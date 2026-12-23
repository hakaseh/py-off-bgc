import numpy as np
import taichi as ti
import xarray as xr
import pandas as pd
import os
import gsw
import sys
from datetime import datetime
from . import physics
from . import bgc_models

# --- Lightweight GPU Field Helpers ---
@ti.kernel
def copy_clamp_field_ti(src: ti.template(), dst: ti.template()):
    for k, j, i in dst:
        dst[k, j, i] = ti.max(0.0, src[k, j, i])

@ti.kernel
def clamp_field_ti(field: ti.template()):
    for k, j, i in field:
        field[k, j, i] = ti.max(0.0, field[k, j, i])

@ti.kernel
def zero_field_ti(field: ti.template()):
    for k, j, i in field:
        field[k, j, i] = 0.0

@ti.kernel
def accumulate_field_ti(acc: ti.template(), src: ti.template(), weight: ti.f32):
    for k, j, i in acc:
        acc[k, j, i] += src[k, j, i] * weight


class OfflineSimulator:
    def __init__(self, 
                 bgc_model_choice, 
                 exp_name, 
                 dt_phys, 
                 bgc_params=None,
                 num_uv_filter=0,
                 sponge_width=5, 
                 tau_lateral=432000.0, 
                 tau_bottom=5184000.0,
                 tau_coast=432000.0, 
                 is_global=False,
                 forcing_save_flags=None):
        
        self.bgc_model_choice = bgc_model_choice
        self.exp_name = exp_name
        self.dt_phys = dt_phys
        self.steps_per_day = int(86400 / self.dt_phys)
        self.bgc_params = bgc_params
        self.num_uv_filter = num_uv_filter
        self.sponge_width = sponge_width
        self.tau_lateral = tau_lateral
        self.tau_bottom = tau_bottom
        self.tau_coast = tau_coast
        self.is_global = is_global
        self.forcing_save_flags = forcing_save_flags or {}      
        
        self.bgc_model = None
        self.ds_clim = None

    def setup_grid(self):
        print("Initializing Grid...")
        if self.ds_t['lat'].ndim == 2:
            self.dx, self.dy = physics.calculate_metrics_curvilinear(self.ds_t['lon'].values, self.ds_t['lat'].values)
            self.lon_2d = self.ds_t['lon'].values
            self.lat_2d = self.ds_t['lat'].values
        else:
            self.dx, self.dy = physics.calculate_grid_metrics(self.ds_t)
            self.lon_2d, self.lat_2d = np.meshgrid(self.ds_t['lon'].values, self.ds_t['lat'].values)
            
        self.nz, self.ny, self.nx = self.ds_t.depth.size, self.ds_t.lat.size, self.ds_t.lon.size
        dz_1d = physics.calculate_dz_from_centers(self.ds_t['depth'].values)
        self.dz_3d = np.tile(dz_1d[:, None, None], (1, self.ny, self.nx))
        self.p_3d = self.ds_t['depth'].values[:, None, None]
        
        ref_val = self.ds_t.isel(time=0).values if 'time' in self.ds_t.dims else self.ds_t.values
        self.water_mask = ~np.isnan(ref_val) 
        self.dz_static = np.where(self.water_mask, self.dz_3d, 0.0).astype(np.float32)
        self.min_dz = float(np.min(np.where(self.dz_static > 1e-6, self.dz_static, 1e6)))

        print("Generating Restoring Map...")
        self.nudge_map = physics.create_restoring_weights(
            water_mask=self.water_mask,
            sponge_width=self.sponge_width,
            dt=self.dt_phys,
            tau_lateral=self.tau_lateral,
            tau_bottom=self.tau_bottom,
            tau_coast=self.tau_coast,
            is_global=self.is_global,
        ).astype(np.float32)

        self.allocate_taichi_memory()

    def allocate_taichi_memory(self):
        print("Allocating GPU Memory (Taichi Fields)...")
        shape_3d = (self.nz, self.ny, self.nx)
        shape_2d = (self.ny, self.nx)

        # 3D Fields
        self.ti_u = ti.field(dtype=ti.f32, shape=shape_3d)
        self.ti_v = ti.field(dtype=ti.f32, shape=shape_3d)
        self.ti_w = ti.field(dtype=ti.f32, shape=(self.nz + 1, self.ny, self.nx))        
        self.ti_u_temp = ti.field(dtype=ti.f32, shape=shape_3d)
        self.ti_v_temp = ti.field(dtype=ti.f32, shape=shape_3d)
        self.ti_temp = ti.field(dtype=ti.f32, shape=shape_3d)
        self.ti_rho = ti.field(dtype=ti.f32, shape=shape_3d)
        self.ti_kz = ti.field(dtype=ti.f32, shape=shape_3d)
        self.ti_dz = ti.field(dtype=ti.f32, shape=shape_3d)
        self.ti_tracer_new = ti.field(dtype=ti.f32, shape=shape_3d)
        self.ti_cp = ti.field(dtype=ti.f32, shape=shape_3d)
        self.ti_dp = ti.field(dtype=ti.f32, shape=shape_3d)
        self.ti_nudge_map = ti.field(dtype=ti.f32, shape=shape_3d)
        self.ti_par_daily = ti.field(dtype=ti.f32, shape=shape_3d)

        # 2D Fields
        self.ti_dx = ti.field(dtype=ti.f32, shape=shape_2d)
        self.ti_dy = ti.field(dtype=ti.f32, shape=shape_2d)
        self.ti_mld = ti.field(dtype=ti.f32, shape=shape_2d)
        self.ti_sw_surf = ti.field(dtype=ti.f32, shape=shape_2d)
        self.ti_o2_sat = ti.field(dtype=ti.f32, shape=shape_2d)
        self.ti_temp_surf = ti.field(dtype=ti.f32, shape=shape_2d)
        self.ti_wind_surf = ti.field(dtype=ti.f32, shape=shape_2d)
        self.ti_ice_surf = ti.field(dtype=ti.f32, shape=shape_2d)
        self.ti_dz_surf = ti.field(dtype=ti.f32, shape=shape_2d)

        # Upload static geometry & restoring weights once
        self.ti_dz.from_numpy(self.dz_static)
        self.ti_dx.from_numpy(self.dx.astype(np.float32, copy=False))
        self.ti_dy.from_numpy(self.dy.astype(np.float32, copy=False))
        self.ti_dz_surf.from_numpy(self.dz_static[0, :, :])
        self.ti_nudge_map.from_numpy(self.nudge_map)

        # Inside allocate_taichi_memory(self):
        self.ti_f_cor = ti.field(dtype=ti.f32, shape=(self.ny, self.nx))
        f_np = (2.0 * 7.2921159e-5 * np.sin(np.deg2rad(self.lat_2d))).astype(np.float32)
        self.ti_f_cor.from_numpy(f_np)
        self.ti_rho_qg = ti.field(dtype=ti.f32, shape=(self.nz, self.ny, self.nx))
        self.ti_rho_tmp = ti.field(dtype=ti.f32, shape=(self.nz, self.ny, self.nx))
        self.ti_n2_prof = ti.field(dtype=ti.f32, shape=(self.nz + 1,))
        self.ti_qx = ti.field(dtype=ti.f32, shape=(self.nz, self.ny, self.nx))
        self.ti_qy = ti.field(dtype=ti.f32, shape=(self.nz, self.ny, self.nx))
        self.ti_qg_rhs = ti.field(dtype=ti.f32, shape=(self.nz + 1, self.ny, self.nx))
        # Note: you can reuse self.ti_cp and self.ti_dp if their shape is >= (nz+1, ny, nx), or allocate:
        self.ti_qg_cp = ti.field(dtype=ti.f32, shape=(self.nz + 1, self.ny, self.nx))
        self.ti_qg_dp = ti.field(dtype=ti.f32, shape=(self.nz + 1, self.ny, self.nx))
    
    
    def setup_io(self):
        self.ds_template = self.ds_t.isel(time=0).drop_vars('time')
        self.out_dir = f"output/{self.exp_name}/{self.bgc_model_choice}"
        os.makedirs(self.out_dir, exist_ok=True)

        static_grid_file = f"{self.out_dir}/static_grid_{self.exp_name}.nc"
        if not os.path.exists(static_grid_file):
            print("Generating Static Grid Metrics File...")
            ds_grid = physics.generate_static_grid(self.ds_template)
            ds_grid.to_netcdf(static_grid_file, engine='h5netcdf')

    def _extract_clim_da(self, obj, clim_var: str, model_var: str):
        """Extract a DataArray for `clim_var` / `model_var` from a Dataset or DataArray."""
        if isinstance(obj, xr.DataArray):
            return obj
        if isinstance(obj, xr.Dataset):
            for candidate in (clim_var, model_var, clim_var.lower(), model_var.lower()):
                if candidate in obj.data_vars:
                    return obj[candidate]
            if len(obj.data_vars) == 1:
                only_name = next(iter(obj.data_vars))
                return obj[only_name]
        return None

    def setup_restoring(self):
        self.ti_restoring_data = {}
        self.clim_data = {}
        self._last_clim_key = {}
        if not self.ds_clim:
            return

        print("Preparing Restoring Targets (Sponge)...")
        shape_3d = (self.nz, self.ny, self.nx)
        t0 = self.ds_t["time"].values[0]

        for model_var in self.bgc_model.names:
            if model_var not in self.ds_clim:
                continue

            obj = self.ds_clim[model_var]
            da_clim = obj[model_var] if isinstance(obj, xr.Dataset) else obj

            ordered_dims = [d for d in ("time", "depth", "lat", "lon") if d in da_clim.dims]
            if ordered_dims and list(da_clim.dims) != ordered_dims:
                da_clim = da_clim.transpose(*ordered_dims)

            self.clim_data[model_var] = da_clim
            self.ti_restoring_data[model_var] = ti.field(dtype=ti.f32, shape=shape_3d)

        # Populate initial restoring fields at t0
        self.update_restoring_targets(t0, force=True)

    def _get_clim_time_key(self, da_clim: xr.DataArray, current_time):
        """Return a hashable key identifying which time slice `_select_clim_for_time` will pick."""
        if "time" not in da_clim.dims or da_clim.sizes["time"] <= 1:
            return "static"

        n_time = da_clim.sizes["time"]
        time_vals = da_clim["time"].values
        is_cftime = len(time_vals) > 0 and hasattr(time_vals[0], "year") and not isinstance(
            time_vals[0], (np.datetime64, pd.Timestamp)
        )

        if is_cftime:
            years = np.array([t.year for t in time_vals])
            months = np.array([t.month for t in time_vals])
            doys = np.array([t.dayofyear for t in time_vals])
            target_month = current_time.month
            target_doy = current_time.dayofyear
        else:
            ts_index = pd.DatetimeIndex(time_vals)
            target_ts = pd.Timestamp(current_time)
            years = ts_index.year.to_numpy()
            months = ts_index.month.to_numpy()
            doys = ts_index.dayofyear.to_numpy()
            target_month = target_ts.month
            target_doy = target_ts.dayofyear

        if len(np.unique(years)) > 1:
            da_sel = da_clim["time"].sel(time=current_time, method="nearest")
            return ("multi", str(da_sel.values))

        if n_time == 12 and len(np.unique(months)) == 12:
            return ("monthly", int(np.argmin(np.abs(months - target_month))))

        raw_diff = np.abs(doys - target_doy)
        circular_diff = np.minimum(raw_diff, 365.25 - raw_diff)
        return ("doy", int(np.argmin(circular_diff)))

    def update_restoring_targets(self, current_time, force: bool = False):
        """Refresh GPU restoring targets only when the active climatology time slice changes."""
        if not self.clim_data:
            return

        for model_var, da_clim in self.clim_data.items():
            key = self._get_clim_time_key(da_clim, current_time)
            if not force and self._last_clim_key.get(model_var) == key:
                continue

            arr_3d = self._select_clim_for_time(da_clim, current_time)
            arr_3d = np.where(self.water_mask, arr_3d, 0.0).astype(np.float32, copy=False)
            self.ti_restoring_data[model_var].from_numpy(arr_3d)
            self._last_clim_key[model_var] = key

    def prepare_forcing(self, ds_forcing, ds_clim=None, ds_restart=None):
        print("Ingesting aligned forcing datasets...")

        self.ds_t = ds_forcing["T"]
        self.ds_s = ds_forcing["S"]
        self.ds_u = ds_forcing["U"]
        self.ds_v = ds_forcing["V"]
        self.ds_sw = ds_forcing["SW"]
        self.ds_k = ds_forcing.get("K")

        self.ds_wind = ds_forcing.get("WIND") if ds_forcing.get("WIND") is not None else xr.zeros_like(self.ds_sw)
        self.ds_ice = ds_forcing.get("ICE") if ds_forcing.get("ICE") is not None else xr.zeros_like(self.ds_sw)

        self.ds_clim = ds_clim
        self.ds_restart = ds_restart

        if isinstance(self.ds_clim, dict):
            print("  -> Loading Climatology variables...")
            for var_name, clim_obj in self.ds_clim.items():
                if clim_obj is not None:
                    clim_obj.load()
        elif self.ds_clim is not None:
            print("  -> Loading Climatology...")
            self.ds_clim.load()

        if self.ds_restart is not None:
            print("  -> Loading Restart...")
            self.ds_restart.load()

        self.setup_grid()
        print(f"Initializing BGC Model: {self.bgc_model_choice}...")
        self.bgc_model = bgc_models.get_model(
            self.bgc_model_choice, self.nz, self.ny, self.nx,
            self.water_mask, params=self.bgc_params
        )
        self.bgc_model.initialize(ds_restart=ds_restart, ds_clim=self.ds_clim)

        if ds_restart is not None:
            ds_restart.close()

        self.setup_io()
        self.setup_restoring()
    
    def _select_clim_for_time(self, da_clim: xr.DataArray, current_time) -> np.ndarray:
        """Select a 3D float32 array for `current_time` across 0/1-step, single-year, or multi-year data."""
        if "time" not in da_clim.dims:
            return np.nan_to_num(da_clim.values).astype(np.float32, copy=False)

        n_time = da_clim.sizes["time"]
        if n_time == 0:
            print(
                f"WARNING: Climatology '{da_clim.name or 'unknown'}' has time dimension of size 0; "
                "falling back to zeros."
            )
            return np.zeros((self.nz, self.ny, self.nx), dtype=np.float32)

        if n_time == 1:
            return np.nan_to_num(da_clim.isel(time=0).values).astype(np.float32, copy=False)

        clim_time = da_clim["time"]
        time_vals = clim_time.values

        is_cftime = len(time_vals) > 0 and hasattr(time_vals[0], "year") and not isinstance(
            time_vals[0], (np.datetime64, pd.Timestamp)
        )

        if is_cftime:
            years = np.array([t.year for t in time_vals])
            months = np.array([t.month for t in time_vals])
            doys = np.array([t.dayofyear for t in time_vals])
            target_month = current_time.month
            target_doy = current_time.dayofyear
        else:
            ts_index = pd.DatetimeIndex(time_vals)
            target_ts = pd.Timestamp(current_time)
            years = ts_index.year.to_numpy()
            months = ts_index.month.to_numpy()
            doys = ts_index.dayofyear.to_numpy()
            target_month = target_ts.month
            target_doy = target_ts.dayofyear

        n_years = len(np.unique(years))

        # Multi-year data -> nearest actual timestamp
        if n_years > 1:
            da_sel = da_clim.sel(time=current_time, method="nearest")
            return np.nan_to_num(da_sel.values).astype(np.float32, copy=False)

        # Single-year monthly climatology (12 distinct months) -> match month
        if n_time == 12 and len(np.unique(months)) == 12:
            idx = int(np.argmin(np.abs(months - target_month)))
            return np.nan_to_num(da_clim.isel(time=idx).values).astype(np.float32, copy=False)

        # Single-year sub-monthly data -> nearest day-of-year (with year wrap-around)
        raw_diff = np.abs(doys - target_doy)
        circular_diff = np.minimum(raw_diff, 365.25 - raw_diff)
        idx = int(np.argmin(circular_diff))
        return np.nan_to_num(da_clim.isel(time=idx).values).astype(np.float32, copy=False)

    
    def run(self): 
        nt = self.ds_t['time'].size
        is_glob_int = 1 if self.is_global else 0
        inv_steps = np.float32(1.0 / self.steps_per_day)
        print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] Starting Simulation ({nt} days)...", flush=True)

        for day in range(nt):
            current_time = self.ds_t.isel(time=day).time.values
            print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] Day {day+1} / {nt} ({str(current_time)[:10]})", flush=True)

            # Refresh sponge restoring targets if month / climatology slice changed
            self.update_restoring_targets(current_time)        
            
            # 1. Load Daily Ocean Forcing
            t = np.nan_to_num(self.ds_t.isel(time=day).values).astype(np.float32, copy=False)
            s = np.maximum(np.nan_to_num(self.ds_s.isel(time=day).values), 0.0)
            u = np.nan_to_num(self.ds_u.isel(time=day).values).copy()
            v = np.nan_to_num(self.ds_v.isel(time=day).values).copy()
            
            # 2. Physics & State Setup
            SA = gsw.SA_from_SP(s, self.p_3d, self.lon_2d, self.lat_2d)
            CT = gsw.CT_from_pt(SA, t)
            rho_3d = np.where(self.water_mask, gsw.sigma0(SA, CT), 0.0).astype(np.float32)
            u[~self.water_mask] = 0.0
            v[~self.water_mask] = 0.0

            # Compute horizontally-averaged locally-referenced N^2(z) for QG Omega
            n2_3d, _ = gsw.Nsquared(SA, CT, self.p_3d, lat=self.lat_2d[np.newaxis, :, :], axis=0)
            # Restrict reference N^2(z) to deep open-ocean columns (e.g. wet below ~500-1000 m)
            # so unstratified winter shelves / subarctic mixed layers don't under-bias N^2
            deep_col = self.water_mask[min(25, self.nz - 1), :, :]
            valid_if = (
                self.water_mask[:-1, :, :] &
                self.water_mask[1:, :, :] &
                deep_col[np.newaxis, :, :] &
                np.isfinite(n2_3d)
            )
            n2_prof_np = np.full(self.nz + 1, 2e-5, dtype=np.float32)
            for k in range(self.nz - 1):
                if np.any(valid_if[k]):
                    # 75th percentile preserves stratified thermocline reference against winter MLD zeros
                    n2_ref = np.percentile(np.clip(n2_3d[k][valid_if[k]], 1e-6, 1e-2), 75)
                    n2_prof_np[k + 1] = max(1e-5, float(n2_ref))
            self.ti_n2_prof.from_numpy(n2_prof_np)
            self.ti_rho_qg.from_numpy(rho_3d)     
            
            # Push daily 3D ocean fields to GPU once
            self.ti_temp.from_numpy(t)
            self.ti_u.from_numpy(u.astype(np.float32, copy=False))
            self.ti_v.from_numpy(v.astype(np.float32, copy=False))
            self.ti_rho.from_numpy(rho_3d)
            
            # Filter U/V and compute W, MLD, Kz on GPU
            for _ in range(self.num_uv_filter):
                physics.filter_uv_checkerboard_ti(self.ti_u, self.ti_v, self.ti_u_temp, self.ti_v_temp, self.ti_dz)
                physics.copy_uv_back_ti(self.ti_u, self.ti_v, self.ti_u_temp, self.ti_v_temp)
            
            physics.calculate_mld_ti(self.ti_rho, self.ti_dz, self.ti_mld)
            
            if self.ds_k is None:
                physics.calculate_full_kz_ti(
                    self.ti_mld, self.ti_rho, self.ti_dz, self.ti_kz,
                    k_mld_max=0.05, k_bg_min=1e-6, k_deep_max=1e-4, k_boundary=1e-4
                )
                physics.calculate_w_qg_ti(
                    self.ti_u, self.ti_v, self.ti_rho_qg, self.ti_rho_tmp,
                    self.ti_dz, self.ti_dx, self.ti_dy,
                    self.ti_f_cor, self.ti_n2_prof, self.ti_w,
                    self.ti_qx, self.ti_qy, self.ti_qg_rhs,
                    self.ti_qg_cp, self.ti_qg_dp,
                    num_rho_filter=self.num_uv_filter, n_iters=120, omega=1.35
                )
            else:
                k_val = np.nan_to_num(self.ds_k.isel(time=day).values).astype(np.float32, copy=False)
                self.ti_kz.from_numpy(k_val)

            # Upload daily-constant O2 surface fields once
            if "oxygen" in self.bgc_model.tracers:
                o2_sat_umol_kg = gsw.O2sol_SP_pt(s[0, :, :], t[0, :, :])
                o2_sat_mmol_m3 = o2_sat_umol_kg * ((rho_3d[0, :, :] + 1000.0) / 1000.0)
                self.ti_o2_sat.from_numpy(o2_sat_mmol_m3.astype(np.float32, copy=False))
                self.ti_temp_surf.from_numpy(t[0, :, :])

            # 3. Load & Align Sub-Daily Atmospheric Forcing
            day_start = current_time.astype("datetime64[D]").astype("datetime64[ns]")
            date_str = str(day_start)[:10]
            step_times = day_start + np.arange(self.steps_per_day) * np.timedelta64(int(self.dt_phys), "s")
                        
            sw_day_da = self.ds_sw.sel(time=slice(date_str, date_str)).load()
            wind_day_da = self.ds_wind.sel(time=slice(date_str, date_str)).load()
            ice_day_da = self.ds_ice.sel(time=slice(date_str, date_str)).load()

            if "time" not in sw_day_da.dims: sw_day_da = sw_day_da.expand_dims("time")
            if "time" not in wind_day_da.dims: wind_day_da = wind_day_da.expand_dims("time")
            if "time" not in ice_day_da.dims: ice_day_da = ice_day_da.expand_dims("time")
            
            sw_steps = np.nan_to_num(sw_day_da.sel(time=step_times, method='nearest').values).astype(np.float32)
            wind_steps = np.nan_to_num(wind_day_da.sel(time=step_times, method='nearest').values).astype(np.float32)
            ice_steps = np.nan_to_num(ice_day_da.sel(time=step_times, method='nearest').values).astype(np.float32)

            zero_field_ti(self.ti_par_daily)

            # --- SUB-STEPPED LOOP (100% GPU-RESIDENT) ---
            for step in range(self.steps_per_day):
                # Upload tiny 2D surface forcing only when values change
                if step == 0 or not np.array_equal(sw_steps[step], sw_steps[step - 1]):
                    self.ti_sw_surf.from_numpy(sw_steps[step])
                if step == 0 or not np.array_equal(wind_steps[step], wind_steps[step - 1]):
                    self.ti_wind_surf.from_numpy(wind_steps[step])
                if step == 0 or not np.array_equal(ice_steps[step], ice_steps[step - 1]):
                    self.ti_ice_surf.from_numpy(ice_steps[step])
                
                # A. ADVECTION (GPU)
                for name, tr_field in self.bgc_model.tracers.items():
                    physics.advection_3d_tvd_ti(
                        tr_field, self.ti_tracer_new,
                        self.ti_u, self.ti_v, self.ti_w,
                        self.ti_dz, self.ti_dx, self.ti_dy,
                        float(self.dt_phys), is_glob_int
                    )
                    copy_clamp_field_ti(self.ti_tracer_new, tr_field)

                # B. RESTORING (GPU)
                for var_name, ti_clim in self.ti_restoring_data.items():
                    physics.apply_restoring_ti(
                        self.bgc_model.tracers[var_name],
                        ti_clim,
                        self.ti_nudge_map
                    )

                # C. BIOLOGY & SINKING (GPU)
                par_3d_ti = self.bgc_model.biology_step(
                    self.ti_temp, self.ti_sw_surf, self.ti_ice_surf, self.ti_dz, self.dt_phys
                )
                accumulate_field_ti(self.ti_par_daily, par_3d_ti, inv_steps)
                self.bgc_model.sinking_step(self.ti_dz, self.min_dz, self.dt_phys)

                # D. AIR-SEA O2 FLUX (GPU, updates k=0 directly)
                if "oxygen" in self.bgc_model.tracers:
                    physics.calc_o2_flux_ti(
                        self.bgc_model.tracers["oxygen"],
                        self.ti_o2_sat, self.ti_temp_surf,
                        self.ti_wind_surf, self.ti_ice_surf,
                        self.ti_dz_surf, float(self.dt_phys)
                    )

                # E. VERTICAL DIFFUSION (GPU)
                for name, tr_field in self.bgc_model.tracers.items():
                    physics.diffusion_implicit_vertical_ti(
                        tr_field, self.ti_kz, self.ti_dz,
                        self.ti_cp, self.ti_dp, float(self.dt_phys)
                    )
                    clamp_field_ti(tr_field)
                
            # Pull diagnostics to CPU once per day for NetCDF I/O
            mld_2d_np = self.ti_mld.to_numpy()
            kz_3d_np = self.ti_kz.to_numpy()
            par_3d_daily = self.ti_par_daily.to_numpy()
            w_raw_np = self.ti_w.to_numpy()
            w_3d_np = 0.5 * (w_raw_np[:-1, :, :] + w_raw_np[1:, :, :])

            self.save_day(
                day, current_time, par_3d_daily, rho_3d, kz_3d_np, w_3d_np, t, s, u, v, mld_2d_np,
                sw_day_da.mean('time').values, wind_day_da.mean('time').values, ice_day_da.mean('time').values
            )

    def save_day(self, day, current_time, par_3d, rho_3d, kz_3d_np, w_3d_np, t, s, u, v, mld_2d_np, sw, wind_surf, ice_surf):
        # Pull all 3D tracers from GPU once per day
        data_map = self.bgc_model.get_tracers_numpy()
        data_map['PAR'] = par_3d
        ds_out = xr.Dataset(coords=self.ds_template.coords)
        
        for var, arr in data_map.items():
            ds_out[var] = (self.ds_template.dims, np.where(self.water_mask, arr, np.nan))
            if var == 'PAR':
                ds_out[var].attrs = {'units': 'W/m2', 'long_name': 'Photosynthetically Active Radiation'}
            elif 'chl' in var:
                ds_out[var].attrs = {'units': 'mg/m3'}                  
            else:
                ds_out[var].attrs = {'units': 'mmol/m3'}  
                
        dims_2d = [dim for dim in self.ds_template.dims if dim != 'depth']
        mask_2d = self.water_mask[0, :, :] 
        
        ds_out['sigma0'] = (self.ds_template.dims, np.where(self.water_mask, rho_3d, np.nan).astype(np.float32))
        ds_out['sigma0'].attrs = {'units': 'kg/m3', 'long_name': 'Potential Density Anomaly (Sigma-0)'}

        ds_out['w'] = (self.ds_template.dims, np.where(self.water_mask, w_3d_np, np.nan).astype(np.float32))
        ds_out['w'].attrs = {'units': 'm/s', 'long_name': 'Vertical velocity'}
        
        ds_out['MLD'] = (dims_2d, np.where(mask_2d, mld_2d_np, np.nan))
        ds_out['MLD'].attrs = {'units': 'm', 'long_name': 'Mixed Layer Depth'}

        forcing_map = {
            'T': {'data': t, 'units': 'celcius', 'long_name': 'Temperature'},
            'S': {'data': s, 'units': 'psu', 'long_name': 'Salinity'},
            'U': {'data': u, 'units': 'm/s', 'long_name': 'Zonal velocity'},
            'V': {'data': v, 'units': 'm/s', 'long_name': 'Meridional velocity'},
            'K': {'data': kz_3d_np, 'units': 'm2/s', 'long_name': 'Vertical eddy diffusivity'},
            'SW': {'data': sw, 'units': 'W/m2', 'long_name': 'Shortwave radiation'},
            'WIND': {'data': wind_surf, 'units': 'm/s', 'long_name': 'Wind speed'},
            'ICE': {'data': ice_surf, 'units': '-', 'long_name': 'Sea ice concentration'}
        }

        for yaml_key, meta in forcing_map.items():
            if self.forcing_save_flags.get(yaml_key, False):
                if meta['data'].ndim == 2:
                    ds_out[yaml_key] = (dims_2d, np.where(mask_2d, meta['data'], np.nan))
                else:
                    ds_out[yaml_key] = (self.ds_template.dims, np.where(self.water_mask, meta['data'], np.nan))
                ds_out[yaml_key].attrs = {'units': meta['units'], 'long_name': meta['long_name']}

        ds_out = ds_out.expand_dims(time=[current_time])
        t_str = pd.to_datetime(current_time).strftime('%Y%m%d')
        fname = f"{self.out_dir}/output_{self.exp_name}_{self.bgc_model_choice}_{t_str}.nc"
        
        if os.path.exists(fname):
            try:
                os.remove(fname)  
            except PermissionError:
                print(f"  [Error] Cannot overwrite {fname}. Skipping save.")
                return 

        ds_out.to_netcdf(fname, engine='h5netcdf')
        print(f"    -> Saved {fname}")
        if 'nitrate' in data_map:
            nit_np = data_map['nitrate']
            print(f"    -> Nitrate Mean, Min, Max: {np.nanmean(nit_np):.1f}, {np.nanmin(nit_np):.1f}, {np.nanmax(nit_np):.1f}")
