import numpy as np
import taichi as ti
import xarray as xr
import pandas as pd
import os
import gsw
import psutil
import sys
from . import physics
from . import bgc_models
from .bgc_models.utils import GLODAP_MAP
from .climatology import generate_restoring_climatology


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

        for var_name, ds in [("Climatology", self.ds_clim), ("Restart", self.ds_restart)]:
            if ds is not None:
                print(f"  -> Loading {var_name}...")
                ds.load()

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
            self.water_mask, self.sponge_width, self.dt_phys,
            self.tau_lateral, self.tau_bottom, self.tau_coast, self.is_global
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

    def setup_io(self):
        self.ds_template = self.ds_t.isel(time=0).drop_vars('time')
        self.out_dir = f"output/{self.exp_name}/{self.bgc_model_choice}"
        os.makedirs(self.out_dir, exist_ok=True)

        static_grid_file = f"{self.out_dir}/static_grid_{self.exp_name}.nc"
        if not os.path.exists(static_grid_file):
            print("Generating Static Grid Metrics File...")
            ds_grid = physics.generate_static_grid(self.ds_template)
            ds_grid.to_netcdf(static_grid_file)

    def setup_restoring(self):
        self.ti_restoring_data = {}
        if self.ds_clim is None:
            return
            
        print("Uploading Restoring Targets (Sponge) to GPU...")
        shape_3d = (self.nz, self.ny, self.nx)
        for model_var in self.bgc_model.names:
            clim_var = GLODAP_MAP.get(model_var, model_var)
            if clim_var in self.ds_clim:
                clim_np = np.nan_to_num(self.ds_clim[clim_var].values).astype(np.float32)
                ti_clim = ti.field(dtype=ti.f32, shape=shape_3d)
                ti_clim.from_numpy(clim_np)
                self.ti_restoring_data[model_var] = ti_clim

    def run(self): 
        nt = self.ds_t['time'].size
        is_glob_int = 1 if self.is_global else 0
        inv_steps = np.float32(1.0 / self.steps_per_day)
        print(f"Starting Simulation ({nt} days)...")
        
        for day in range(nt):
            print(f"  Day {day+1} / {nt}")
            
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

            # Push daily 3D ocean fields to GPU once
            self.ti_temp.from_numpy(t)
            self.ti_u.from_numpy(u.astype(np.float32, copy=False))
            self.ti_v.from_numpy(v.astype(np.float32, copy=False))
            self.ti_rho.from_numpy(rho_3d)
            
            # Filter U/V and compute W, MLD, Kz on GPU
            for _ in range(self.num_uv_filter):
                physics.filter_uv_checkerboard_ti(self.ti_u, self.ti_v, self.ti_u_temp, self.ti_v_temp, self.ti_dz)
                physics.copy_uv_back_ti(self.ti_u, self.ti_v, self.ti_u_temp, self.ti_v_temp)
            
            physics.calculate_w_rigid_lid_ti(self.ti_u, self.ti_v, self.ti_dz, self.ti_dx, self.ti_dy, self.ti_w) 
            physics.calculate_mld_ti(self.ti_rho, self.ti_dz, self.ti_mld)
            
            if self.ds_k is None:
                physics.calculate_full_kz_ti(
                    self.ti_mld, self.ti_rho, self.ti_dz, self.ti_kz,
                    k_mld_max=0.05, k_bg_min=1e-6, k_deep_max=1e-4, k_boundary=1e-4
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
            current_time = self.ds_t.isel(time=day).time.values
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

            self.save_day(
                day, current_time, par_3d_daily, rho_3d, kz_3d_np, t, s, u, v, mld_2d_np,
                sw_day_da.mean('time').values, wind_day_da.mean('time').values, ice_day_da.mean('time').values
            )

    def save_day(self, day, current_time, par_3d, rho_3d, kz_3d_np, t, s, u, v, mld_2d_np, sw, wind_surf, ice_surf):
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

        ds_out.to_netcdf(fname)
        print(f"    -> Saved {fname}")
        if 'nitrate' in data_map:
            nit_np = data_map['nitrate']
            print(f"    -> Nitrate Mean, Min, Max: {np.nanmean(nit_np):.1f}, {np.nanmin(nit_np):.1f}, {np.nanmax(nit_np):.1f}")