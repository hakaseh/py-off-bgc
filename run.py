import os
import sys
import glob
import yaml
import shutil
import warnings
import numpy as np
import xarray as xr
import taichi as ti
from src.utils import dims_ds, slice_ds
from src.simulator import OfflineSimulator

def _load_local_var(filepath, varname):
    # Check if the path is a glob pattern (contains wildcards)
    if '*' in filepath or '?' in filepath:
        # Check if the pattern actually matches any files
        if not glob.glob(filepath):
            raise FileNotFoundError(f"No files matched the pattern: {filepath}")
        
        ds = xr.open_mfdataset(filepath, engine='h5netcdf', parallel=True, chunks={'time': 10}, data_vars=None)
    else:
        # It's a single file
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Missing input file: {filepath}")
            
        ds = xr.open_dataset(filepath, engine='h5netcdf')  

    return ds[varname]

def _is_kelvin(da: xr.DataArray) -> bool:
    raw_units = str(da.attrs.get("units", "")).strip().lower()
    norm = raw_units.replace(" ", "").replace("_", "")

    # 1. Explicit units check (avoid matching "degc" or "celsius")
    if norm in {"k", "kelvin", "degk", "degreesk", "degreeakelvin", "degreeskelvin"}:
        return True
    if "kelvin" in raw_units or norm.endswith("k") and "c" not in norm:
        return True

    # 2. Value-range fallback (ocean T in °C is ~ [-2, 35], in K is ~ [271, 308])
    sample = da.isel(time=0, depth=0)
    vals = sample.values
    finite = vals[np.isfinite(vals)]
    if finite.size > 0 and float(np.median(finite)) > 150.0:
        return True

    return False

def run_simulation(cfg, config_file_path, run_name):
    # Initialize Taichi (Allows config to toggle GPU/CPU)
    if cfg.get('USE_GPU', False) == True:
        ti.init(arch=ti.metal, default_fp=ti.f32, fast_math=True)
    else:
        if not cfg['CPU_THREADS']:
            # YAML did not provide it, so we leave the argument out entirely
            ti.init(arch=ti.cpu, default_fp=ti.f32, fast_math=True)
        else:
            # YAML provided a number, so we pass the argument
            ti.init(arch=ti.cpu, default_fp=ti.f32, fast_math=True, cpu_max_num_threads=cfg['CPU_THREADS'])

    lon0, lon1 = cfg['LON_BOUNDS']
    lat0, lat1 = cfg['LAT_BOUNDS']
    dep0, dep1 = cfg['DEPTH_BOUNDS']
    date0, date1 = cfg['DATE_BOUNDS']
    
    lat_range = slice(lat0, lat1)
    lon_range = slice(lon0, lon1)
    depth_range = slice(dep0, dep1)
    time_range = slice(date0, date1)

    print(f"Loading forcing data...")

    # 1. Check which wind inputs have valid file paths
    # Extract the FORCING dictionary first
    forcing_cfg = cfg.get('FORCING', {})
    
    # Check the nested keys
    wind_defined = forcing_cfg.get('WIND', {}).get('FILE') is not None
    wind_u_defined = forcing_cfg.get('WIND_U', {}).get('FILE') is not None
    wind_v_defined = forcing_cfg.get('WIND_V', {}).get('FILE') is not None
    wind_uv_defined = wind_u_defined and wind_v_defined

    # 2. Check for missing U or V pairs
    if wind_u_defined != wind_v_defined:
        raise ValueError("Configuration Error: WIND_U and WIND_V must both be defined together.")

    # 3. Throw an error if BOTH or NEITHER are defined
    if wind_defined and wind_uv_defined:
        raise ValueError(
            "Configuration Error: Both WIND and WIND_U/WIND_V are defined. "
            "Provide either the total wind magnitude OR the U/V components, not both."
        )
    elif not wind_defined and not wind_uv_defined:
        warnings.warn(
                "No wind forcing defined in configuration. Wind fields will default to zero, "
                "resulting in zero air-sea gas flux for this simulation."
            )

    # 1. Create empty dictionary
    datasets = {}

    # 2. LOAD AND SLICE ALL VARIABLES FIRST
    for var_key, var_data in cfg['FORCING'].items():
        file_path = var_data.get('FILE', False)
        internal_name = var_data.get('NAME', False)
        
        if not file_path:
            datasets[var_key] = None
            continue
        
        print(f"Loading and subsetting {var_key} from {file_path}...")
        ds_raw = _load_local_var(file_path, internal_name)
        ds_dimmed = dims_ds(ds_raw, cfg)
        
        # SLICE IMMEDIATELY (Reduces memory footprint massively before interpolation)
        try:
            datasets[var_key] = slice_ds(ds_dimmed, cfg)
        except Exception as e:
            raise ValueError(f"Failed to slice {var_key}. Check if bounds exist in data. Error: {e}")
    # this is the sliced reference dataset used for interpolation and benchmarking.
    ref_ocean = datasets.get('T')
    # at least three grid cells are required along each of lon, lat, and depth
    print(f"Sliced dimension sizes are: {ref_ocean.sizes}")
    # 2.5 ALIGN OCEAN VELOCITIES ('U', 'V') TO TEMPERATURE ('T') GRID
    for vel_var in ['U', 'V']:
        ds_vel = datasets.get(vel_var)
        # Convert cm/s -> m/s when units say cm/s (or values clearly look like cm/s)
        units = ds_vel.attrs.get('units', '').strip().lower().replace(' ', '')
        is_cm_s = units in ['cm/s', 'cms-1', 'cm.s-1', 'centimeter/second', 'centimeters/second']
        if not is_cm_s and not units:
            # Fallback if units attribute is missing: max surface ocean speed on Day 1 > 10 is almost certainly cm/s
            ds_vel_1 = ds_vel.isel(time=0,depth=0)
            max_abs = float(np.nanmax(np.abs(ds_vel_1.where(ds_vel_1 != 0.0).values)))
            if max_abs > 10.0:
                is_cm_s = True
        if is_cm_s:
            print(f"Converting {vel_var} from cm/s to m/s...")
            # update ds_vel instead of datasets[vel_var] as it is used for u/v interpolation below
            ds_vel = ds_vel * 0.01
            datasets[vel_var] = ds_vel
            datasets[vel_var].attrs['units'] = 'm/s'
            
        # Interpolation of U and V to the temperature grid    
        shape_mismatch = (
            ds_vel.sizes['lat'] != ref_ocean.sizes['lat']
            or ds_vel.sizes['lon'] != ref_ocean.sizes['lon']
        )
        coord_mismatch = (
            not shape_mismatch
            and (
                not np.allclose(ds_vel['lat'].values, ref_ocean['lat'].values, atol=1e-4)
                or not np.allclose(ds_vel['lon'].values, ref_ocean['lon'].values, atol=1e-4)
            )
        )
        if shape_mismatch or coord_mismatch:
            print(f"Grid/coord mismatch in {vel_var}: Interpolating to T grid...")
            # Mask zeroed land values to NaN so land doesn't dilute ocean currents during interp
            ds_vel_clean = ds_vel.where(ds_vel != 0.0)
            ds_vel_interp = (
                ds_vel_clean.interp(
                    lat=ref_ocean['lat'],
                    lon=ref_ocean['lon'],
                    method='linear',
                )
                .ffill(dim="lat").bfill(dim="lat")
                .ffill(dim="lon").bfill(dim="lon")
                .fillna(0.0)
            )
            # Preserve original attributes/name cleanly
            ds_vel_interp.name = ds_vel.name
            ds_vel_interp.attrs.update(ds_vel.attrs)
            datasets[vel_var] = ds_vel_interp
    
    if _is_kelvin(ref_ocean):
        print("Converting T from Kelvin to Celsius...")
        datasets["T"] = datasets["T"] - 273.15
        datasets["T"].attrs["units"] = "degC"
        ref_ocean = datasets["T"]  

    # 3. CALCULATE WIND MAGNITUDE (Outside the loop, after U and V are loaded)
    if datasets.get("WIND_U") is not None and datasets.get("WIND_V") is not None:            
        datasets["WIND"] = np.sqrt(datasets["WIND_U"]**2 + datasets["WIND_V"]**2)
        print("Calculated WIND magnitude from U and V components.")

    # 4. ALIGN ATMOSPHERIC DATA TO OCEAN DATA (Outside the loop)
    # We use Temperature ('T') as the gold standard "ocean" grid reference
    ref_ocean = datasets.get('T')
    if ref_ocean is not None:
        atmos_vars = ['SW', 'WIND', 'ICE']
        for var in atmos_vars:
            ds_atm = datasets.get(var)
            if ds_atm is not None:
                if var == 'ICE':
                    print("Processing sea ice...")
                    # 1. Fix NaNs before interpolation
                    ds_atm = ds_atm.fillna(0)

                    # 2. Check metadata first (bulletproof for the 0.9% edge case)
                    units = ds_atm.attrs.get('units', '').strip().lower()
                    
                    if units in ['%', 'percent', 'percentage']:
                        print("  -> Metadata indicates percentage. Converting to fraction...")
                        ds_atm = ds_atm / 100.0
                        ds_atm.attrs['units'] = '1' # Update attribute for safety

                    # 3. Fallback: No metadata, but values are clearly > 1
                    elif ds_atm.max().item() > 1.01:
                        print("  -> Values > 1 detected. Assuming percentage and converting to fraction...")
                        ds_atm = ds_atm / 100.0
                        
                    # 4. Fallback warning for the ambiguous case
                    else:
                        print("  -> Assuming sea ice is already a fraction (0-1).")
                
                # To be deleted (leave it for sensitivity test for now)
                #if ds_atm.sizes['time'] != ref_ocean.sizes['time']:
                #    print(f"Temporal mismatch in {var}: Resampling to daily...")
                #    ds_atm = ds_atm.resample(time="1D").mean()
                
                # Force time alignment to fix 00:00 vs 12:00 offsets
                #ds_atm['time'] = ref_ocean['time']

                # Spatial Check
                if ds_atm.sizes['lat'] != ref_ocean.sizes['lat'] or ds_atm.sizes['lon'] != ref_ocean.sizes['lon']:
                    print(f"Spatial mismatch in {var}: Interpolating to ocean grid...")
                    interp_kwargs = {}
                    for dim, ref_coord in (("lat", ref_ocean.lat), ("lon", ref_ocean.lon)):
                        if dim in ds_atm.dims:
                            interp_kwargs[dim] = ref_coord

                    if ("lat" in ds_atm.dims and ds_atm.sizes["lat"] < 2) or (
                        "lon" in ds_atm.dims and ds_atm.sizes["lon"] < 2
                    ):
                        method = "nearest"
                    else:
                        method = "linear"

                    ds_atm = ds_atm.interp(
                        **interp_kwargs, method=method
                    ).ffill(dim="lat").bfill(dim="lat").ffill(dim="lon").bfill(dim="lon")

                    if var == "ICE":
                        ds_atm = ds_atm.fillna(0.0)
                datasets[var] = ds_atm
    
    # Climatology and restart
    
    clim_cfg = cfg.get("CLIMATOLOGY") or {}
    clim_dict = {}
    
    for var_key, var_cfg in clim_cfg.items():
        if not var_cfg:
            continue
        var_name = var_key.lower()
        src_file = var_cfg["FILE"]
        src_var_name = var_cfg["NAME"]
    
        if os.path.exists(src_file):
            ds_var = xr.open_dataset(src_file, engine='h5netcdf')
            ds_var = dims_ds(ds_var, cfg)
            ds_var = slice_ds(ds_var, cfg, slice_time=False)
            if src_var_name in ds_var:
                clim_dict[var_name] = ds_var[src_var_name]
            else:
                raise KeyError(
                    f"Variable '{src_var_name}' not found in '{src_file}' for '{var_key}'."
                )
        else:
            print(f"Warning: climatology file not found for {var_key} at {src_file}")
    
    ds_clim = clim_dict if clim_dict else None
        
    if cfg['RESTART_FILE']:
        ds_restart = xr.open_dataset(cfg['RESTART_FILE'], engine='h5netcdf').squeeze() 
        ds_restart = dims_ds(ds_restart, cfg)
        ds_restart = slice_ds(ds_restart, cfg)
    else:
        ds_restart = None
    
    save_flags = {key: val.get('SAVE', False) for key, val in cfg['FORCING'].items()}

    # Initialize Simulator
    sim = OfflineSimulator(
        bgc_model_choice=cfg['BGC_MODEL'], exp_name=run_name,
        dt_phys=cfg['DT_SEC'], num_uv_filter=cfg.get('NUM_UV_FILTER', 0), sponge_width=cfg.get('SPONGE_WIDTH', 0),
        tau_lateral=cfg['TAU_LATERAL'], tau_bottom=cfg['TAU_BOTTOM'], 
        tau_coast=cfg['TAU_COAST'], is_global=cfg.get('IS_GLOBAL', False),
        forcing_save_flags=save_flags
    )

    sim.prepare_forcing(ds_forcing=datasets, ds_clim=ds_clim, ds_restart=ds_restart)

    shutil.copy(config_file_path, os.path.join(sim.out_dir, os.path.basename(config_file_path)))
    sim.run()

# ==========================================
# COMMAND LINE INTERFACE
# ==========================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run.py <path_to_config.yaml>")
        sys.exit(1)

    config_file_path = sys.argv[1]

    if not os.path.exists(config_file_path):
        print(f"Error: Could not find configuration file at '{config_file_path}'")
        sys.exit(1)

    with open(config_file_path, 'r') as file:
        cfg = yaml.safe_load(file)

    # --- NEW LOGIC HERE ---
    # 1. os.path.basename removes "configs/" -> "hokkaido_era5.yml"
    # 2. os.path.splitext removes ".yml" -> "hokkaido_era5"
    run_name = os.path.splitext(os.path.basename(config_file_path))[0]
    
    # Dynamically overwrite the EXP_NAME in the dictionary
    print(f"Starting experiment: {run_name}")

    # Run the simulation
    run_simulation(cfg, config_file_path, run_name)
