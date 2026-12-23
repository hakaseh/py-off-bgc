import xarray as xr
import numpy as np
import os
import sys
import yaml
import pandas as pd
from src.utils import dims_ds,slice_ds

# Main program
def generate_climatology(cfg, run_name):

    # Load one time step to get depth, lat, lon from the temperature data
    da_ref = xr.open_mfdataset(cfg["FORCING"]["T"]["FILE"], engine='h5netcdf')[cfg["FORCING"]["T"]["NAME"]]
    da_ref = dims_ds(da_ref, cfg)
    da_ref = da_ref.isel(time=0).squeeze()
    da_ref = slice_ds(da_ref, cfg)
    target_mask = da_ref.notnull()

    source_clim = cfg.get("SOURCE_CLIMATOLOGY") or {}
    
    for var_key, var_cfg in source_clim.items():
        src_file = var_cfg["FILE"]
        src_name = var_cfg["NAME"]
        out_var = var_key.lower()  # e.g., "NITRATE" -> "nitrate"
        print(f"Processing {var_key} (out='{out_var}') from {src_file} [var='{src_name}']...")
        clim_out_path = f"input/{run_name}/{out_var}_climatology_{run_name}.nc"
        if os.path.exists(clim_out_path):
            print(
                f"{clim_out_path} already exists. If you want to create a new climatology, "
                "please delete it and re-run prep.py..."
            )
            continue

        with xr.open_dataset(src_file, engine='h5netcdf') as ds_src:
            da_in = dims_ds(ds_src[src_name], cfg)

        da_filled = da_in.interpolate_na(dim="lon", method="nearest", fill_value="extrapolate")
        da_filled = da_filled.interpolate_na(dim="lat", method="nearest", fill_value="extrapolate")

        da_regridded = da_filled.interp_like(da_ref)
        da_regridded = da_regridded.ffill(dim="depth")
        da_regridded = da_regridded.clip(min=0.0)
        da_masked = da_regridded.where(target_mask)

        # If the source variable already has 'time' (e.g., 12 months from WOA2023), keep it.
        # Otherwise (e.g., GLODAP), add a length-1 'time' dimension.
        if "time" not in da_masked.dims:
            da_masked = da_masked.expand_dims("time")

        ds_clim_out = xr.Dataset({out_var: da_masked.astype("float32")})
        ds_clim_out.attrs["source_file"] = src_file
        ds_clim_out.to_netcdf(clim_out_path, engine='h5netcdf')
        print(f"Saved climatology to: {clim_out_path}")

# ==========================================
# COMMAND LINE INTERFACE
# ==========================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python prep.py <path_to_config.yaml>")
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
    # Create a directory inside "input" if it does not exist
    os.makedirs(f"input/{run_name}", exist_ok=True)

    # Run the program
    generate_climatology(cfg, run_name)
