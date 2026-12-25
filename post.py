import calendar
from datetime import datetime
import os
from pathlib import Path
import sys
import xarray as xr
import yaml


def _parse_yyyymm(val: str | int) -> tuple[int, int]:
    s = str(val).strip()
    if len(s) == 8 and s.isdigit():
        dt = datetime.strptime(s, "%Y%m%d")
        return dt.year, dt.month
    if len(s) == 6 and s.isdigit():
        dt = datetime.strptime(s, "%Y%m")
        return dt.year, dt.month
    dt = datetime.fromisoformat(s)
    return dt.year, dt.month


def _iter_year_months(date_bounds) -> list[tuple[int, int]]:
    if not date_bounds or len(date_bounds) != 2:
        raise ValueError("DATE_BOUNDS must contain exactly [start, end].")

    start_y, start_m = _parse_yyyymm(date_bounds[0])
    end_y, end_m = _parse_yyyymm(date_bounds[1])

    year, month = start_y, start_m
    months: list[tuple[int, int]] = []
    while (year, month) <= (end_y, end_m):
        months.append((year, month))
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return months


def save_monthly_means(
    date_bounds,
    out_dir: str | Path,
    run_name: str,
    bgc_model_choice: str,
    require_complete_month: bool = True,
    parallel: bool = False,
) -> list[Path]:
    out_root = Path(out_dir)
    monthly_dir = out_root / "monthly"
    monthly_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    prefix = f"output_{run_name}_{bgc_model_choice}_"

    for year, month in _iter_year_months(date_bounds):
        pattern = str(out_root / f"{prefix}{year:04d}{month:02d}[0-9][0-9].nc")
        month_files = sorted(Path(out_root).glob(f"{prefix}{year:04d}{month:02d}[0-9][0-9].nc"))
        if not month_files:
            print(f"Year {year} Month {month} data missing. Skipping...")
            continue

        expected_days = calendar.monthrange(year, month)[1]
        if require_complete_month and len(month_files) != expected_days:
            print(f"Year {year} Month {month} data only have {len(month_files)} while expecting {expected_days}. Skipping...")
            continue

        with xr.open_mfdataset(
            pattern,
            engine="h5netcdf",
            combine="by_coords",
            chunks={"time": -1},
            parallel=parallel,
        ) as ds_month:
            # Guard against duplicate/overlapping boundary days if any exist
            ds_month = ds_month.sortby("time")
            n_days = ds_month.sizes.get("time", 0)
            if require_complete_month and n_days != expected_days:
                print(f"Year {year} Month {month} data only have {len(month_files)} while expecting {expected_days}. Skipping...")
                continue

            ds_mean = ds_month.mean(dim="time", keep_attrs=True)
            timestamp = datetime(year, month, 1)
            ds_mean = ds_mean.expand_dims(time=[timestamp])

            fname = monthly_dir / f"monthly_output_{run_name}_{bgc_model_choice}_{year:04d}{month:02d}.nc"
            encoding = {
                var: {"zlib": True, "complevel": 1}
                for var in ds_mean.data_vars
            }
            ds_mean.to_netcdf(fname, engine="h5netcdf", encoding=encoding)
            written.append(fname)

    return written


# ==========================================
# COMMAND LINE INTERFACE
# ==========================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python post.py <path_to_config.yaml>")
        sys.exit(1)

    config_file_path = sys.argv[1]
    if not os.path.exists(config_file_path):
        print(f"Error: Could not find configuration file at '{config_file_path}'")
        sys.exit(1)

    with open(config_file_path, "r") as file:
        cfg = yaml.safe_load(file)

    run_name = os.path.splitext(os.path.basename(config_file_path))[0]
    out_dir = f"output/{run_name}/{cfg['BGC_MODEL']}"

    monthly_files = save_monthly_means(
        date_bounds=cfg["DATE_BOUNDS"],
        out_dir=out_dir,
        run_name=run_name,
        bgc_model_choice=cfg["BGC_MODEL"],
        require_complete_month=True,
        parallel=False,
    )
    print(f"Wrote {len(monthly_files)} monthly files to {Path(out_dir) / 'monthly'}")