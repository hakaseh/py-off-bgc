import numpy as np
import taichi as ti
from abc import ABC, abstractmethod
from .utils import apply_sinking_ti, GLODAP_MAP

class BaseBGCModel(ABC):
    def __init__(self, nz, ny, nx, water_mask):
        self.nz, self.ny, self.nx = nz, ny, nx
        self.water_mask = water_mask
        self.tracers = {}
        self.names = []
        self.sinking_config = {}

    def _allocate_tracers(self):
        """Allocate persistent GPU Taichi fields for all registered tracer names."""
        self.tracers = {
            n: ti.field(dtype=ti.f32, shape=(self.nz, self.ny, self.nx))
            for n in self.names
        }

    def initialize(self, ds_restart=None, ds_clim=None):
        """Universal Initialization from prepared xarray Datasets -> uploads once to GPU."""
        if ds_restart is None and ds_clim is None:
            raise ValueError("Initialization Error: Provide either ds_restart or ds_clim.")

        if ds_restart is not None:
            print("  [Init] Initializing from Restart Dataset")
            for name in self.names:
                if name in ds_restart:
                    data = np.nan_to_num(ds_restart[name].values)
                    arr = np.where(self.water_mask, data, 0.0).astype(np.float32)
                else:
                    print(f"    WARNING: '{name}' missing in restart! Setting to 0.01")
                    arr = np.where(self.water_mask, 0.01, 0.0).astype(np.float32)
                self.tracers[name].from_numpy(arr)
        else:
            print("  [Init] Initializing from Climatology Dataset")
            for name in self.names:
                clim_var = GLODAP_MAP.get(name, name)
                if clim_var in ds_clim:
                    print(f"    -> Loading '{name}' (from '{clim_var}')")
                    data = np.nan_to_num(ds_clim[clim_var].values)
                    arr = np.where(self.water_mask, data, 0.0).astype(np.float32)
                else:
                    print(f"    -> '{name}' not in climatology. Seeding with 0.01.")
                    arr = np.where(self.water_mask, 0.01, 0.0).astype(np.float32)
                self.tracers[name].from_numpy(arr)

    def get_tracers_numpy(self):
        """Pull all tracers to CPU as NumPy arrays (call only for NetCDF I/O)."""
        return {name: field.to_numpy() for name, field in self.tracers.items()}

    @abstractmethod
    def biology_step(self, ti_temp, ti_sw, ti_ice, ti_dz, dt):
        pass

    def sinking_step(self, ti_dz, min_dz, dt):
        """Applies sinking in-place on GPU Taichi fields."""
        for name, speed_day in self.sinking_config.items():
            if name in self.tracers and speed_day > 0.0:
                apply_sinking_ti(
                    self.tracers[name],
                    ti_dz,
                    float(dt),
                    float(speed_day),
                    float(min_dz)
                )