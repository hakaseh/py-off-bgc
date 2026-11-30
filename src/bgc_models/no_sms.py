import taichi as ti
from dataclasses import dataclass
from .base import BaseBGCModel


# 1. Define the Taichi GPU Kernel (using ti.template() for GPU-resident ti.fields)
@ti.kernel
def biology_kernel_ti(
    nitrate: ti.template(),
    oxygen: ti.template(),
    temp: ti.template(),
    par: ti.template(),
    dz: ti.template(),
    dt: ti.f32,
    p_no_sms: ti.f32
):
    nz, ny, nx = nitrate.shape

    # Massively parallel loop across the 3D grid
    for k, j, i in ti.ndrange(nz, ny, nx):
        # For an inert tracer, the Source-Minus-Sink (SMS) biological term is zero.
        # If this were active biology, you would calculate uptake/remineralization here:
        # sms_nitrate = ...
        # nitrate[k, j, i] += sms_nitrate * dt
        pass


class Model_NO_SMS(BaseBGCModel):
    def __init__(self, nz, ny, nx, water_mask, params=None):
        super().__init__(nz, ny, nx, water_mask)

        # 1. Setup GPU-Resident Tracers (Taichi fields)
        self.names = ['nitrate', 'oxygen']
        self.tracers = {
            n: ti.field(dtype=ti.f32, shape=(nz, ny, nx)) for n in self.names
        }

        # Pre-allocate PAR field once (remains 0.0 since there is no phytoplankton)
        self.par_3d = ti.field(dtype=ti.f32, shape=(nz, ny, nx))

        # 2. Sinking Config (empty: dissolved tracers do not sink; handled by BaseBGCModel)
        self.sinking_config = {}

        # 3. Handle Parameters
        if params is None:
            self.params = Params_BGC()
        else:
            self.params = params

    def biology_step(self, t_curr, sw_curr, ice_curr, dz, dt):
        """Step biology forward (all inputs are Taichi fields)."""
        biology_kernel_ti(
            self.tracers['nitrate'],
            self.tracers['oxygen'],
            t_curr,
            self.par_3d,
            dz,
            float(dt),
            float(self.params.p_no_sms)
        )

        return self.par_3d


@dataclass
class Params_BGC:
    """
    Parameter set for the inert tracer model.
    """
    p_no_sms: float = 0.0