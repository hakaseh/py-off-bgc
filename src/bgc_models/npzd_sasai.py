import taichi as ti
from dataclasses import dataclass
from .base import BaseBGCModel
from .utils import calculate_par_ti


@ti.kernel
def npzd_kernel_ti(
    nitrate: ti.template(), phy: ti.template(),
    zoo: ti.template(), det: ti.template(),
    oxygen: ti.template(), temp: ti.template(),
    par: ti.template(), dz: ti.template(),
    dt: ti.f32, p: ti.template()
):
    dt_day = dt / 86400.0
    eps = 1e-12
    nz, ny, nx = nitrate.shape

    # --- A. Unpack Parameters ---
    p_res = p[0]; p_pmo = p[1]; p_exc = p[2]
    p_gra = p[3]; p_ivl = p[4]; p_p2z = p[5]
    p_aef = p[6]; p_gef = p[7]; p_zmo = p[8]
    p_dec = p[9]; p_gro = p[10]; p_upt = p[11]
    p_aff = p[12]; p_ini = p[13]; p_the = p[14]
    p_act = p[15]; p_gas = p[16]; p_ref = p[17]

    # --- B. GPU Multi-Threading Loop ---
    for k, j, i in ti.ndrange(nz, ny, nx):
        if dz[k, j, i] > 1e-6:

            # Read current values
            c_n = ti.max(0.0, nitrate[k, j, i])
            c_p = ti.max(0.0, phy[k, j, i])
            c_z = ti.max(0.0, zoo[k, j, i])
            c_d = ti.max(0.0, det[k, j, i])
            c_ox = oxygen[k, j, i]

            t = temp[k, j, i]
            irrad = par[k, j, i]

            # --- C. SOURCES / SINKS ---

            # Temperature and light limitation
            lim_tem = ti.exp(-p_act / p_gas * (1.0 / (t + 273.15) - 1.0 / (p_ref + 273.15)))
            lim_lig = 1.0 - ti.exp(-p_ini * p_the * irrad / (p_gro * lim_tem + eps))

            # Optimal nutrient uptake & realized growth rate
            r_gro = (
                p_gro * c_n / (
                    c_n + p_upt / p_aff + 2.0 * ti.sqrt(p_upt * c_n / p_aff) + eps
                ) * lim_lig * lim_tem * c_p
            )

            r_pre = p_res * c_p
            r_pmo = p_pmo * c_p * c_p
            r_pex = p_exc * r_gro
            r_gra = p_gra * ti.max(0.0, 1.0 - ti.exp(p_ivl * (p_p2z - c_p))) * c_z
            r_zmo = p_zmo * c_z * c_z
            r_dec = p_dec * c_d

            # --- D. DERIVATIVES ---
            d_nitrate = -r_gro + r_pre + r_pex + (p_aef - p_gef) * r_gra + r_dec
            d_phy = r_gro - r_pre - r_pmo - r_pex - r_gra
            d_zoo = r_gra - (p_aef - p_gef) * r_gra - (1.0 - p_aef) * r_gra - r_zmo
            d_det = r_pmo + (1.0 - p_aef) * r_gra + r_zmo - r_dec
            d_oxygen = -(172.0 / 16.0) * d_nitrate

            # --- E. UPDATE IN-PLACE ---
            nitrate[k, j, i] = ti.max(0.0, c_n + d_nitrate * dt_day)
            phy[k, j, i] = ti.max(0.0, c_p + d_phy * dt_day)
            zoo[k, j, i] = ti.max(0.0, c_z + d_zoo * dt_day)
            det[k, j, i] = ti.max(0.0, c_d + d_det * dt_day)
            oxygen[k, j, i] = ti.max(0.0, c_ox + d_oxygen * dt_day)


class Model_NPZD(BaseBGCModel):
    def __init__(self, nz, ny, nx, water_mask, params=None):
        super().__init__(nz, ny, nx, water_mask)

        self.names = ['nitrate', 'phy', 'zoo', 'det', 'oxygen']

        # Allocate GPU-resident Taichi fields
        self.tracers = {
            n: ti.field(dtype=ti.f32, shape=(nz, ny, nx)) for n in self.names
        }
        self.par_3d = ti.field(dtype=ti.f32, shape=(nz, ny, nx))

        self.params = params if params is not None else Params_BGC()

        # Pack parameters into a 1D GPU-resident Taichi field
        param_order = [
            'p_res', 'p_pmo', 'p_exc', 'p_gra', 'p_ivl', 'p_p2z',
            'p_aef', 'p_gef', 'p_zmo', 'p_dec', 'p_gro', 'p_upt',
            'p_aff', 'p_ini', 'p_the', 'p_act', 'p_gas', 'p_ref', 'p_sin'
        ]
        self.param_arr = ti.field(dtype=ti.f32, shape=len(param_order))
        for idx, name in enumerate(param_order):
            self.param_arr[idx] = float(getattr(self.params, name))

        # Sinking velocities (handled by BaseBGCModel.sinking_step)
        self.sinking_config = {
            'det': self.params.p_sin
        }

    def biology_step(self, t_curr, sw_curr, ice_curr, dz, dt):
        """Step biology forward directly on the GPU (all inputs are Taichi fields)."""

        # 1. Calc Shared PAR (in-place update of self.par_3d)
        self.par_3d.fill(0.0)
        calculate_par_ti(sw_curr, ice_curr, self.tracers['phy'], dz, self.par_3d)

        # 2. Call the Taichi GPU Kernel
        npzd_kernel_ti(
            self.tracers['nitrate'], self.tracers['phy'],
            self.tracers['zoo'], self.tracers['det'],
            self.tracers['oxygen'],
            t_curr, self.par_3d, dz,
            float(dt), self.param_arr
        )

        return self.par_3d


@dataclass
class Params_BGC:
    """
    Configuration object for NPZD Model.
    Default values from Sasai et al. (2022).
    """
    p_res: float = 0.12     # respiration rate (1/d)
    p_pmo: float = 0.24     # phy mortality rate (m3/mmol/d)
    p_exc: float = 0.135    # extracellular excretion fraction (-)
    p_gra: float = 1.4      # maximum grazing rate (1/d)
    p_ivl: float = 1.4      # Ivlev constant (m3/mmol)
    p_p2z: float = 0.04     # grazing threshold (mmol/m3)
    p_aef: float = 0.7      # assimilation efficiency (-)
    p_gef: float = 0.3      # growth efficiency (-)
    p_zmo: float = 0.12     # zooplankton mortality rate (m3/mmol/d)
    p_dec: float = 0.3      # decomposition rate (1/d)
    p_gro: float = 1.5      # maximum growth rate (1/d)
    p_upt: float = 1.0      # maximum uptake rate (1/d)
    p_aff: float = 2.0      # nutrient affinity (m3/mmol/d)
    p_ini: float = 2.0      # chl-specific initial slope of growth
    p_the: float = 0.6      # chl-to-carbon ratio
    p_act: float = 4.8e4    # activation energy (J/mol)
    p_gas: float = 8.3145   # gas constant (J/mol/K)
    p_ref: float = 20.0     # reference temperature (degC)
    p_sin: float = 30.0     # detritus sinking speed (m/d)