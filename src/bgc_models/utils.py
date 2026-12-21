import taichi as ti

@ti.kernel
def zero_field_ti(out: ti.template()):
    for k, j, i in out:
        out[k, j, i] = 0.0

@ti.kernel
def add_inplace_ti(out: ti.template(), src: ti.template()):
    for k, j, i in out:
        out[k, j, i] += src[k, j, i]

def sum_fields(fields, out):
    """Sum any number of 3D Taichi fields into `out` on the GPU."""
    zero_field_ti(out)
    for f in fields:
        add_inplace_ti(out, f)
        
@ti.kernel
def calculate_par_ti(
    sw_surface: ti.template(),
    ice: ti.template(),
    psum: ti.template(),
    dz: ti.template(),
    par: ti.template()
):
    """
    Beer-Lambert Law for light attenuation.
    Calculates optical depth column-by-column, perfectly parallelized across the 2D surface.
    """
    nz, ny, nx = psum.shape
    for j, i in ti.ndrange(ny, nx):
        # Clear column first on GPU
        for k in range(nz):
            par[k, j, i] = 0.0        
        if dz[0, j, i] > 1e-6:
            open_water = ti.max(0.0, 1.0 - ice[j, i])
            # 1. Surface light (approx 43% of SW radiation)
            light = open_water * sw_surface[j, i] * 0.43
            
            # 2. Iterate down the water column
            for k in range(nz):
                if dz[k, j, i] < 1e-6:
                    break  # Hit the seafloor, stop calculating light
                    
                # k_total = k_water + (k_phyto * phytoplankton_sum)
                k_total = 0.04 + 0.03 * psum[k, j, i]
                tau = k_total * dz[k, j, i]
                
                # PAR at the center of the current cell
                par[k, j, i] = light * ti.math.exp(-0.5 * tau)
                
                # Attenuate the light for the TOP of the next cell down
                light = light * ti.math.exp(-tau)


@ti.kernel
def apply_sinking_ti(
    tracer: ti.template(), 
    dz: ti.template(), 
    dt: ti.f32, 
    w_sink: ti.f32, 
    min_dz: ti.f32
):
    """
    1D Upwind Vertical Sinking with Adaptive Sub-stepping.
    Retains sinking particles on shallow shelves (<= 120 m) for benthic recycling,
    with smooth transition to deep-seafloor sediment burial (> 200 m).
    """
    w_s = w_sink / 86400.0

    if w_s > 0.0:
        dt_safe = (min_dz / ti.max(w_s, 1e-12)) * 0.9
        n_steps = ti.max(1, ti.cast(ti.ceil(dt / dt_safe), ti.i32))
        dt_sub = dt / float(n_steps)
        nz, ny, nx = tracer.shape

        for j, i in ti.ndrange(ny, nx):
            if dz[0, j, i] > 1e-6:
                for step in range(n_steps):
                    flux_in = 0.0
                    col_depth = 0.0
                    for k in range(nz):
                        h = dz[k, j, i]
                        if h < 1e-6:
                            break
                        col_depth += h
                        is_bottom = (k == nz - 1) or (dz[k + 1, j, i] < 1e-6)

                        flux_out = w_s * tracer[k, j, i]
                        if is_bottom:
                            # Shallow shelf (<= 120 m): burial_frac = 0.0 (full benthic retention/remineralization)
                            # Shelf break (120..200 m): linear ramp from 0.0 -> 1.0
                            # Deep slope & abyss (>= 200 m): burial_frac = 1.0 (sediment burial, no canyon traps)
                            burial_frac = ti.min(1.0, ti.max(0.0, (col_depth - 120.0) / 80.0))
                            flux_out = burial_frac * flux_out

                        trend = (flux_in - flux_out) / h
                        tracer[k, j, i] = ti.max(0.0, tracer[k, j, i] + trend * dt_sub)
                        flux_in = flux_out