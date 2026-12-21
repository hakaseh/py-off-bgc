import numpy as np
import taichi as ti
import math
import xarray as xr

# ==========================================
# 1. SETUP FUNCTIONS (Pure NumPy - Runs Once)
# ==========================================

def generate_static_grid(ds_template):
    R_EARTH = 6371000.0
    
    # 1. Calculate 1D differences and pad the last value
    dlon_vals = np.abs(np.diff(ds_template['lon'].values))
    dlon_vals = np.append(dlon_vals, dlon_vals[-1])
    
    dlat_vals = np.abs(np.diff(ds_template['lat'].values))
    dlat_vals = np.append(dlat_vals, dlat_vals[-1])
    
    lat_vals = ds_template['lat'].values
    
    # 2. Use meshgrid to generate full 2D grids for math
    # indexing='ij' ensures the output shape is strictly (lat, lon)
    dlat_2d, dlon_2d = np.meshgrid(dlat_vals, dlon_vals, indexing='ij')
    lat_2d, _ = np.meshgrid(lat_vals, dlon_vals, indexing='ij')
    
    # 3. Convert all 2D grids to radians
    dlon_rad = np.radians(dlon_2d)
    dlat_rad = np.radians(dlat_2d)
    lat_rad = np.radians(lat_2d)
    
    # 4. Calculate 2D Area directly (no manual broadcasting needed!)
    area = (R_EARTH**2) * dlat_rad * dlon_rad * np.cos(lat_rad)
    
    # 5. Build the Xarray Dataset
    ds_grid = xr.Dataset(
        data_vars={'area': (['lat', 'lon'], area)},
        coords=ds_template.coords
    )
    
    # 6. Handle Depth / Volume if present
    if 'depth' in ds_template.coords:
        ddep_vals = np.abs(np.diff(ds_template['depth'].values))
        ddep_vals = np.append(ddep_vals, ddep_vals[-1])
        
        ds_grid['dz'] = (['depth'], ddep_vals)
        
        # Note: We still use basic numpy broadcasting for the 3D volume step.
        # Generating a full 3D meshgrid would waste a massive amount of RAM,
        # and simple 1D depth * 2D area broadcasting is standard and safe here.
        volume = area[None, :, :] * ddep_vals[:, None, None]
        
        ds_grid['volume'] = (['depth', 'lat', 'lon'], volume)
        ds_grid['dz'].attrs = {'units': 'm'}
        ds_grid['volume'].attrs = {'units': 'm3'}
        
    ds_grid['area'].attrs = {'units': 'm2'}
    
    return ds_grid

def haversine_dist(lon1, lat1, lon2, lat2):
    R = 6371000.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam/2.0)**2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return R * c

def calculate_metrics_curvilinear(lon_2d, lat_2d):
    dx_inner = haversine_dist(lon_2d[:, :-1], lat_2d[:, :-1], lon_2d[:, 1:], lat_2d[:, 1:])
    dx = np.concatenate([dx_inner, dx_inner[:, -1:]], axis=1)
    dy_inner = haversine_dist(lon_2d[:-1, :], lat_2d[:-1, :], lon_2d[1:, :], lat_2d[1:, :])
    dy = np.concatenate([dy_inner, dy_inner[-1:, :]], axis=0)
    return np.maximum(dx, 1.0), np.maximum(dy, 1.0)

def calculate_grid_metrics(ds):
    lat = ds['lat'].values
    lon = ds['lon'].values
    if lat.ndim == 1:
        lon_2d, lat_2d = np.meshgrid(lon, lat)
    else:
        lon_2d, lat_2d = lon, lat
        
    R_EARTH = 6371000.0
    lat_rad = np.radians(lat_2d)
    lon_rad = np.radians(lon_2d)
    
    dlat = np.gradient(lat_rad, axis=0)
    dy = R_EARTH * dlat
    dlon = np.gradient(lon_rad, axis=1)
    dx = R_EARTH * np.cos(lat_rad) * dlon
    return np.maximum(np.abs(dx), 1.0), np.maximum(np.abs(dy), 1.0)

def calculate_dz_from_centers(depths_1d):
    midpoints = 0.5 * (depths_1d[:-1] + depths_1d[1:])
    surface = np.array([0.0])
    bottom = np.array([depths_1d[-1] + (depths_1d[-1] - midpoints[-1])])
    interfaces = np.concatenate([surface, midpoints, bottom])
    return np.diff(interfaces)

def create_restoring_weights(water_mask, sponge_width, dt, tau_lateral=86400.0, tau_bottom=86400.0*30, tau_coast=86400.0, is_global=False):
    nz, ny, nx = water_mask.shape
    restore_rate = np.zeros((nz, ny, nx))
    rate_lateral, rate_bottom, rate_coast = 1.0 / tau_lateral, 1.0 / tau_bottom, 1.0 / tau_coast
    
    for i in range(sponge_width):
        val = ((sponge_width - i) / sponge_width) * rate_lateral
        restore_rate[:, i, :] = np.maximum(restore_rate[:, i, :], val)
        restore_rate[:, -(i+1), :] = np.maximum(restore_rate[:, -(i+1), :], val)
        if not is_global:
            restore_rate[:, :, i] = np.maximum(restore_rate[:, :, i], val)
            restore_rate[:, :, -(i+1)] = np.maximum(restore_rate[:, :, -(i+1)], val)

    for j in range(ny):
        for i in range(nx):
            col = water_mask[:, j, i]
            if np.any(col):
                k_bot = np.where(col)[0][-1]
                restore_rate[k_bot, j, i] = np.maximum(restore_rate[k_bot, j, i], rate_bottom)

    coastal_mask_2d = np.zeros_like(water_mask[0], dtype=bool)
    surface_water = water_mask[0]
    coastal_mask_2d[1:, :] |= (~surface_water[:-1, :])
    coastal_mask_2d[:-1, :] |= (~surface_water[1:, :])
    coastal_mask_2d[:, 1:] |= (~surface_water[:, :-1])
    coastal_mask_2d[:, :-1] |= (~surface_water[:, 1:])
    coastal_mask_2d &= surface_water
    
    restore_rate[0] = np.where(coastal_mask_2d, np.maximum(restore_rate[0], rate_coast), restore_rate[0])
    nudge_coeff = np.where(water_mask, np.minimum(restore_rate * dt, 1.0), 0.0)
    return nudge_coeff

@ti.kernel
def apply_restoring_ti(
    tracer: ti.template(),
    clim: ti.template(),
    nudge: ti.template()
):
    """
    Applies climatology restoring 100% in-place. 
    Zero temporary arrays created!
    """
    nz, ny, nx = tracer.shape
    for k, j, i in ti.ndrange(nz, ny, nx):
        # Calculate the difference and apply the nudge weight instantly
        diff = clim[k, j, i] - tracer[k, j, i]
        tracer[k, j, i] += diff * nudge[k, j, i]


# ==========================================
# 2. TAICHI GPU PHYSICS KERNELS
# ==========================================
@ti.func
def van_leer_limiter(r):
    return (r + ti.abs(r)) / (1.0 + ti.abs(r))

@ti.func
def minmod_limiter(r):
    return ti.max(0.0, ti.min(1.0, r))
    
@ti.kernel
def filter_uv_checkerboard_ti(
    u: ti.template(), v: ti.template(), 
    u_temp: ti.template(), v_temp: ti.template(), 
    dz: ti.template()
):
    nz, ny, nx = u.shape
    
    # 1. Copy original values to the temp arrays
    for k, j, i in u:
        u_temp[k, j, i] = u[k, j, i]
        v_temp[k, j, i] = v[k, j, i]

    # 2. Mask-aware smoothing (only average with valid ocean neighbors)
    for k, j, i in ti.ndrange(nz, (1, ny-1), (1, nx-1)):
        if dz[k, j, i] > 1e-6:
            u_sum = u[k, j, i]
            v_sum = v[k, j, i]
            valid_weight = 1.0
            
            # Check West
            if dz[k, j, i-1] > 1e-6:
                u_sum += 0.5 * u[k, j, i-1]
                v_sum += 0.5 * v[k, j, i-1]
                valid_weight += 0.5
                
            # Check East
            if dz[k, j, i+1] > 1e-6:
                u_sum += 0.5 * u[k, j, i+1]
                v_sum += 0.5 * v[k, j, i+1]
                valid_weight += 0.5
                
            # Check South
            if dz[k, j-1, i] > 1e-6:
                u_sum += 0.5 * u[k, j-1, i]
                v_sum += 0.5 * v[k, j-1, i]
                valid_weight += 0.5
                
            # Check North
            if dz[k, j+1, i] > 1e-6:
                u_sum += 0.5 * u[k, j+1, i]
                v_sum += 0.5 * v[k, j+1, i]
                valid_weight += 0.5
            
            # Normalize by the actual number of valid ocean neighbors
            u_temp[k, j, i] = u_sum / valid_weight
            v_temp[k, j, i] = v_sum / valid_weight

@ti.kernel
def copy_uv_back_ti(u: ti.template(), v: ti.template(), u_temp: ti.template(), v_temp: ti.template()):
    for I in ti.grouped(u):
        u[I] = u_temp[I]
        v[I] = v_temp[I]

@ti.kernel
def filter_scalar_3d_ti(field: ti.template(), field_tmp: ti.template(), dz: ti.template()):
    """Gentle 5-point horizontal Laplacian smoother for 3D density before Q-vector gradients."""
    nz, ny, nx = field.shape
    for k, j, i in field:
        field_tmp[k, j, i] = field[k, j, i]

    for k, j, i in ti.ndrange(nz, (1, ny - 1), (1, nx - 1)):
        if dz[k, j, i] > 1e-6:
            val_c = field[k, j, i]
            w_sum = 4.0
            acc = 4.0 * val_c

            if dz[k, j, i - 1] > 1e-6:
                acc += field[k, j, i - 1]
                w_sum += 1.0
            if dz[k, j, i + 1] > 1e-6:
                acc += field[k, j, i + 1]
                w_sum += 1.0
            if dz[k, j - 1, i] > 1e-6:
                acc += field[k, j - 1, i]
                w_sum += 1.0
            if dz[k, j + 1, i] > 1e-6:
                acc += field[k, j + 1, i]
                w_sum += 1.0

            field_tmp[k, j, i] = acc / w_sum

    for k, j, i in field:
        field[k, j, i] = field_tmp[k, j, i]


@ti.kernel
def _qg_compute_q_ti(
    u: ti.template(), v: ti.template(), rho: ti.template(),
    dz: ti.template(), dx: ti.template(), dy: ti.template(),
    f_cor: ti.template(),
    qx: ti.template(), qy: ti.template()
):
    nz, ny, nx = u.shape
    g_over_rho0 = 9.80665 / 1025.0

    for k, j, i in qx:
        qx[k, j, i] = 0.0
        qy[k, j, i] = 0.0

    for k, j, i in ti.ndrange((0, nz), (1, ny - 1), (1, nx - 1)):
        if (dz[k, j, i] > 1e-6 and
            dz[k, j, i - 1] > 1e-6 and dz[k, j, i + 1] > 1e-6 and
            dz[k, j - 1, i] > 1e-6 and dz[k, j + 1, i] > 1e-6):

            inv_2dx = 0.5 / dx[j, i]
            inv_2dy = 0.5 / dy[j, i]

            du_dx = (u[k, j, i + 1] - u[k, j, i - 1]) * inv_2dx
            dv_dx = (v[k, j, i + 1] - v[k, j, i - 1]) * inv_2dx
            du_dy = (u[k, j + 1, i] - u[k, j - 1, i]) * inv_2dy
            dv_dy = (v[k, j + 1, i] - v[k, j - 1, i]) * inv_2dy

            db_dx = -g_over_rho0 * (rho[k, j, i + 1] - rho[k, j, i - 1]) * inv_2dx
            db_dy = -g_over_rho0 * (rho[k, j + 1, i] - rho[k, j - 1, i]) * inv_2dy

            # Optional Rossby-number damping factor 1 / (1 + Ro) in high-curvature jets (Ro = |zeta|/|f|)
            zeta = dv_dx - du_dy
            f_abs = ti.max(2e-5, ti.abs(f_cor[j, i]))
            ro = ti.abs(zeta) / f_abs
            # Quadratic high-Ro regularizer: preserves eddies (Ro~0.1 -> 0.90), damps tight jets (Ro~0.6 -> 0.20)
            ro_damp = 1.0 / (1.0 + (ro / 0.3) * (ro / 0.3))

            
            qx[k, j, i] = -ro_damp * (du_dx * db_dx + dv_dx * db_dy)
            qy[k, j, i] = -ro_damp * (du_dy * db_dx + dv_dy * db_dy)


@ti.kernel
def _qg_compute_rhs_ti(
    qx: ti.template(), qy: ti.template(),
    dz: ti.template(), dx: ti.template(), dy: ti.template(),
    rhs: ti.template(), w: ti.template()
):
    nz, ny, nx = qx.shape

    for k, j, i in w:
        w[k, j, i] = 0.0
        rhs[k, j, i] = 0.0

    # +2 * div_h(Q) on interior interfaces k = 1 .. nz-1 (+w is upward)
    for k, j, i in ti.ndrange((1, nz), (2, ny - 2), (2, nx - 2)):
        wet_here = dz[k - 1, j, i] > 1e-6 and dz[k, j, i] > 1e-6
        wet_e = dz[k - 1, j, i + 1] > 1e-6 and dz[k, j, i + 1] > 1e-6
        wet_w = dz[k - 1, j, i - 1] > 1e-6 and dz[k, j, i - 1] > 1e-6
        wet_n = dz[k - 1, j + 1, i] > 1e-6 and dz[k, j + 1, i] > 1e-6
        wet_s = dz[k - 1, j - 1, i] > 1e-6 and dz[k, j - 1, i] > 1e-6

        if wet_here and wet_e and wet_w and wet_n and wet_s:
            qx_e = 0.5 * (qx[k - 1, j, i + 1] + qx[k, j, i + 1])
            qx_w = 0.5 * (qx[k - 1, j, i - 1] + qx[k, j, i - 1])
            qy_n = 0.5 * (qy[k - 1, j + 1, i] + qy[k, j + 1, i])
            qy_s = 0.5 * (qy[k - 1, j - 1, i] + qy[k, j - 1, i])

            div_q = ((qx_e - qx_w) * 0.5 / dx[j, i]) + ((qy_n - qy_s) * 0.5 / dy[j, i])
            rhs[k, j, i] = 2.0 * div_q


@ti.kernel
def _qg_vertical_line_sor_ti(
    w: ti.template(), rhs: ti.template(), n2_prof: ti.template(),
    f_cor: ti.template(), dz: ti.template(), dx: ti.template(), dy: ti.template(),
    cp_buf: ti.template(), dp_buf: ti.template(),
    color: ti.i32, omega: ti.f32
):
    """2D Red-Black horizontal sweep with exact implicit tridiagonal solve along each vertical column."""
    nz, ny, nx = dz.shape

    for j, i in ti.ndrange((1, ny - 1), (1, nx - 1)):
        if (j + i) % 2 == color:
            # Find number of active interior interfaces (1 .. k_end)
            k_bot = 0
            for k in range(nz):
                if dz[k, j, i] > 1e-6:
                    k_bot += 1
            n_int = k_bot - 1  # interior interfaces: k = 1 .. n_int

            if n_int >= 1:
                f2_loc = ti.max(1e-10, f_cor[j, i] * f_cor[j, i])
                inv_dx2 = 1.0 / (dx[j, i] * dx[j, i])
                inv_dy2 = 1.0 / (dy[j, i] * dy[j, i])

                # Forward Thomas sweep for k = 1 .. n_int (w[0]=0 and w[n_int+1]=0)
                for k in range(1, n_int + 1):
                    N2_k = n2_prof[k]
                    c_x = N2_k * inv_dx2
                    c_y = N2_k * inv_dy2

                    h_up = dz[k - 1, j, i]
                    h_dn = dz[k, j, i]
                    h_sum = 0.5 * (h_up + h_dn)

                    a_k = f2_loc / (h_up * h_sum) if k > 1 else 0.0
                    c_k = f2_loc / (h_dn * h_sum) if k < n_int else 0.0
                    b_k = -2.0 * (c_x + c_y) - (f2_loc / (h_up * h_sum) + f2_loc / (h_dn * h_sum))

                    horiz_nb = c_x * (w[k, j, i + 1] + w[k, j, i - 1]) + c_y * (w[k, j + 1, i] + w[k, j - 1, i])
                    d_k = rhs[k, j, i] - horiz_nb

                    if k == 1:
                        cp_buf[k, j, i] = c_k / b_k
                        dp_buf[k, j, i] = d_k / b_k
                    else:
                        denom = b_k - a_k * cp_buf[k - 1, j, i]
                        cp_buf[k, j, i] = c_k / denom
                        dp_buf[k, j, i] = (d_k - a_k * dp_buf[k - 1, j, i]) / denom

                # Backward substitution with SOR relaxation
                for rev in range(n_int):
                    k = n_int - rev
                    w_line = dp_buf[k, j, i]
                    if k < n_int:
                        w_line = dp_buf[k, j, i] - cp_buf[k, j, i] * dp_buf[k + 1, j, i]
                    dp_buf[k, j, i] = w_line  # store unrelaxed column solution for k-1 step
                    w[k, j, i] = (1.0 - omega) * w[k, j, i] + omega * w_line


def calculate_w_qg_ti(
    u, v, rho_smooth, rho_tmp, dz, dx, dy, f_cor, n2_prof, w,
    qx_buf, qy_buf, rhs_buf, cp_buf, dp_buf,
    num_rho_filter=4, num_q_filter=2, n_iters=120, omega=1.35
):
    """Diagnose QG vertical velocity w (+w upward) with quadratic Q-vector de-aliasing."""
    for _ in range(num_rho_filter):
        filter_scalar_3d_ti(rho_smooth, rho_tmp, dz)

    _qg_compute_q_ti(u, v, rho_smooth, dz, dx, dy, f_cor, qx_buf, qy_buf)

    # De-alias quadratic products (du/dx * db/dx) before differentiating div_h(Q)
    for _ in range(num_q_filter):
        filter_scalar_3d_ti(qx_buf, rho_tmp, dz)
        filter_scalar_3d_ti(qy_buf, rho_tmp, dz)

    _qg_compute_rhs_ti(qx_buf, qy_buf, dz, dx, dy, rhs_buf, w)

    for _ in range(n_iters):
        _qg_vertical_line_sor_ti(w, rhs_buf, n2_prof, f_cor, dz, dx, dy, cp_buf, dp_buf, 0, omega)
        _qg_vertical_line_sor_ti(w, rhs_buf, n2_prof, f_cor, dz, dx, dy, cp_buf, dp_buf, 1, omega)
        
@ti.kernel
def calculate_w_rigid_lid_ti(
    u: ti.template(), v: ti.template(), dz: ti.template(),
    dx: ti.template(), dy: ti.template(), w: ti.template()
):
    nz, ny, nx = u.shape

    for k, j, i in w:
        w[k, j, i] = 0.0

    for j, i in ti.ndrange((1, ny - 1), (1, nx - 1)):
        k_bottom = 0
        total_depth = 0.0
        bottom_error = 0.0

        # Pass 1: Total depth and full-column divergence residual
        for k in range(nz):
            if dz[k, j, i] > 1e-6:
                u_w = 0.5 * (u[k, j, i - 1] + u[k, j, i]) if dz[k, j, i - 1] > 1e-6 else 0.0
                u_e = 0.5 * (u[k, j, i] + u[k, j, i + 1]) if dz[k, j, i + 1] > 1e-6 else 0.0
                v_s = 0.5 * (v[k, j - 1, i] + v[k, j, i]) if dz[k, j - 1, i] > 1e-6 else 0.0
                v_n = 0.5 * (v[k, j, i] + v[k, j + 1, i]) if dz[k, j + 1, i] > 1e-6 else 0.0

                div_h = ((u_e - u_w) / dx[j, i]) + ((v_n - v_s) / dy[j, i])
                bottom_error += div_h * dz[k, j, i]
                total_depth += dz[k, j, i]
                k_bottom += 1

        # Pass 2: Store W on interior water interfaces w[1 .. k_bottom - 1]
        # (w[0] = 0 at surface; seafloor w_b = 0 is enforced directly in advection)
        if k_bottom > 1 and total_depth > 1e-6:
            w_accum = 0.0
            z_accum = 0.0
            for k in range(k_bottom - 1):
                u_w = 0.5 * (u[k, j, i - 1] + u[k, j, i]) if dz[k, j, i - 1] > 1e-6 else 0.0
                u_e = 0.5 * (u[k, j, i] + u[k, j, i + 1]) if dz[k, j, i + 1] > 1e-6 else 0.0
                v_s = 0.5 * (v[k, j - 1, i] + v[k, j, i]) if dz[k, j - 1, i] > 1e-6 else 0.0
                v_n = 0.5 * (v[k, j, i] + v[k, j + 1, i]) if dz[k, j + 1, i] > 1e-6 else 0.0

                div_h = ((u_e - u_w) / dx[j, i]) + ((v_n - v_s) / dy[j, i])
                w_accum += div_h * dz[k, j, i]
                z_accum += dz[k, j, i]

                w_corr = w_accum - bottom_error * (z_accum / total_depth)
                # apply a safety cap (max w allowed)
                w[k + 1, j, i] = ti.max(-1e-5, ti.min(1e-5, w_corr))


@ti.kernel
def advection_3d_tvd_ti(
    tracer: ti.template(), tracer_new: ti.template(),
    u: ti.template(), v: ti.template(), w: ti.template(),
    dz: ti.template(), dx: ti.template(), dy: ti.template(),
    dt: ti.f32, is_global: ti.i32
):
    nz, ny, nx = tracer.shape

    # 1. Copy over boundary/land values
    for k, j, i in tracer:
        tracer_new[k, j, i] = tracer[k, j, i]

    # 2. Compute Conservative 3D TVD advection across ALL vertical layers (0 .. nz-1)
    for k, j, i in ti.ndrange(nz, (1, ny - 1), nx):
        if is_global == 0 and (i == 0 or i == nx - 1):
            continue

        if dz[k, j, i] > 1e-6:
            c = tracer[k, j, i]

            # ==========================================
            # X-AXIS (Zonal) Interface Velocities & Fluxes
            # ==========================================
            i_w = i - 1 if (is_global == 1 or i > 0) else 0
            i_e = i + 1 if (is_global == 1 or i < nx - 1) else nx - 1
            if is_global == 1:
                if i_w < 0: i_w += nx
                if i_e >= nx: i_e -= nx

            u_w = 0.0 if dz[k, j, i_w] < 1e-6 else 0.5 * (u[k, j, i_w] + u[k, j, i])
            u_e = 0.0 if dz[k, j, i_e] < 1e-6 else 0.5 * (u[k, j, i] + u[k, j, i_e])

            # --- West Face (between i_w and i) ---
            i_up_w = i_w if u_w > 0.0 else i
            i_dn_w = i if u_w > 0.0 else i_w
            i_up_up_w = i_w - 1 if u_w > 0.0 else i + 1
            if is_global == 1:
                if i_up_up_w < 0: i_up_up_w += nx
                elif i_up_up_w >= nx: i_up_up_w -= nx
            else:
                i_up_w = ti.max(0, ti.min(nx - 1, i_up_w))
                i_dn_w = ti.max(0, ti.min(nx - 1, i_dn_w))
                i_up_up_w = ti.max(0, ti.min(nx - 1, i_up_up_w))

            c_up_w = tracer[k, j, i_up_w]
            c_dn_w = tracer[k, j, i_dn_w]
            c_up_up_w = tracer[k, j, i_up_up_w] if dz[k, j, i_up_up_w] > 1e-6 else c_up_w

            denom_w = c_dn_w - c_up_w
            r_w = 0.0
            if ti.abs(denom_w) > 1e-8:
                r_w = (c_up_w - c_up_up_w) / denom_w

            cfl_w = ti.abs(u_w) * dt / dx[j, i_up_w]
            flux_w = 0.0
            if is_global == 0 and (i <= 1 or i >= nx - 1):
                flux_w = u_w * c_up_w
            else:
                flux_w = u_w * c_up_w + 0.5 * u_w * ti.max(0.0, 1.0 - cfl_w) * van_leer_limiter(r_w) * denom_w

            # --- East Face (between i and i_e) ---
            i_up_e = i if u_e > 0.0 else i_e
            i_dn_e = i_e if u_e > 0.0 else i
            i_up_up_e = i - 1 if u_e > 0.0 else i_e + 1
            if is_global == 1:
                if i_up_up_e < 0: i_up_up_e += nx
                elif i_up_up_e >= nx: i_up_up_e -= nx
                if i_up_e >= nx: i_up_e -= nx
                if i_dn_e >= nx: i_dn_e -= nx
            else:
                i_up_e = ti.max(0, ti.min(nx - 1, i_up_e))
                i_dn_e = ti.max(0, ti.min(nx - 1, i_dn_e))
                i_up_up_e = ti.max(0, ti.min(nx - 1, i_up_up_e))

            c_up_e = tracer[k, j, i_up_e]
            c_dn_e = tracer[k, j, i_dn_e]
            c_up_up_e = tracer[k, j, i_up_up_e] if dz[k, j, i_up_up_e] > 1e-6 else c_up_e

            denom_e = c_dn_e - c_up_e
            r_e = 0.0
            if ti.abs(denom_e) > 1e-8:
                r_e = (c_up_e - c_up_up_e) / denom_e

            cfl_e = ti.abs(u_e) * dt / dx[j, i_up_e]
            flux_e = 0.0
            if is_global == 0 and (i <= 0 or i >= nx - 2):
                flux_e = u_e * c_up_e
            else:
                flux_e = u_e * c_up_e + 0.5 * u_e * ti.max(0.0, 1.0 - cfl_e) * van_leer_limiter(r_e) * denom_e

            term_x = (flux_e - flux_w) / dx[j, i]

            # ==========================================
            # Y-AXIS (Meridional) Interface Velocities & Fluxes
            # ==========================================
            j_s = ti.max(0, j - 1)
            j_n = ti.min(ny - 1, j + 1)

            v_s = 0.0 if dz[k, j_s, i] < 1e-6 else 0.5 * (v[k, j_s, i] + v[k, j, i])
            v_n = 0.0 if dz[k, j_n, i] < 1e-6 else 0.5 * (v[k, j, i] + v[k, j_n, i])

            # --- South Face (between j_s and j) ---
            j_up_s = j_s if v_s > 0.0 else j
            j_dn_s = j if v_s > 0.0 else j_s
            j_up_up_s = ti.max(0, ti.min(ny - 1, j_s - 1 if v_s > 0.0 else j + 1))

            c_up_s = tracer[k, j_up_s, i]
            c_dn_s = tracer[k, j_dn_s, i]
            c_up_up_s = tracer[k, j_up_up_s, i] if dz[k, j_up_up_s, i] > 1e-6 else c_up_s

            denom_s = c_dn_s - c_up_s
            r_s = 0.0
            if ti.abs(denom_s) > 1e-8:
                r_s = (c_up_s - c_up_up_s) / denom_s

            cfl_s = ti.abs(v_s) * dt / dy[j_up_s, i]
            flux_s = 0.0
            if is_global == 0 and (j <= 1 or j >= ny - 1):
                flux_s = v_s * c_up_s
            else:
                flux_s = v_s * c_up_s + 0.5 * v_s * ti.max(0.0, 1.0 - cfl_s) * van_leer_limiter(r_s) * denom_s

            # --- North Face (between j and j_n) ---
            j_up_n = j if v_n > 0.0 else j_n
            j_dn_n = j_n if v_n > 0.0 else j
            j_up_up_n = ti.max(0, ti.min(ny - 1, j - 1 if v_n > 0.0 else j_n + 1))

            c_up_n = tracer[k, j_up_n, i]
            c_dn_n = tracer[k, j_dn_n, i]
            c_up_up_n = tracer[k, j_up_up_n, i] if dz[k, j_up_up_n, i] > 1e-6 else c_up_n

            denom_n = c_dn_n - c_up_n
            r_n = 0.0
            if ti.abs(denom_n) > 1e-8:
                r_n = (c_up_n - c_up_up_n) / denom_n

            cfl_n = ti.abs(v_n) * dt / dy[j_up_n, i]
            flux_n = 0.0
            if is_global == 0 and (j <= 0 or j >= ny - 2):
                flux_n = v_n * c_up_n
            else:
                flux_n = v_n * c_up_n + 0.5 * v_n * ti.max(0.0, 1.0 - cfl_n) * van_leer_limiter(r_n) * denom_n

            term_y = (flux_n - flux_s) / dy[j, i]

            # ==========================================
            # Z-AXIS (Vertical) Conservative TVD Fluxes
            # (+w is upward: from k+1 -> k -> k-1)
            # ==========================================
            # --- Top Face (interface k, between k-1 above and k below) ---
            w_t = 0.0
            flux_t = 0.0
            if k > 0:
                if dz[k - 1, j, i] > 1e-6:
                    w_t = w[k, j, i]
                    k_up_t = k if w_t > 0.0 else k - 1
                    k_dn_t = k - 1 if w_t > 0.0 else k
                    k_up_up_t = k + 1 if w_t > 0.0 else k - 2
                    k_uu_safe_t = ti.max(0, ti.min(nz - 1, k_up_up_t))

                    c_up_t = tracer[k_up_t, j, i]
                    c_dn_t = tracer[k_dn_t, j, i]
                    c_up_up_t = c_up_t
                    if k_up_up_t >= 0 and k_up_up_t < nz and dz[k_uu_safe_t, j, i] > 1e-6:
                        c_up_up_t = tracer[k_uu_safe_t, j, i]

                    denom_t = c_dn_t - c_up_t
                    r_t = 0.0
                    if ti.abs(denom_t) > 1e-8:
                        r_t = (c_up_t - c_up_up_t) / denom_t

                    cfl_t = ti.abs(w_t) * dt / dz[k_up_t, j, i]
                    flux_t = w_t * c_up_t + 0.5 * w_t * ti.max(0.0, 1.0 - cfl_t) * minmod_limiter(r_t) * denom_t

            # --- Bottom Face (interface k+1, between k above and k+1 below) ---
            w_b = 0.0
            flux_b = 0.0
            if k < nz - 1:
                if dz[k + 1, j, i] > 1e-6:
                    w_b = w[k + 1, j, i]
                    k_up_b = k + 1 if w_b > 0.0 else k
                    k_dn_b = k if w_b > 0.0 else k + 1
                    k_up_up_b = k + 2 if w_b > 0.0 else k - 1
                    k_uu_safe_b = ti.max(0, ti.min(nz - 1, k_up_up_b))

                    c_up_b = tracer[k_up_b, j, i]
                    c_dn_b = tracer[k_dn_b, j, i]
                    c_up_up_b = c_up_b
                    if k_up_up_b >= 0 and k_up_up_b < nz and dz[k_uu_safe_b, j, i] > 1e-6:
                        c_up_up_b = tracer[k_uu_safe_b, j, i]

                    denom_b = c_dn_b - c_up_b
                    r_b = 0.0
                    if ti.abs(denom_b) > 1e-8:
                        r_b = (c_up_b - c_up_up_b) / denom_b

                    cfl_b = ti.abs(w_b) * dt / dz[k_up_b, j, i]
                    flux_b = w_b * c_up_b + 0.5 * w_b * ti.max(0.0, 1.0 - cfl_b) * minmod_limiter(r_b) * denom_b

            term_z = (flux_t - flux_b) / dz[k, j, i]

            # ==========================================
            # DIVERGENCE CORRECTION (Advective Form) + LOCAL MONOTONICITY GUARD
            # ==========================================
            div_u = (u_e - u_w) / dx[j, i]
            div_v = (v_n - v_s) / dy[j, i]
            div_w = (w_t - w_b) / dz[k, j, i]
            total_div = div_u + div_v + div_w

            c_adv = c - dt * (term_x + term_y + term_z - c * total_div)

            # Enforce discrete maximum principle across active inflow/neighbor stencil
            # (Prevents TVD + non-zero 3D velocity divergence at topography from creating new extrema)
            c_min = c
            c_max = c
            if u_w > 0.0 and dz[k, j, i_w] > 1e-6:
                c_min = ti.min(c_min, tracer[k, j, i_w]); c_max = ti.max(c_max, tracer[k, j, i_w])
            if u_e < 0.0 and dz[k, j, i_e] > 1e-6:
                c_min = ti.min(c_min, tracer[k, j, i_e]); c_max = ti.max(c_max, tracer[k, j, i_e])
            if v_s > 0.0 and dz[k, j_s, i] > 1e-6:
                c_min = ti.min(c_min, tracer[k, j_s, i]); c_max = ti.max(c_max, tracer[k, j_s, i])
            if v_n < 0.0 and dz[k, j_n, i] > 1e-6:
                c_min = ti.min(c_min, tracer[k, j_n, i]); c_max = ti.max(c_max, tracer[k, j_n, i])
            if w_t < 0.0 and k > 0 and dz[k - 1, j, i] > 1e-6:
                c_min = ti.min(c_min, tracer[k - 1, j, i]); c_max = ti.max(c_max, tracer[k - 1, j, i])
            if w_b > 0.0 and k < nz - 1 and dz[k + 1, j, i] > 1e-6:
                c_min = ti.min(c_min, tracer[k + 1, j, i]); c_max = ti.max(c_max, tracer[k + 1, j, i])

            tracer_new[k, j, i] = ti.max(0.0, ti.min(c_max, ti.max(c_min, c_adv)))
                
@ti.func
def thickness_harmonic_kz(kz_a: ti.f32, dz_a: ti.f32, kz_b: ti.f32, dz_b: ti.f32) -> ti.f32:
    """Thickness-weighted harmonic mean of diffusivity across two adjacent layers."""
    eps = 1e-9
    k_a = ti.max(kz_a, eps)
    k_b = ti.max(kz_b, eps)
    return (dz_a + dz_b) / (dz_a / k_a + dz_b / k_b)


@ti.kernel
def diffusion_implicit_vertical_ti(
    tracer: ti.template(), kz: ti.template(), dz: ti.template(),
    cp: ti.template(), dp: ti.template(), dt: ti.f32
):
    nz, ny, nx = tracer.shape

    # Massively parallelize across the horizontal domain
    for j, i in ti.ndrange(ny, nx):
        if dz[0, j, i] > 1e-6:

            # 1. Find the actual ocean bottom for this specific column
            k_bot = 0
            for k in range(nz):
                if dz[k, j, i] > 1e-6:
                    k_bot = k

            if k_bot > 0:
                # ==========================================
                # FORWARD SWEEP (Top to Bottom)
                # ==========================================

                # --- Surface Cell (k = 0) ---
                dz_eff_bot = 0.5 * (dz[0, j, i] + dz[1, j, i])
                k_eff_bot = thickness_harmonic_kz(
                    kz[0, j, i], dz[0, j, i], kz[1, j, i], dz[1, j, i]
                )

                # A_0 (upper diagonal) is 0 because there is no flux through the ocean surface
                C_0 = -(dt / dz[0, j, i]) * (k_eff_bot / dz_eff_bot)
                B_0 = 1.0 - C_0

                cp[0, j, i] = C_0 / B_0
                dp[0, j, i] = tracer[0, j, i] / B_0

                # --- Interior Cells (k = 1 to k_bot - 1) ---
                for k in range(1, k_bot):
                    dz_eff_top = 0.5 * (dz[k-1, j, i] + dz[k, j, i])
                    k_eff_top = thickness_harmonic_kz(
                        kz[k-1, j, i], dz[k-1, j, i], kz[k, j, i], dz[k, j, i]
                    )

                    dz_eff_bot = 0.5 * (dz[k, j, i] + dz[k+1, j, i])
                    k_eff_bot = thickness_harmonic_kz(
                        kz[k, j, i], dz[k, j, i], kz[k+1, j, i], dz[k+1, j, i]
                    )

                    A_k = -(dt / dz[k, j, i]) * (k_eff_top / dz_eff_top)
                    C_k = -(dt / dz[k, j, i]) * (k_eff_bot / dz_eff_bot)
                    B_k = 1.0 - A_k - C_k

                    denom = B_k - A_k * cp[k-1, j, i]
                    cp[k, j, i] = C_k / denom
                    dp[k, j, i] = (tracer[k, j, i] - A_k * dp[k-1, j, i]) / denom

                # --- Bottom Cell (k = k_bot) ---
                dz_eff_top = 0.5 * (dz[k_bot-1, j, i] + dz[k_bot, j, i])
                k_eff_top = thickness_harmonic_kz(
                    kz[k_bot-1, j, i], dz[k_bot-1, j, i], kz[k_bot, j, i], dz[k_bot, j, i]
                )

                A_k = -(dt / dz[k_bot, j, i]) * (k_eff_top / dz_eff_top)
                # C_k is 0 because there is no flux into the sea floor
                B_k = 1.0 - A_k

                denom = B_k - A_k * cp[k_bot-1, j, i]
                dp[k_bot, j, i] = (tracer[k_bot, j, i] - A_k * dp[k_bot-1, j, i]) / denom

                # ==========================================
                # BACKWARD SUBSTITUTION (Bottom to Top)
                # ==========================================

                # Set the bottom tracer value
                tracer[k_bot, j, i] = dp[k_bot, j, i]

                # Work our way back up to the surface, solving the equations in-place
                for step in range(1, k_bot + 1):
                    k = k_bot - step
                    tracer[k, j, i] = dp[k, j, i] - cp[k, j, i] * tracer[k+1, j, i]

@ti.kernel
def calculate_mld_ti(rho: ti.template(), dz: ti.template(), mld: ti.template()):
    nz, ny, nx = rho.shape
    for j, i in ti.ndrange(ny, nx):
        if dz[0, j, i] < 1e-6 or ti.math.isnan(rho[0, j, i]):
            mld[j, i] = ti.math.nan
            continue
            
        depth = 0.0
        k_ref = 0
        for k in range(nz):
            depth += dz[k, j, i]
            if depth >= 10.0:
                k_ref = k
                break
                
        rho_ref = rho[k_ref, j, i]
        found = 0
        current_depth = 0.0
        for k in range(nz):
            if k >= k_ref and (rho[k, j, i] - rho_ref) > 0.03 and found == 0:
                mld[j, i] = current_depth
                found = 1
            current_depth += dz[k, j, i]
            
        if found == 0:
            mld[j, i] = current_depth

@ti.kernel
def calculate_full_kz_ti(
    mld: ti.template(), rho: ti.template(), dz: ti.template(), kz: ti.template(),
    k_mld_max: ti.f32, k_bg_min: ti.f32, k_deep_max: ti.f32, k_boundary: ti.f32
):
    nz, ny, nx = rho.shape
    for j, i in ti.ndrange(ny, nx):
        if dz[0, j, i] < 1e-6:
            for k in range(nz):
                kz[k, j, i] = ti.math.nan
            continue

        z_top = 0.0
        mld_loc = ti.max(mld[j, i], dz[0, j, i])

        for k in range(nz):
            if dz[k, j, i] < 1e-6:
                kz[k, j, i] = 0.0
                continue

            # Cell-center depth (matches cell-centered kz used in thickness_harmonic_kz)
            z_center = z_top + 0.5 * dz[k, j, i]
            z_top += dz[k, j, i]

            is_bottom = (k == nz - 1) or (dz[k + 1, j, i] < 1e-6)
            is_coast = False
            if i > 0 and dz[k, j, i - 1] < 1e-6: is_coast = True
            if i < nx - 1 and dz[k, j, i + 1] < 1e-6: is_coast = True
            if j > 0 and dz[k, j - 1, i] < 1e-6: is_coast = True
            if j < ny - 1 and dz[k, j + 1, i] < 1e-6: is_coast = True

            local_bg = k_boundary if (is_bottom or is_coast) else k_bg_min
            local_ceil = k_boundary if (is_bottom or is_coast) else k_deep_max

            # 1. Cell-centered stratification N^2 for Gargett (1984) interior mixing (a0 = 1e-7 m^2/s^2)
            k_up = k - 1 if (k > 0 and dz[k - 1, j, i] > 1e-6) else k
            k_dn = k + 1 if (k < nz - 1 and dz[k + 1, j, i] > 1e-6) else k
            N2 = 1e-7
            if k_dn > k_up:
                drho = rho[k_dn, j, i] - rho[k_up, j, i]
                # Center-to-center vertical distance between k_up and k_dn
                dz_span = 0.5 * dz[k_up, j, i] + 0.5 * dz[k_dn, j, i]
                if k_dn - k_up == 2:
                    dz_span += dz[k, j, i]
                N2 = ti.max((9.81 / 1025.0) * (drho / dz_span), 1e-7)

            k_interior = ti.min(ti.max(1e-7 / ti.sqrt(N2), local_bg), local_ceil)

            # 2. Mixed-layer KPP profile + smooth entrainment transition zone below MLD
            k_entrain_base = 3e-4
            h_trans = 12.0

            if z_center <= mld_loc:
                sigma = z_center / mld_loc
                k_kpp = k_mld_max * 6.75 * sigma * (1.0 - sigma) * (1.0 - sigma)
                kz[k, j, i] = ti.max(k_interior, k_kpp + sigma * k_entrain_base)
            else:
                excess_z = z_center - mld_loc
                k_trans = k_entrain_base * ti.exp(-excess_z / h_trans)
                kz[k, j, i] = ti.max(k_interior, k_trans)

@ti.kernel
def calc_o2_flux_ti(
    o2_3d: ti.template(), 
    o2_sat: ti.template(), 
    temp: ti.template(),
    wind: ti.template(), 
    ice: ti.template(), 
    dz: ti.template(), 
    dt: ti.f32
):
    ny, nx = o2_sat.shape
    for j, i in ti.ndrange(ny, nx):
        if dz[j, i] > 1e-6:
            ts = temp[j, i]
            sc_o2 = ti.max(1.0, 1920.4 - 135.6*ts + 5.2122*(ts**2) - 0.10939*(ts**3) + 0.00093777*(ts**4))
            kw_m_s = (0.251 * (wind[j, i]**2) * ti.math.pow(sc_o2 / 660.0, -0.5)) / 360000.0
            open_water = ti.max(0.0, 1.0 - ice[j, i])
            flux = kw_m_s * (o2_sat[j, i] - o2_3d[0, j, i]) * open_water
            o2_3d[0, j, i] = ti.max(0.0, o2_3d[0, j, i] + (flux / dz[j, i]) * dt)
