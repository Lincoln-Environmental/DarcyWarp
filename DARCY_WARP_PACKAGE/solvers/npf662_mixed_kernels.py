"""FP32 NPF preconditioner kernels; FP64 physical residual and Krylov stay authoritative.

Mirrors the Cartesian restriction/prolongation and face K-cycle kernels.
Energy reductions accumulate FP64, as in the production 2D mixed solver.
"""


import warp as wp


@wp.kernel
def cast_coefficients(source: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float32),
    invalid: wp.array(dtype=wp.int32)):
    i = wp.tid()
    value = wp.float32(source[i])
    out[i] = value
    if not wp.isfinite(value) or (value == wp.float32(0.) and source[i] != wp.float64(0.)):
        wp.atomic_max(invalid, 0, 1)


@wp.kernel
def scaled_rhs(vector: wp.array(dtype=wp.float64), diagonal: wp.array(dtype=wp.float64),
    free: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.float32),
    slots: wp.array(dtype=wp.int32), compact: bool):
    i = wp.tid()
    out[i] = wp.float32(0.)
    if free[i] != 0:
        slot = i
        if compact:
            slot = slots[i]
        out[i] = wp.float32(vector[slot]*diagonal[i])


@wp.kernel
def cast_correction(source: wp.array(dtype=wp.float32), out: wp.array(dtype=wp.float64),
                    rows: wp.array(dtype=wp.int32), compact: bool):
    slot = wp.tid()
    row = slot
    if compact:
        row = rows[slot]
    out[slot] = wp.float64(source[row])


@wp.kernel
def smooth_factored_lines(xp: wp.array3d(dtype=wp.float32), xm: wp.array3d(dtype=wp.float32),
    yp: wp.array3d(dtype=wp.float32), ym: wp.array3d(dtype=wp.float32),
    diagonal: wp.array3d(dtype=wp.float32), active: wp.array3d(dtype=wp.int32),
    fixed: wp.array3d(dtype=wp.int32), rhs: wp.array3d(dtype=wp.float32),
    old: wp.array3d(dtype=wp.float32), inverse: wp.array3d(dtype=wp.float32),
    upper: wp.array3d(dtype=wp.float32), lower: wp.array3d(dtype=wp.float32),
    forward: wp.array3d(dtype=wp.float32), out: wp.array3d(dtype=wp.float32), omega: wp.float32, color: int):
    j, i = wp.tid()
    if color >= 0 and (j+i)%2 != color:
        return
    previous = wp.float32(0.)
    for k in range(old.shape[0]):
        value = wp.float32(0.)
        if active[k,j,i] != 0 and fixed[k,j,i] == 0:
            value = rhs[k,j,i]
            if i+1 < old.shape[2]: value += xp[k,j,i]*old[k,j,i+1]
            if i > 0: value += xm[k,j,i]*old[k,j,i-1]
            if j+1 < old.shape[1]: value += yp[k,j,i]*old[k,j+1,i]
            if j > 0: value += ym[k,j,i]*old[k,j-1,i]
            value = value*inverse[k,j,i]+lower[k,j,i]*previous
            if diagonal[k,j,i] == wp.float32(0.): value = old[k,j,i]
        forward[k,j,i] = value
        previous = value
    previous = wp.float32(0.)
    for reverse in range(old.shape[0]):
        k = old.shape[0]-1-reverse
        value = forward[k,j,i]-upper[k,j,i]*previous
        previous = value
        out[k,j,i] = wp.float32(0.)
        if active[k,j,i] != 0 and fixed[k,j,i] == 0:
            out[k,j,i] = old[k,j,i]+omega*(value-old[k,j,i])


@wp.kernel(enable_backward=False)
def smooth_initial_lines(rhs: wp.array(ndim=3), inverse: wp.array(ndim=3),
                         upper: wp.array(ndim=3), lower: wp.array(ndim=3),
                         forward: wp.array(ndim=3), out: wp.array(ndim=3), omega: wp.float64):
    """First homogeneous Jacobi sweep from zero, using the cached vertical factors.

    Fixed, inactive and zero-pivot rows have zero factors. No horizontal
    neighbours contribute until the second sweep.
    """
    j, i = wp.tid()
    previous = type(rhs[0, 0, 0])(0.)
    for k in range(rhs.shape[0]):
        previous = rhs[k, j, i] * inverse[k, j, i] + lower[k, j, i] * previous
        forward[k, j, i] = previous
    previous = type(rhs[0, 0, 0])(0.)
    for reverse in range(rhs.shape[0]):
        k = rhs.shape[0] - 1 - reverse
        previous = forward[k, j, i] - upper[k, j, i] * previous
        out[k, j, i] = type(rhs[0, 0, 0])(omega) * previous


@wp.kernel(enable_backward=False)
def residual_3d_kernel(x: wp.array(ndim=1), rhs: wp.array(ndim=1),
                       xp: wp.array(ndim=1), xm: wp.array(ndim=1),
                       yp: wp.array(ndim=1), ym: wp.array(ndim=1),
                       zp: wp.array(ndim=1), zm: wp.array(ndim=1),
                       storage: wp.array(ndim=1), active: wp.array(dtype=wp.int32),
                       fixed: wp.array(dtype=wp.int32), residual: wp.array(ndim=1),
                       nx: int, plane: int):
    """Apply the sanitised K-cycle faces in their original summation order.

    Setup and each refresh zero exterior and inactive-neighbour faces.
    Long links are applied separately. Only the local RHS is read so the
    second coarse solve can replace that RHS with its own residual.
    """
    i = wp.tid()
    zero = type(x[0])(0.)
    if active[i] == 0 or fixed[i] != 0:
        residual[i] = zero
        return
    centre = x[i]
    value = wp.max(storage[i], zero) * centre
    if xp[i] > zero:
        value += xp[i] * (centre - x[i + 1])
    if xm[i] > zero:
        value += xm[i] * (centre - x[i - 1])
    if yp[i] > zero:
        value += yp[i] * (centre - x[i + nx])
    if ym[i] > zero:
        value += ym[i] * (centre - x[i - nx])
    if zp[i] > zero:
        value += zp[i] * (centre - x[i + plane])
    if zm[i] > zero:
        value += zm[i] * (centre - x[i - plane])
    residual[i] = rhs[i] - value


@wp.kernel(enable_backward=False)
def energy_partials(x: wp.array(ndim=1), rhs: wp.array(ndim=1),
                    xp: wp.array(ndim=1), xm: wp.array(ndim=1),
                    yp: wp.array(ndim=1), ym: wp.array(ndim=1),
                    zp: wp.array(ndim=1), zm: wp.array(ndim=1),
                    diagonal: wp.array(ndim=1), active: wp.array(dtype=wp.int32),
                    fixed: wp.array(dtype=wp.int32), numerator: wp.array(dtype=wp.float64),
                    denominator: wp.array(dtype=wp.float64), nx: int, plane: int, span: int, lanes: int):
    """Reduce r·x and x·Ax together, preserving FP64 accumulation in mixed mode.

    A CPU lane sums one contiguous block in order. A CUDA block reduces
    one value per lane, including zeros for a partially occupied last block.
    """
    thread = wp.tid()
    block = thread // lanes
    start = block * span
    zero = type(x[0])(0.)
    num = wp.float64(0.)
    den = wp.float64(0.)
    for i in range(start + thread % lanes, wp.min(start + span, x.shape[0]), lanes):
        if active[i] != 0 and fixed[i] == 0:
            value = diagonal[i] * x[i]
            if xp[i] > zero:
                value -= xp[i] * x[i + 1]
            if xm[i] > zero:
                value -= xm[i] * x[i - 1]
            if yp[i] > zero:
                value -= yp[i] * x[i + nx]
            if ym[i] > zero:
                value -= ym[i] * x[i - nx]
            if zp[i] > zero:
                value -= zp[i] * x[i + plane]
            if zm[i] > zero:
                value -= zm[i] * x[i - plane]
            num += wp.float64(rhs[i]) * wp.float64(x[i])
            den += wp.float64(x[i]) * wp.float64(value)
    if lanes == 1:
        numerator[block] = num
        denominator[block] = den
    else:
        wp.tile_store(numerator, wp.tile_sum(wp.tile(num)), offset=block)
        wp.tile_store(denominator, wp.tile_sum(wp.tile(den)), offset=block)


@wp.kernel(enable_backward=False)
def energy_weight(numerator: wp.array(dtype=wp.float64), denominator: wp.array(dtype=wp.float64),
                  alpha: wp.array(dtype=wp.float64), lanes: int):
    """Finish both reductions and guard the correction weight at zero energy."""
    lane = wp.tid()
    num = wp.float64(0.)
    den = wp.float64(0.)
    for i in range(lane, numerator.shape[0], lanes):
        num += numerator[i]
        den += denominator[i]
    if lanes > 1:
        num = wp.tile_sum(wp.tile(num))[0]
        den = wp.tile_sum(wp.tile(den))[0]
    if lane == 0:
        alpha[0] = wp.float64(0.)
        if wp.abs(den) > wp.float64(0.):
            alpha[0] = num / den


@wp.kernel
def axpy_active_device_scalar_3d_kernel(
    destination: wp.array(dtype=wp.float32, ndim=3),
    source: wp.array(dtype=wp.float32, ndim=3),
    active: wp.array(dtype=wp.int32, ndim=3),
    bc_mask: wp.array(dtype=wp.int32, ndim=3),
    alpha: wp.array(dtype=wp.float64, ndim=1),
    nx: int,
    ny: int,
    nz: int,
):
    k, j, i = wp.tid()
    if k < nz and j < ny and i < nx and active[k, j, i] != 0 and bc_mask[k, j, i] == 0:
        destination[k, j, i] = destination[k, j, i] + wp.float32(alpha[0]) * source[k, j, i]


@wp.kernel
def restrict_blockavg_axes_3d_kernel(
    r_f: wp.array(dtype=wp.float32, ndim=3),
    active_f: wp.array(dtype=wp.int32, ndim=3),
    bc_mask_f: wp.array(dtype=wp.int32, ndim=3),
    b_c: wp.array(dtype=wp.float32, ndim=3),
    nx_f: int,
    ny_f: int,
    nz_f: int,
    nx_c: int,
    ny_c: int,
    nz_c: int,
    coarsen_y: int,
    coarsen_x: int,
):
    """Residual restriction with independent horizontal coarsening factors."""
    kc, jc, ic = wp.tid()
    if kc >= nz_c or jc >= ny_c or ic >= nx_c:
        return

    j0 = coarsen_y * jc
    i0 = coarsen_x * ic
    s = wp.float32(0.0)
    n = wp.float32(0.0)
    for dj in range(2):
        if coarsen_y == 1 and dj != 0:
            continue
        jf = j0 + dj
        if jf >= ny_f:
            continue
        for di in range(2):
            if coarsen_x == 1 and di != 0:
                continue
            i_f = i0 + di
            if i_f >= nx_f:
                continue
            if active_f[kc, jf, i_f] != 0 and bc_mask_f[kc, jf, i_f] == 0:
                s = s + r_f[kc, jf, i_f]
                n = n + wp.float32(1.0)
    if n > wp.float32(0.0):
        b_c[kc, jc, ic] = s / n
    else:
        b_c[kc, jc, ic] = wp.float32(0.0)


@wp.kernel(enable_backward=False)
def prolong_correction(coarse: wp.array(ndim=3), target: wp.array(ndim=3),
                       active: wp.array3d(dtype=wp.int32), fixed: wp.array3d(dtype=wp.int32),
                       coarsen_y: int, coarsen_x: int, project: bool):
    """Prolong once and either mask the correction for projection or add it directly."""
    k, j, i = wp.tid()
    zero = type(coarse[0, 0, 0])(0.)
    if active[k, j, i] == 0 or fixed[k, j, i] != 0:
        target[k, j, i] = zero
        return
    jc = j // coarsen_y
    ic = i // coarsen_x
    jc1 = wp.min(jc + 1, coarse.shape[1] - 1)
    ic1 = wp.min(ic + 1, coarse.shape[2] - 1)
    fx = zero
    fy = zero
    if coarsen_x == 2 and (i & 1) == 1:
        fx = type(coarse[0, 0, 0])(0.5)
    if coarsen_y == 2 and (j & 1) == 1:
        fy = type(coarse[0, 0, 0])(0.5)
    one = type(coarse[0, 0, 0])(1.)
    value = (coarse[k, jc, ic] * (one - fx) * (one - fy)
             + coarse[k, jc, ic1] * fx * (one - fy)
             + coarse[k, jc1, ic] * (one - fx) * fy
             + coarse[k, jc1, ic1] * fx * fy)
    if not project:
        value = target[k, j, i] + value
    target[k, j, i] = value
