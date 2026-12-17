# SPDX-License-Identifier: AGPL-3.0-or-later
"""LAK3 stage, lakebed and bank exchange in the SFR routing order."""

import warp as wp

from .sfr2_routing import Network, Reaches, _release


@wp.struct
class Lakes:
    number: wp.array(dtype=int)
    curve: wp.array2d(dtype=wp.vec3d)
    stage: wp.array(dtype=wp.float64)
    forcing: wp.array(dtype=wp.vec4d)
    start: wp.array(dtype=int)
    cell: wp.array(dtype=int)
    limit: wp.array(dtype=wp.float64)
    face: wp.array(dtype=wp.vec4d)  # conductance, bottom, top, side type
    theta: wp.float64
    smooth: wp.float64
    offset: int
    crest: wp.array(dtype=wp.float64)
    ramp: wp.float64


@wp.func
def _lookup(lake: Lakes, k: int, stage: wp.float64) -> wp.vec2d:
    # FINTERP and VOLTERP interpolate 151 stage records and extend the
    # final interval linearly above the last supplied elevation.
    lo = int(0)  # noqa: RUF046, UP018 - mutable Warp loop variable
    hi = int(150)  # noqa: RUF046, UP018
    while hi - lo > 1:
        m = (lo + hi) // 2
        if lake.curve[k, m][0] <= stage:
            lo = m
        else:
            hi = m
    a = lake.curve[k, lo]
    b = lake.curve[k, hi]
    f = wp.max(wp.float64(0.0), (stage - a[0]) / (b[0] - a[0]))
    return wp.vec2d(a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]))


@wp.func
def _contact(
    face: wp.vec4d,
    h: wp.float64,
    start: wp.float64,
    end: wp.float64,
    theta: wp.float64,
    smooth: wp.float64,
    limit: wp.float64,
) -> wp.vec2d:
    c = face[0]
    z = face[1]
    head = wp.max(z, h)
    a = wp.max(start, z)
    b = wp.max(end, z)
    one = wp.float64(1.0)
    zero = wp.float64(0.0)
    ca = c
    cb = c
    if face[3] > zero:
        # Side conductance is per unit of wetted aquifer thickness.
        upper = face[2]
        if face[3] == one:
            upper = wp.min(upper, head)
        ca = c * (upper - z)
        cb = ca
    elif smooth > zero:
        ca = c * wp.min(one, (wp.max(a, head) - z) / smooth)
        cb = c * wp.min(one, (wp.max(b, head) - z) / smooth)
    q = (one - theta) * ca * (a - head) + theta * cb * (b - head)
    tangent = wp.where(h > z, (one - theta) * ca + theta * cb, zero)
    if limit >= zero and h < z - wp.float64(0.5) * smooth:
        q = wp.min(q, limit)
        tangent = zero
    return wp.vec2d(q, tangent)


@wp.func
def _outlet(lake: Lakes, r: Reaches, net: Network, target: int, stage: wp.float64) -> wp.float64:
    # FXLKOT_TERP uses the upstream end of the first reach, even when
    # the groundwater grid splits that reach into smaller pieces.
    request = net.supply[target]
    if request <= wp.float64(1.0e-6):
        return _release(r, net, target, stage)
    x = wp.clamp((stage - lake.crest[target]) / lake.ramp, wp.float64(0.0), wp.float64(1.0))
    return request * x * (wp.float64(2.0) - x)


@wp.kernel(enable_backward=False)
def route(
    lake: Lakes,
    r: Reaches,
    net: Network,
    offset: int,
    substep: int,
    head: wp.array(dtype=wp.float64),
    dt: wp.float64,
    result: wp.array2d(dtype=wp.float64),
):
    # Each independent lake has one scalar balance and one disjoint
    # slice of the contact ledger. The groundwater solver gathers by cell.
    s = offset + wp.tid()
    k = lake.number[s]
    i = net.bounds[s][0]
    forcing = lake.forcing[k]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    prior = wp.where(substep == 0, zero, one)
    fraction = one / wp.float64(wp.max(1, net.substeps))
    theta = wp.where(net.steady == 0, lake.theta, one)
    invdt = wp.where(net.steady == 0, one / dt, zero)
    initial = lake.stage[k]
    v0 = _lookup(lake, k, initial)[0]
    qin = net.supply[s] + forcing[2]
    for j in range(net.starts[s], net.starts[s + 1]):
        qin += result[net.tributaries[j], 19]
    bottom = lake.curve[k, 0][0]
    lo = bottom
    hi = wp.max(initial, bottom + one)
    stage = hi
    bracketed = bool(False)  # noqa: UP018 - mutable Warp loop variable
    for it in range(100):
        av = _lookup(lake, k, stage)
        residual = (av[0] - v0) * invdt + (forcing[1] - forcing[0]) * av[1] + forcing[3] - qin
        for j in range(lake.start[k], lake.start[k + 1]):
            residual += _contact(
                lake.face[j],
                head[lake.cell[j]],
                initial,
                stage,
                theta,
                lake.smooth,
                lake.limit[j],
            )[0]
        for j in range(net.split_start[s], net.split_start[s + 1]):
            target = net.split_target[j]
            residual += _outlet(lake, r, net, target, stage)
        if residual >= zero:
            bracketed = True
            hi = stage
        else:
            lo = stage
            if not bracketed:
                hi = bottom + wp.float64(2.0) * (hi - bottom)
        stage = wp.where(bracketed, (lo + hi) * wp.float64(0.5), hi)
        if stage == lo or (bracketed and stage == hi):
            break
    if not bracketed:
        result[i, 0] = wp.float64(-1.0)
        return
    if lo == bottom:
        stage = lo
    av = _lookup(lake, k, stage)
    rain = forcing[0] * av[1]
    change = (av[0] - v0) * invdt
    remaining = qin + rain - change
    for j in range(lake.start[k], lake.start[k + 1]):
        flux = _contact(
            lake.face[j],
            head[lake.cell[j]],
            initial,
            stage,
            theta,
            lake.smooth,
            lake.limit[j],
        )
        a = lake.offset + j
        result[a, 3] = flux[0]
        result[a, 1] = one
        result[a, 6] = flux[1]
        remaining -= wp.min(zero, flux[0])
    remaining = wp.max(remaining, zero)
    withdrawal = wp.min(forcing[3], remaining)
    remaining -= withdrawal
    evap = wp.min(forcing[1] * av[1], remaining)
    remaining -= evap
    out = withdrawal
    for j in range(net.split_start[s], net.split_start[s + 1]):
        target = net.split_target[j]
        request = _outlet(lake, r, net, target, stage)
        release = wp.min(remaining, request)
        remaining -= release
        net.given[target] = release
        receiver = net.bounds[target][0]
        result[receiver, 18] = prior * result[receiver, 18] + fraction * release
        out += release
    loss = zero
    for j in range(lake.start[k], lake.start[k + 1]):
        a = lake.offset + j
        q = wp.min(remaining, result[a, 3])
        remaining -= wp.max(zero, q)
        result[a, 2] = prior * result[a, 2] + fraction * q
        direct = q
        if lake.limit[j] >= zero and head[lake.cell[j]] < lake.face[j][1] - wp.float64(0.5) * lake.smooth:
            direct = zero
        result[a, 10] = prior * result[a, 10] + fraction * direct
        loss += q
    lake.stage[k] = stage
    result[i, 0] = qin
    result[i, 1] = out
    result[i, 2] = prior * result[i, 2] + fraction * loss
    result[i, 3] = stage - bottom
    result[i, 4] = av[1]
    result[i, 8] = prior * result[i, 8] + fraction * rain
    result[i, 9] = prior * result[i, 9] + fraction * evap
    # Only individual faces enter the groundwater matrix.
    result[i, 10] = zero
    result[i, 13] = result[i, 2]
    result[i, 14] = av[0]
    result[i, 15] = prior * result[i, 15] + fraction * change
    result[i, 16] = prior * result[i, 16] + fraction * qin
    result[i, 17] = prior * result[i, 17] + fraction * out
    result[i, 19] = prior * result[i, 19] + fraction * withdrawal
