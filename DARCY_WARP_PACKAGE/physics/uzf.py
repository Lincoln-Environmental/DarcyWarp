# SPDX-License-Identifier: AGPL-3.0-or-later
"""UZF1 land columns. One thread per horizontal cell, independent trial wave states."""

import warp as wp

from .sfr2_routing import State, Trial
from .sfr2_wave_routing import WaveColumn, _route_column


@wp.struct
class Land:
    cell: wp.array(dtype=int)
    lake_row: wp.array(dtype=int)
    geometry: wp.array(dtype=wp.vec4d)  # land, seepage coefficient, maximum intake, surface K
    soil: wp.array(dtype=wp.vec4d)  # residual, saturated, exponent, initial
    forcing: wp.array(dtype=wp.vec4d)  # FINF, PET, EXTDP, EXTWC
    depression: wp.float64
    threshold: wp.float64
    trailing: int
    capacity: int
    delayed: int
    clip_excess: int


@wp.func
def _roots(
    col: WaveColumn,
    i: int,
    count: int,
    capacity: int,
    root: wp.float64,
    limit: wp.float64,
    demand: wp.float64,
) -> wp.vec2d:
    # Split the interval crossing the root tip before extracting water.
    # Wave 1 is deepest. Depth is the bottom of each moisture interval.
    n = count
    for j in range(1, count + 1):
        below = col.waves[i, j]
        top = wp.float64(0.0)
        if j < count:
            top = col.waves[i, j + 1][3]
        if below[3] > root and top < root and below[0] > limit:
            if n == capacity:
                return wp.vec2d(wp.float64(-1.0), wp.float64(0.0))
            for k in range(count, j, -1):
                col.waves[i, k + 1] = col.waves[i, k]
            below[3] = root
            col.waves[i, j + 1] = below
            n += 1
            break
    used = wp.float64(0.0)
    for j in range(1, n + 1):
        wave = col.waves[i, j]
        lower = wave[3]
        upper = wp.float64(0.0)
        if j < n:
            upper = col.waves[i, j + 1][3]
        if lower <= root:
            delta = wp.min(wp.max(wave[0] - limit, wp.float64(0.0)), demand / root)
            used += delta * (lower - upper)
            wave[0] -= delta
            wave[1] = col.conductivity * wp.pow(
                (wave[0] - col.residual) / (col.saturated - col.residual), col.exponent
            )
        if j > 1:
            prev = col.waves[i, j - 1]
            if wp.abs(wave[0] - prev[0]) > wp.float64(1.0e-14):
                wave[2] = (wave[1] - prev[1]) / (wave[0] - prev[0])
        col.waves[i, j] = wave
        col.flags[i, j] = wp.vec2i(0, 0)
    return wp.vec2d(wp.float64(n), used)


@wp.kernel(enable_backward=False)
def route_land(
    land: Land,
    old: State,
    trial: State,
    t: Trial,
    head: wp.array(dtype=wp.float64),
    dt: wp.float64,
    steady: int,
    offset: int,
    under: int,
    result: wp.array2d(dtype=wp.float64),
):
    i = wp.tid()
    lake_row = land.lake_row[i]
    if (lake_row >= 0) != (under != 0):
        return
    j = offset + i
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    g = land.geometry[i]
    h = head[land.cell[i]]
    depth = wp.max(g[0] - h, zero)
    f = land.forcing[i]
    if lake_row >= 0:
        # The bed contact has already capped leakage by the vertical K.
        # Direct connected seepage bypasses the soil column.
        f = wp.vec4d((result[lake_row, 2] - result[lake_row, 10]) / t.area[i], zero, zero, zero)
    area = t.area[i]
    frac = wp.clamp((h - g[0]) / land.depression, zero, one)
    cap = wp.min(f[0], g[2])
    if land.clip_excess != 0 and lake_row < 0:
        f[0] = cap
    if lake_row >= 0:
        frac = zero
        cap = f[0]
    flux = cap * (one - frac)
    t.depth[i] = depth
    t.flux[i] = flux
    seep = g[1] * frac * wp.max(h - g[0], zero)
    tangent = g[1] * frac
    if frac > zero and frac < one:
        tangent += g[1] * frac + cap * area / land.depression
    soil = land.soil[i]
    water = zero
    uptake = zero
    recharge = flux * area
    change = zero
    result[j, 0] = f[0] * area
    if land.delayed != 0:
        if steady != 0:
            theta = (soil[1] - soil[0]) * wp.pow(flux / t.conductivity[i], one / soil[2])
            water = theta * depth * area
            trial.counts[i] = 1
            trial.columns.waves[i, 1] = wp.vec4d(soil[0] + theta, flux, zero, depth)
            trial.columns.flags[i, 1] = wp.vec2i(0, 0)
        else:
            n = old.counts[i]
            trial.counts[i] = n
            col = trial.columns
            for k in range(1, n + 1):
                col.waves[i, k] = old.columns.waves[i, k]
                col.flags[i, k] = old.columns.flags[i, k]
            col.residual = soil[0]
            col.saturated = soil[1]
            col.exponent = soil[2]
            col.conductivity = t.conductivity[i]
            _route_column(
                i,
                col,
                trial.counts,
                t.depth,
                t.flux,
                t.conductivity,
                t.area,
                old.storage,
                dt,
                land.trailing,
                land.capacity,
                t.budget,
                land.threshold,
            )
            if trial.counts[i] < 1:
                result[j, 0] = wp.float64(-1.0)
                return
            recharge = t.budget[i][1]
            water = t.budget[i][2]
            if f[1] > zero and f[2] > zero and water > zero:
                used = _roots(
                    col,
                    i,
                    trial.counts[i],
                    land.capacity,
                    f[2],
                    wp.max(soil[0] + wp.float64(1.0e-5), f[3]),
                    f[1] * dt,
                )
                if used[0] < zero:
                    result[j, 0] = wp.float64(-1.0)
                    return
                trial.counts[i] = int(used[0])
                uptake = used[1] * area / dt
                water = wp.max(zero, water - used[1] * area)
            change = (water - old.storage[i]) / dt
        trial.storage[i] = water
    gwet = zero
    if f[1] > zero and f[2] > zero:
        potential = wp.max(zero, f[1] * area - uptake)
        gwet = potential * wp.max(zero, one - depth / f[2])
        if depth > zero and depth < f[2]:
            tangent += potential / f[2]
    result[j, 1] = one
    result[j, 2] = recharge
    result[j, 3] = depth
    result[j, 4] = seep
    result[j, 5] = gwet
    result[j, 6] = tangent
    result[j, 7] = (f[0] - flux) * area
    result[j, 9] = uptake
    result[j, 10] = recharge - seep - gwet
    result[j, 11] = water
    result[j, 12] = change
    result[j, 13] = flux * area


@wp.kernel(enable_backward=False)
def runoff(
    base: wp.array(dtype=wp.float64),
    starts: wp.array(dtype=int),
    rows: wp.array(dtype=int),
    result: wp.array2d(dtype=wp.float64),
    supply: wp.array(dtype=wp.float64),
    bounds: wp.array(dtype=wp.vec2i),
    method: wp.array(dtype=int),
    length: wp.array(dtype=wp.float64),
    baseline: wp.array(dtype=wp.vec3d),
    lateral: wp.array(dtype=wp.vec3d),
):
    i = wp.tid()
    q = wp.float64(0.0)
    for k in range(starts[i], starts[i + 1]):
        j = rows[k]
        q += result[j, 7] + result[j, 4]
    lo = bounds[i][0]
    hi = bounds[i][1]
    if method[lo] < 0:
        supply[i] = base[i] + q
    else:
        total = wp.float64(0.0)
        for j in range(lo, hi):
            total += length[j]
        for j in range(lo, hi):
            b = baseline[j]
            b[0] += q * length[j] / total
            lateral[j] = b
