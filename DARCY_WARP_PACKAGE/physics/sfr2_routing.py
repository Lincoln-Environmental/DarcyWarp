# SPDX-License-Identifier: AGPL-3.0-or-later
"""Legacy SFR2 reach hydraulics and trial unsaturated flow on Warp.

Equations and conventions follow GWF2SFR7FM/BD, GWF2SFR7FLW and
CALC_UNSAT_INFIL in USGS MODFLOW-2005 and MODFLOW-NWT. See docs/SFR2.md.
"""

import warp as wp

from .sfr2_wave_routing import WaveColumn, _route_column
from .sfr_kernels import sfr2_bottom_flow, sfr2_rectangular_infiltration


@wp.struct
class Reaches:
    cell: wp.array(dtype=int)
    method: wp.array(dtype=int)
    length: wp.array(dtype=wp.float64)
    top: wp.array(dtype=wp.float64)
    thickness: wp.array(dtype=wp.float64)
    bed_k: wp.array(dtype=wp.float64)
    width: wp.array(dtype=wp.float64)
    depth: wp.array(dtype=wp.float64)
    manning: wp.array(dtype=wp.vec2d)
    section: wp.array2d(dtype=wp.vec2d)
    power: wp.array(dtype=wp.vec4d)
    table: wp.array2d(dtype=wp.vec3d)
    points: wp.array(dtype=int)
    lateral: wp.array(dtype=wp.vec3d)
    soil: wp.array(dtype=wp.vec4d)
    max_area: wp.array(dtype=wp.float64)
    tolerance: wp.float64
    capacity: int
    trailing: int
    unsat: int


@wp.struct
class Network:
    bounds: wp.array(dtype=wp.vec2i)
    starts: wp.array(dtype=int)
    tributaries: wp.array(dtype=int)
    supply: wp.array(dtype=wp.float64)


@wp.struct
class State:
    columns: WaveColumn
    counts: wp.array(dtype=int)
    storage: wp.array(dtype=wp.float64)
    loss: wp.array(dtype=wp.float64)


@wp.struct
class Trial:
    depth: wp.array(dtype=wp.float64)
    flux: wp.array(dtype=wp.float64)
    conductivity: wp.array(dtype=wp.float64)
    area: wp.array(dtype=wp.float64)
    budget: wp.array(dtype=wp.vec4d)


# Columns of the small output table. Rates are positive into the aquifer.
FIELDS = (
    "inflow",
    "outflow",
    "loss",
    "depth",
    "width",
    "perimeter",
    "conductance",
    "runoff",
    "precipitation",
    "evaporation",
    "recharge",
    "storage",
    "storage_rate",
    "infiltration",
)


@wp.func
def _eight_point(r: Reaches, i: int, d: wp.float64) -> wp.vec3d:
    """Integrate the two overbanks and the main channel independently."""
    q = wp.float64(0.0)
    width = wp.float64(0.0)
    perimeter = wp.float64(0.0)
    area = wp.float64(0.0)
    wet = wp.float64(0.0)
    for j in range(r.section.shape[1] - 1):
        a = r.section[i, j]
        b = r.section[i, j + 1]
        lo = wp.min(a[1], b[1])
        hi = wp.max(a[1], b[1])
        if d > lo:
            f = wp.float64(1.0)
            if d < hi:
                f = (d - lo) / (hi - lo)
            w = (b[0] - a[0]) * f
            dy = (hi - lo) * f
            area += w * (d - lo - wp.float64(0.5) * dy)
            width += w
            wet += wp.sqrt(w * w + dy * dy)
        if j == 1 or j == 4 or j == 6:
            if wet > wp.float64(0.0):
                coefficient = r.manning[i][1]
                if j == 4:
                    coefficient = r.manning[i][0]
                q += coefficient * area * wp.pow(area / wet, wp.float64(2.0 / 3.0))
                perimeter += wet
            area = wp.float64(0.0)
            wet = wp.float64(0.0)
    return wp.vec3d(q, width, perimeter)


@wp.func
def _rating(r: Reaches, i: int, d: wp.float64) -> wp.vec3d:
    m = r.method[i]
    w = r.width[i]
    q = wp.float64(0.0)
    if m == 1:
        q = r.manning[i][0] * w * wp.pow(d, wp.float64(5.0 / 3.0))
    elif m == 2:
        return _eight_point(r, i, d)
    elif m == 3:
        p = r.power[i]
        q = wp.pow(d / p[0], wp.float64(1.0) / p[1])
        w = p[2] * wp.pow(q, p[3])
    elif m == 4:
        a = r.table[i, 0]
        if d <= a[1]:
            q = a[0] * d / a[1]
            w = a[2] * d / a[1]
        else:
            j = int(1)  # noqa: RUF046, UP018 - Warp loop variable
            while j < r.points[i] - 1 and d > r.table[i, j][1]:
                j += 1
            a = r.table[i, j - 1]
            b = r.table[i, j]
            f = wp.log(d / a[1]) / wp.log(b[1] / a[1])
            q = a[0] * wp.pow(b[0] / a[0], f)
            w = a[2] * wp.pow(b[2] / a[2], f)
    return wp.vec3d(q, w, w)


@wp.func
def _exchange(
    r: Reaches,
    i: int,
    d: wp.float64,
    h: wp.float64,
    qin: wp.float64,
    rating: wp.vec3d,
    counts: wp.array2d(dtype=int),
    old: wp.float64,
    check: wp.float64,
) -> wp.vec4d:
    bottom = r.top[i] - r.thickness[i]
    c = r.bed_k[i] * r.length[i] * rating[2] / r.thickness[i]
    loss = c * (r.top[i] + d - wp.max(bottom, h))
    if r.unsat != 0 and h < bottom and (r.method[i] == 1 or r.method[i] == 2):
        loss = sfr2_bottom_flow(
            d,
            r.bed_k[i],
            r.soil[i][3],
            rating[2],
            r.thickness[i],
            r.max_area[i],
            r.length[i],
            check,
            counts,
            i,
            r.capacity,
            r.trailing,
            old,
            wp.float64(1.0e-30),
        )
    lateral = r.lateral[i]
    rain = lateral[1] * rating[1]
    supply = qin + lateral[0] + rain
    et = wp.min(lateral[2] * rating[1], supply - wp.min(loss, wp.float64(0.0)))
    loss = wp.min(loss, supply - et)
    return wp.vec4d(wp.max(wp.float64(0.0), supply - et - loss), loss, rain, et)


@wp.kernel(enable_backward=False)
def check_connection(r: Reaches, head: wp.array(dtype=wp.float64), connected: wp.array(dtype=int)):
    i = wp.tid()
    if head[r.cell[i]] >= r.top[i] - r.thickness[i]:
        wp.atomic_max(connected, 0, 1)


@wp.kernel(enable_backward=False)
def route_segments(
    r: Reaches,
    network: Network,
    offset: int,
    head: wp.array(dtype=wp.float64),
    counts: wp.array2d(dtype=int),
    old: wp.array(dtype=wp.float64),
    dt: wp.float64,
    result: wp.array2d(dtype=wp.float64),
):
    # One independent segment per lane. Every parent level has completed.
    s = offset + wp.tid()
    qin = network.supply[s]
    for j in range(network.starts[s], network.starts[s + 1]):
        qin += result[network.tributaries[j], 1]
    check = wp.max(wp.float64(1.0e-12) / dt, wp.float64(5.0e-8))
    for i in range(network.bounds[s][0], network.bounds[s][1]):
        h = head[r.cell[i]]
        d = r.depth[i]
        if r.method[i] != 0:
            # Bracket Q(d) = (Qin + Qout(d))/2, including a supply-limited loss.
            low = wp.float64(0.0)
            high = wp.float64(1.0)
            d = high
            bracketed = bool(False)  # noqa: UP018 - Warp loop variable
            for iteration in range(96):
                rating = _rating(r, i, d)
                balance = _exchange(r, i, d, h, qin, rating, counts, old[i], check)
                if rating[0] >= (qin + balance[0]) * wp.float64(0.5):
                    high = d
                    bracketed = True
                else:
                    low = d
                    if not bracketed:
                        high *= wp.float64(2.0)
                if not bracketed:
                    d = high
                else:
                    d = (low + high) * wp.float64(0.5)
                    if high - low < r.tolerance:
                        if low == wp.float64(0.0) and qin + balance[0] == wp.float64(0.0):
                            d = wp.float64(0.0)
                        break
            if not bracketed or high - low >= r.tolerance:
                result[i, 0] = wp.float64(-1.0)
                return
        rating = _rating(r, i, d)
        balance = _exchange(r, i, d, h, qin, rating, counts, old[i], check)
        result[i, 0] = qin
        result[i, 1] = balance[0]
        result[i, 2] = balance[1]
        result[i, 3] = d
        result[i, 4] = rating[1]
        result[i, 5] = rating[2]
        result[i, 6] = r.bed_k[i] * r.length[i] * rating[2] / r.thickness[i]
        result[i, 7] = r.lateral[i][0]
        result[i, 8] = balance[2]
        result[i, 9] = balance[3]
        result[i, 10] = balance[1]
        result[i, 13] = balance[1]
        qin = balance[0]


@wp.kernel(enable_backward=False)
def infiltrate(
    r: Reaches,
    old: State,
    trial: Trial,
    head: wp.array(dtype=wp.float64),
    slots: int,
    result: wp.array2d(dtype=wp.float64),
):
    i = wp.tid()
    first = i * slots
    soil = r.soil[i]
    depth = wp.max(wp.float64(0.0), r.top[i] - r.thickness[i] - head[r.cell[i]])
    remaining = result[i, 2]
    capacity = soil[3]
    if r.method[i] == 1:
        # STRM(11) is recalculated after FLOWOT. Preserve the channel loss
        # separately when CALCUNSATFLOBOT retained the previous step's loss.
        supply = result[i, 1] + remaining
        seep = sfr2_rectangular_infiltration(
            result[i, 3], r.bed_k[i], soil[3], r.thickness[i], r.width[i], r.length[i], supply, remaining
        )
        remaining = wp.min(seep, capacity) * trial.area[first]
    if r.method[i] == 2:
        theta = old.columns.waves[first, old.counts[first]][0]
        if theta <= soil[0]:
            theta = soil[0] + wp.float64(0.01)
        relative = (theta - soil[0]) / (soil[1] - soil[0])
        pressure = wp.float64(
            wp.float32(wp.float64(wp.float32(-0.15)) * wp.pow(relative, -wp.float64(1.0) / soil[2]))
        )
        capacity = wp.min(
            soil[3], r.bed_k[i] * (wp.float64(1.0) + (result[i, 3] - pressure) / r.thickness[i])
        )
    for j in range(first, first + slots):
        trial.depth[j] = depth
        trial.flux[j] = wp.float64(0.0)
        if remaining > wp.float64(0.0) and depth > wp.float64(0.0) and trial.area[j] > wp.float64(0.0):
            trial.flux[j] = wp.min(capacity, remaining / trial.area[j])
            remaining = wp.max(wp.float64(0.0), remaining - trial.flux[j] * trial.area[j])


@wp.kernel(enable_backward=False)
def advance(r: Reaches, old: State, candidate: State, trial: Trial, slots: int, dt: wp.float64):
    # Copy only occupied slots. Trial iterations never mutate the accepted state.
    j = wp.tid()
    i = j // slots
    n = old.counts[j]
    candidate.counts[j] = n
    for k in range(1, n + 1):
        candidate.columns.waves[j, k] = old.columns.waves[j, k]
        candidate.columns.flags[j, k] = old.columns.flags[j, k]
    col = candidate.columns
    col.residual = r.soil[i][0]
    col.saturated = r.soil[i][1]
    col.exponent = r.soil[i][2]
    _route_column(
        j,
        col,
        candidate.counts,
        trial.depth,
        trial.flux,
        trial.conductivity,
        trial.area,
        old.storage,
        dt,
        r.trailing,
        r.capacity,
        trial.budget,
    )
    candidate.storage[j] = trial.budget[j][2]


@wp.kernel(enable_backward=False)
def combine(r: Reaches, candidate: State, trial: Trial, slots: int, result: wp.array2d(dtype=wp.float64)):
    i = wp.tid()
    total = wp.vec4d()
    for j in range(i * slots, (i + 1) * slots):
        if candidate.counts[j] < 1:
            result[i, 0] = wp.float64(-2.0)
            return
        total += trial.budget[j]
    direct = wp.float64(0.0)
    if trial.depth[i * slots] <= wp.float64(0.0):
        direct = result[i, 2]
    result[i, 13] = total[0] + direct
    candidate.loss[i] = result[i, 13]
    result[i, 10] = total[1] + direct
    result[i, 11] = total[2]
    result[i, 12] = total[3]
