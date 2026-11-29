# SPDX-License-Identifier: AGPL-3.0-or-later
"""FP64 Warp counterpart of physics.sfr.

The scalar equations are translated from USGS MF6 6.6.2 (CC0-1.0)
and legacy MODFLOW-2005 SFR2; see docs/SFR_PORT.md. The steady reach
iteration is a safeguarded equation-level port, not an iteration-for-
iteration reproduction of the Fortran solver.
"""
from __future__ import annotations

import numpy as np
import warp as wp


@wp.func
def _smooth(depth: wp.float64) -> wp.float64:
    zero = wp.float64(0.0)
    if depth <= zero:
        return zero
    if depth > wp.float64(1.0e-5) - wp.float64(1.0e-14):
        return wp.float64(1.0)
    x = depth / wp.float64(1.0e-5)
    return wp.float64(2.0) * x - x * x


@wp.func
def _depth(flow: wp.float64, coefficient: wp.float64) -> wp.float64:
    if flow <= wp.float64(0.0):
        return wp.float64(0.0)
    return (flow / coefficient) ** wp.float64(0.6)


@wp.func
def _exchange(depth: wp.float64, head: wp.float64, top: wp.float64,
              thickness: wp.float64, conductance: wp.float64) -> wp.float64:
    return _smooth(depth) * conductance * (wp.max(head, top - thickness) - top - depth)


@wp.func
def _residual(depth: wp.float64, head: wp.float64, top: wp.float64,
              thickness: wp.float64, conductance: wp.float64,
              coefficient: wp.float64, total: wp.float64,
              midpoint: wp.float64) -> wp.float64:
    leakage = wp.max(_exchange(depth, head, top, thickness, conductance), -total)
    discharge = _smooth(depth) * coefficient * depth ** (wp.float64(5.0) / wp.float64(3.0))
    return discharge - midpoint - wp.float64(0.5) * leakage


@wp.kernel
def _steady_level(
    reaches: wp.array(dtype=wp.int32),
    geometry: wp.array2d(dtype=wp.float64),
    offsets: wp.array(dtype=wp.int32),
    parents: wp.array(dtype=wp.int32),
    fractions: wp.array(dtype=wp.float64),
    heads: wp.array(dtype=wp.float64),
    connected: wp.array(dtype=wp.int32),
    inflow: wp.array(dtype=wp.float64),
    lateral: wp.array(dtype=wp.float64),
    unit_conversion: wp.float64,
    depth_tolerance: wp.float64,
    max_iterations: int,
    depths: wp.array(dtype=wp.float64),
    upstream: wp.array(dtype=wp.float64),
    outflow: wp.array(dtype=wp.float64),
    exchange: wp.array(dtype=wp.float64),
    errors: wp.array(dtype=wp.int32),
):
    """Solve independent reaches at one dependency level."""
    i = reaches[wp.tid()]
    zero = wp.float64(0.0)
    half = wp.float64(0.5)
    qu = inflow[i]
    for j in range(offsets[i], offsets[i + 1]):
        qu = qu + outflow[parents[j]] * fractions[j]
    upstream[i] = qu
    total = qu + lateral[i]
    midpoint = qu + half * lateral[i]

    length = geometry[i, 0]
    width = geometry[i, 1]
    top = geometry[i, 2]
    thickness = geometry[i, 3]
    bed_k = geometry[i, 4]
    slope = geometry[i, 5]
    roughness = geometry[i, 6]
    head = heads[i]
    coefficient = unit_conversion * width * wp.sqrt(slope) / roughness
    initial = _depth(midpoint, coefficient)
    depths[i] = initial
    outflow[i] = total
    exchange[i] = zero
    errors[i] = 0

    if connected[i] == 0 or bed_k == zero:
        return
    if total == zero and head <= top:
        return

    conductance = bed_k * length * width / thickness
    low = wp.float64(0.0)
    if midpoint == zero:
        low = wp.min(wp.float64(1.0e-12), half * (head - top))
        if _residual(low, head, top, thickness, conductance, coefficient, total, midpoint) >= zero:
            return

    high = wp.max(wp.float64(1.0), wp.max(initial, head - top))
    bracketed = int(0)
    for j in range(max_iterations):
        if _residual(high, head, top, thickness, conductance, coefficient, total, midpoint) >= zero:
            bracketed = 1
            break
        high = high * wp.float64(2.0)
    if bracketed == 0:
        errors[i] = 1
        return

    converged = int(0)
    for j in range(max_iterations):
        depth = half * (low + high)
        residual = _residual(depth, head, top, thickness, conductance, coefficient, total, midpoint)
        if residual > zero:
            high = depth
        else:
            low = depth
        if high - low <= depth_tolerance:
            converged = 1
            break
    if converged == 0:
        errors[i] = 2
        return

    depth = half * (low + high)
    gain = wp.max(_exchange(depth, head, top, thickness, conductance), -total)
    depths[i] = depth
    outflow[i] = wp.max(total + gain, zero)
    exchange[i] = gain


def route_steady(*, geometry, levels, predecessors, heads, connected, inflow,
                 lateral, unit_conversion, depth_tolerance, max_iterations,
                 device):
    """Launch one FP64 kernel per topological level.

    :param geometry: Validated (n, 7) geometry, in Reach field order.
    :param levels: Topologically sorted arrays of independent reach indices.
    :param predecessors: Incoming (reach index, fraction) lists.
    :param heads: Connected head per reach.
    :param connected: Integer active/non-CHD exchange mask.
    :param inflow: External volumetric inflow.
    :param lateral: Distributed volumetric inflow.
    :param unit_conversion: Manning unit conversion.
    :param depth_tolerance: Absolute depth bracket tolerance.
    :param max_iterations: Bracket/bisection iteration cap.
    :param device: Warp CPU or CUDA device.
    :return: Depth, upstream, outflow and aquifer-to-stream exchange.
    """
    n = len(heads)
    offsets = [0]
    parents = []
    fractions = []
    for incoming in predecessors:
        for parent, fraction in incoming:
            parents.append(parent)
            fractions.append(fraction)
        offsets.append(len(parents))
    if not parents:
        # Zero-edge networks still receive valid buffers; no entries accessed.
        parents.append(0)
        fractions.append(0.0)

    geom_dev = wp.array(geometry, dtype=wp.float64, device=device)
    offsets_dev = wp.array(np.asarray(offsets, dtype=np.int32), dtype=wp.int32, device=device)
    parents_dev = wp.array(np.asarray(parents, dtype=np.int32), dtype=wp.int32, device=device)
    fractions_dev = wp.array(np.asarray(fractions, dtype=np.float64), dtype=wp.float64, device=device)
    heads_dev = wp.array(heads, dtype=wp.float64, device=device)
    connected_dev = wp.array(connected, dtype=wp.int32, device=device)
    inflow_dev = wp.array(inflow, dtype=wp.float64, device=device)
    lateral_dev = wp.array(lateral, dtype=wp.float64, device=device)
    depths_dev = wp.zeros(n, dtype=wp.float64, device=device)
    upstream_dev = wp.zeros(n, dtype=wp.float64, device=device)
    outflow_dev = wp.zeros(n, dtype=wp.float64, device=device)
    exchange_dev = wp.zeros(n, dtype=wp.float64, device=device)
    errors_dev = wp.zeros(n, dtype=wp.int32, device=device)
    level_buffers = []
    for level in levels:
        level_dev = wp.array(level, dtype=wp.int32, device=device)
        level_buffers.append(level_dev)
        wp.launch(
            _steady_level, dim=len(level),
            inputs=[level_dev, geom_dev, offsets_dev, parents_dev, fractions_dev,
                    heads_dev, connected_dev, inflow_dev, lateral_dev,
                    unit_conversion, depth_tolerance, max_iterations],
            outputs=[depths_dev, upstream_dev, outflow_dev, exchange_dev, errors_dev],
            device=device)
    errors = errors_dev.numpy()
    if np.any(errors):
        raise RuntimeError(f"SFR Warp steady solve failed at reaches {np.flatnonzero(errors).tolist()}")
    return depths_dev.numpy(), upstream_dev.numpy(), outflow_dev.numpy(), exchange_dev.numpy()


@wp.func
def kinematic_residual(
    qa: wp.float64, qb: wp.float64, qc: wp.float64, qd: wp.float64,
    aa: wp.float64, ab: wp.float64, ac: wp.float64, ad: wp.float64,
    qsrc: wp.float64, length: wp.float64, weight: wp.float64,
    dt: wp.float64, courant: wp.float64,
) -> wp.float64:
    """Direct GwfSfrCommon.kinematic_residual translation for device callers."""
    if courant > wp.float64(1.0):
        return (qd - qc) / length + (ac - aa) / dt - qsrc
    return ((weight * (qd - qc) + (wp.float64(1.0) - weight) * (qb - qa)) / length
            + wp.float64(0.5) * ((ad - ab) + (ac - aa)) / dt - qsrc)


@wp.func
def kinematic_storage(
    aa: wp.float64, ab: wp.float64, ac: wp.float64, ad: wp.float64,
    length: wp.float64, dt: wp.float64, courant: wp.float64,
) -> wp.float64:
    """Direct GwfSfrCommon.kinematic_storage translation; native sign retained."""
    if courant > wp.float64(1.0):
        return (aa - ac) * length / dt
    return wp.float64(0.5) * ((ac + ad) - (aa + ab)) * length / dt


@wp.func
def sfr2_bottom_flow(
    depth: wp.float64, bed_k: wp.float64, unsat_k: wp.float64,
    wet_perimeter: wp.float64, bed_thickness: wp.float64,
    max_area: wp.float64, length: wp.float64, flow_check: wp.float64,
    wave_counts: wp.array2d(dtype=wp.int32), reach_index: int,
    max_waves: int, ntrail: int, old_bottom_flow: wp.float64,
    near_zero: wp.float64,
) -> wp.float64:
    """Legacy CALCUNSATFLOBOT, including native wave-capacity guard."""
    area = wet_perimeter * length
    flow = wp.min(bed_k * (wp.float64(1.0) + depth / bed_thickness) * area, unsat_k * max_area)
    if wp.abs(flow) > wp.float64(1.0e-30):
        if wp.abs((flow - old_bottom_flow) / area) <= flow_check:
            flow = old_bottom_flow
        for j in range(wave_counts.shape[1]):
            if wave_counts[reach_index, j] > max_waves - (2 * ntrail + 1):
                flow = wp.float64(0.0)
    if flow - flow_check < near_zero:
        flow = wp.float64(0.0)
    return flow


@wp.func
def sfr2_rectangular_infiltration(
    depth: wp.float64, bed_k: wp.float64, unsat_k: wp.float64,
    bed_thickness: wp.float64, wet_perimeter: wp.float64,
    length: wp.float64, flow: wp.float64, bottom_flow: wp.float64,
) -> wp.float64:
    """Legacy CALC_UNSAT_INFIL ICALC=1; not delayed aquifer recharge."""
    if bottom_flow <= wp.float64(0.0) or flow <= wp.float64(0.0):
        return wp.float64(0.0)
    seepage = unsat_k
    if unsat_k > bed_k:
        seepage = bed_k * (wp.float64(1.0) + depth / bed_thickness)
    return wp.min(seepage, flow / (wet_perimeter * length))
