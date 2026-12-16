# SPDX-License-Identifier: AGPL-3.0-or-later
"""FP64 Warp counterpart of physics.sfr.

The scalar equations are translated from USGS MF6 6.6.2 (CC0-1.0)
and legacy MODFLOW-2005 SFR2. See docs/SFR_PORT.md.
"""
from __future__ import annotations

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.physics.sfr_xsections import PackedSections, ReachHydraulics, section_terms, wide_manning_power


KinematicResult = wp.types.vector(length=7, dtype=wp.float64)
_CUDA_WARP_SIZE = 32
_ROUTING_LEVELS_PER_LAUNCH = 64


@wp.func
def _finite_scalar(value: wp.float64) -> bool:
    """Check finiteness in both the Python scalar entry point and Warp kernels.

    :param value: FP64 scalar to check.
    :return: Whether the scalar is finite.
    """
    maximum = wp.float64(1.7976931348623157e308)
    return -maximum <= value and value <= maximum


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
def _depth(flow: wp.float64, reach: ReachHydraulics, tolerance: wp.float64, limit: int) -> wp.float64:
    """Translate sfr_calc_reach_depth and sfr_calc_xs_depth.

    :param flow: Target volumetric Manning discharge.
    :param reach: Reach hydraulic geometry.
    :param tolerance: Native maximum depth change.
    :param limit: Maximum native Newton iterations for tabular sections.
    :return: Manning depth, or a negative failure flag if the target cannot be resolved.
    """
    zero = wp.float64(0.0)
    failed = wp.float64(-1.0)
    if not _finite_scalar(flow):
        return failed
    if flow <= zero:
        return zero
    if reach.last - reach.first < 2:
        depth = wide_manning_power(flow / (wp.float64(reach.manning) * wp.float64(reach.width)), wp.float64(0.6))
        if _finite_scalar(depth):
            return depth
        return failed
    step = wp.float64(2.0) * wp.float64(0.999) * tolerance
    depth = wp.float64(0.0)
    discharge = wp.float64(0.0)
    for iteration in range(limit):
        shifted = _discharge(depth + step, reach)
        if shifted == discharge:
            break
        change = step / (shifted - discharge) * (discharge - flow)
        depth -= change
        discharge = _discharge(depth, reach)
        if wp.abs(change) < tolerance and _manning_bracket(flow, depth, reach, tolerance):
            return depth

    # The native forward difference can round to zero after the initial
    # Newton jump from the dry bed. Solve the same discharge equation with a
    # finite bracket in that case instead of accepting the dry-start overshoot.
    lower = wp.float64(0.0)
    upper = wp.float64(1.0)
    q_lower = wp.float64(0.0)
    q_upper = _discharge(upper, reach)
    for iteration in range(limit):
        if q_upper >= flow:
            break
        upper *= wp.float64(2.0)
        q_upper = _discharge(upper, reach)
    if not _finite_scalar(q_upper) or q_upper < flow:
        return failed
    for iteration in range(limit):
        depth = wp.float64(0.5) * (lower + upper)
        discharge = _discharge(depth, reach)
        if discharge >= flow:
            upper = depth
            q_upper = discharge
        else:
            lower = depth
            q_lower = discharge
        if upper - lower <= tolerance:
            # A midpoint quantised to the depth tolerance can map two
            # distinct nearby flows to the same area. That makes both the
            # wave speed and the transient storage slope spuriously zero.
            # Interpolate inside the final bracket, retaining certification.
            if q_upper > q_lower:
                fraction = (flow - q_lower) / (q_upper - q_lower)
                depth = lower + fraction * (upper - lower)
                if lower <= depth and depth <= upper and _manning_bracket(flow, depth, reach, tolerance):
                    return depth
            depth = wp.float64(0.5) * (lower + upper)
            if _manning_bracket(flow, depth, reach, tolerance):
                return depth
            return failed
    return failed


@wp.func
def _wave_courant(flow: wp.float64, reach: ReachHydraulics, length: wp.float64,
                  timestep: wp.float64, tolerance: wp.float64, iterations: int) -> wp.float64:
    """Calculate the native wave-speed estimate at the initial available discharge.

    :param flow: Reach supply after the initial groundwater exchange estimate.
    :param reach: Current hydraulic geometry.
    :param length: Reach length.
    :param timestep: Physical routing interval.
    :param tolerance: Depth tolerance defining the discharge perturbation.
    :param iterations: Depth inversion iteration cap.
    :return: Courant number, or a negative failure flag after an unsuccessful inversion.
    """
    if flow > wp.float64(0.0):
        dq = wp.float64(0.999) * tolerance
        depth = _depth(flow, reach, tolerance, iterations)
        shifted = _depth(flow + dq, reach, tolerance, iterations)
        if depth < wp.float64(0.0) or shifted < wp.float64(0.0):
            return wp.float64(-1.0)
        area = section_terms(depth, reach)[0]
        perturbed = section_terms(shifted, reach)[0]
        if perturbed > area:
            return dq / (perturbed - area) * timestep / length
    return wp.float64(0.0)


@wp.func
def _exchange(depth: wp.float64, head: wp.float64, reach: ReachHydraulics) -> wp.float64:
    """Calculate outward groundwater exchange through the wetted bed.

    :param depth: Midpoint reach depth.
    :param head: Groundwater head before bed-bottom clipping.
    :param reach: Reach geometry and conductivity divided by bed thickness.
    :return: Volumetric leakage, positive from aquifer to reach.
    """
    top = wp.float64(reach.top)
    conductance = wp.float64(reach.bed_factor) * section_terms(depth, reach)[1]
    return _smooth(depth) * conductance * (wp.max(head, top - wp.float64(reach.thickness)) - (top + depth))


@wp.func
def _discharge(depth: wp.float64, reach: ReachHydraulics) -> wp.float64:
    """Evaluate Manning discharge with channel smoothing.

    :param depth: Midpoint depth.
    :param reach: Reach geometry and Manning multiplier.
    :return: Volumetric discharge.
    """
    if depth <= wp.float64(0.0):
        return wp.float64(0.0)
    return _smooth(depth) * section_terms(depth, reach, True)[3]


@wp.func
def _manning_bracket(flow: wp.float64, depth: wp.float64, reach: ReachHydraulics,
                     tolerance: wp.float64) -> bool:
    """Check the target discharge against the allowed interval around a depth.

    :param flow: Target volumetric discharge.
    :param depth: Candidate hydraulic depth.
    :param reach: Manning and cross-section properties.
    :param tolerance: Maximum permissible depth error.
    :return: Whether finite Manning discharges bound the target.
    """
    zero = wp.float64(0.0)
    if depth < zero or not _finite_scalar(depth):
        return False
    low = _discharge(wp.max(depth - tolerance, zero), reach)
    high = _discharge(depth + tolerance, reach)
    roundoff = wp.float64(8.0 * 2.220446049250313e-16) * wp.abs(flow)
    return _finite_scalar(low) and _finite_scalar(high) and low - roundoff <= flow and flow <= high + roundoff


@wp.func
def _wide_manning_bracket(flow: wp.float64, depth: wp.float64, discharge: wp.float64,
                          reach: ReachHydraulics, tolerance: wp.float64) -> bool:
    """Certify a wet wide-channel bracket or evaluate the general bracket.

    On the unsmoothed branch, the derivative at the lower endpoint is
    proportional to ``(1-tolerance/depth)**(2/3)``. Replacing that factor by
    ``1-tolerance/depth`` gives a lower bound on both sides of the bracket.
    Use half that bound and reserve FP64 roundoff in the polynomial estimate.

    :param flow: Target Manning discharge.
    :param depth: Candidate depth.
    :param discharge: Wide-channel polynomial discharge at the candidate.
    :param reach: Hydraulic coefficients used for the general bracket.
    :param tolerance: Native depth tolerance.
    :return: Whether the native depth bracket contains the target.
    """
    if depth - tolerance > wp.float64(1.e-5) and _finite_scalar(flow + depth + tolerance):
        relative = tolerance / depth
        margin = wp.float64(0.5) * relative * discharge * (wp.float64(1.) - relative)
        roundoff = wp.float64(64. * 2.220446049250313e-16) * wp.max(wp.abs(flow), discharge)
        upper_factor = wp.float64(1.) + relative
        if (wp.abs(flow - discharge) + roundoff < margin
                and _finite_scalar(discharge * upper_factor * upper_factor)):
            return True
    return _manning_bracket(flow, depth, reach, tolerance)


@wp.func
def _solve_wide_wet_reach(
    head: wp.float64, reach: ReachHydraulics, total: wp.float64,
    midpoint: wp.float64, tolerance: wp.float64, max_iterations: int,
) -> wp.vec4d:
    """Solve the fully wetted, supply-unlimited wide-channel balance.

    With depth ``x**3``, the steady balance is a monotone polynomial
    ``manning * width * x**5 + 0.5 * bed_conductance * x**3 = target``.

    :param head: Groundwater head.
    :param reach: Wide-channel hydraulic geometry.
    :param total: Downstream surface-water supply before exchange.
    :param midpoint: Midpoint streamflow before exchange.
    :param tolerance: Native reach depth change tolerance.
    :param max_iterations: Native reach iteration limit.
    :return: Depth, outflow, aquifer exchange and flag requesting the hybrid solver.
    """
    zero = wp.float64(0.0)
    fallback = wp.vec4d(zero, total, zero, wp.float64(1.0))
    half = wp.float64(0.5)
    width = wp.float64(reach.width)
    bed = half * wp.float64(reach.bed_factor) * width
    manning = wp.float64(reach.manning) * width
    head_above_bed = wp.max(head - wp.float64(reach.top), -wp.float64(reach.thickness))
    target = midpoint + bed * head_above_bed
    if bed <= zero or manning <= zero or target <= zero or not _finite_scalar(target):
        return fallback

    # Either term in isolation supplies an upper bound for the coupled root.
    root = wide_manning_power(target / manning, wp.float64(0.2))
    if bed * root * root * root > target:
        root = wide_manning_power(target / bed, wp.float64(1.0 / 3.0))
    for iteration in range(wp.min(max_iterations, 8)):
        root_squared = root * root
        depth = root_squared * root
        if depth <= wp.float64(1.0e-5) or not _finite_scalar(depth):
            return fallback
        discharge = manning * depth * root_squared
        seepage = bed * depth
        residual = discharge + seepage - target
        # Resolve the polynomial to FP64 roundoff so the fast solve introduces
        # no reach depth tolerance of its own.
        if wp.abs(residual) <= wp.float64(32.0 * 2.220446049250313e-16) * target:
            gain = _exchange(depth, head, reach)
            if gain > -total and _wide_manning_bracket(midpoint + half * gain, depth, discharge, reach, tolerance):
                return wp.vec4d(depth, total + gain, gain, zero)
            return fallback
        derivative = wp.float64(5.0) * discharge + wp.float64(3.0) * seepage
        if derivative <= zero or not _finite_scalar(derivative):
            return fallback
        root -= root * residual / derivative
    return fallback


@wp.func
def solve_reach_steady(
    head: wp.float64, reach: ReachHydraulics, total: wp.float64,
    midpoint: wp.float64, tolerance: wp.float64, max_iterations: int,
) -> wp.vec4d:
    """Translate the MF6 6.6.2 hybrid iteration in ``sfr_calc_steady``.

    :param head: Groundwater head.
    :param reach: Reach hydraulic geometry and optional section data.
    :param total: Downstream surface-water supply before exchange.
    :param midpoint: Midpoint streamflow before exchange.
    :param tolerance: MF6 maximum reach depth change.
    :param max_iterations: Reach iteration limit.
    :return: Depth, downstream discharge, aquifer-to-stream exchange and failure flag.
    """
    zero = wp.float64(0.0)
    half = wp.float64(0.5)
    tiny = wp.float64(1.0e-30)
    top = wp.float64(reach.top)
    if reach.last - reach.first < 2 and max_iterations >= 8:
        wide = _solve_wide_wet_reach(head, reach, total, midpoint, tolerance, max_iterations)
        if wide[3] == zero:
            return wide
    initial = _depth(midpoint, reach, tolerance, max_iterations)
    failed = wp.vec4d(zero, total, zero, wp.float64(1.0))
    if initial < zero:
        return failed
    if reach.bed_factor == zero or (head <= top and (initial == zero or total < tiny)):
        return wp.vec4d(initial, total, zero, zero)

    lower = wp.float64(0.0)
    upper = wp.float64(1.0)
    if initial > tiny:
        if top - head > tiny:
            upper = wp.float64(0.9) * initial
        else:
            upper = wp.float64(1.1) * initial + head - top
    elif top - head <= tiny:
        upper = wp.float64(0.99) * (head - top)
    upper_loss = wp.min(-_exchange(upper, head, reach), total)
    lower_residual = -initial
    upper_depth = _depth(midpoint - half * upper_loss, reach, tolerance, max_iterations)
    if upper_depth < zero:
        return failed
    if upper_depth > tiny and upper - upper_depth < tiny:
        upper = upper_depth

    depth = half * (lower + upper)
    previous_change = wp.float64(0.0)
    previous_loss = wp.float64(0.0)
    oscillations = int(0)
    exchange_switches = int(0)
    increment = wp.float64(2.0) * wp.float64(0.999) * tolerance
    for iteration in range(max_iterations):
        loss = -_exchange(depth, head, reach)
        bisect = loss >= total
        next_depth = depth
        change = wp.float64(0.0)
        if not bisect:
            discharge = _discharge(depth, reach)
            residual = midpoint - half * loss - discharge
            derivative = zero
            if reach.last - reach.first < 2 and depth > wp.float64(1.e-5):
                # Beyond bed smoothing, the wide-channel loss is linear in
                # depth and discharge is proportional to depth**(5/3).
                bed_conductance = wp.float64(reach.bed_factor) * wp.float64(reach.width)
                derivative = -half * bed_conductance - wp.float64(5. / 3.) * discharge / depth
            else:
                perturbed_depth = depth + increment
                perturbed_loss = -_exchange(perturbed_depth, head, reach)
                perturbed_residual = midpoint - half * perturbed_loss - _discharge(perturbed_depth, reach)
                if perturbed_depth != depth:
                    derivative = (residual - perturbed_residual) / (depth - perturbed_depth)
            if wp.abs(derivative) > tiny:
                change = -residual / derivative
            next_depth = depth + change
            bisect = ((next_depth >= upper or next_depth <= lower)
                      and (wp.abs(change) > wp.abs(previous_change) or next_depth < tiny))
            if loss * previous_loss < tiny:
                exchange_switches += 1
            else:
                exchange_switches = 0
            if change * previous_change < tiny or wp.abs(change) > wp.abs(previous_change):
                oscillations += 1
            bisect = bisect or exchange_switches > 7 or oscillations > 12
        else:
            upper = depth
        if bisect:
            next_depth = half * (lower + upper)

        next_loss = -_exchange(next_depth, head, reach)
        if next_loss > total:
            next_loss = total
            if loss < total and wp.abs(upper - lower) < tolerance * wp.float64(1.0e-6):
                next_depth = _depth(midpoint - half * next_loss, reach, tolerance, max_iterations)
                if next_depth < zero:
                    return failed
        error = wp.abs(change)
        if bisect:
            hydraulic_depth = _depth(midpoint - half * next_loss, reach, tolerance, max_iterations)
            if hydraulic_depth < zero:
                return failed
            change = next_depth - hydraulic_depth
            if lower_residual * change < zero:
                upper = next_depth
            else:
                lower = next_depth
                lower_residual = change
            error = wp.min(wp.abs(change), wp.abs(upper - lower))
        if error < tolerance:
            return wp.vec4d(next_depth, total - next_loss, -next_loss, zero)

        depth = next_depth
        previous_change = change
        previous_loss = loss
        if bisect:
            previous_loss = next_loss
    return wp.vec4d(depth, total, zero, wp.float64(1.0))


@wp.struct
class ChannelData:
    """Device-resident accepted endpoint flows and timestep controls."""

    upstream: wp.array(dtype=wp.float64)
    downstream: wp.array(dtype=wp.float64)
    dt: wp.array(dtype=wp.float64)
    weight: wp.float64
    max_picard: int


@wp.kernel(enable_backward=False)
def _advance_channel(
    channel: ChannelData, status: wp.array(dtype=wp.int32), routed_upstream: wp.array(dtype=wp.float64),
    routed_downstream: wp.array(dtype=wp.float64), transient: bool,
):
    """Commit the routed endpoint arrays to the device's accepted channel state.

    :param channel: Resident buffers containing the previously accepted endpoint flows.
    :param status: Current reach status.
    :param routed_upstream: Upstream discharge of the accepted trial.
    :param routed_downstream: Downstream discharge of the accepted trial.
    :param transient: Whether the native transient routing updated upstream endpoint discharge.
    :return: None.
    """
    i = wp.tid()
    if transient and status[i] == 1:
        channel.upstream[i] = routed_upstream[i]
    channel.downstream[i] = routed_downstream[i]


@wp.struct
class ReachConnections:
    """Sparse ordinary and diversion connections with per-edge discharges."""

    offsets: wp.array(dtype=wp.int32)
    parents: wp.array(dtype=wp.int32)
    fractions: wp.array(dtype=wp.float64)
    diversion_indices: wp.array(dtype=wp.int32)
    diversion_offsets: wp.array(dtype=wp.int32)
    diversion_priorities: wp.array(dtype=wp.int32)
    diversion_targets: wp.array(dtype=wp.int32)
    diversion_values: wp.array(dtype=wp.float64)
    diversion_rates: wp.array(dtype=wp.float64)
    remaining: wp.array(dtype=wp.float64)
    edge_rates: wp.array(dtype=wp.float64)


@wp.struct
class ReachModes:
    """Static-shape reach status and stage fields updated between timesteps."""

    status: wp.array(dtype=wp.int32)
    stage: wp.array(dtype=wp.float64)


@wp.struct
class SurfaceWater:
    """Rainfall volume, runoff volume and potential evaporation depth rate."""

    forcing: wp.array(dtype=wp.vec3d)
    budget: wp.array(dtype=wp.vec3d)


@wp.struct
class SurfaceSolution:
    """Hydraulic solution and realized rainfall, runoff and evaporation rates."""

    hydraulic: KinematicResult
    budget: wp.vec3d


@wp.struct
class ReachAudit:
    """Resident outputs and scratch used to check the routed endpoint."""

    depth: wp.array(dtype=wp.float64)
    upstream: wp.array(dtype=wp.float64)
    outflow: wp.array(dtype=wp.float64)
    exchange: wp.array(dtype=wp.float64)
    diagnostics: wp.array(dtype=wp.vec3d)
    remaining: wp.array(dtype=wp.float64)
    diversions: wp.array(dtype=wp.float64)
    outgoing: wp.array(dtype=wp.float64)
    outlet: wp.array(dtype=wp.float64)
    volume: wp.array(dtype=wp.float64)
    metrics: wp.array(dtype=wp.float64)


@wp.func
def _surface_wetting(depth: wp.float64) -> wp.float64:
    """Apply the native SFR cubic wetted-width scaling.

    :param depth: Depth above the channel bed.
    :return: Fraction of the wetted top width.
    """
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    threshold = wp.float64(1.0e-5)
    interval = threshold * wp.float64(1.0e-5)
    if depth <= zero:
        return zero
    if depth < interval:
        return depth * depth * (wp.float64(2.0) - depth / interval) / interval
    if depth < threshold - interval:
        return depth / threshold
    if depth < threshold:
        distance = threshold - depth
        return one - distance * distance * (wp.float64(2.0) - distance / interval) / interval
    return one


@wp.func
def diversion_flow(supply: wp.float64, target: wp.float64, priority: int) -> wp.float64:
    """Evaluate the native SFR diversion priority using remaining reach flow.

    :param supply: Discharge remaining after earlier diversions.
    :param target: Threshold, fraction or requested volumetric rate.
    :param priority: EXCESS (1), FRACTION (2), THRESHOLD (3) or UPTO (4).
    :return: Volumetric rate diverted to the receiving reach.
    """
    if priority == 1:
        return wp.max(supply - target, wp.float64(0.0))
    if priority == 2:
        return supply * target
    if priority == 3:
        if supply < target:
            return wp.float64(0.0)
        return target
    return wp.min(supply, target)


@wp.func
def _reach_hydraulics(i: int, geometry: wp.array2d(dtype=wp.float64), connected: bool,
                      unit_conversion: wp.float64, sections: PackedSections) -> ReachHydraulics:
    """Read one reach's section and Manning coefficients.

    :param i: Reach index.
    :param geometry: Reach geometry table.
    :param connected: Whether the reach exchanges water with a groundwater cell.
    :param unit_conversion: Manning unit conversion.
    :param sections: Packed cross sections.
    :return: Hydraulic coefficients for the reach.
    """
    reach = ReachHydraulics()
    reach.width = geometry[i, 1]
    reach.top = geometry[i, 2]
    reach.thickness = geometry[i, 3]
    reach.manning = unit_conversion * wp.sqrt(geometry[i, 5]) / geometry[i, 6]
    reach.bed_factor = wp.float64(0.0)
    reach.points = sections.points
    reach.first = sections.offsets[i]
    reach.last = sections.offsets[i + 1]
    if connected:
        reach.bed_factor = geometry[i, 4] * geometry[i, 0] / reach.thickness
    return reach


@wp.func
def _reach_solution(i: int, head: wp.float64, geometry: wp.array2d(dtype=wp.float64),
                    connected: bool, upstream: wp.float64, lateral: wp.float64,
                    unit_conversion: wp.float64, tolerance: wp.float64,
                    max_iterations: int, channel: ChannelData, sections: PackedSections, modes: ReachModes) -> KinematicResult:
    """Select native steady or kinematic reach equations for the current step.

    :param i: Reach index.
    :param head: Groundwater head in the owning cell.
    :param geometry: Reach geometry table.
    :param connected: Whether aquifer exchange is enabled.
    :param upstream: Routed inflow including external end inflow.
    :param lateral: Distributed water input.
    :param unit_conversion: Manning unit conversion.
    :param tolerance: Native reach depth tolerance.
    :param max_iterations: Native reach iteration cap.
    :param channel: Previous accepted endpoint discharges and timestep.
    :param sections: Packed cross sections for all reaches.
    :param modes: Active, inactive and fixed-stage reach settings.
    :return: Depth, discharge, exchange, storage, continuity, failure flag and Courant number.
    """
    zero = wp.float64(0.0)
    length = geometry[i, 0]
    reach = _reach_hydraulics(i, geometry, connected, unit_conversion, sections)
    if modes.status[i] < 0:
        depth = wp.max(modes.stage[i] - reach.top, zero)
        supply = upstream + lateral
        gain = _exchange(depth, head, reach)
        if gain < -supply:
            return KinematicResult(zero, zero, -supply, zero, zero, zero, zero)
        return KinematicResult(depth, supply + gain, gain, zero, zero, zero, zero)
    if channel.dt[0] == zero:
        steady = solve_reach_steady(head, reach, upstream + lateral,
            upstream + wp.float64(0.5) * lateral, tolerance, max_iterations)
        return KinematicResult(steady[0], steady[1], steady[2], zero, zero, steady[3], zero)
    return solve_reach_transient(head, reach, length,
        upstream, lateral, channel.upstream[i], channel.downstream[i], channel.downstream[i], channel.dt[0],
        channel.weight, tolerance, max_iterations, channel.max_picard)


@wp.func
def _surface_reach_solution(
    i: int, head: wp.float64, geometry: wp.array2d(dtype=wp.float64), connected: bool,
    upstream: wp.float64, forcing: wp.vec3d, unit_conversion: wp.float64,
    tolerance: wp.float64, max_iterations: int, channel: ChannelData,
    sections: PackedSections, modes: ReachModes,
) -> SurfaceSolution:
    """Close the native wetted-area evaporation and reach-flow equations.

    :param i: Reach index.
    :param head: Groundwater head in the owning cell.
    :param geometry: Reach geometry table.
    :param connected: Whether aquifer exchange is enabled.
    :param upstream: Routed upstream inflow including external inflow.
    :param forcing: Rainfall, runoff and potential evaporation in reach order.
    :param unit_conversion: Manning unit conversion.
    :param tolerance: Native reach depth change tolerance.
    :param max_iterations: Native discharge iteration cap.
    :param channel: Previous accepted endpoint discharges and timestep.
    :param sections: Packed cross sections.
    :param modes: Active, inactive and fixed-stage reach settings.
    :return: Routed hydraulics and realized surface-water rates.
    """
    zero = wp.float64(0.0)
    result = SurfaceSolution()
    rainfall = forcing[0]
    runoff = wp.max(forcing[1], -(upstream + rainfall))
    lateral = rainfall + runoff
    supply = wp.max(upstream + lateral, zero)
    result.budget = wp.vec3d(rainfall, runoff, zero)
    if forcing[2] == zero or supply == zero:
        result.hydraulic = _reach_solution(i, head, geometry, connected, upstream, lateral,
            unit_conversion, tolerance, max_iterations, channel, sections, modes)
        return result

    reach = ReachHydraulics()
    reach.width = geometry[i, 1]
    reach.manning = zero
    reach.points = sections.points
    reach.first = sections.offsets[i]
    reach.last = sections.offsets[i + 1]
    evaporation_factor = geometry[i, 0] * forcing[2]
    if modes.status[i] < 0:
        depth = wp.max(modes.stage[i] - geometry[i, 2], zero)
        evaporation = wp.min(supply, evaporation_factor * section_terms(depth, reach)[2] * _surface_wetting(depth))
        solution = _reach_solution(i, head, geometry, connected, upstream, lateral - evaporation,
            unit_conversion, tolerance, max_iterations, channel, sections, modes)
        if solution[0] == zero and depth > zero:
            # sfr_calc_constant recomputes supply at zero depth on depletion.
            solution[2] = -supply
            evaporation = zero
        result.hydraulic = solution
        result.budget = wp.vec3d(rainfall, runoff, evaporation)
        return result

    lower = zero
    upper = supply
    evaporation = zero
    flow_tolerance = wp.float64(1.0e-12) * wp.max(wp.float64(1.0), supply)
    solution = KinematicResult()
    for iteration in range(channel.max_picard):
        solution = _reach_solution(i, head, geometry, connected, upstream, lateral - evaporation,
            unit_conversion, tolerance, max_iterations, channel, sections, modes)
        if solution[5] != zero:
            result.hydraulic = solution
            return result
        depth = solution[0]
        demand = wp.min(supply, evaporation_factor * section_terms(depth, reach)[2] * _surface_wetting(depth))
        if wp.abs(demand - evaporation) <= flow_tolerance:
            result.hydraulic = solution
            result.budget = wp.vec3d(rainfall, runoff, evaporation)
            return result
        if demand > evaporation:
            lower = evaporation
        else:
            upper = evaporation
        if iteration == 0:
            evaporation = demand
        else:
            evaporation = wp.float64(0.5) * (lower + upper)
    solution[5] = wp.float64(1.0)
    result.hydraulic = solution
    return result


@wp.func
def _rectangular_surface_solution(
    i: int, head: wp.float64, geometry: wp.array2d(dtype=wp.float64), connected: bool,
    upstream: wp.float64, forcing: wp.vec3d, unit_conversion: wp.float64,
    tolerance: wp.float64, max_iterations: int, channel: ChannelData, sections: PackedSections, modes: ReachModes,
) -> SurfaceSolution:
    """Solve a rectangular reach without evaporation, including transient channel storage.

    :param i: Reach index.
    :param head: Head in the mapped aquifer cell.
    :param geometry: Validated per-reach hydraulic properties.
    :param connected: Whether the mapped cell exchanges flow.
    :param upstream: Routed upstream discharge.
    :param forcing: Surface rates with zero potential evaporation.
    :param unit_conversion: Manning unit factor.
    :param tolerance: Native depth tolerance.
    :param max_iterations: Native iteration limit.
    :param channel: Previous endpoint flows, storage controls and timestep.
    :param sections: Empty station intervals for rectangular sections.
    :param modes: Reach status and fixed stages.
    :return: Native hydraulic solution and realized surface-water rates.
    """
    zero = wp.float64(0.0)
    reach = _reach_hydraulics(i, geometry, connected, unit_conversion, sections)
    reach.first = 0
    reach.last = 0
    rainfall = forcing[0]
    runoff = wp.max(forcing[1], -(upstream + rainfall))
    lateral = rainfall + runoff
    solution = SurfaceSolution()
    solution.budget = wp.vec3d(rainfall, runoff, zero)
    supply = upstream + lateral
    if modes.status[i] < 0:
        depth = wp.max(modes.stage[i] - reach.top, zero)
        gain = _exchange(depth, head, reach)
        if gain < -supply:
            solution.hydraulic = KinematicResult(zero, zero, -supply, zero, zero, zero, zero)
        else:
            solution.hydraulic = KinematicResult(depth, supply + gain, gain, zero, zero, zero, zero)
    elif channel.dt[0] > zero:
        solution.hydraulic = solve_reach_transient(head, reach, geometry[i, 0], upstream, lateral,
            channel.upstream[i], channel.downstream[i], channel.downstream[i], channel.dt[0],
            channel.weight, tolerance, max_iterations, channel.max_picard)
    else:
        steady = solve_reach_steady(head, reach, supply, upstream + wp.float64(0.5) * lateral,
                                   tolerance, max_iterations)
        solution.hydraulic = KinematicResult(steady[0], steady[1], steady[2], zero, zero, steady[3], zero)
    return solution


@wp.func
def _route_reach(
    i: int,
    geometry: wp.array2d(dtype=wp.float64),
    connections: ReachConnections,
    heads: wp.array(dtype=wp.float64),
    cells: wp.array(dtype=wp.int32),
    inflow: wp.array(dtype=wp.float64),
    surface: SurfaceWater,
    unit_conversion: wp.float64,
    depth_tolerance: wp.float64,
    max_iterations: int,
    channel: ChannelData,
    sections: PackedSections,
    modes: ReachModes,
    depths: wp.array(dtype=wp.float64),
    upstream: wp.array(dtype=wp.float64),
    outflow: wp.array(dtype=wp.float64),
    exchange: wp.array(dtype=wp.float64),
    errors: wp.array(dtype=wp.int32),
    diagnostics: wp.array(dtype=wp.vec3d),
    rectangular: bool, reuse_inlet: bool,
):
    """Gather upstream discharge and write one reach's hydraulic solution.

    :param i: Reach to solve.
    :param geometry: Per-reach hydraulic coefficients.
    :param connections: Incoming CSR edges and diversion allocation state.
    :param heads: Groundwater heads in solver order.
    :param cells: Groundwater cell indices, with -1 disabling exchange.
    :param inflow: External inflow per reach.
    :param surface: Surface-water inputs and realized budgets per reach.
    :param unit_conversion: Manning unit conversion.
    :param depth_tolerance: Maximum reach depth change.
    :param max_iterations: Native iteration cap.
    :param channel: Previous accepted endpoint discharges and timestep.
    :param sections: Packed reach cross sections.
    :param modes: Reach status and fixed-stage inputs.
    :param depths: Output midpoint depth.
    :param upstream: Output upstream flow including external inflow.
    :param outflow: Output downstream flow.
    :param exchange: Output aquifer-to-stream flow.
    :param errors: Output convergence flags.
    :param diagnostics: Storage release, continuity residual and Courant number per reach.
    :param rectangular: The entire batch uses rectangular reaches with zero evaporation.
    :param reuse_inlet: Reuse a solution just evaluated at this head and identical inlet.
    :return: None.
    """
    if modes.status[i] == 0:
        upstream[i] = wp.float64(0.0)
        depths[i] = wp.float64(0.0)
        outflow[i] = wp.float64(0.0)
        exchange[i] = wp.float64(0.0)
        errors[i] = 0
        diagnostics[i] = wp.vec3d(wp.float64(0.0))
        surface.budget[i] = wp.vec3d(wp.float64(0.0))
        connections.remaining[i] = wp.float64(0.0)
        for j in range(connections.offsets[i], connections.offsets[i + 1]):
            connections.edge_rates[j] = wp.float64(0.0)
        for j in range(connections.diversion_offsets[i], connections.diversion_offsets[i + 1]):
            connections.diversion_rates[j] = wp.float64(0.0)
        return
    qu = inflow[i]
    for j in range(connections.offsets[i], connections.offsets[i + 1]):
        diversion = connections.diversion_indices[j]
        rate = wp.float64(0.0)
        if diversion >= 0:
            rate = connections.diversion_rates[diversion]
        else:
            parent = connections.parents[j]
            rate = connections.remaining[parent] * connections.fractions[j]
        connections.edge_rates[j] = rate
        qu += rate
    # The parallel predictor has already solved every reach with this
    # head, forcing and previous state. Always rebuild the incoming edges.
    # A changed inlet, even by one ULP, requires a fresh hydraulic solve.
    if reuse_inlet and qu == upstream[i] and errors[i] == 0:
        return
    upstream[i] = qu
    cell = cells[i]
    head = geometry[i, 2]
    if cell >= 0:
        head = heads[cell]
    if rectangular:
        solved = _rectangular_surface_solution(i, head, geometry, cell >= 0, qu, surface.forcing[i],
            unit_conversion, depth_tolerance, max_iterations, channel, sections, modes)
    else:
        solved = _surface_reach_solution(i, head, geometry, cell >= 0, qu, surface.forcing[i],
            unit_conversion, depth_tolerance, max_iterations, channel, sections, modes)
    surface.budget[i] = solved.budget
    result = solved.hydraulic
    depths[i] = result[0]
    outflow[i] = result[1]
    exchange[i] = result[2]
    errors[i] = int(result[5])
    diagnostics[i] = wp.vec3d(result[3], result[4], result[6])
    remaining = result[1]
    for j in range(connections.diversion_offsets[i], connections.diversion_offsets[i + 1]):
        rate = wp.float64(0.0)
        if modes.status[connections.diversion_targets[j]] != 0:
            rate = diversion_flow(remaining, connections.diversion_values[j], connections.diversion_priorities[j])
        connections.diversion_rates[j] = rate
        remaining -= rate
    connections.remaining[i] = remaining


@wp.kernel(enable_backward=False)
def _steady_group(
    reaches: wp.array(dtype=wp.int32), serial: int, reuse_inlet: bool,
    geometry: wp.array2d(dtype=wp.float64), connections: ReachConnections,
    heads: wp.array(dtype=wp.float64), cells: wp.array(dtype=wp.int32),
    inflow: wp.array(dtype=wp.float64), surface: SurfaceWater,
    unit_conversion: wp.float64, depth_tolerance: wp.float64, max_iterations: int, channel: ChannelData,
    sections: PackedSections, modes: ReachModes,
    depths: wp.array(dtype=wp.float64), upstream: wp.array(dtype=wp.float64),
    outflow: wp.array(dtype=wp.float64), exchange: wp.array(dtype=wp.float64),
    errors: wp.array(dtype=wp.int32),
    diagnostics: wp.array(dtype=wp.vec3d),
):
    """Launch an independent level or consecutive single-reach levels.

    :param reaches: Ordered reach indices in the group.
    :param serial: Number of successive reaches per lane.
    :param reuse_inlet: Check the predictions from the current parallel evaluation.
    :param geometry: Per-reach hydraulic coefficients.
    :param connections: Incoming CSR edges and diversion allocation state.
    :param heads: Groundwater heads in solver order.
    :param cells: Groundwater cell indices, with -1 disabling exchange.
    :param inflow: External inflow per reach.
    :param surface: Surface-water inputs and realized budgets per reach.
    :param unit_conversion: Manning unit conversion.
    :param depth_tolerance: Maximum reach depth change.
    :param max_iterations: Native iteration cap.
    :param channel: Previous accepted endpoint discharges and timestep.
    :param sections: Packed reach cross sections.
    :param modes: Reach status and fixed-stage inputs.
    :param depths: Output midpoint depth.
    :param upstream: Output upstream flow including external inflow.
    :param outflow: Output downstream flow.
    :param exchange: Output aquifer-to-stream flow.
    :param errors: Output convergence flags.
    :param diagnostics: Storage release, continuity residual and Courant number per reach.
    :return: None.
    """
    start = wp.tid() * serial
    for index in range(start, start + serial):
        _route_reach(reaches[index], geometry, connections, heads, cells, inflow,
                     surface, unit_conversion, depth_tolerance, max_iterations, channel, sections, modes, depths, upstream,
                     outflow, exchange, errors, diagnostics, False, reuse_inlet)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    __syncwarp();
#endif
""")
def _route_level_barrier():
    ...


@wp.kernel(enable_backward=False)
def _rectangular_levels(
    reaches: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32), first: int, stop: int, reuse_inlet: bool,
    geometry: wp.array2d(dtype=wp.float64), connections: ReachConnections,
    heads: wp.array(dtype=wp.float64), cells: wp.array(dtype=wp.int32),
    inflow: wp.array(dtype=wp.float64), surface: SurfaceWater,
    unit_conversion: wp.float64, depth_tolerance: wp.float64, max_iterations: int, channel: ChannelData,
    sections: PackedSections, modes: ReachModes,
    depths: wp.array(dtype=wp.float64), upstream: wp.array(dtype=wp.float64),
    outflow: wp.array(dtype=wp.float64), exchange: wp.array(dtype=wp.float64),
    errors: wp.array(dtype=wp.int32), diagnostics: wp.array(dtype=wp.vec3d),
):
    """Route consecutive narrow levels with exactly one CUDA warp.

    :param reaches: Ordered indices in the network.
    :param offsets: Offsets delimiting independent dependency levels.
    :param first: First dependency level in this launch.
    :param stop: Exclusive dependency level bound.
    :param reuse_inlet: Check the predictions from the current parallel evaluation.
    """
    lane = wp.tid()
    for level in range(first, stop):
        index = offsets[level] + lane
        if index < offsets[level + 1]:
            _route_reach(reaches[index], geometry, connections, heads, cells, inflow,
                surface, unit_conversion, depth_tolerance, max_iterations, channel, sections, modes,
                depths, upstream, outflow, exchange, errors, diagnostics, True, reuse_inlet)
        _route_level_barrier()


@wp.kernel
def _gather_heads(head: wp.array(dtype=wp.float64), mapping: wp.array(dtype=wp.int32),
                  reach_head: wp.array(dtype=wp.float64)):
    """Gather only the groundwater heads needed by stream routing.

    :param head: Groundwater head field in flat grid order.
    :param mapping: Groundwater cell index per reach, with -1 disabling exchange.
    :param reach_head: Output per-reach groundwater heads.
    :return: None.
    """
    reach = wp.tid()
    cell = mapping[reach]
    if cell >= 0:
        reach_head[reach] = head[cell]


@wp.kernel(enable_backward=False)
def _save_outer_state(depth: wp.array(dtype=wp.float64), inlet: wp.array(dtype=wp.float64),
                      errors: wp.array(dtype=wp.int32), saved: wp.array(dtype=wp.vec3d)):
    """Keep the preceding ordered IMS reach state on the routing device."""
    i = wp.tid()
    saved[i] = wp.vec3d(depth[i], inlet[i], wp.float64(errors[i]))


@wp.kernel(enable_backward=False)
def _outer_changes(previous: wp.array(dtype=wp.vec3d), depth: wp.array(dtype=wp.float64),
                   inlet: wp.array(dtype=wp.float64), errors: wp.array(dtype=wp.int32),
                   status: wp.array(dtype=wp.int32), geometry: wp.array2d(dtype=wp.float64),
                   sections: PackedSections, dt: wp.float64, changes: wp.array(dtype=wp.float64)):
    """Reduce the native IMS stage and flow-equivalent length limits over active reaches."""
    i = wp.tid()
    if status[i] == 0:
        return
    prior = previous[i]
    if prior[2] != wp.float64(0.) or errors[i] != 0:
        wp.atomic_max(changes, 2, wp.float64(1.))
        return
    width = geometry[i, 1]
    first = sections.offsets[i]
    last = sections.offsets[i + 1]
    if last - first > 1:
        width = sections.points[last - 1][0] - sections.points[first][0]
    stage = wp.abs(depth[i] - prior[0])
    flow = wp.abs(inlet[i] - prior[1]) * dt / (width * geometry[i, 0])
    if not wp.isfinite(stage) or not wp.isfinite(flow):
        wp.atomic_max(changes, 2, wp.float64(1.))
        return
    wp.atomic_max(changes, 0, stage)
    wp.atomic_max(changes, 1, flow)


@wp.kernel(enable_backward=False)
def compare_reach_heads(head: wp.array(dtype=wp.float64), mapping: wp.array(dtype=wp.int32),
                        routed: wp.array(dtype=wp.float64), changed: wp.array(dtype=wp.int32)):
    """Detect a changed groundwater head at any connected reach.

    :param head: Current groundwater heads in solver order.
    :param mapping: Owning free groundwater cell per reach or -1.
    :param routed: Reach heads from the current stream route.
    :param changed: Output flag set when any mapped head differs.
    :return: None.
    """
    i = wp.tid()
    cell = mapping[i]
    if cell >= 0 and head[cell] != routed[i]:
        wp.atomic_max(changed, 0, 1)


@wp.kernel(enable_backward=False)
def _audit_connections(connections: ReachConnections, modes: ReachModes, audit: ReachAudit,
                       absolute: wp.float64, relative: wp.float64):
    """Reconstruct available diversion flows and sum actual outgoing links.

    :param connections: Sparse stream topology and routed connection rates.
    :param modes: Current reach status.
    :param audit: Routed discharge and independent connection scratch.
    :param absolute: Absolute volumetric tolerance.
    :param relative: Relative volumetric tolerance.
    :return: None.
    """
    i = wp.tid()
    zero = wp.float64(0.0)
    remaining = audit.outflow[i]
    for j in range(connections.diversion_offsets[i], connections.diversion_offsets[i + 1]):
        rate = zero
        if modes.status[i] != 0 and modes.status[connections.diversion_targets[j]] != 0:
            rate = diversion_flow(remaining, connections.diversion_values[j], connections.diversion_priorities[j])
        actual = connections.diversion_rates[j]
        if (not wp.isfinite(actual) or actual < zero
                or wp.abs(actual - rate) > absolute + relative * wp.max(wp.abs(actual), wp.abs(rate))):
            wp.atomic_max(audit.metrics, 0, wp.float64(1.0))
        audit.diversions[j] = rate
        remaining -= rate
    audit.remaining[i] = remaining
    for j in range(connections.offsets[i], connections.offsets[i + 1]):
        wp.atomic_add(audit.outgoing, connections.parents[j], connections.edge_rates[j])


@wp.kernel(enable_backward=False)
def _audit_reaches(geometry: wp.array2d(dtype=wp.float64), links: ReachConnections,
                   head: wp.array(dtype=wp.float64), mapping: wp.array(dtype=wp.int32),
                   inflow: wp.array(dtype=wp.float64), surface: SurfaceWater,
                   conversion: wp.float64, depth_tolerance: wp.float64, iterations: int,
                   channel: ChannelData, sections: PackedSections, modes: ReachModes, audit: ReachAudit,
                   absolute: wp.float64, relative: wp.float64):
    """Check the actual routed endpoint without solving the network again.

    :param geometry: Reach geometry table.
    :param links: Incoming CSR and actual edge flows.
    :param head: Groundwater head at each mapped reach.
    :param mapping: Owning free groundwater cell per reach.
    :param inflow: External inflow by reach.
    :param surface: Surface forcing and realized budgets.
    :param conversion: Manning unit conversion.
    :param depth_tolerance: Native reach depth tolerance.
    :param iterations: Native depth inversion iteration cap.
    :param channel: Previous physical discharge and current timestep.
    :param sections: Packed cross sections.
    :param modes: Current reach status.
    :param audit: Routed hydraulics and reduced acceptance metrics.
    :param absolute: Absolute volumetric tolerance.
    :param relative: Relative volumetric tolerance.
    :return: None.
    """
    i = wp.tid()
    zero = wp.float64(0.0)
    half = wp.float64(0.5)
    one = wp.float64(1.0)
    qu, qd, depth, gain = audit.upstream[i], audit.outflow[i], audit.depth[i], audit.exchange[i]
    surface_rates = surface.budget[i]
    lat = surface_rates[0] + surface_rates[1] - surface_rates[2]
    release, measured_residual, courant = audit.diagnostics[i][0], audit.diagnostics[i][1], audit.diagnostics[i][2]
    failed = (not wp.isfinite(qu) or not wp.isfinite(qd) or not wp.isfinite(depth) or not wp.isfinite(gain)
              or not wp.isfinite(lat) or not wp.isfinite(release) or not wp.isfinite(courant)
              or not wp.isfinite(measured_residual) or qu < zero or qd < zero or depth < zero or courant < zero)
    active = modes.status[i] != 0
    incoming = inflow[i] if active else zero
    for j in range(links.offsets[i], links.offsets[i + 1]):
        rate = links.edge_rates[j]
        expected = zero
        if active:
            diversion = links.diversion_indices[j]
            if diversion >= 0:
                expected = audit.diversions[diversion]
            else:
                expected = audit.remaining[links.parents[j]] * links.fractions[j]
        incoming += rate
        if (not wp.isfinite(rate) or rate < zero
                or wp.abs(rate - expected) > absolute + relative * wp.max(wp.abs(rate), wp.abs(expected))):
            failed = True
    tolerance = absolute + relative * (qu + qd + wp.abs(lat) + wp.abs(gain) + wp.abs(release))
    remainder = qd - audit.outgoing[i]
    audit.outlet[i] = wp.max(remainder, zero)
    audit.volume[i] = zero
    continuity = qd - qu - lat - gain
    storage_error = wp.abs(release)
    exchange_error = wp.abs(gain)
    depth_error = wp.abs(depth)
    surface_error = wp.max(wp.abs(surface_rates[0]), wp.max(wp.abs(surface_rates[1]), wp.abs(surface_rates[2])))
    if active and not failed:
        reach = _reach_hydraulics(i, geometry, mapping[i] >= 0, conversion, sections)
        length = geometry[i, 0]
        audit.volume[i] = length * section_terms(depth, reach)[2] * _surface_wetting(depth) * depth
        runoff = wp.max(surface.forcing[i][1], -(qu + surface.forcing[i][0]))
        supply = wp.max(qu + surface.forcing[i][0] + runoff, zero)
        fixed = modes.status[i] < 0
        expected_depth = depth
        if fixed:
            expected_depth = wp.max(modes.stage[i] - reach.top, zero)
        evaporation = zero
        if surface.forcing[i][2] > zero:
            evaporation = wp.min(supply, surface.forcing[i][2] * length *
                                 section_terms(expected_depth, reach)[2] * _surface_wetting(expected_depth))
        uncapped = _exchange(expected_depth, head[i], reach)
        if fixed and uncapped < -(supply - evaporation):
            evaporation = zero
            uncapped = -supply
            expected_depth = zero
        exchange_error = wp.abs(gain - wp.max(uncapped, -(qu + lat)))
        surface_error = wp.max(wp.abs(surface_rates[0] - surface.forcing[i][0]),
            wp.max(wp.abs(surface_rates[1] - runoff), wp.abs(surface_rates[2] - evaporation)))
        depth_error = zero
        if fixed:
            depth_error = wp.abs(depth - expected_depth)
        elif channel.dt[0] == zero:
            target = qu + half * (lat + gain)
            depleted = qu + lat > zero and gain <= -(qu + lat)
            if not depleted:
                if reach.last - reach.first < 2 and reach.bed_factor == zero:
                    expected = _depth(target, reach, depth_tolerance, iterations)
                    failed = expected < zero
                    depth_error = wp.abs(depth - expected)
                elif not _manning_bracket(wp.max(target, zero), depth, reach, depth_tolerance):
                    failed = True
                    wp.atomic_add(audit.metrics, 10, one)
        else:
            qa, qb = channel.upstream[i], channel.downstream[i]
            dc = _depth(qu, reach, depth_tolerance, iterations)
            dd = _depth(qd, reach, depth_tolerance, iterations)
            da = _depth(qa, reach, depth_tolerance, iterations)
            failed = dc < zero or dd < zero or da < zero
            aa = section_terms(da, reach)[0]
            ac = section_terms(dc, reach)[0]
            initial_discharge = qb
            if initial_discharge == zero:
                initial_discharge = half * (qu + qb)
            initial_downstream_depth = _depth(initial_discharge, reach, depth_tolerance, iterations)
            failed = failed or initial_downstream_depth < zero
            initial_depth = half * (dc + initial_downstream_depth)
            wave_flow = qu + lat + wp.max(_exchange(initial_depth, head[i], reach), -(qu + lat))
            initial_courant = _wave_courant(wave_flow, reach, length, channel.dt[0], depth_tolerance, iterations)
            if initial_courant < zero or (initial_courant > one) != (courant > one):
                failed = True
            numerical_release = -(ac - aa) * length / channel.dt[0]
            flow_difference = qd - qu
            if courant <= one:
                db = _depth(qb, reach, depth_tolerance, iterations)
                failed = failed or db < zero
                ab = section_terms(db, reach)[0]
                ad = section_terms(dd, reach)[0]
                numerical_release = -half * (ad - ab + ac - aa) * length / channel.dt[0]
                flow_difference = channel.weight * (qd - qu) + (one - channel.weight) * (qb - qa)
            depth_error = wp.abs(depth - half * (dc + dd))
            storage_error = wp.abs(release - numerical_release)
            continuity = flow_difference - lat - gain - numerical_release
    elif not active:
        if qd != zero or qu != zero or gain != zero or release != zero or depth != zero:
            failed = True
    if (failed or not wp.isfinite(audit.volume[i]) or not wp.isfinite(remainder) or wp.abs(qu - incoming) > tolerance
            or remainder < -tolerance or wp.abs(continuity) > tolerance or storage_error > tolerance
            or exchange_error > tolerance or surface_error > tolerance or depth_error > depth_tolerance
            or wp.abs(measured_residual) > tolerance):
        wp.atomic_max(audit.metrics, 0, one)
    magnitude = wp.abs(continuity)
    wp.atomic_max(audit.metrics, 1, magnitude)
    wp.atomic_add(audit.metrics, 2, magnitude * magnitude)
    wp.atomic_add(audit.metrics, 3, continuity + (qu - incoming) - (remainder - audit.outlet[i]))
    wp.atomic_add(audit.metrics, 4, tolerance)
    wp.atomic_max(audit.metrics, 5, exchange_error)
    wp.atomic_max(audit.metrics, 6, storage_error)
    wp.atomic_max(audit.metrics, 7, surface_error)
    wp.atomic_max(audit.metrics, 8, depth_error)
    scale = zero
    if tolerance > zero:
        scale = magnitude / tolerance
    elif magnitude != zero:
        scale = wp.float64(wp.inf)
    wp.atomic_add(audit.metrics, 9, scale * scale)


@wp.kernel(enable_backward=False)
def _scatter_exchange(
    mapping: wp.array(dtype=wp.int32), geometry: wp.array2d(dtype=wp.float64),
    heads: wp.array(dtype=wp.float64), upstream: wp.array(dtype=wp.float64),
    surface: SurfaceWater, exchange: wp.array(dtype=wp.float64),
    errors: wp.array(dtype=wp.int32), unit_conversion: wp.float64,
    tolerance: wp.float64, max_iterations: int, channel: ChannelData, sections: PackedSections, modes: ReachModes,
    slots: wp.array(dtype=wp.int32), cells: wp.array(dtype=wp.vec4d),
    failed: wp.array(dtype=wp.int32), reach_tangent: wp.array(dtype=wp.float64),
):
    """Accumulate routed fluxes and native local perturbations by GWF cell.

    :param mapping: Flat owning groundwater cell per reach, or -1.
    :param geometry: Reach hydraulic geometry.
    :param heads: Current groundwater head per reach.
    :param upstream: Routed total end inflows.
    :param surface: Surface-water inputs and realized budgets per reach.
    :param exchange: Unperturbed aquifer-to-stream exchange.
    :param errors: Reach convergence flags.
    :param unit_conversion: Manning unit conversion.
    :param tolerance: Native maximum reach depth change.
    :param max_iterations: Native reach iteration limit.
    :param channel: Previous accepted endpoint discharges and timestep.
    :param sections: Packed reach cross sections.
    :param modes: Reach status and fixed-stage inputs.
    :param slots: Optional grid-to-accumulator indices for sparse stream networks.
    :param cells: Cell flux, tangent, inflow and outflow accumulator.
    :param failed: Global reach failure flag.
    :param reach_tangent: Optional unaggregated derivatives for endpoint reporting.
    :return: None.
    """
    i = wp.tid()
    if reach_tangent.shape[0] > 0:
        reach_tangent[i] = wp.float64(0.)
    if errors[i] != 0:
        wp.atomic_max(failed, 0, 1)
        return
    cell = mapping[i]
    if cell < 0 or modes.status[i] == 0:
        return
    if geometry[i, 4] == wp.float64(0.0):
        return
    perturbation = wp.float64(1.0e-4)
    rate = exchange[i]
    slope = wp.float64(0.)
    # The storage solve clips both disconnected heads to the bed bottom.
    # Keep the steady solver's finite difference across its wet/dry branches.
    if channel.dt[0] == wp.float64(0.) or heads[i] + perturbation > geometry[i, 2] - geometry[i, 3]:
        shifted = _surface_reach_solution(i, heads[i] + perturbation, geometry, True, upstream[i], surface.forcing[i],
                                         unit_conversion, tolerance, max_iterations, channel, sections, modes).hydraulic
        if shifted[5] != wp.float64(0.0):
            wp.atomic_max(failed, 0, 1)
            return
        slope = (shifted[2] - rate) / perturbation
    if reach_tangent.shape[0] > 0:
        reach_tangent[i] = slope
    if slots.shape[0] > 0:
        cell = slots[cell]
    wp.atomic_add(cells, cell, wp.vec4d(rate, slope, wp.max(-rate, wp.float64(0.0)),
                                     wp.max(rate, wp.float64(0.0))))


class SFRRouter:
    """Persistent rectangular reach routing on a Warp CPU or CUDA device."""

    def __init__(self, *, geometry, levels, predecessors, mapping, inflow, surface_forcing,
                 unit_conversion, depth_tolerance, max_iterations, device, use_graph=True,
                 storage_weight=1., max_picard=100, diversion_values, diversion_offsets, diversion_priorities,
                 section_points, section_offsets, reach_status, constant_stage, edge_weights, diversion_targets):
        """Upload network geometry, CSR and forcing and allocate routing outputs.

        :param geometry: Reach geometry in ``Reach`` field order.
        :param levels: Independent reach indices in dependency order.
        :param predecessors: Incoming edge lists per reach.
        :param mapping: Owning flat groundwater cells or -1 for disabled exchange.
        :param inflow: External end inflows per reach.
        :param surface_forcing: Rainfall, runoff and potential evaporation per reach.
        :param unit_conversion: Manning conversion factor.
        :param depth_tolerance: Native reach depth tolerance.
        :param max_iterations: Native reach iteration cap.
        :param device: Warp CPU or CUDA device.
        :param use_graph: Capture repeat routing launches when using CUDA.
        :param storage_weight: Native kinematic temporal weight.
        :param max_picard: Native kinematic exchange iteration cap.
        :param diversion_values: Requested diversion settings in edge order.
        :param diversion_offsets: CSR offsets by diverting reach.
        :param diversion_priorities: Native priority for each diversion.
        :param section_points: Station, depth and roughness fraction per table point.
        :param section_offsets: CSR section offsets by reach.
        :param reach_status: Active, inactive and fixed-stage reach status codes.
        :param constant_stage: Current fixed-stage values per reach.
        :param edge_weights: Normal per-edge flow weights in incoming CSR order.
        :param diversion_targets: Receiving reach number for every diversion.
        :return: None.
        """
        self.device = wp.get_device(ident=device)
        self.graph_enabled = bool(use_graph and self.device.is_cuda)
        self.graph = None
        self.graph_layout = None
        self.routing_timestep = None
        self.has_evaporation = bool(np.any(np.asarray(surface_forcing)[:, 2] != 0.))
        self.rectangular_levels = None
        if (self.device.is_cuda and len(levels) and len(section_points) == 0
                and max(map(len, levels)) <= _CUDA_WARP_SIZE):
            level_offsets = np.zeros(len(levels) + 1, dtype=np.int32)
            np.cumsum([len(level) for level in levels], out=level_offsets[1:])
            self.rectangular_levels = (
                wp.array(data=np.concatenate(levels), dtype=wp.int32, device=self.device),
                wp.array(data=level_offsets, dtype=wp.int32, device=self.device),
            )
        self.resident_state = None
        self.count = len(mapping)
        self.outer_heads = self.outer_state = self.outer_metrics = None
        offsets = np.zeros(self.count + 1, dtype=np.int32)
        np.cumsum([len(edges) for edges in predecessors], out=offsets[1:])
        edges = [edge for incoming in predecessors for edge in incoming]
        parents, unused_fractions, diversion_indices = zip(*edges) if edges else ((), (), ())
        self.mapping = wp.array(data=mapping, dtype=wp.int32, device=self.device)
        self.head = wp.zeros(shape=self.count, dtype=wp.float64, device=self.device)
        cells = np.where(np.asarray(mapping) >= 0, np.arange(self.count), -1).astype(np.int32)
        self.inflow = wp.array(data=inflow, dtype=wp.float64, device=self.device)
        self.surface = SurfaceWater()
        self.surface.forcing = wp.array(data=surface_forcing, dtype=wp.vec3d, device=self.device)
        self.surface.budget = wp.empty_like(self.surface.forcing)
        self.depth = wp.empty(shape=self.count, dtype=wp.float64, device=self.device)
        self.upstream = wp.zeros_like(self.depth)
        self.outflow = wp.empty_like(self.depth)
        self.exchange = wp.empty_like(self.depth)
        self.errors = wp.empty(shape=self.count, dtype=wp.int32, device=self.device)
        self.diagnostics = wp.empty(shape=self.count, dtype=wp.vec3d, device=self.device)
        self.audit = None
        self.host_router = None
        self.host_routing_calls = 0
        self.host_endpoint_copies = 0
        self.channel = ChannelData()
        self.channel.upstream = wp.zeros_like(self.depth)
        self.channel.downstream = wp.zeros_like(self.depth)
        self.channel.dt = wp.zeros(shape=1, dtype=wp.float64, device=self.device)
        self.channel.weight = storage_weight
        self.channel.max_picard = max_picard
        self.connections = ReachConnections()
        self.connections.offsets = wp.array(data=offsets, dtype=wp.int32, device=self.device)
        self.connections.parents = wp.array(data=np.asarray(parents, dtype=np.int32), dtype=wp.int32, device=self.device)
        self.connections.fractions = wp.array(data=edge_weights, dtype=wp.float64, device=self.device)
        self.connections.diversion_indices = wp.array(data=np.asarray(diversion_indices, dtype=np.int32), dtype=wp.int32, device=self.device)
        self.connections.diversion_offsets = wp.array(data=diversion_offsets, dtype=wp.int32, device=self.device)
        self.connections.diversion_priorities = wp.array(data=diversion_priorities, dtype=wp.int32, device=self.device)
        self.connections.diversion_targets = wp.array(data=diversion_targets, dtype=wp.int32, device=self.device)
        self.connections.diversion_values = wp.array(data=diversion_values, dtype=wp.float64, device=self.device)
        self.connections.diversion_rates = wp.empty_like(self.connections.diversion_values)
        self.connections.remaining = wp.empty_like(self.depth)
        self.connections.edge_rates = wp.empty(shape=len(edges), dtype=wp.float64, device=self.device)
        self.modes = ReachModes()
        self.modes.status = wp.array(data=reach_status, dtype=wp.int32, device=self.device)
        self.modes.stage = wp.array(data=constant_stage, dtype=wp.float64, device=self.device)
        self.sections = PackedSections()
        self.sections.points = wp.array(data=section_points, dtype=wp.vec3d, device=self.device)
        self.sections.offsets = wp.array(data=section_offsets, dtype=wp.int32, device=self.device)
        self.inputs = [wp.array(data=geometry, dtype=wp.float64, device=self.device),
                       self.connections,
                       self.head, wp.array(data=cells, dtype=wp.int32, device=self.device), self.inflow,
                       self.surface, unit_conversion, depth_tolerance, max_iterations, self.channel, self.sections, self.modes]
        self.parallel_inlets = None
        self.parallel_trial = False
        self.has_inlet_guess = False
        self.last_route_ordered = True
        self.ordered_calls = self.parallel_calls = 0
        # Warp CPU executes lanes serially. All level widths can traverse
        # the same topological ordering in a single compiled call.
        if self.device.is_cpu and len(levels) > 1:
            ordered = wp.array(data=np.concatenate(levels), dtype=wp.int32, device=self.device)
            self.groups = [(ordered, self.count)]
            return
        if (self.graph_enabled and self.rectangular_levels is not None and len(levels) >= 64
                and wp.is_conditional_graph_supported()):
            from .sfr_parallel import ParallelInlets

            self.parallel_inlets = ParallelInlets.build(router=self, predecessors=predecessors)
        self.groups = []
        first = 0
        while first < len(levels):
            last = first + 1
            if len(levels[first]) == 1:
                while last < len(levels) and len(levels[last]) == 1:
                    last += 1
            indices = np.concatenate(levels[first:last])
            self.groups.append((wp.array(data=indices, dtype=wp.int32, device=self.device), last - first))
            first = last

    def update_channel(self, *, previous, timestep):
        """Set the accepted endpoint flows and routing mode once per timestep.

        :param previous: Accepted channel state, or None without channel storage.
        :param timestep: Active routing step length, or None for steady routing.
        :return: None.
        """
        if self.routing_timestep != timestep:
            self.channel.dt.fill_(value=0.0 if timestep is None else timestep)
            self.routing_timestep = timestep
        if previous is not None and previous is not self.resident_state:
            from DARCY_WARP_PACKAGE.physics.sfr import DeviceChannelState

            if isinstance(previous, DeviceChannelState):
                wp.copy(dest=self.channel.upstream, src=previous.device_upstream)
                wp.copy(dest=self.channel.downstream, src=previous.device_downstream)
            else:
                self.channel.upstream.assign(previous.upstream)
                self.channel.downstream.assign(previous.downstream)
            self.resident_state = previous
        if self.host_router is not None:
            self.host_router.update_channel(previous=previous, timestep=timestep)

    def update_surface(self, *, forcing):
        """Install surface rates and refresh the rectangular kernel eligibility.

        :param forcing: Rainfall, runoff and evaporation columns in reach order.
        :return: None.
        """
        self.surface.forcing.assign(forcing)
        self.has_evaporation = bool(np.any(forcing[:, 2] != 0.))

    def _uses_rectangular_levels(self):
        """Check whether every level can use the rectangular kernel.

        :return: Whether the network fits the specialization on this timestep.
        """
        return self.rectangular_levels is not None and not self.has_evaporation

    def accept_channel(self, *, state, timestep):
        """Advance the persistent previous-state buffers after public acceptance.

        :param state: Immutable host checkpoint of the same accepted trial.
        :param timestep: Routing step duration or None for steady routing.
        :return: None.
        """
        wp.launch(kernel=_advance_channel, dim=self.count, device=self.device,
                  inputs=[self.channel, self.modes.status, self.upstream, self.outflow, timestep is not None])
        self.resident_state = state
        if self.host_router is not None:
            self.host_router.accept_channel(state=state, timestep=timestep)

    def accept_channel_device(self, *, network_id, timestep):
        """Publish independently owned accepted channel endpoints without a host copy.

        :param network_id: Fingerprint of the ordered reach network.
        :param timestep: Physical routing duration or None for a steady step.
        :return: Device-owned accepted channel state.
        """
        from DARCY_WARP_PACKAGE.physics.sfr import DeviceChannelState

        self.accept_channel(state=None, timestep=timestep)
        self.resident_state = DeviceChannelState(upstream=wp.clone(src=self.channel.upstream),
                                                 downstream=wp.clone(src=self.channel.downstream), network_id=network_id)
        return self.resident_state

    def enable_host_routing(self, *, router):
        """Install a Warp CPU route for a CUDA groundwater workspace.

        :param router: Host router constructed with matching geometry and forcing.
        :return: None.
        """
        self.host_router = router
        router.head = wp.empty(shape=self.count, dtype=wp.float64, device='cpu', pinned=True)
        router.inputs[2] = router.head

    def publish_host_endpoint(self):
        """Copy accepted or candidate endpoint diagnostics from the host route.

        :return: None. Newton iterations already have the sparse coupled rates.
        """
        host = self.host_router
        if host is None:
            return
        for target, source in ((self.depth, host.depth), (self.outflow, host.outflow),
                (self.diagnostics, host.diagnostics), (self.surface.budget, host.surface.budget),
                (self.connections.diversion_rates, host.connections.diversion_rates),
                (self.connections.edge_rates, host.connections.edge_rates)):
            if len(source):
                wp.copy(dest=target, src=source)
                self.host_endpoint_copies += 1

    def _launch(self, *, groups=None, reuse_inlet=False):
        """Enqueue the routing groups in dependency order.

        :param groups: Optional ordered groups for a downstream-only recovery probe.
        :param reuse_inlet: Repair only predictions inconsistent with the upstream route.
        :return: None.
        """
        if groups is None and self._uses_rectangular_levels():
            indices, offsets = self.rectangular_levels
            count = offsets.size - 1
            for first in range(0, count, _ROUTING_LEVELS_PER_LAUNCH):
                stop = min(first + _ROUTING_LEVELS_PER_LAUNCH, count)
                wp.launch(kernel=_rectangular_levels, dim=_CUDA_WARP_SIZE, block_dim=_CUDA_WARP_SIZE,
                    inputs=[indices, offsets, first, stop, reuse_inlet, *self.inputs], device=self.device,
                    outputs=[self.depth, self.upstream, self.outflow, self.exchange, self.errors, self.diagnostics])
            return
        for indices, serial in self.groups if groups is None else groups:
            wp.launch(kernel=_steady_group, dim=len(indices) // serial,
                      inputs=[indices, serial, reuse_inlet, *self.inputs], device=self.device,
                      outputs=[self.depth, self.upstream, self.outflow, self.exchange, self.errors, self.diagnostics])

    def save_outer_heads(self, *, head):
        """Save the preceding groundwater iterate only at mapped stream cells."""
        if self.outer_heads is None:
            self.outer_heads = wp.zeros_like(self.head)
        wp.launch(kernel=_gather_heads, dim=self.count, inputs=[head, self.mapping],
                  outputs=[self.outer_heads], device=self.device)

    def ordered_outer_state(self):
        """Route the saved iterate before the final IMS comparison."""
        wp.copy(dest=self.head, src=self.outer_heads)
        self._route_gathered()
        endpoint = self.host_router or self
        if self.outer_state is None:
            self.outer_state = wp.empty(self.count, dtype=wp.vec3d, device=endpoint.device)
            self.outer_metrics = wp.empty(3, dtype=wp.float64, device=endpoint.device)
        wp.launch(kernel=_save_outer_state, dim=self.count, device=endpoint.device,
                  inputs=[endpoint.depth, endpoint.upstream, endpoint.errors, self.outer_state])

    def outer_changes(self, *, timestep):
        """Read two IMS maxima and an error flag after both ordered routes."""
        endpoint = self.host_router or self
        self.outer_metrics.zero_()
        wp.launch(kernel=_outer_changes, dim=self.count, device=endpoint.device,
                  inputs=[self.outer_state, endpoint.depth, endpoint.upstream, endpoint.errors,
                          endpoint.modes.status, endpoint.inputs[0], endpoint.sections, timestep, self.outer_metrics])
        stage, flow, failed = self.outer_metrics.numpy()
        if failed:
            return np.inf, np.inf
        return float(stage), float(flow)

    def recovery_route(self, *, reaches):
        """Recompute downstream reaches on the CPU using their current predecessor flows.

        :param reaches: Topologically ordered indices including the perturbed roots.
        :return: Per-reach exchange over the requested subset.
        :raises SFRConvergenceError: If a recomputed reach fails to converge.
        """
        from DARCY_WARP_PACKAGE.physics.sfr import SFRConvergenceError

        indices = wp.array(data=reaches, dtype=wp.int32, device=self.device)
        self._launch(groups=((indices, len(indices)),))
        failed = self.errors.numpy()[reaches] != 0
        if np.any(failed):
            raise SFRConvergenceError(f'SFR Warp solve failed at reaches {reaches[failed].tolist()}')
        return self.exchange.numpy()[reaches]

    def evaluate(self, *, head):
        """Gather and route at the supplied device-resident groundwater heads.

        :param head: Flat groundwater heads on the router device.
        :return: None. Reach arrays remain on the device.
        """
        wp.launch(kernel=_gather_heads, dim=self.count, inputs=[head, self.mapping],
                  outputs=[self.head], device=self.device)
        self._route_gathered()

    def _route_gathered(self):
        """Route from the compact head buffer populated by the current or previous iterate."""
        self.last_route_ordered = True
        if self.host_router is not None:
            self.ordered_calls += 1
            host = self.host_router
            wp.copy(dest=host.head, src=self.head)
            wp.synchronize_stream(wp.get_stream(device=self.device))
            host._launch()
            for target, source in ((self.upstream, host.upstream), (self.exchange, host.exchange), (self.errors, host.errors)):
                wp.copy(dest=target, src=source)
            self.host_routing_calls += 1
            return
        parallel = self.parallel_inlets if self._uses_rectangular_levels() else None
        if self.parallel_trial and parallel is not None and (self.has_inlet_guess or parallel.chain):
            try:
                if not self.has_inlet_guess:
                    parallel.seed_chain()
                parallel.route()
                self.has_inlet_guess = True
                self.parallel_calls += 1
                self.last_route_ordered = False
                return
            except RuntimeError:
                if self.parallel_inlets.graph is not None:
                    raise
                self.parallel_inlets = parallel = None
        verify = parallel is not None and self.has_inlet_guess
        self.has_inlet_guess = True
        self.ordered_calls += 1
        if not self.graph_enabled:
            self._launch()
            return
        rectangular = self._uses_rectangular_levels()
        layout = (rectangular, verify)
        if self.graph is None or self.graph_layout != layout:
            wp.load_module(device=self.device, block_dim=_CUDA_WARP_SIZE if rectangular else 256)
            with wp.ScopedCapture(device=self.device) as capture:
                if verify:
                    parallel.ordered()
                else:
                    self._launch()
            self.graph = capture.graph
            self.graph_layout = layout
        wp.capture_launch(graph=self.graph)

    def assemble(self, *, head, cells, failed, slots=None, reach_tangent=None):
        """Route the network and add exchange to its coupled groundwater rows.

        :param head: Current or trial groundwater heads on the device.
        :param slots: Optional grid-to-accumulator indices shared by all packages.
        :param cells: Shared per-cell boundary flux and derivative accumulator.
        :param failed: Shared convergence failure flag.
        :param reach_tangent: Optional per-reach derivative output before cell reduction.
        :return: None.
        """
        self.evaluate(head=head)
        wp.launch(kernel=_scatter_exchange, dim=self.count, device=self.device,
            inputs=[self.mapping, self.inputs[0], self.head, self.upstream, self.surface,
                    self.exchange, self.errors, *self.inputs[-6:], slots, cells, failed, reach_tangent])

    def enqueue_endpoint_check(self, *, absolute, relative):
        """Check resident reaches and connections using fixed-shape scratch.

        :param absolute: Absolute volumetric flow tolerance.
        :param relative: Relative volumetric flow tolerance.
        :return: None. Reduced metrics stay on the routing device.
        """
        if self.audit is None:
            audit = ReachAudit()
            audit.depth, audit.upstream, audit.outflow = self.depth, self.upstream, self.outflow
            audit.exchange, audit.diagnostics = self.exchange, self.diagnostics
            audit.remaining = wp.empty_like(self.outflow)
            audit.outgoing = wp.empty_like(self.outflow)
            audit.outlet = wp.empty_like(self.outflow)
            audit.volume = wp.empty_like(self.outflow)
            audit.diversions = wp.empty_like(self.connections.diversion_rates)
            audit.metrics = wp.zeros(11, dtype=wp.float64, device=self.device)
            self.audit = audit
        self.publish_host_endpoint()
        self.audit.outgoing.zero_()
        self.audit.metrics.zero_()
        wp.launch(kernel=_audit_connections, dim=self.count, device=self.device,
                  inputs=[self.connections, self.modes, self.audit, absolute, relative])
        wp.launch(kernel=_audit_reaches, dim=self.count, device=self.device,
                  inputs=[*self.inputs[:3], self.mapping, *self.inputs[4:], self.audit, absolute, relative])

    def endpoint_check(self):
        """Read only the scalar physical audit reductions.

        :return: Acceptance and per-package FP64 residual diagnostics.
        """
        metrics = self.audit.metrics.numpy()
        rms = float(np.sqrt(metrics[2] / self.count))
        scaled_rms = float(np.sqrt(metrics[9] / self.count))
        return dict(accepted=bool(np.isfinite(metrics).all() and metrics[0] == 0.
                                  and abs(metrics[3]) <= metrics[4] and scaled_rms <= 1.),
                    continuity_max=float(metrics[1]), continuity_rms=rms, continuity_scaled_rms=scaled_rms,
                    network_residual=float(metrics[3]), exchange_max=float(metrics[5]), storage_max=float(metrics[6]),
                    surface_max=float(metrics[7]), depth_max=float(metrics[8]),
                    manning_bracket_failures=int(metrics[10]))

    def read_result(self, *, package, head_shape):
        """Read reach arrays from a checked endpoint in original package order.

        :param package: Settings of the routed package.
        :param head_shape: Groundwater shape including the leading layer axis.
        :return: Network results with volumetric groundwater exchange.
        """
        storage, residual, courant = self.diagnostics.numpy().T.copy()
        rainfall, runoff, evaporation = self.surface.budget.numpy().T.copy()
        return package.network.assemble_result(head_shape=head_shape, cells=self.mapping.numpy(),
            status=package.reach_status, depth=self.depth.numpy().copy(), upstream=self.upstream.numpy().copy(),
            outflow=self.outflow.numpy().copy(), exchange=self.exchange.numpy().copy(),
            rainfall=rainfall, runoff=runoff, evaporation=evaporation,
            diversion=self.connections.diversion_rates.numpy().copy(),
            edge_flows=self.connections.edge_rates.numpy().copy(), storage=storage, residual=residual,
            courant=courant, outlet=self.audit.outlet.numpy().copy(), storage_volume=self.audit.volume.numpy().copy())

    def report_arrays(self):
        """Expose the device-checked reach arrays until the next routing evaluation.

        :return: Per-reach, connection and diversion arrays for deferred reporting.
        """
        return dict(depth=self.depth, upstream=self.upstream, outflow=self.outflow, exchange=self.exchange,
                    outlet=self.audit.outlet, diversion=self.connections.diversion_rates,
                    storage_volume=self.audit.volume, connection_flows=self.connections.edge_rates,
                    status=self.modes.status, surface=self.surface.budget, diagnostics=self.diagnostics)


@wp.kernel
def sum_exchange(exchange: wp.array(dtype=wp.float64), totals: wp.array(dtype=wp.float64)):
    """Accumulate groundwater inflow and outflow independently by reach.

    :param exchange: Per-reach groundwater-outward exchange.
    :param totals: Two-element accumulator for inflow and outflow magnitudes.
    :return: None.
    """
    rate = exchange[wp.tid()]
    if rate < wp.float64(0.0):
        wp.atomic_add(totals, 0, -rate)
    elif rate > wp.float64(0.0):
        wp.atomic_add(totals, 1, rate)


@wp.kernel(enable_backward=False)
def sum_audited_cell_exchange(mapping: wp.array(dtype=wp.int32), exchange: wp.array(dtype=wp.float64),
                              expected: wp.array(dtype=wp.vec3d)):
    """Accumulate independently checked stream rates by their receiving cell.

    :param mapping: Reach-to-cell mapping.
    :param exchange: Routed groundwater-outward exchange per reach.
    :param expected: Signed exchange, losing magnitude and gaining magnitude per cell.
    :return: None.
    """
    i = wp.tid()
    cell = mapping[i]
    if cell >= 0:
        rate = exchange[i]
        wp.atomic_add(expected, cell, wp.vec3d(rate, wp.max(-rate, wp.float64(0.0)), wp.max(rate, wp.float64(0.0))))


@wp.kernel(enable_backward=False)
def check_assembled_cell_exchange(expected: wp.array(dtype=wp.vec3d), assembled: wp.array(dtype=wp.vec4d),
                                  absolute: wp.float64, relative: wp.float64, metrics: wp.array(dtype=wp.float64)):
    """Compare stream exchange against the actual accepted groundwater contributions.

    :param expected: Reach-reduced expected rates by cell.
    :param assembled: Exchange and tangent arrays used in the accepted groundwater residual.
    :param absolute: Absolute flow tolerance.
    :param relative: Relative flow tolerance.
    :param metrics: Reduced failure flag and maximum exchange mismatch.
    :return: None.
    """
    i = wp.tid()
    reference = expected[i]
    actual = assembled[i]
    scale = wp.abs(reference[1]) + wp.abs(reference[2])
    error = wp.max(wp.abs(reference[0] - actual[0]),
        wp.max(wp.abs(reference[1] - actual[2]), wp.abs(reference[2] - actual[3])))
    if (not wp.isfinite(actual[0]) or not wp.isfinite(actual[2]) or not wp.isfinite(actual[3])
            or not wp.isfinite(error) or error > absolute + relative * scale):
        wp.atomic_max(metrics, 0, wp.float64(1.0))
    wp.atomic_max(metrics, 1, error)


def route_network(*, geometry, levels, predecessors, heads, connected, inflow,
                 surface_forcing, unit_conversion, depth_tolerance, max_iterations, device,
                 diversion_values, diversion_offsets, diversion_priorities, section_points, section_offsets,
                 reach_status, constant_stage, edge_weights, diversion_targets, previous, timestep,
                 storage_weight, max_picard, linearize=False):
    """Evaluate one standalone reach network on a Warp device.

    :param geometry: Reach geometry in ``Reach`` field order.
    :param levels: Independent reach indices in dependency order.
    :param predecessors: Incoming edge lists per reach.
    :param heads: Head per reach.
    :param connected: Integer mask enabling groundwater exchange.
    :param inflow: External inflow per reach.
    :param surface_forcing: Rainfall, runoff and potential evaporation per reach.
    :param unit_conversion: Manning unit conversion.
    :param depth_tolerance: Native maximum depth change.
    :param max_iterations: Native reach iteration limit.
    :param device: Warp CPU or CUDA device.
    :param diversion_values: Native diversion settings in CSR order.
    :param diversion_offsets: Offsets by diverting reach.
    :param diversion_priorities: Native priority for each diversion.
    :param section_points: Station, height and Manning multiplier per table point.
    :param section_offsets: CSR offsets by reach.
    :param reach_status: Per-reach status codes.
    :param constant_stage: Fixed-stage values per reach.
    :param edge_weights: Normal per-edge flow weights in incoming CSR order.
    :param diversion_targets: Receiving reach number for every diversion.
    :param previous: Accepted channel state for transient routing.
    :param timestep: Transient routing interval or None for steady routing.
    :param storage_weight: Temporal kinematic wave weight.
    :param max_picard: Kinematic and surface water iteration limits.
    :param linearize: Also compute independent-head perturbations in bulk by reach.
    :return: Reach hydraulics, diagnostics, connection flows, surface budgets and optional local tangent.
    :raises RuntimeError: If any reach fails to converge.
    """
    router = SFRRouter(geometry=geometry, levels=levels, predecessors=predecessors,
        mapping=np.where(connected, np.arange(len(heads)), -1).astype(np.int32),
        inflow=inflow, surface_forcing=surface_forcing, unit_conversion=unit_conversion,
        depth_tolerance=depth_tolerance, max_iterations=max_iterations, device=device, use_graph=False,
        diversion_values=diversion_values, diversion_offsets=diversion_offsets, diversion_priorities=diversion_priorities,
        section_points=section_points, section_offsets=section_offsets, reach_status=reach_status,
        constant_stage=constant_stage, edge_weights=edge_weights, diversion_targets=diversion_targets,
        storage_weight=1. if storage_weight is None else storage_weight, max_picard=max_picard)
    router.update_channel(previous=previous, timestep=timestep)
    head = wp.array(data=heads, dtype=wp.float64, device=router.device)
    tangent = None
    if linearize:
        cells = wp.zeros(shape=len(heads), dtype=wp.vec4d, device=router.device)
        failed = wp.zeros(shape=1, dtype=wp.int32, device=router.device)
        router.assemble(head=head, cells=cells, failed=failed)
        tangent = cells.numpy()[:, 1].copy()
        if failed.numpy()[0]:
            from DARCY_WARP_PACKAGE.physics.sfr import SFRConvergenceError
            raise SFRConvergenceError('SFR Warp reach or its local head perturbation failed')
    else:
        router.evaluate(head=head)
    errors = router.errors.numpy()
    if np.any(errors):
        from DARCY_WARP_PACKAGE.physics.sfr import SFRConvergenceError
        raise SFRConvergenceError(f"SFR Warp solve failed at reaches {np.flatnonzero(errors).tolist()}")
    return (router.depth.numpy(), router.upstream.numpy(), router.outflow.numpy(), router.exchange.numpy(),
            router.connections.diversion_rates.numpy(), router.connections.edge_rates.numpy(),
            router.diagnostics.numpy(), router.surface.budget.numpy(), tangent)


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
def solve_reach_transient(
    head: wp.float64, reach: ReachHydraulics, length: wp.float64, current_in: wp.float64,
    lateral: wp.float64, old_in: wp.float64, old_out: wp.float64, guess_out: wp.float64,
    timestep: wp.float64, weight: wp.float64, tolerance: wp.float64,
    max_iterations: int, max_picard: int,
) -> KinematicResult:
    """Route a reach with the MF6 kinematic-wave equation.

    :param head: Groundwater head in the receiving cell.
    :param reach: Reach hydraulic geometry and optional tabular section.
    :param length: Reach length.
    :param current_in: Routed and external inflow at the upstream end.
    :param lateral: Volumetric distributed surface input.
    :param old_in: Accepted previous upstream inflow.
    :param old_out: Accepted previous downstream discharge.
    :param guess_out: Current estimate of downstream discharge.
    :param timestep: Length of the groundwater timestep.
    :param weight: Native temporal weighting factor.
    :param tolerance: Native maximum reach depth change.
    :param max_iterations: Maximum Newton discharge iterations.
    :param max_picard: Maximum Picard exchange iterations.
    :return: Depth, outflow, exchange, storage release, residual, failure flag and Courant number.
    """
    zero = wp.float64(0.0)
    half = wp.float64(0.5)
    largest = wp.float64(1.7976931348623157e308)
    dq = wp.float64(0.999) * tolerance
    qtol = wp.float64(2.0) * dq
    failed_inversion = KinematicResult(zero, zero, zero, zero, zero, wp.float64(1.0), zero)
    current_depth = _depth(current_in, reach, tolerance, max_iterations)
    previous_depth_in = _depth(old_in, reach, tolerance, max_iterations)
    if current_depth < zero or previous_depth_in < zero:
        return failed_inversion
    ac = section_terms(current_depth, reach)[0]
    aa = section_terms(previous_depth_in, reach)[0]
    qd = guess_out
    if qd == zero:
        qd = half * (current_in + old_out)
    downstream_depth = _depth(qd, reach, tolerance, max_iterations)
    if downstream_depth < zero:
        return failed_inversion
    depth = half * (current_depth + downstream_depth)
    total = current_in + lateral
    gain = wp.max(_exchange(depth, head, reach), -total)

    courant = _wave_courant(total + gain, reach, length, timestep, tolerance, max_iterations)
    if courant < zero:
        return failed_inversion

    downstream_area_required = courant <= wp.float64(1.0)
    ab = zero
    ad = zero
    if downstream_area_required:
        ad = section_terms(downstream_depth, reach)[0]
        ab = ad
        if qd != old_out:
            old_downstream_depth = _depth(old_out, reach, tolerance, max_iterations)
            if old_downstream_depth < zero:
                return failed_inversion
            ab = section_terms(old_downstream_depth, reach)[0]
    residual = wp.float64(0.0)
    converged = bool(False)
    picard_limit = max_picard
    if reach.bed_factor == zero:
        picard_limit = 1
    for iteration in range(picard_limit):
        previous_depth = depth
        source_density = (lateral + gain) / length
        # Keep the native Newton correction tolerance. Use a tighter flow
        # tolerance so the residual also closes in volumetric units.
        flow_scale = (wp.abs(current_in) + wp.abs(qd) + wp.abs(lateral) + wp.abs(gain)) / length
        continuity_tol = wp.min(qtol, wp.float64(1.0e-12) / length + wp.float64(1.0e-10) * flow_scale)
        discharge_converged = bool(False)
        for step in range(max_iterations):
            residual = kinematic_residual(old_in, old_out, current_in, qd, aa, ab, ac, ad,
                source_density, length, weight, timestep, courant)
            ad_next = ad
            if downstream_area_required:
                shifted_depth = _depth(qd + dq, reach, tolerance, max_iterations)
                if shifted_depth < zero:
                    return failed_inversion
                ad_next = section_terms(shifted_depth, reach)[0]
            residual_next = kinematic_residual(old_in, old_out, current_in, qd + dq, aa, ab, ac, ad_next,
                source_density, length, weight, timestep, courant)
            derivative = (residual_next - residual) / dq
            change = wp.float64(0.0)
            if derivative > zero:
                change = -residual / derivative
            if qd + change < wp.float64(1.0e-30):
                change = -qd
            qd += change
            if downstream_area_required:
                downstream_depth = _depth(qd, reach, tolerance, max_iterations)
                if downstream_depth < zero:
                    return failed_inversion
                ad = section_terms(downstream_depth, reach)[0]
            residual = kinematic_residual(old_in, old_out, current_in, qd, aa, ab, ac, ad,
                source_density, length, weight, timestep, courant)
            if wp.abs(change) < qtol and wp.abs(residual) <= continuity_tol:
                discharge_converged = True
                break
        if not downstream_area_required:
            # The high-Courant continuity and storage equations omit the
            # downstream area. Only the final midpoint depth needs inversion.
            downstream_depth = _depth(qd, reach, tolerance, max_iterations)
            if downstream_depth < zero:
                return failed_inversion
        depth = half * (current_depth + downstream_depth)
        next_gain = wp.max(_exchange(depth, head, reach), -total)
        residual = kinematic_residual(old_in, old_out, current_in, qd, aa, ab, ac, ad,
            (lateral + next_gain) / length, length, weight, timestep, courant)
        depth_converged = reach.bed_factor == zero or wp.abs(depth - previous_depth) <= tolerance
        exchange_converged = wp.abs(next_gain - gain) < qtol
        gain = next_gain
        if not discharge_converged:
            break
        if (discharge_converged and depth_converged and exchange_converged and wp.abs(residual) <= continuity_tol
                and zero <= depth and depth <= largest and zero <= qd and qd <= largest
                and wp.abs(gain) <= largest and zero <= courant and courant <= largest):
            converged = True
            break

    # Report release to the reach as positive. In MF6 6.6.2 the storage
    # output helper reverses sign between branches, and its DONE is undefined.
    storage = kinematic_storage(aa, ab, ac, ad, length, timestep, courant)
    if courant <= wp.float64(1.0):
        storage = -storage
    failed = wp.float64(1.0)
    if converged and wp.abs(storage) <= largest:
        failed = zero
    return KinematicResult(depth, qd, gain, storage, residual * length, failed, courant)


@wp.kernel(enable_backward=False)
def _sample_reach(properties: ReachHydraulics, length: wp.float64, head: wp.float64,
                  upstream: wp.float64, lateral: wp.float64, timestep: wp.float64,
                  old_in: wp.float64, old_out: wp.float64, weight: wp.float64,
                  tolerance: wp.float64, max_iterations: int, max_picard: int,
                  result: wp.array(dtype=KinematicResult)):
    """Evaluate a tabular reach's section loops for the host endpoint audit.

    :param properties: Native reach hydraulics.
    :param length: Reach length.
    :param head: Groundwater head.
    :param upstream: Upstream and external volumetric inflow.
    :param lateral: Distributed surface input.
    :param timestep: Routing timestep or zero for steady flow.
    :param old_in: Accepted previous upstream flow.
    :param old_out: Accepted previous downstream flow.
    :param weight: Native kinematic temporal weight.
    :param tolerance: Native reach depth tolerance.
    :param max_iterations: Maximum native Newton iterations.
    :param max_picard: Maximum native exchange iterations.
    :param result: Single output record with depth, flux, storage and convergence flag.
    :return: None.
    """
    zero = wp.float64(0.0)
    if timestep > zero:
        result[0] = solve_reach_transient(head, properties, length, upstream, lateral,
            old_in, old_out, old_out, timestep, weight, tolerance, max_iterations, max_picard)
    else:
        solution = solve_reach_steady(head, properties, upstream + lateral,
            upstream + wp.float64(0.5) * lateral, tolerance, max_iterations)
        result[0] = KinematicResult(solution[0], solution[1], solution[2], zero, zero, solution[3], zero)


def sample_tabular_reach(*, properties, length, head, upstream, lateral, timestep,
                         old_in, old_out, weight, tolerance, max_iterations, max_picard):
    """Solve one tabular reach using the compiled FP64 CPU geometry routines.

    :param properties: Native reach hydraulics.
    :param length: Reach length.
    :param head: Groundwater head.
    :param upstream: Upstream and external volumetric inflow.
    :param lateral: Distributed surface input.
    :param timestep: Routing timestep or zero for steady flow.
    :param old_in: Accepted previous upstream flow.
    :param old_out: Accepted previous downstream flow.
    :param weight: Native kinematic temporal weight.
    :param tolerance: Native reach depth tolerance.
    :param max_iterations: Maximum native Newton iterations.
    :param max_picard: Maximum native exchange iterations.
    :return: Individual reach depths, fluxes and storage terms.
    :raises RuntimeError: If the reach solution does not converge.
    """
    from DARCY_WARP_PACKAGE.physics.sfr import ReachResult, SFRConvergenceError

    result = wp.empty(shape=1, dtype=KinematicResult, device='cpu')
    wp.launch(kernel=_sample_reach, dim=1, inputs=[properties, length, head, upstream, lateral,
        timestep, old_in, old_out, weight, tolerance, max_iterations, max_picard], outputs=[result], device='cpu')
    depth, outflow, exchange, storage, residual, failed, courant = result.numpy()[0]
    if failed or not np.isfinite(result.numpy()).all():
        raise SFRConvergenceError('SFR tabular reach iteration failed')
    return ReachResult(depth=depth, outflow=outflow, exchange=exchange, storage=storage,
                       kinematic_residual=residual, courant=courant)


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
