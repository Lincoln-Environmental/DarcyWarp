# SPDX-License-Identifier: AGPL-3.0-or-later
"""FP64 Warp counterpart of physics.sfr.

The scalar equations are translated from USGS MF6 6.6.2 (CC0-1.0)
and legacy MODFLOW-2005 SFR2. See docs/SFR_PORT.md.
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
def _discharge(depth: wp.float64, coefficient: wp.float64) -> wp.float64:
    """Evaluate the one-point Manning discharge with channel smoothing.

    :param depth: Midpoint depth.
    :param coefficient: Manning coefficient including width and unit conversion.
    :return: Volumetric discharge.
    """
    return _smooth(depth) * coefficient * depth ** (wp.float64(5.0) / wp.float64(3.0))


@wp.func
def solve_rectangular_steady(
    head: wp.float64, top: wp.float64, thickness: wp.float64,
    conductance: wp.float64, coefficient: wp.float64, total: wp.float64,
    midpoint: wp.float64, tolerance: wp.float64, max_iterations: int,
) -> wp.vec4d:
    """Translate the MF6 6.6.2 hybrid iteration in ``sfr_calc_steady``.

    :param head: Groundwater head.
    :param top: Streambed surface.
    :param thickness: Streambed thickness.
    :param conductance: Fully wet conductance, or zero when exchange is disabled.
    :param coefficient: Manning coefficient including width and unit conversion.
    :param total: Downstream surface-water supply before exchange.
    :param midpoint: Midpoint streamflow before exchange.
    :param tolerance: MF6 maximum reach depth change.
    :param max_iterations: Reach iteration limit.
    :return: Depth, downstream discharge, aquifer-to-stream exchange and failure flag.
    """
    zero = wp.float64(0.0)
    half = wp.float64(0.5)
    tiny = wp.float64(1.0e-30)
    initial = _depth(midpoint, coefficient)
    if conductance == zero or (head <= top and (initial == zero or total < tiny)):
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
    upper_loss = wp.min(-_exchange(upper, head, top, thickness, conductance), total)
    lower_residual = -_depth(midpoint, coefficient)
    upper_depth = _depth(midpoint - half * upper_loss, coefficient)
    if upper_depth > tiny and upper - upper_depth < tiny:
        upper = upper_depth

    depth = half * (lower + upper)
    previous_change = wp.float64(0.0)
    previous_loss = wp.float64(0.0)
    oscillations = int(0)
    exchange_switches = int(0)
    increment = wp.float64(2.0) * wp.float64(0.999) * tolerance
    for iteration in range(max_iterations):
        loss = -_exchange(depth, head, top, thickness, conductance)
        bisect = loss >= total
        next_depth = depth
        change = wp.float64(0.0)
        if not bisect:
            perturbed_depth = depth + increment
            perturbed_loss = -_exchange(perturbed_depth, head, top, thickness, conductance)
            residual = midpoint - half * loss - _discharge(depth, coefficient)
            perturbed_residual = midpoint - half * perturbed_loss - _discharge(perturbed_depth, coefficient)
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

        next_loss = -_exchange(next_depth, head, top, thickness, conductance)
        if next_loss > total:
            next_loss = total
            if loss < total and wp.abs(upper - lower) < tolerance * wp.float64(1.0e-6):
                next_depth = _depth(midpoint - half * next_loss, coefficient)
        hydraulic_depth = _depth(midpoint - half * next_loss, coefficient)
        error = wp.abs(change)
        if bisect:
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


@wp.struct
class ReachConnections:
    """Sparse ordinary and diversion connections with per-edge discharges."""

    offsets: wp.array(dtype=wp.int32)
    parents: wp.array(dtype=wp.int32)
    fractions: wp.array(dtype=wp.float64)
    diversion_indices: wp.array(dtype=wp.int32)
    diversion_offsets: wp.array(dtype=wp.int32)
    diversion_priorities: wp.array(dtype=wp.int32)
    diversion_values: wp.array(dtype=wp.float64)
    diversion_rates: wp.array(dtype=wp.float64)
    remaining: wp.array(dtype=wp.float64)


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
def _reach_solution(i: int, head: wp.float64, geometry: wp.array2d(dtype=wp.float64),
                    connected: bool, upstream: wp.float64, lateral: wp.float64,
                    unit_conversion: wp.float64, tolerance: wp.float64,
                    max_iterations: int, channel: ChannelData) -> wp.vec4d:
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
    :return: Depth, downstream discharge, aquifer exchange and failure flag.
    """
    zero = wp.float64(0.0)
    length = geometry[i, 0]
    width = geometry[i, 1]
    top = geometry[i, 2]
    thickness = geometry[i, 3]
    coefficient = unit_conversion * width * wp.sqrt(geometry[i, 5]) / geometry[i, 6]
    conductance = zero
    if connected:
        conductance = geometry[i, 4] * length * width / thickness
    if channel.dt[0] == zero:
        return solve_rectangular_steady(head, top, thickness, conductance, coefficient, upstream + lateral,
            upstream + wp.float64(0.5) * lateral, tolerance, max_iterations)
    result = solve_rectangular_transient(head, top, thickness, conductance, coefficient, width, length,
        upstream, lateral, channel.upstream[i], channel.downstream[i], channel.downstream[i], channel.dt[0],
        channel.weight, tolerance, max_iterations, channel.max_picard)
    return wp.vec4d(result[0], result[1], result[2], result[5])


@wp.func
def _route_reach(
    i: int,
    geometry: wp.array2d(dtype=wp.float64),
    connections: ReachConnections,
    heads: wp.array(dtype=wp.float64),
    cells: wp.array(dtype=wp.int32),
    inflow: wp.array(dtype=wp.float64),
    lateral: wp.array(dtype=wp.float64),
    unit_conversion: wp.float64,
    depth_tolerance: wp.float64,
    max_iterations: int,
    channel: ChannelData,
    depths: wp.array(dtype=wp.float64),
    upstream: wp.array(dtype=wp.float64),
    outflow: wp.array(dtype=wp.float64),
    exchange: wp.array(dtype=wp.float64),
    errors: wp.array(dtype=wp.int32),
):
    """Gather upstream discharge and write one reach's hydraulic solution.

    :param i: Reach to solve.
    :param geometry: Per-reach hydraulic coefficients.
    :param connections: Incoming CSR edges and diversion allocation state.
    :param heads: Groundwater heads in solver order.
    :param cells: Groundwater cell indices, with -1 disabling exchange.
    :param inflow: External inflow per reach.
    :param lateral: Distributed inflow per reach.
    :param unit_conversion: Manning unit conversion.
    :param depth_tolerance: Maximum reach depth change.
    :param max_iterations: Native iteration cap.
    :param channel: Previous accepted endpoint discharges and timestep.
    :param depths: Output midpoint depth.
    :param upstream: Output upstream flow including external inflow.
    :param outflow: Output downstream flow.
    :param exchange: Output aquifer-to-stream flow.
    :param errors: Output convergence flags.
    :return: None.
    """
    qu = inflow[i]
    for j in range(connections.offsets[i], connections.offsets[i + 1]):
        diversion = connections.diversion_indices[j]
        if diversion >= 0:
            qu += connections.diversion_rates[diversion]
        else:
            qu += connections.remaining[connections.parents[j]] * connections.fractions[j]
    upstream[i] = qu
    cell = cells[i]
    head = geometry[i, 2]
    if cell >= 0:
        head = heads[cell]
    actual_lateral = wp.max(lateral[i], -qu)
    result = _reach_solution(i, head, geometry, cell >= 0, qu, actual_lateral, unit_conversion,
                             depth_tolerance, max_iterations, channel)
    depths[i] = result[0]
    outflow[i] = result[1]
    exchange[i] = result[2]
    errors[i] = int(result[3])
    remaining = result[1]
    for j in range(connections.diversion_offsets[i], connections.diversion_offsets[i + 1]):
        rate = diversion_flow(remaining, connections.diversion_values[j], connections.diversion_priorities[j])
        connections.diversion_rates[j] = rate
        remaining -= rate
    connections.remaining[i] = remaining


@wp.kernel
def _steady_group(
    reaches: wp.array(dtype=wp.int32), serial: int,
    geometry: wp.array2d(dtype=wp.float64), connections: ReachConnections,
    heads: wp.array(dtype=wp.float64), cells: wp.array(dtype=wp.int32),
    inflow: wp.array(dtype=wp.float64), lateral: wp.array(dtype=wp.float64),
    unit_conversion: wp.float64, depth_tolerance: wp.float64, max_iterations: int, channel: ChannelData,
    depths: wp.array(dtype=wp.float64), upstream: wp.array(dtype=wp.float64),
    outflow: wp.array(dtype=wp.float64), exchange: wp.array(dtype=wp.float64),
    errors: wp.array(dtype=wp.int32),
):
    """Launch an independent level or consecutive single-reach levels.

    :param reaches: Ordered reach indices in the group.
    :param serial: Number of successive reaches per lane.
    :param geometry: Per-reach hydraulic coefficients.
    :param connections: Incoming CSR edges and diversion allocation state.
    :param heads: Groundwater heads in solver order.
    :param cells: Groundwater cell indices, with -1 disabling exchange.
    :param inflow: External inflow per reach.
    :param lateral: Distributed inflow per reach.
    :param unit_conversion: Manning unit conversion.
    :param depth_tolerance: Maximum reach depth change.
    :param max_iterations: Native iteration cap.
    :param channel: Previous accepted endpoint discharges and timestep.
    :param depths: Output midpoint depth.
    :param upstream: Output upstream flow including external inflow.
    :param outflow: Output downstream flow.
    :param exchange: Output aquifer-to-stream flow.
    :param errors: Output convergence flags.
    :return: None.
    """
    start = wp.tid() * serial
    for index in range(start, start + serial):
        _route_reach(reaches[index], geometry, connections, heads, cells, inflow,
                     lateral, unit_conversion, depth_tolerance, max_iterations, channel, depths, upstream,
                     outflow, exchange, errors)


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


@wp.kernel
def _scatter_exchange(
    mapping: wp.array(dtype=wp.int32), geometry: wp.array2d(dtype=wp.float64),
    heads: wp.array(dtype=wp.float64), upstream: wp.array(dtype=wp.float64),
    lateral: wp.array(dtype=wp.float64), exchange: wp.array(dtype=wp.float64),
    errors: wp.array(dtype=wp.int32), unit_conversion: wp.float64,
    tolerance: wp.float64, max_iterations: int, channel: ChannelData, cells: wp.array(dtype=wp.vec4d),
    failed: wp.array(dtype=wp.int32),
):
    """Accumulate routed fluxes and native local perturbations by GWF cell.

    :param mapping: Flat owning groundwater cell per reach, or -1.
    :param geometry: Reach hydraulic geometry.
    :param heads: Current groundwater head per reach.
    :param upstream: Routed total end inflows.
    :param lateral: Distributed reach inflows.
    :param exchange: Unperturbed aquifer-to-stream exchange.
    :param errors: Reach convergence flags.
    :param unit_conversion: Manning unit conversion.
    :param tolerance: Native maximum reach depth change.
    :param max_iterations: Native reach iteration limit.
    :param channel: Previous accepted endpoint discharges and timestep.
    :param cells: Cell flux, tangent, inflow and outflow accumulator.
    :param failed: Global reach failure flag.
    :return: None.
    """
    i = wp.tid()
    if errors[i] != 0:
        wp.atomic_max(failed, 0, 1)
        return
    cell = mapping[i]
    if cell < 0:
        return
    if geometry[i, 4] == wp.float64(0.0):
        return
    perturbation = wp.float64(1.0e-4)
    shifted = _reach_solution(i, heads[i] + perturbation, geometry, True, upstream[i], wp.max(lateral[i], -upstream[i]),
                              unit_conversion, tolerance, max_iterations, channel)
    if shifted[3] != wp.float64(0.0):
        wp.atomic_max(failed, 0, 1)
        return
    rate = exchange[i]
    slope = (shifted[2] - rate) / perturbation
    wp.atomic_add(cells, cell, wp.vec4d(rate, slope, wp.max(-rate, wp.float64(0.0)),
                                     wp.max(rate, wp.float64(0.0))))


class SFRRouter:
    """Persistent rectangular reach routing on a Warp CPU or CUDA device."""

    def __init__(self, *, geometry, levels, predecessors, mapping, inflow, lateral,
                 unit_conversion, depth_tolerance, max_iterations, device, use_graph=True,
                 storage_weight=1., max_picard=100, diversion_values, diversion_offsets, diversion_priorities):
        """Upload network geometry, CSR and forcing and allocate routing outputs.

        :param geometry: Reach geometry in ``Reach`` field order.
        :param levels: Independent reach indices in dependency order.
        :param predecessors: Incoming edge lists per reach.
        :param mapping: Owning flat groundwater cells or -1 for disabled exchange.
        :param inflow: External end inflows per reach.
        :param lateral: Distributed inflows per reach.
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
        :return: None.
        """
        self.device = wp.get_device(ident=device)
        self.graph_enabled = bool(use_graph and self.device.is_cuda)
        self.graph = None
        self.count = len(mapping)
        offsets = np.zeros(self.count + 1, dtype=np.int32)
        np.cumsum([len(edges) for edges in predecessors], out=offsets[1:])
        edges = [edge for incoming in predecessors for edge in incoming]
        parents, fractions, diversion_indices = zip(*edges) if edges else ((), (), ())
        self.mapping = wp.array(data=mapping, dtype=wp.int32, device=self.device)
        self.head = wp.zeros(shape=self.count, dtype=wp.float64, device=self.device)
        cells = np.where(np.asarray(mapping) >= 0, np.arange(self.count), -1).astype(np.int32)
        self.inflow = wp.array(data=inflow, dtype=wp.float64, device=self.device)
        self.lateral = wp.array(data=lateral, dtype=wp.float64, device=self.device)
        self.depth = wp.empty(shape=self.count, dtype=wp.float64, device=self.device)
        self.upstream = wp.empty_like(self.depth)
        self.outflow = wp.empty_like(self.depth)
        self.exchange = wp.empty_like(self.depth)
        self.errors = wp.empty(shape=self.count, dtype=wp.int32, device=self.device)
        self.channel = ChannelData()
        self.channel.upstream = wp.zeros_like(self.depth)
        self.channel.downstream = wp.zeros_like(self.depth)
        self.channel.dt = wp.zeros(shape=1, dtype=wp.float64, device=self.device)
        self.channel.weight = storage_weight
        self.channel.max_picard = max_picard
        self.connections = ReachConnections()
        self.connections.offsets = wp.array(data=offsets, dtype=wp.int32, device=self.device)
        self.connections.parents = wp.array(data=np.asarray(parents, dtype=np.int32), dtype=wp.int32, device=self.device)
        self.connections.fractions = wp.array(data=np.asarray(fractions), dtype=wp.float64, device=self.device)
        self.connections.diversion_indices = wp.array(data=np.asarray(diversion_indices, dtype=np.int32), dtype=wp.int32, device=self.device)
        self.connections.diversion_offsets = wp.array(data=diversion_offsets, dtype=wp.int32, device=self.device)
        self.connections.diversion_priorities = wp.array(data=diversion_priorities, dtype=wp.int32, device=self.device)
        self.connections.diversion_values = wp.array(data=diversion_values, dtype=wp.float64, device=self.device)
        self.connections.diversion_rates = wp.empty_like(self.connections.diversion_values)
        self.connections.remaining = wp.empty_like(self.depth)
        self.inputs = [wp.array(data=geometry, dtype=wp.float64, device=self.device),
                       self.connections,
                       self.head, wp.array(data=cells, dtype=wp.int32, device=self.device), self.inflow,
                       self.lateral, unit_conversion, depth_tolerance, max_iterations, self.channel]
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
        self.channel.dt.fill_(value=0.0 if timestep is None else timestep)
        if timestep is not None:
            self.channel.upstream.assign(previous.upstream)
            self.channel.downstream.assign(previous.downstream)

    def _launch(self):
        """Enqueue the routing groups in dependency order.

        :return: None.
        """
        for indices, serial in self.groups:
            wp.launch(kernel=_steady_group, dim=len(indices) // serial,
                      inputs=[indices, serial, *self.inputs], device=self.device,
                      outputs=[self.depth, self.upstream, self.outflow, self.exchange, self.errors])

    def evaluate(self, *, head):
        """Gather and route at the supplied device-resident groundwater heads.

        :param head: Flat groundwater heads on the router device.
        :return: None. Reach arrays remain on the device.
        """
        wp.launch(kernel=_gather_heads, dim=self.count, inputs=[head, self.mapping],
                  outputs=[self.head], device=self.device)
        if not self.graph_enabled:
            self._launch()
            return
        if self.graph is None:
            wp.load_module(device=self.device)
            with wp.ScopedCapture(device=self.device) as capture:
                self._launch()
            self.graph = capture.graph
        wp.capture_launch(graph=self.graph)

    def assemble(self, *, head, cells, failed):
        """Route the network and add exchange to its coupled groundwater rows.

        :param head: Current or trial groundwater heads on the device.
        :param cells: Shared per-cell boundary flux and derivative accumulator.
        :param failed: Shared convergence failure flag.
        :return: None.
        """
        self.evaluate(head=head)
        wp.launch(kernel=_scatter_exchange, dim=self.count, device=self.device,
            inputs=[self.mapping, self.inputs[0], self.head, self.upstream, self.lateral,
                    self.exchange, self.errors, *self.inputs[-4:], cells, failed])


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


def route_steady(*, geometry, levels, predecessors, heads, connected, inflow,
                 lateral, unit_conversion, depth_tolerance, max_iterations, device,
                 diversion_values, diversion_offsets, diversion_priorities):
    """Evaluate one standalone reach network on a Warp device.

    :param geometry: Reach geometry in ``Reach`` field order.
    :param levels: Independent reach indices in dependency order.
    :param predecessors: Incoming edge lists per reach.
    :param heads: Head per reach.
    :param connected: Integer mask enabling groundwater exchange.
    :param inflow: External inflow per reach.
    :param lateral: Distributed inflow per reach.
    :param unit_conversion: Manning unit conversion.
    :param depth_tolerance: Native maximum depth change.
    :param max_iterations: Native reach iteration limit.
    :param device: Warp CPU or CUDA device.
    :param diversion_values: Native diversion settings in CSR order.
    :param diversion_offsets: Offsets by diverting reach.
    :param diversion_priorities: Native priority for each diversion.
    :return: Depth, upstream flow, outflow, outward groundwater exchange and diversion flows.
    :raises RuntimeError: If any reach fails to converge.
    """
    router = SFRRouter(geometry=geometry, levels=levels, predecessors=predecessors,
        mapping=np.where(connected, np.arange(len(heads)), -1).astype(np.int32),
        inflow=inflow, lateral=lateral, unit_conversion=unit_conversion,
        depth_tolerance=depth_tolerance, max_iterations=max_iterations, device=device, use_graph=False,
        diversion_values=diversion_values, diversion_offsets=diversion_offsets, diversion_priorities=diversion_priorities)
    router.evaluate(head=wp.array(data=heads, dtype=wp.float64, device=router.device))
    errors = router.errors.numpy()
    if np.any(errors):
        raise RuntimeError(f"SFR Warp steady solve failed at reaches {np.flatnonzero(errors).tolist()}")
    return (router.depth.numpy(), router.upstream.numpy(), router.outflow.numpy(), router.exchange.numpy(),
            router.connections.diversion_rates.numpy())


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


KinematicResult = wp.types.vector(length=6, dtype=wp.float64)


@wp.func
def solve_rectangular_transient(
    head: wp.float64, top: wp.float64, thickness: wp.float64, conductance: wp.float64,
    coefficient: wp.float64, width: wp.float64, length: wp.float64, current_in: wp.float64,
    lateral: wp.float64, old_in: wp.float64, old_out: wp.float64, guess_out: wp.float64,
    timestep: wp.float64, weight: wp.float64, tolerance: wp.float64,
    max_iterations: int, max_picard: int,
) -> KinematicResult:
    """Route a rectangular reach with the MF6 kinematic-wave equation.

    :param head: Groundwater head in the receiving cell.
    :param top: Streambed surface.
    :param thickness: Streambed thickness.
    :param conductance: Fully wet conductance, or zero for disconnected cells.
    :param coefficient: Rectangular Manning coefficient.
    :param width: Channel width.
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
    :return: Depth, outflow, exchange, storage release rate, residual and failure flag.
    """
    zero = wp.float64(0.0)
    half = wp.float64(0.5)
    dq = wp.float64(0.999) * tolerance
    qtol = wp.float64(2.0) * dq
    ac = _depth(current_in, coefficient) * width
    aa = _depth(old_in, coefficient) * width
    ab = _depth(old_out, coefficient) * width
    qd = guess_out
    if qd == zero:
        qd = half * (current_in + old_out)
    ad = _depth(qd, coefficient) * width
    depth = half * (ac + ad) / width
    total = current_in + lateral
    gain = wp.max(_exchange(depth, head, top, thickness, conductance), -total)

    final_discharge = total + gain
    courant = wp.float64(0.0)
    if final_discharge > zero:
        area = width * _depth(final_discharge, coefficient)
        perturbed_area = width * _depth(final_discharge + dq, coefficient)
        if perturbed_area > area:
            courant = dq / (perturbed_area - area) * timestep / length

    residual = wp.float64(0.0)
    failed = wp.float64(0.0)
    picard_limit = max_picard
    if conductance == zero:
        picard_limit = 1
    for iteration in range(picard_limit):
        source_density = (lateral + gain) / length
        failed = wp.float64(1.0)
        for step in range(max_iterations):
            residual = kinematic_residual(old_in, old_out, current_in, qd, aa, ab, ac, ad,
                source_density, length, weight, timestep, courant)
            ad_next = _depth(qd + dq, coefficient) * width
            residual_next = kinematic_residual(old_in, old_out, current_in, qd + dq, aa, ab, ac, ad_next,
                source_density, length, weight, timestep, courant)
            derivative = (residual_next - residual) / dq
            change = wp.float64(0.0)
            if derivative > zero:
                change = -residual / derivative
            if qd + change < wp.float64(1.0e-30):
                change = -qd
            qd += change
            ad = _depth(qd, coefficient) * width
            residual = kinematic_residual(old_in, old_out, current_in, qd, aa, ab, ac, ad,
                source_density, length, weight, timestep, courant)
            if wp.abs(change) < qtol and (wp.abs(residual) < qtol or (qd == zero and residual >= zero)):
                failed = zero
                break
        depth = half * (ac + ad) / width
        next_gain = wp.max(_exchange(depth, head, top, thickness, conductance), -total)
        if wp.abs(next_gain - gain) <= qtol:
            break
        if iteration < picard_limit - 1:
            gain = next_gain

    # Report release to the reach as positive. In MF6 6.6.2 the storage
    # output helper reverses sign between branches, and its DONE is undefined.
    storage = kinematic_storage(aa, ab, ac, ad, length, timestep, courant)
    if courant <= wp.float64(1.0):
        storage = -storage
    return KinematicResult(depth, qd, gain, storage, residual * length, failed)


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
