# SPDX-License-Identifier: AGPL-3.0-or-later
"""Experimental MF6 6.6.2 rectangular SFR equation port.

Adapted from USGS MODFLOW 6.6.2 (CC0-1.0), gwf-sfr.f90,
submodules/gwf-sfr-steady.f90 and ModelUtilities/GwfSfrCommon.f90.
Legacy SFR2 infiltration equations are from MODFLOW-2005 gwf2sfr7.f.
See docs/SFR_PORT.md for the source map, restrictions and verification status.

All flows are volumes/time. Exchange is positive from aquifer to stream,
i.e. outward-positive in DarcyWarp. The corresponding groundwater RHS
is its negative. This module does not change the native NPF/STO operator.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Reach:
    """Wide rectangular reach geometry (the MF6 one-point cross section).

    :param length: Reach length [L].
    :param width: Constant channel width [L].
    :param bed_top: Top elevation of streambed [L].
    :param bed_thickness: Streambed thickness [L].
    :param bed_k: Streambed hydraulic conductivity [L/T].
    :param slope: Positive longitudinal bed slope.
    :param manning_n: Positive Manning roughness.
    :param cell: Zero-based groundwater cell tuple, or None for no exchange.
    """
    length: float
    width: float
    bed_top: float
    bed_thickness: float
    bed_k: float
    slope: float
    manning_n: float
    cell: tuple[int, ...] | None = None

    def __post_init__(self):
        values = (self.length, self.width, self.bed_top, self.bed_thickness,
                  self.bed_k, self.slope, self.manning_n)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Reach geometry must be finite")
        if min(self.length, self.width, self.bed_thickness,
               self.slope, self.manning_n) <= 0.0 or self.bed_k < 0.0:
            raise ValueError("Invalid rectangular reach geometry")
        if self.cell is not None:
            if not isinstance(self.cell, tuple) or len(self.cell) not in (2, 3):
                raise ValueError("Use a 2D or 3D zero-based cell tuple")
            for index in self.cell:
                if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) or index < 0:
                    raise ValueError("Invalid groundwater cell index")


def channel_smoothing(depth: float) -> float:
    """Port of MF6 sChSmooth (SmoothingFunctions.f90).

    :param depth: Stream depth [L] in model length units.
    :return: Wetting multiplier.
    """
    if depth <= 0.0:
        return 0.0
    if depth > 1.0e-5 - 1.0e-14:
        return 1.0
    x = depth / 1.0e-5
    return 2.0 * x - x * x


def manning_depth(flow: float, reach: Reach, unit_conversion: float = 1.0) -> float:
    """Port of sfr_calc_reach_depth for a one-point cross section.

    :param flow: Volumetric channel discharge.
    :param reach: Wide rectangular reach.
    :param unit_conversion: MF6 Manning length/time conversion factor.
    :return: Normal depth [L], without wetting smoothing as in MF6.
    """
    if flow <= 0.0:
        return 0.0
    coefficient = unit_conversion * reach.width * math.sqrt(reach.slope) / reach.manning_n
    return (flow / coefficient) ** 0.6


def manning_flow(depth: float, reach: Reach, unit_conversion: float = 1.0) -> float:
    """Port of sfr_calc_qman for a one-point cross section.

    :param depth: Stream depth.
    :param reach: Wide rectangular reach.
    :param unit_conversion: MF6 Manning length/time conversion factor.
    :return: Smoothed volumetric channel discharge.
    """
    if depth <= 0.0:
        return 0.0
    coefficient = unit_conversion * reach.width * math.sqrt(reach.slope) / reach.manning_n
    return channel_smoothing(depth) * coefficient * depth ** (5.0 / 3.0)


def groundwater_exchange(depth: float, head: float, reach: Reach, *, connected: bool = True) -> float:
    """Port of sfr_calc_qgwf/sfr_calc_cond for a one-point cross section.

    :param depth: Stream depth.
    :param head: Groundwater head.
    :param reach: Reach geometry.
    :param connected: True only for an active, non-CHD receiving cell.
    :return: Exchange [L3/T], positive into the stream, before supply limitation.
    """
    if not connected or reach.bed_k == 0.0:
        return 0.0
    conductance = reach.bed_k * reach.length * reach.width / reach.bed_thickness
    bottom = reach.bed_top - reach.bed_thickness
    stage = reach.bed_top + depth
    return channel_smoothing(depth) * conductance * (max(head, bottom) - stage)


@dataclass(frozen=True)
class ReachResult:
    """Steady single-reach solution; exchange is aquifer-to-stream positive."""
    depth: float
    outflow: float
    exchange: float
    storage: float = 0.0
    kinematic_residual: float = 0.0


def solve_steady_reach(reach: Reach, *, upstream: float, lateral: float,
                       head: float, connected: bool = True,
                       unit_conversion: float = 1.0,
                       depth_tolerance: float = 1.0e-10,
                       max_iterations: int = 128) -> ReachResult:
    """Solve the rectangular steady MF6 midpoint equations at fixed GWF head.

    :param reach: Reach geometry.
    :param upstream: Total upstream and external end inflow [L3/T].
    :param lateral: Distributed input after supply-limited runoff adjustment [L3/T].
    :param head: Fixed groundwater head for this routing evaluation.
    :param connected: Whether groundwater exchange is enabled.
    :param unit_conversion: MF6 Manning conversion factor.
    :param depth_tolerance: Maximum reach depth change [L].
    :param max_iterations: Reach iteration limit.
    :return: Depth, outflow and exchange.
    :raises ValueError: If forcing or numerical controls are invalid.
    :raises RuntimeError: If the native reach iteration fails to converge.
    """
    if not all(math.isfinite(value) for value in
               (upstream, lateral, head, unit_conversion, depth_tolerance)):
        raise ValueError("Non-finite SFR input")
    if upstream < 0.0 or upstream + lateral < 0.0 or unit_conversion <= 0.0 or depth_tolerance <= 0.0:
        raise ValueError("Invalid SFR forcing or numerical control")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    total = upstream + lateral
    midpoint = upstream + 0.5 * lateral
    conductance = reach.bed_k * reach.length * reach.width / reach.bed_thickness if connected else 0.0
    coefficient = unit_conversion * reach.width * math.sqrt(reach.slope) / reach.manning_n
    from DARCY_WARP_PACKAGE.physics.sfr_kernels import solve_rectangular_steady
    from warp import float64

    depth, outflow, exchange, failed = solve_rectangular_steady(
        head=float64(head), top=float64(reach.bed_top), thickness=float64(reach.bed_thickness),
        conductance=float64(conductance), coefficient=float64(coefficient), total=float64(total),
        midpoint=float64(midpoint), tolerance=float64(depth_tolerance), max_iterations=max_iterations)
    if float(failed):
        raise RuntimeError("SFR steady depth iteration failed")
    return ReachResult(depth=float(depth), outflow=float(outflow), exchange=float(exchange))


def solve_transient_reach(*, reach, upstream, lateral, head, connected, old_in, old_out,
                          dt, weight, unit_conversion, depth_tolerance, max_iterations, max_picard):
    """Evaluate one transient reach using accepted endpoint flows.

    :param reach: Reach geometry.
    :param upstream: Routed and external upstream flow [L3/T].
    :param lateral: Distributed surface inflow [L3/T].
    :param head: Groundwater trial or accepted head.
    :param connected: Whether to calculate aquifer exchange.
    :param old_in: Accepted upstream flow for the previous timestep.
    :param old_out: Accepted downstream flow for the previous timestep.
    :param dt: Timestep length.
    :param weight: Native numerical storage weight.
    :param unit_conversion: Manning conversion factor.
    :param depth_tolerance: Native maximum reach depth change.
    :param max_iterations: Native Newton iteration limit.
    :param max_picard: Native Picard iteration limit.
    :return: Reach depth, downstream flow, exchange and storage.
    :raises RuntimeError: If the kinematic reach equations fail to converge.
    """
    from DARCY_WARP_PACKAGE.physics.sfr_kernels import solve_rectangular_transient
    from warp import float64

    conductance = reach.bed_k * reach.length * reach.width / reach.bed_thickness if connected else 0.0
    coefficient = unit_conversion * reach.width * math.sqrt(reach.slope) / reach.manning_n
    solved = solve_rectangular_transient(head=float64(head), top=float64(reach.bed_top),
        thickness=float64(reach.bed_thickness), conductance=float64(conductance),
        coefficient=float64(coefficient), width=float64(reach.width), length=float64(reach.length),
        current_in=float64(upstream), lateral=float64(lateral), old_in=float64(old_in), old_out=float64(old_out),
        guess_out=float64(old_out), timestep=float64(dt), weight=float64(weight), tolerance=float64(depth_tolerance),
        max_iterations=max_iterations, max_picard=max_picard)
    depth, outflow, exchange, storage, residual, failed = map(float, solved)
    if failed:
        raise RuntimeError('SFR transient reach iteration failed')
    return ReachResult(depth=depth, outflow=outflow, exchange=exchange,
                       storage=storage, kinematic_residual=residual)


def kinematic_residual(qa, qb, qc, qd, aa, ab, ac, ad, qsrc, length, weight, dt, courant):
    """Direct port of GwfSfrCommon.kinematic_residual.

    :param qa: Previous upstream flow.
    :param qb: Previous downstream flow.
    :param qc: Current upstream flow.
    :param qd: Current downstream flow.
    :param aa: Previous upstream area.
    :param ab: Previous downstream area.
    :param ac: Current upstream area.
    :param ad: Current downstream area.
    :param qsrc: Distributed lateral source including leakage [L2/T].
    :param length: Reach length.
    :param weight: Temporal weighting factor.
    :param dt: Groundwater timestep length.
    :param courant: Wave Courant number.
    :return: Kinematic wave residual [L2/T].
    """
    if courant > 1.0:
        return (qd - qc) / length + (ac - aa) / dt - qsrc
    return ((weight * (qd - qc) + (1.0 - weight) * (qb - qa)) / length
            + 0.5 * ((ad - ab) + (ac - aa)) / dt - qsrc)


def kinematic_storage(aa, ab, ac, ad, length, dt, courant):
    """Direct port of GwfSfrCommon.kinematic_storage.

    :param aa: Previous upstream area.
    :param ab: Previous downstream area.
    :param ac: Current upstream area.
    :param ad: Current downstream area.
    :param length: Reach length.
    :param dt: Groundwater timestep length.
    :param courant: Wave Courant number.
    :return: Native MF6 storage term [L3/T], retaining its branch-specific sign.
    """
    if courant > 1.0:
        return (aa - ac) * length / dt
    return 0.5 * ((ac + ad) - (aa + ab)) * length / dt


def sfr2_unsat_bottom_flow(depth, bed_k, unsat_k, wet_perimeter, bed_thickness,
                           max_area, length, flow_check, wave_counts, max_waves,
                           ntrail, old_bottom_flow, near_zero):
    """Port of legacy CALCUNSATFLOBOT, not an unsaturated routing solver.

    :param depth: Stream depth.
    :param bed_k: Effective streambed conductivity.
    :param unsat_k: Saturated vertical conductivity beneath stream.
    :param wet_perimeter: Wetted perimeter.
    :param bed_thickness: Streambed thickness.
    :param max_area: Maximum infiltration area.
    :param length: Reach length.
    :param flow_check: Native flow-change tolerance.
    :param wave_counts: Number of waves in each unsaturated column.
    :param max_waves: Allocated maximum wave count.
    :param ntrail: Native number of trailing-wave increments.
    :param old_bottom_flow: Previously calculated bed-bottom flow.
    :param near_zero: Native NEARZERO threshold.
    :return: Streambed-bottom flow before wave propagation [L3/T].
    """
    area = wet_perimeter * length
    flow = min(bed_k * (1.0 + depth / bed_thickness) * area, unsat_k * max_area)
    if abs(flow) > 1.0e-30:
        if abs((flow - old_bottom_flow) / area) <= flow_check:
            flow = old_bottom_flow
        for count in wave_counts:
            if count > max_waves - (2 * ntrail + 1):
                flow = 0.0
    if flow - flow_check < near_zero:
        flow = 0.0
    return flow


def sfr2_rectangular_infiltration(depth, bed_k, unsat_k, bed_thickness,
                                  wet_perimeter, length, flow, bottom_flow):
    """Port of CALC_UNSAT_INFIL ICALC=1 seepage calculation.

    :param depth: Stream depth.
    :param bed_k: Effective streambed conductivity.
    :param unsat_k: Saturated vertical conductivity beneath stream.
    :param bed_thickness: Streambed thickness.
    :param wet_perimeter: Wetted perimeter.
    :param length: Reach length.
    :param flow: Available stream discharge.
    :param bottom_flow: Result of sfr2_unsat_bottom_flow.
    :return: Unsaturated-column surface flux [L/T], not aquifer recharge.
    """
    if bottom_flow <= 0.0 or flow <= 0.0:
        return 0.0
    area = wet_perimeter * length
    if area <= 0.0:
        raise ValueError("Positive wetted area required")
    if unsat_k <= bed_k:
        seepage = unsat_k
    else:
        seepage = bed_k * (1.0 + depth / bed_thickness)
    return min(seepage, flow / area)


@dataclass(frozen=True)
class NetworkResult:
    """Reach results and signed volumetric groundwater source grid."""
    depth: np.ndarray
    stage: np.ndarray
    upstream: np.ndarray
    outflow: np.ndarray
    exchange: np.ndarray
    outlet: np.ndarray
    groundwater_rhs: np.ndarray
    storage: np.ndarray
    storage_volume: np.ndarray
    kinematic_residual: np.ndarray
    diversion: np.ndarray
    lateral: np.ndarray


@dataclass(frozen=True, eq=False)
class ChannelState:
    """Accepted kinematic-wave endpoint discharge arrays in reach order.

    :param upstream: Previous discharge at the upstream end [L3/T].
    :param downstream: Previous discharge at the downstream end [L3/T].
    """

    upstream: np.ndarray
    downstream: np.ndarray

    def __post_init__(self):
        """Own the arrays so trial evaluations cannot modify accepted state.

        :return: None.
        :raises ValueError: If endpoint discharges are invalid.
        """
        for name in ('upstream', 'downstream'):
            values = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if values.ndim != 1 or not np.all(np.isfinite(values) & (values >= 0.0)):
                raise ValueError('SFR accepted endpoint flows must be finite nonnegative vectors')
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        if self.upstream.shape != self.downstream.shape:
            raise ValueError('SFR accepted endpoint flow sizes differ')


class SFRNetwork:
    """Fixed directed acyclic rectangular network at prescribed GWF heads.

    :param reaches: Reach geometries in zero-based reach order.
    :param connections: (source, destination, fraction) directed edges.
        Normal fractions leaving a reach must sum to one. Diversions remove
        their allocated flow before these fractions are applied.
    :param diversions: (source, destination, MF6 priority) edges.
    """
    def __init__(self, reaches, connections, *, diversions=()):
        """Validate connectivity and sort reaches in dependency order.

        :param reaches: Reach geometries in zero-based reach order.
        :param connections: Ordinary edges with a fraction of remaining discharge.
        :param diversions: Diversion edges with a native priority name.
        :return: None.
        :raises ValueError: If the topology contains invalid edges or a cycle.
        """
        self.reaches = tuple(reaches)
        n = len(self.reaches)
        if n == 0 or any(not isinstance(reach, Reach) for reach in self.reaches):
            raise ValueError("At least one Reach is required")
        self.predecessors = [[] for unused in range(n)]
        successors = [[] for unused in range(n)]
        outgoing = np.zeros(n, dtype=np.float64)
        ordered_diversions = sorted(diversions)
        priorities = {'EXCESS': 1, 'FRACTION': 2, 'THRESHOLD': 3, 'UPTO': 4}
        self.diversions = tuple(ordered_diversions)
        self.diversion_priorities = np.zeros(len(self.diversions), dtype=np.int32)
        self.diversion_offsets = np.zeros(n + 1, dtype=np.int32)
        edges = [(source, destination, fraction, -1) for source, destination, fraction in connections]
        edges.extend((source, destination, 0., index)
                     for index, (source, destination, priority) in enumerate(ordered_diversions))
        for source, destination, fraction, diversion in edges:
            if (not isinstance(source, (int, np.integer))
                    or not isinstance(destination, (int, np.integer))
                    or source < 0 or source >= n or destination < 0 or destination >= n
                    or source == destination):
                raise ValueError("Invalid SFR connection")
            if any(target == destination for target in successors[source]):
                raise ValueError("Duplicate SFR connection")
            if diversion < 0:
                if not math.isfinite(fraction) or fraction < 0.0 or fraction > 1.0:
                    raise ValueError("Invalid SFR split fraction")
                outgoing[source] += fraction
            else:
                priority = str(ordered_diversions[diversion][2]).upper()
                if priority not in priorities:
                    raise ValueError(f"Invalid SFR diversion priority {priority}")
                self.diversion_priorities[diversion] = priorities[priority]
                self.diversion_offsets[source + 1] += 1
            successors[source].append(destination)
            self.predecessors[destination].append((source, float(fraction), diversion))
        for source in {source for source, destination, fraction, diversion in edges if diversion < 0}:
            if not math.isclose(outgoing[source], 1.0, rel_tol=0.0, abs_tol=1.0e-12):
                raise ValueError("Downstream split fractions must sum to one")
        np.cumsum(self.diversion_offsets, out=self.diversion_offsets)
        self.terminal = np.array([not targets for targets in successors], dtype=bool)
        indegree = np.array([len(parents) for parents in self.predecessors], dtype=np.int64)
        level = [int(index) for index in np.flatnonzero(indegree == 0)]
        self.levels = []
        while level:
            self.levels.append(np.asarray(level, dtype=np.int32))
            next_level = []
            for source in level:
                for destination in successors[source]:
                    indegree[destination] -= 1
                    if indegree[destination] == 0:
                        next_level.append(destination)
            level = next_level
        if sum(len(level) for level in self.levels) != n:
            raise ValueError("SFR network contains a directed cycle")
        self.geometry = np.asarray(
            [(r.length, r.width, r.bed_top, r.bed_thickness, r.bed_k,
              r.slope, r.manning_n) for r in self.reaches], dtype=np.float64)

    def groundwater_mapping(self, *, active, fixed):
        """Find the flat, free groundwater cell associated with each reach.

        :param active: Active groundwater mask.
        :param fixed: Prescribed-head groundwater mask.
        :return: Flat cell indices or -1 where exchange is disabled.
        :raises ValueError: If a reach cell lies outside the groundwater grid.
        """
        active = np.asarray(active, dtype=bool)
        fixed = np.asarray(fixed, dtype=bool)
        if active.shape != fixed.shape:
            raise ValueError("Groundwater masks must have a common shape")
        cells = np.full(len(self.reaches), -1, dtype=np.int32)
        for index, reach in enumerate(self.reaches):
            cell = reach.cell
            if cell is None:
                continue
            if len(cell) != active.ndim or any(i >= n for i, n in zip(cell, active.shape, strict=True)):
                raise ValueError("SFR cell outside head grid")
            if active[cell] and not fixed[cell]:
                cells[index] = np.ravel_multi_index(cell, active.shape)
        return cells

    def solve_steady(self, heads, *, inflow, lateral, active=None, fixed=None,
                     unit_conversion=1.0, depth_tolerance=1.0e-10,
                     max_iterations=128, device=None):
        """Route and assemble the aquifer RHS without modifying a GWF solver.

        :param heads: 2D or 3D groundwater head grid.
        :param inflow: Nonnegative external end inflow per reach [L3/T].
        :param lateral: Nonnegative distributed lateral inflow per reach [L3/T].
        :param active: Optional active-cell mask.
        :param fixed: Optional prescribed-head mask; exchange is suppressed.
        :param unit_conversion: MF6 Manning conversion factor.
        :param depth_tolerance: Maximum reach depth change.
        :param max_iterations: Reach iteration limit.
        :param device: None uses the Python reference; 'cpu' or 'cuda:0' uses Warp.
        :return: NetworkResult. groundwater_rhs is positive into the aquifer.
        """
        return self._route(heads=heads, inflow=inflow, lateral=lateral, active=active, fixed=fixed,
                           unit_conversion=unit_conversion, depth_tolerance=depth_tolerance,
                           max_iterations=max_iterations, device=device)

    def _route(self, *, heads, inflow, lateral, active, fixed, unit_conversion, depth_tolerance,
               max_iterations, device=None, previous=None, timestep=None, storage_weight=1., max_picard=100,
               diversion_values=None):
        """Route the reach network with optional previous kinematic state.

        :param heads: 2D or 3D groundwater head grid.
        :param inflow: External end inflow per reach [L3/T].
        :param lateral: Distributed lateral inflow per reach [L3/T].
        :param active: Optional active-cell mask.
        :param fixed: Optional prescribed-head cell mask.
        :param unit_conversion: Manning unit conversion.
        :param depth_tolerance: Maximum reach depth change.
        :param max_iterations: Native reach iteration limit.
        :param device: Optional device for bulk steady evaluation.
        :param previous: Accepted endpoint flows for channel storage.
        :param timestep: Timestep length when channel storage is active.
        :param storage_weight: Kinematic-wave temporal weight.
        :param max_picard: Native Picard iteration limit.
        :param diversion_values: Diversion flow values in network diversion order.
        :return: Per-reach solution and cell-aggregated groundwater RHS.
        :raises ValueError: If forcing, masks or controls are invalid.
        :raises RuntimeError: If a reach fails to converge.
        """
        heads = np.asarray(heads, dtype=np.float64)
        if heads.ndim not in (2, 3):
            raise ValueError("Expected a 2D or 3D head grid")
        n = len(self.reaches)
        inflow = np.asarray(inflow, dtype=np.float64)
        lateral = np.asarray(lateral, dtype=np.float64)
        if (inflow.shape != (n,) or lateral.shape != (n,)
                or not np.all(np.isfinite(inflow)) or not np.all(np.isfinite(lateral))
                or np.any(inflow < 0.0)):
            raise ValueError("Expected finite per-reach rates and nonnegative external inflow")
        if (not math.isfinite(unit_conversion) or unit_conversion <= 0.0
                or not math.isfinite(depth_tolerance) or depth_tolerance <= 0.0
                or isinstance(max_iterations, bool) or not isinstance(max_iterations, int)
                or max_iterations < 1):
            raise ValueError("Invalid routing controls")
        active = np.ones(heads.shape, dtype=bool) if active is None else np.asarray(active, dtype=bool)
        fixed = np.zeros(heads.shape, dtype=bool) if fixed is None else np.asarray(fixed, dtype=bool)
        if active.shape != heads.shape or fixed.shape != heads.shape:
            raise ValueError("Groundwater masks must match head grid")
        cells = self.groundwater_mapping(active=active, fixed=fixed)
        connected = cells >= 0
        reach_heads = np.zeros(n, dtype=np.float64)
        reach_heads[connected] = heads.ravel()[cells[connected]]
        if not np.isfinite(reach_heads).all():
            raise ValueError("Non-finite connected groundwater head")
        storage = np.zeros(n, dtype=np.float64)
        residual = np.zeros_like(storage)
        if diversion_values is None:
            diversion_values = np.zeros(len(self.diversions))
        diversion = np.zeros(len(self.diversions))
        realised_lateral = np.zeros_like(lateral)
        if device is None:
            from DARCY_WARP_PACKAGE.physics.sfr_kernels import diversion_flow
            from warp import float64

            depth = np.zeros(n, dtype=np.float64)
            outflow = np.zeros(n, dtype=np.float64)
            remaining = np.zeros(n, dtype=np.float64)
            exchange = np.zeros(n, dtype=np.float64)
            upstream = inflow.copy()
            for level in self.levels:
                for i in level:
                    for parent, fraction, edge in self.predecessors[i]:
                        upstream[i] += diversion[edge] if edge >= 0 else remaining[parent] * fraction
                    realised_lateral[i] = max(lateral[i], -upstream[i])
                    options = dict(reach=self.reaches[i], upstream=upstream[i], lateral=realised_lateral[i],
                                   head=reach_heads[i], connected=bool(connected[i]),
                                   unit_conversion=unit_conversion, depth_tolerance=depth_tolerance,
                                   max_iterations=max_iterations)
                    if timestep is None:
                        result = solve_steady_reach(**options)
                    else:
                        result = solve_transient_reach(**options, dt=timestep, weight=storage_weight,
                            old_in=previous.upstream[i], old_out=previous.downstream[i], max_picard=max_picard)
                    depth[i] = result.depth
                    outflow[i] = result.outflow
                    remaining[i] = result.outflow
                    for edge in range(self.diversion_offsets[i], self.diversion_offsets[i + 1]):
                        diversion[edge] = float(diversion_flow(supply=float64(remaining[i]),
                            target=float64(diversion_values[edge]), priority=int(self.diversion_priorities[edge])))
                        remaining[i] -= diversion[edge]
                    exchange[i] = result.exchange
                    storage[i] = result.storage
                    residual[i] = result.kinematic_residual
        else:
            from DARCY_WARP_PACKAGE.physics.sfr_kernels import route_steady
            depth, upstream, outflow, exchange, diversion = route_steady(
                geometry=self.geometry, levels=self.levels,
                predecessors=self.predecessors, heads=reach_heads,
                connected=connected, inflow=inflow, lateral=lateral,
                unit_conversion=unit_conversion, depth_tolerance=depth_tolerance,
                max_iterations=max_iterations, device=device, diversion_values=diversion_values,
                diversion_offsets=self.diversion_offsets, diversion_priorities=self.diversion_priorities)
            realised_lateral = np.maximum(lateral, -upstream)
        if not all(np.all(np.isfinite(array)) for array in (depth, upstream, outflow, exchange)):
            raise RuntimeError("Non-finite SFR solution")
        rhs = np.bincount(cells[connected], weights=-exchange[connected], minlength=heads.size).reshape(heads.shape)
        outlet = np.where(self.terminal, outflow, 0.0)
        return NetworkResult(depth=depth, stage=self.geometry[:, 2] + depth, upstream=upstream,
            outflow=outflow, exchange=exchange, outlet=outlet, groundwater_rhs=rhs,
            storage=storage, storage_volume=self.geometry[:, 0] * self.geometry[:, 1] * depth,
            kinematic_residual=residual, diversion=diversion, lateral=realised_lateral)


@dataclass(frozen=True, eq=False)
class SFRPackage:
    """Rectangular channel routing coupled to an NPF groundwater model.

    :param network: Reach geometry and connectivity.
    :param inflow: External inflow per reach [L3/T].
    :param lateral: Positive distributed inflow per reach [L3/T].
    :param unit_conversion: Combined Manning length and time conversion factor.
    :param depth_tolerance: Maximum reach depth change [L].
    :param max_iterations: Maximum native iterations per reach.
    :param use_graph: Capture and replay CUDA routing kernel launches.
    :param diversion_values: Native diversion settings in network diversion order.
    :param storage_weight: Enable channel storage with the specified temporal weight.
    :param initial_stage: Optional initial stage per reach. The default is the bed surface.
    :param max_picard: Native exchange Picard iteration limit.
    :param previous: Accepted state, populated by the groundwater step driver.
    :param timestep: Routing timestep, populated by the groundwater step driver.
    """

    network: SFRNetwork
    inflow: np.ndarray
    lateral: np.ndarray
    unit_conversion: float = 1.0
    depth_tolerance: float = 1.0e-5
    max_iterations: int = 100
    use_graph: bool = True
    diversion_values: np.ndarray | None = None
    storage_weight: float | None = None
    initial_stage: np.ndarray | None = None
    max_picard: int = 100
    previous: ChannelState | None = None
    timestep: float | None = None

    def __post_init__(self):
        """Own forcing arrays and validate controls.

        :return: None.
        :raises ValueError: If forcing or numerical controls are invalid.
        """
        n = len(self.network.reaches)
        for name in ("inflow", "lateral"):
            rates = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if rates.shape != (n,) or not np.isfinite(rates).all() or (name == 'inflow' and np.any(rates < 0.0)):
                raise ValueError(f"Invalid SFR {name} rates for {n} reaches")
            rates.setflags(write=False)
            object.__setattr__(self, name, rates)
        count = len(self.network.diversions)
        values = np.zeros(count) if self.diversion_values is None else np.array(self.diversion_values, dtype=np.float64, copy=True)
        if values.shape != (count,) or not np.all(np.isfinite(values) & (values >= 0.0)):
            raise ValueError(f'SFR requires {count} finite nonnegative diversion settings')
        if np.any(values[self.network.diversion_priorities == 2] > 1.0):
            raise ValueError('SFR FRACTION diversion settings must be between zero and one')
        values.setflags(write=False)
        object.__setattr__(self, 'diversion_values', values)
        if (not math.isfinite(self.unit_conversion) or self.unit_conversion <= 0.0
                or not math.isfinite(self.depth_tolerance) or self.depth_tolerance <= 0.0
                or isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int)
                or self.max_iterations < 1 or not isinstance(self.max_picard, int) or self.max_picard < 1):
            raise ValueError("Invalid routing controls")
        if self.storage_weight is not None and not 0.0 <= self.storage_weight <= 1.0:
            raise ValueError('SFR storage weight must be between zero and one')
        if self.initial_stage is not None:
            stage = np.array(self.initial_stage, dtype=np.float64, copy=True)
            if stage.shape != (n,) or not np.isfinite(stage).all() or np.any(stage < self.network.geometry[:, 2]):
                raise ValueError('SFR initial stages must be finite and at or above the streambed')
            stage.setflags(write=False)
            object.__setattr__(self, 'initial_stage', stage)
        if self.timestep is not None and (self.storage_weight is None or self.previous is None
                or not math.isfinite(self.timestep) or self.timestep <= 0.):
            raise ValueError('SFR transient routing requires storage, a previous state and a positive timestep')
        if self.previous is not None and self.previous.upstream.shape != (n,):
            raise ValueError('SFR accepted state does not match its reach count')

    def initial_state(self):
        """Initialize both endpoint discharges from the specified initial stages.

        :return: Initial immutable channel state.
        """
        geometry = self.network.geometry
        flows = np.zeros(len(geometry))
        if self.initial_stage is not None:
            for i, reach in enumerate(self.network.reaches):
                flows[i] = manning_flow(depth=self.initial_stage[i] - reach.bed_top, reach=reach,
                                        unit_conversion=self.unit_conversion)
        return ChannelState(upstream=flows, downstream=flows)

    def evaluate(self, *, head, active, fixed):
        """Route the complete package at a groundwater trial or endpoint.

        :param head: Groundwater head field.
        :param active: Active-cell mask.
        :param fixed: Prescribed-head mask.
        :return: Individual reach and aggregated groundwater budgets.
        :raises RuntimeError: If a reach fails to converge.
        """
        return self.network._route(heads=head, inflow=self.inflow, lateral=self.lateral,
            active=active, fixed=fixed, unit_conversion=self.unit_conversion,
            depth_tolerance=self.depth_tolerance, max_iterations=self.max_iterations, previous=self.previous,
            timestep=self.timestep, storage_weight=self.storage_weight, max_picard=self.max_picard,
            diversion_values=self.diversion_values)


def sfr_groundwater_terms(*, packages, head, active, fixed):
    """Assemble host verification terms for independently routed packages.

    :param packages: SFR packages for the current timestep.
    :param head: Groundwater head field.
    :param active: Active-cell mask.
    :param fixed: Prescribed-head mask.
    :return: Cell outflow, local slope, gross exchange and individual reach rates.
    :raises RuntimeError: If a reach fails to converge.
    """
    outflow = np.zeros_like(head)
    slope = np.zeros_like(head)
    gross = np.zeros_like(head)
    reach_rates = []
    for package in packages:
        result = package.evaluate(head=head, active=active, fixed=fixed)
        reach_rates.append(result.exchange)
        outflow -= result.groundwater_rhs
        cells = package.network.groundwater_mapping(active=active, fixed=fixed)
        selected = np.flatnonzero(cells >= 0)
        np.add.at(gross.ravel(), cells[selected], np.abs(result.exchange[selected]))
        # sfr_fn holds routed upstream flows fixed for its local perturbation.
        perturbation = 1.0e-4
        for i in selected:
            options = dict(reach=package.network.reaches[i], upstream=result.upstream[i], lateral=result.lateral[i],
                head=head.ravel()[cells[i]] + perturbation, unit_conversion=package.unit_conversion,
                depth_tolerance=package.depth_tolerance, max_iterations=package.max_iterations)
            if package.timestep is None:
                shifted = solve_steady_reach(**options)
            else:
                shifted = solve_transient_reach(**options, connected=True, dt=package.timestep,
                    weight=package.storage_weight, old_in=package.previous.upstream[i],
                    old_out=package.previous.downstream[i], max_picard=package.max_picard)
            slope.ravel()[cells[i]] += (shifted.exchange - result.exchange[i]) / perturbation
    return outflow, slope, gross, np.concatenate(reach_rates)
