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

from dataclasses import dataclass, replace
from hashlib import sha256
import math

import numpy as np


class SFRConvergenceError(RuntimeError):
    """A stream reach failed to solve its hydraulic equation."""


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
    :param cross_section: Optional (station, height, roughness multiplier) points.
    """
    length: float
    width: float
    bed_top: float
    bed_thickness: float
    bed_k: float
    slope: float
    manning_n: float
    cell: tuple[int, ...] | None = None
    cross_section: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self):
        """Validate finite reach inputs and normalize optional station data.

        :return: None.
        :raises ValueError: If the geometry or cross section is invalid.
        """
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
        if len(self.cross_section):
            table = np.asarray(self.cross_section, dtype=np.float64)
            if (table.ndim != 2 or table.shape[1] != 3 or len(table) < 2 or not np.isfinite(table).all()
                    or np.any(table[:, :2] < 0.) or table[:, 1].min() != 0.
                    or np.any(np.diff(table[:, 0]) < 0.) or table[-1, 0] <= table[0, 0]
                    or np.any(table[:, 2] <= 0.)):
                raise ValueError('Invalid SFR cross section station, height or roughness data')
            object.__setattr__(self, 'cross_section', tuple(tuple(row) for row in table))


def _hydraulic_properties(*, reach, unit_conversion, connected):
    """Make FP64 hydraulic inputs for the shared reach equations on the CPU.

    :param reach: Validated reach geometry.
    :param unit_conversion: Combined Manning conversion factor.
    :param connected: Whether the reach exchanges with groundwater.
    :return: Warp hydraulic structure with optional tabular points.
    """
    from DARCY_WARP_PACKAGE.physics.sfr_xsections import ReachHydraulics
    import warp as wp

    properties = ReachHydraulics()
    properties.width = reach.width
    properties.top = reach.bed_top
    properties.thickness = reach.bed_thickness
    properties.bed_factor = reach.bed_k * reach.length / reach.bed_thickness if connected else 0.
    properties.manning = unit_conversion * math.sqrt(reach.slope) / reach.manning_n
    properties.first = 0
    properties.last = len(reach.cross_section)
    if reach.cross_section:
        properties.points = wp.array(data=reach.cross_section, dtype=wp.vec3d, device='cpu')
    return properties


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


def _tabular_geometry(*, depth, table):
    """Evaluate native wetted trapezoids and vertical wall contributions in NumPy.

    :param depth: Water depth above bed datum.
    :param table: Station, height and roughness fraction at each cross-section point.
    :return: Individual wetted widths, areas and perimeters.
    """
    station, height, unused_roughness = np.asarray(table, dtype=np.float64).T
    bottom = np.minimum(height[:-1], height[1:])
    top = np.maximum(height[:-1], height[1:])
    submerged = np.maximum(np.minimum(depth, top) - bottom, 0.)
    rise = top - bottom
    fraction = np.divide(submerged, rise, out=np.ones_like(rise), where=rise > 0.)
    width = np.where(depth > bottom, np.diff(station) * fraction, 0.)
    area = width * (np.maximum(depth - top, 0.) + 0.5 * submerged)
    perimeter = np.hypot(width, submerged)
    left_wall = (station[1:-1] == station[:-2]) & (height[:-2] > height[1:-1])
    perimeter[1:] += np.where(left_wall, np.minimum(depth, height[:-2]) - height[1:-1], 0.)
    right_wall = (station[2:] == station[1:-1]) & (height[2:] > height[1:-1])
    perimeter[:-1] += np.where(right_wall, np.minimum(depth, height[2:]) - height[1:-1], 0.)
    return width, area, perimeter


def _surface_wetting(*, depth):
    """Compute native top-width smoothing with the SFR threshold and epsilon.

    :param depth: Water depth above the streambed.
    :return: Fraction of wetted surface width used for evaporation and volume.
    """
    thickness = 1.0e-5
    smoothing = thickness * 1.0e-5
    if depth < 0.0:
        return 0.0
    if depth < smoothing:
        return depth ** 2 * (2.0 / smoothing - depth / smoothing ** 2)
    if depth < thickness - smoothing:
        return depth / thickness
    if depth < thickness:
        remaining = thickness - depth
        return 1.0 + remaining ** 2 * (remaining / smoothing ** 2 - 2.0 / smoothing)
    return 1.0


def _wetted_surface_area(*, reach, depth):
    """Calculate the native smoothed wetted top width times reach length.

    :param reach: Reach length and cross-section geometry.
    :param depth: Water depth above the streambed.
    :return: Wetted plan area [L²].
    """
    width = reach.width
    if reach.cross_section:
        widths, unused_area, unused_perimeter = _tabular_geometry(depth=depth, table=reach.cross_section)
        width = widths.sum()
    return _surface_wetting(depth=depth) * width * reach.length


def manning_depth(flow: float, reach: Reach, unit_conversion: float = 1.0, *,
                  depth_tolerance=1.0e-10, max_iterations=128) -> float:
    """Estimate depth by native Manning inversion for the given cross section.

    :param flow: Volumetric channel discharge.
    :param reach: Wide rectangular reach.
    :param unit_conversion: MF6 Manning length/time conversion factor.
    :param depth_tolerance: Native maximum depth change for a tabular section.
    :param max_iterations: Native Newton iteration cap for a tabular section.
    :return: Normal depth [L].
    :raises RuntimeError: If the tabular reach fails to converge.
    """
    if flow <= 0.0:
        return 0.0
    if reach.cross_section:
        return solve_steady_reach(reach=reach, upstream=flow, lateral=0., head=reach.bed_top,
            connected=False, unit_conversion=unit_conversion, depth_tolerance=depth_tolerance,
            max_iterations=max_iterations).depth
    coefficient = unit_conversion * reach.width * math.sqrt(reach.slope) / reach.manning_n
    return (flow / coefficient) ** 0.6


def manning_flow(depth: float, reach: Reach, unit_conversion: float = 1.0) -> float:
    """Port of sfr_calc_qman with wide-rectangular or tabular hydraulics.

    :param depth: Stream depth.
    :param reach: Wide rectangular reach.
    :param unit_conversion: MF6 Manning length/time conversion factor.
    :return: Smoothed volumetric channel discharge.
    """
    if depth <= 0.0:
        return 0.0
    if reach.cross_section:
        unused_width, area, perimeter = _tabular_geometry(depth=depth, table=reach.cross_section)
        if perimeter.sum() <= 0.0:
            return 0.0
        radius = np.divide(area, perimeter, out=np.zeros_like(area), where=perimeter > 0.)
        multipliers = np.array(reach.cross_section)[:-1, 2]
        conveyance = np.sum(area * radius ** (2.0 / 3.0) / (reach.manning_n * multipliers))
        return channel_smoothing(depth) * unit_conversion * math.sqrt(reach.slope) * float(conveyance)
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
    perimeter = reach.width
    if reach.cross_section:
        unused_width, unused_area, section_perimeter = _tabular_geometry(depth=depth, table=reach.cross_section)
        perimeter = float(section_perimeter.sum())
    conductance = reach.bed_k * reach.length * perimeter / reach.bed_thickness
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
    courant: float = 0.0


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
    from DARCY_WARP_PACKAGE.physics.sfr_kernels import sample_tabular_reach, solve_reach_steady
    from warp import float64

    properties = _hydraulic_properties(reach=reach, unit_conversion=unit_conversion, connected=connected)
    if reach.cross_section:
        return sample_tabular_reach(properties=properties, length=reach.length, head=head,
            upstream=upstream, lateral=lateral, timestep=0., old_in=0., old_out=0., weight=1.,
            tolerance=depth_tolerance, max_iterations=max_iterations, max_picard=1)
    depth, outflow, exchange, failed = solve_reach_steady(head=float64(head), reach=properties,
        total=float64(total), midpoint=float64(midpoint), tolerance=float64(depth_tolerance), max_iterations=max_iterations)
    if float(failed):
        raise SFRConvergenceError("SFR steady depth iteration failed")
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
    from DARCY_WARP_PACKAGE.physics.sfr_kernels import sample_tabular_reach, solve_reach_transient
    from warp import float64

    properties = _hydraulic_properties(reach=reach, unit_conversion=unit_conversion, connected=connected)
    if reach.cross_section:
        return sample_tabular_reach(properties=properties, length=reach.length, head=head,
            upstream=upstream, lateral=lateral, timestep=dt, old_in=old_in, old_out=old_out, weight=weight,
            tolerance=depth_tolerance, max_iterations=max_iterations, max_picard=max_picard)
    solved = solve_reach_transient(head=float64(head), reach=properties, length=float64(reach.length),
        current_in=float64(upstream), lateral=float64(lateral), old_in=float64(old_in), old_out=float64(old_out),
        guess_out=float64(old_out), timestep=float64(dt), weight=float64(weight), tolerance=float64(depth_tolerance),
        max_iterations=max_iterations, max_picard=max_picard)
    depth, outflow, exchange, storage, residual, failed, courant = map(float, solved)
    if failed:
        raise SFRConvergenceError('SFR transient reach failed discharge, exchange, depth or continuity convergence')
    return ReachResult(depth=depth, outflow=outflow, exchange=exchange,
                       storage=storage, kinematic_residual=residual, courant=courant)


def solve_fixed_stage(*, reach, stage, head, connected, supply):
    """Translate the native ``sfr_calc_constant`` reach water balance.

    :param reach: Reach hydraulics.
    :param stage: Specified stream stage.
    :param head: Current aquifer head.
    :param connected: Whether aquifer exchange is enabled.
    :param supply: Upstream and distributed surface-water supply.
    :return: Stage-derived depth, exchange and outgoing streamflow.
    """
    depth = max(stage - reach.bed_top, 0.0)
    exchange = groundwater_exchange(depth=depth, head=head, reach=reach, connected=connected)
    if exchange < -supply:
        return ReachResult(depth=0., outflow=0., exchange=-supply)
    return ReachResult(depth=depth, outflow=supply + exchange, exchange=exchange)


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
    rainfall: np.ndarray
    runoff: np.ndarray
    evaporation: np.ndarray
    connection_flows: np.ndarray
    courant: np.ndarray
    tangent: np.ndarray | None = None


@dataclass(frozen=True, eq=False)
class ChannelState:
    """Accepted kinematic-wave endpoint discharge arrays in reach order.

    :param upstream: Previous discharge at the upstream end [L3/T].
    :param downstream: Previous discharge at the downstream end [L3/T].
    :param network_id: Fingerprint of the owning ordered reach network.
    """

    upstream: np.ndarray
    downstream: np.ndarray
    network_id: str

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
        if not isinstance(self.network_id, str) or len(self.network_id) != 64:
            raise ValueError('SFR checkpoint requires a network fingerprint')


class DeviceChannelState:
    """Own an accepted CUDA channel endpoint with a lazy independent host view."""

    def __init__(self, *, upstream, downstream, network_id):
        self.device_upstream = upstream
        self.device_downstream = downstream
        self.network_id = network_id
        self.shape = upstream.shape
        self._host = None

    def __deepcopy__(self, memo):
        return self

    def _host_state(self):
        if self._host is None:
            self._host = ChannelState(upstream=self.device_upstream.numpy(), downstream=self.device_downstream.numpy(),
                                      network_id=self.network_id)
        return self._host

    @property
    def upstream(self):
        """Read accepted upstream discharges for an independent host evaluation."""
        return self._host_state().upstream

    @property
    def downstream(self):
        """Read accepted downstream discharges for an independent host evaluation."""
        return self._host_state().downstream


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
        self._mapped_reaches = np.array([i for i, reach in enumerate(self.reaches)
                                        if reach.cell is not None], dtype=np.intp)
        coordinates = [self.reaches[i].cell for i in self._mapped_reaches]
        self._cell_axes = None
        if coordinates and all(len(cell) == len(coordinates[0]) for cell in coordinates):
            self._cell_axes = tuple(np.asarray(coordinates, dtype=np.intp).T)
        self.predecessors = [[] for unused in range(n)]
        successors = [[] for unused in range(n)]
        outgoing = np.zeros(n, dtype=np.float64)
        ordered_diversions = sorted((source, target, str(priority).upper()) for source, target, priority in diversions)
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
        self.connection_sources = np.array([parent for incoming in self.predecessors
                                             for parent, fraction, diversion in incoming], dtype=np.int32)
        self.connection_offsets = np.zeros(n + 1, dtype=np.int32)
        np.cumsum([len(incoming) for incoming in self.predecessors], out=self.connection_offsets[1:])
        self.connection_targets = np.repeat(np.arange(n), np.diff(self.connection_offsets))
        self.connection_fractions = np.asarray([fraction for incoming in self.predecessors
                                                for parent, fraction, diversion in incoming], dtype=np.float64)
        self.ordinary_edges = np.asarray([diversion < 0 for incoming in self.predecessors
                                         for parent, fraction, diversion in incoming], dtype=bool)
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
        self.section_points, self.section_offsets = self.pack_sections(reaches=self.reaches)
        digest = sha256()
        for array in (self.geometry.astype('<f8'), self.section_offsets.astype('<i4'), self.section_points.astype('<f8')):
            digest.update(array.tobytes())
        digest.update(repr(tuple(reach.cell for reach in self.reaches)).encode())
        digest.update(repr(tuple(tuple(incoming) for incoming in self.predecessors)).encode())
        digest.update(repr(self.diversions).encode())
        self.fingerprint = digest.hexdigest()

    @staticmethod
    def pack_sections(*, reaches):
        """Pack station, elevation and roughness tables in reach order.

        :param reaches: Ordered sequence of validated reach geometry.
        :return: Packed points and their per-reach CSR offsets.
        """
        offsets = np.zeros(len(reaches) + 1, dtype=np.int32)
        np.cumsum([len(reach.cross_section) for reach in reaches], out=offsets[1:])
        points = np.asarray([point for reach in reaches for point in reach.cross_section],
                            dtype=np.float64).reshape(-1, 3)
        return points, offsets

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
        if self._mapped_reaches.size:
            axes = self._cell_axes
            if axes is None or len(axes) != active.ndim:
                raise ValueError("SFR cell outside head grid")
            try:
                flat = np.ravel_multi_index(axes, active.shape)
            except ValueError as error:
                raise ValueError("SFR cell outside head grid") from error
            cells[self._mapped_reaches] = np.where(active[axes] & ~fixed[axes], flat, -1)
        return cells

    def connection_weights(self, *, status, upstream_fraction=None):
        """Determine ordinary split normalizers from the active receivers.

        :param status: Integer status per reach, with zero for inactive reaches.
        :param upstream_fraction: Optional MODFLOW upstream fraction per receiving reach.
        :return: Normalized, per-edge weights in incoming CSR order.
        :raises ValueError: If specified MF6 fractions have an invalid sum.
        """
        receiving = status[self.connection_targets] != 0
        sources = self.connection_sources
        fractions = self.connection_fractions
        if upstream_fraction is not None:
            fractions = upstream_fraction[self.connection_targets]
            edge_count = np.bincount(sources[receiving], minlength=len(self.reaches))
            total = np.bincount(sources[receiving], weights=fractions[receiving], minlength=len(self.reaches))
            if np.any((edge_count > 0) & (np.abs(total - 1.) > 1.e-6)):
                raise ValueError('SFR USTRF must sum to one over active downstream connections')
            diverted_receiver = receiving & ~self.ordinary_edges
            if np.any(diverted_receiver & (fractions != 0.) & (edge_count[sources] > 1)):
                raise ValueError('SFR diversion destinations require zero USTRF when other downstream connections exist')
        ordinary = np.where(receiving & self.ordinary_edges, fractions, 0.)
        totals = np.bincount(sources, weights=ordinary, minlength=len(self.reaches))
        return np.divide(ordinary, totals[sources], out=np.zeros_like(ordinary), where=totals[sources] > 0.)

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
               diversion_values=None, reach_status=None, constant_stage=None, edge_weights=None,
               hydraulic_reaches=None, rainfall=None, evaporation=None, linearize=False):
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
        :param reach_status: Per-reach status, with zero inactive and negative fixed stage.
        :param constant_stage: Specified stages of fixed-stage reaches.
        :param edge_weights: Active downstream weights in incoming CSR order.
        :param hydraulic_reaches: Reach properties including current period BEDK and MANNING.
        :param rainfall: Volumetric rainfall rates, or None for no rainfall.
        :param evaporation: Potential evaporation depth rates, or None for no evaporation.
        :param linearize: Also evaluate reach-specific local head perturbations using Warp.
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
        courant = np.zeros_like(storage)
        if diversion_values is None:
            diversion_values = np.zeros(len(self.diversions))
        if reach_status is None:
            reach_status = np.ones(n, dtype=np.int32)
            constant_stage = self.geometry[:, 2]
            edge_weights = self.connection_weights(status=reach_status)
        if hydraulic_reaches is None:
            hydraulic_reaches = self.reaches
        edge_flows = np.zeros(len(self.connection_sources))
        diversion = np.zeros(len(self.diversions))
        rainfall = np.zeros_like(lateral) if rainfall is None else rainfall
        evaporation = np.zeros_like(lateral) if evaporation is None else evaporation
        tangent = None
        if device is None and not linearize and not np.any(evaporation):
            from DARCY_WARP_PACKAGE.physics.sfr_kernels import diversion_flow
            from warp import float64

            depth = np.zeros(n, dtype=np.float64)
            outflow = np.zeros(n, dtype=np.float64)
            remaining = np.zeros(n, dtype=np.float64)
            exchange = np.zeros(n, dtype=np.float64)
            upstream = np.where(reach_status != 0, inflow, 0.0)
            actual_rain = np.where(reach_status != 0, rainfall, 0.0)
            actual_runoff = np.zeros_like(lateral)
            actual_evaporation = np.zeros_like(lateral)
            for level in self.levels:
                for i in level:
                    if reach_status[i] == 0:
                        continue
                    for index, (parent, fraction, edge) in enumerate(self.predecessors[i], self.connection_offsets[i]):
                        rate = (diversion[edge] if edge >= 0 else
                                remaining[parent] * edge_weights[index])
                        edge_flows[index] = rate
                        upstream[i] += rate
                    actual_runoff[i] = max(lateral[i], -(upstream[i] + actual_rain[i]))
                    surface_flow = actual_rain[i] + actual_runoff[i]
                    options = dict(reach=hydraulic_reaches[i], upstream=upstream[i], lateral=surface_flow,
                                   head=reach_heads[i], connected=bool(connected[i]),
                                   unit_conversion=unit_conversion, depth_tolerance=depth_tolerance,
                                   max_iterations=max_iterations)
                    if reach_status[i] < 0:
                        result = solve_fixed_stage(reach=hydraulic_reaches[i], stage=constant_stage[i],
                            head=reach_heads[i], connected=bool(connected[i]), supply=upstream[i] + surface_flow)
                    elif timestep is None:
                        result = solve_steady_reach(**options)
                    else:
                        result = solve_transient_reach(**options, dt=timestep, weight=storage_weight,
                            old_in=previous.upstream[i], old_out=previous.downstream[i], max_picard=max_picard)
                    depth[i] = result.depth
                    outflow[i] = result.outflow
                    remaining[i] = result.outflow
                    for edge in range(self.diversion_offsets[i], self.diversion_offsets[i + 1]):
                        if reach_status[self.diversions[edge][1]] == 0:
                            continue
                        diversion[edge] = float(diversion_flow(supply=float64(remaining[i]),
                            target=float64(diversion_values[edge]), priority=int(self.diversion_priorities[edge])))
                        remaining[i] -= diversion[edge]
                    exchange[i] = result.exchange
                    storage[i] = result.storage
                    residual[i] = result.kinematic_residual
                    courant[i] = result.courant
        else:
            from DARCY_WARP_PACKAGE.physics.sfr_kernels import route_network
            geometry = self.geometry.copy()
            geometry[:, 1] = [reach.width for reach in hydraulic_reaches]
            geometry[:, 4] = [reach.bed_k for reach in hydraulic_reaches]
            geometry[:, 6] = [reach.manning_n for reach in hydraulic_reaches]
            points, offsets = self.pack_sections(reaches=hydraulic_reaches)
            depth, upstream, outflow, exchange, diversion, edge_flows, diagnostics, surface, tangent = route_network(
                geometry=geometry, levels=self.levels,
                predecessors=self.predecessors, heads=reach_heads,
                connected=connected, inflow=inflow, surface_forcing=np.column_stack((rainfall, lateral, evaporation)),
                unit_conversion=unit_conversion, depth_tolerance=depth_tolerance,
                max_iterations=max_iterations, device='cpu' if device is None else device, diversion_values=diversion_values,
                diversion_offsets=self.diversion_offsets, diversion_priorities=self.diversion_priorities,
                section_points=points, section_offsets=offsets,
                reach_status=reach_status, constant_stage=constant_stage, edge_weights=edge_weights,
                diversion_targets=np.array([target for source, target, priority in self.diversions], dtype=np.int32),
                previous=previous, timestep=timestep, storage_weight=storage_weight, max_picard=max_picard,
                linearize=linearize)
            storage, residual, courant = diagnostics.T
            actual_rain, actual_runoff, actual_evaporation = surface.T
        return self.assemble_result(head_shape=heads.shape, cells=cells, status=reach_status, depth=depth,
            upstream=upstream, outflow=outflow, exchange=exchange, rainfall=actual_rain, runoff=actual_runoff,
            evaporation=actual_evaporation, diversion=diversion,
            edge_flows=edge_flows, storage=storage, residual=residual, courant=courant,
            hydraulic_reaches=hydraulic_reaches, tangent=tangent)

    def assemble_result(self, *, head_shape, cells, status, depth, upstream, outflow, exchange,
                        rainfall, runoff, evaporation, diversion, edge_flows, storage, residual,
                        courant, hydraulic_reaches=None, tangent=None, outlet=None, storage_volume=None):
        """Assemble common reach and GWF budgets from routed endpoint arrays.

        :param head_shape: Groundwater grid shape.
        :param cells: Groundwater cell mapping in reach order.
        :param status: Active and inactive reach status.
        :param depth: Midpoint reach depth.
        :param upstream: Total reach inflow at the upstream endpoint.
        :param outflow: Discharge before downstream allocation.
        :param exchange: Groundwater-outward reach flux.
        :param rainfall: Realized volumetric rainfall rates.
        :param runoff: Realized signed runoff rates.
        :param evaporation: Realized nonnegative evaporation rates.
        :param diversion: Diversion allocations.
        :param edge_flows: Individual allocated connection rates.
        :param storage: Numerical storage release rate.
        :param residual: Reach continuity residual in units of volume per time.
        :param courant: Courant number used for each reach.
        :param hydraulic_reaches: Current reach cross sections when period inputs override the network.
        :param tangent: Optional local derivative of each reach's groundwater outflow.
        :param outlet: Optional device-checked external outlet rate by reach.
        :param storage_volume: Optional device-computed physical channel volume by reach.
        :return: Reach and cell-aggregated budgets.
        :raises SFRConvergenceError: If the hydraulic arrays contain nonfinite values.
        """
        if not all(np.all(np.isfinite(array)) for array in (depth, upstream, outflow, exchange)):
            raise SFRConvergenceError("Non-finite SFR solution")
        connected = cells >= 0
        rhs = np.bincount(cells[connected], weights=-exchange[connected], minlength=np.prod(head_shape)).reshape(head_shape)
        if outlet is None:
            transferred = np.bincount(self.connection_sources, weights=edge_flows, minlength=len(depth))
            outlet = np.maximum(outflow - transferred, 0.0)
        if storage_volume is None:
            reaches = self.reaches if hydraulic_reaches is None else hydraulic_reaches
            storage_volume = np.asarray([_wetted_surface_area(reach=reach, depth=height) * height
                                        for reach, height in zip(reaches, depth, strict=True)])
        stage = np.where(status != 0, self.geometry[:, 2] + depth, 1.0e30)
        return NetworkResult(depth=depth, stage=stage, upstream=upstream,
            outflow=outflow, exchange=exchange, outlet=outlet, groundwater_rhs=rhs,
            storage=storage, storage_volume=storage_volume,
            kinematic_residual=residual, diversion=diversion, lateral=rainfall + runoff - evaporation,
            rainfall=rainfall, runoff=runoff, evaporation=evaporation, connection_flows=edge_flows,
            courant=courant, tangent=tangent)


@dataclass(frozen=True, eq=False)
class SFRPackage:
    """Rectangular channel routing coupled to an NPF groundwater model.

    :param network: Reach geometry and connectivity.
    :param inflow: External inflow per reach [L3/T].
    :param lateral: Signed runoff per reach [L3/T].
    :param routing_backend: Use the groundwater device or Warp CPU for routing.
    :param rainfall: Volumetric rainfall per reach [L3/T].
    :param evaporation: Potential evaporation per reach [L/T].
    :param cross_sections: Optional per-reach table replacements in absolute distance and elevation.
    :param unit_conversion: Combined Manning length and time conversion factor.
    :param depth_tolerance: Maximum reach depth change [L].
    :param max_iterations: Maximum native iterations per reach.
    :param use_graph: Capture and replay CUDA routing kernel launches.
    :param diversion_values: Native diversion settings in network diversion order.
    :param reach_status: Per-reach status codes (active=1, inactive=0, fixed stage=-1).
    :param constant_stage: Specified stages of fixed-stage reaches.
    :param upstream_fraction: Optional native receiving fractions per reach.
    :param manning_values: Optional period Manning coefficients in reach order.
    :param bed_k_values: Optional period streambed conductivity in reach order.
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
    reach_status: np.ndarray | None = None
    constant_stage: np.ndarray | None = None
    upstream_fraction: np.ndarray | None = None
    manning_values: np.ndarray | None = None
    bed_k_values: np.ndarray | None = None
    storage_weight: float | None = None
    initial_stage: np.ndarray | None = None
    max_picard: int = 100
    previous: ChannelState | DeviceChannelState | None = None
    timestep: float | None = None
    rainfall: np.ndarray | None = None
    evaporation: np.ndarray | None = None
    cross_sections: tuple | None = None
    routing_backend: str = 'device'

    def __post_init__(self):
        """Own forcing arrays and validate controls.

        :return: None.
        :raises ValueError: If forcing or numerical controls are invalid.
        """
        n = len(self.network.reaches)
        if self.routing_backend not in ('device', 'cpu'):
            raise ValueError('SFR routing_backend must be device or cpu')
        for name in ('inflow', 'lateral', 'rainfall', 'evaporation'):
            value = getattr(self, name)
            rates = np.zeros(n) if value is None and name in {'rainfall', 'evaporation'} else np.array(
                value, dtype=np.float64, copy=True)
            if rates.shape != (n,) or not np.isfinite(rates).all() or (name != 'lateral' and np.any(rates < 0.0)):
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
        status = np.ones(n, dtype=np.int32) if self.reach_status is None else np.array(self.reach_status, dtype=np.int32, copy=True)
        stages = (self.network.geometry[:, 2].copy() if self.constant_stage is None
                  else np.array(self.constant_stage, dtype=np.float64, copy=True))
        if status.shape != (n,) or not np.isin(status, (-1, 0, 1)).all():
            raise ValueError('Invalid SFR reach status')
        if stages.shape != (n,) or not np.isfinite(stages).all():
            raise ValueError('Invalid SFR fixed-stage values')
        for name, array in zip(('reach_status', 'constant_stage'), (status, stages), strict=True):
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        for name in ('upstream_fraction', 'manning_values', 'bed_k_values'):
            value = getattr(self, name)
            if value is None:
                continue
            array = np.array(value, dtype=np.float64, copy=True)
            if (array.shape != (n,) or not np.all(np.isfinite(array) & (array >= 0.))
                    or (name == 'manning_values' and np.any(array <= 0.))
                    or (name == 'upstream_fraction' and np.any(array > 1.))):
                raise ValueError(f'Invalid SFR {name} data')
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        self.connection_weights()
        if self.cross_sections is not None:
            sections = tuple(None if section is None else tuple(tuple(point) for point in section)
                             for section in self.cross_sections)
            if len(sections) != n or any(section == () for section in sections):
                raise ValueError('SFR cross-section settings must match the reach count and contain points')
            object.__setattr__(self, 'cross_sections', sections)
            for i, section in enumerate(sections):
                if section is not None:
                    self.hydraulic_reach(index=i)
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
        if self.previous is not None:
            shape = self.previous.shape if isinstance(self.previous, DeviceChannelState) else self.previous.upstream.shape
            if shape != (n,) or self.previous.network_id != self.network.fingerprint:
                raise ValueError('SFR accepted state does not match the ordered network')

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
        return ChannelState(upstream=flows, downstream=flows, network_id=self.network.fingerprint)

    def connection_weights(self):
        """Return incoming CSR normal weights for the current status and USTRF.

        :return: Per-edge routed fractions, zero for diversions.
        """
        return self.network.connection_weights(status=self.reach_status, upstream_fraction=self.upstream_fraction)

    def surface_forcing(self):
        """Pack surface-water inputs for a persistent Warp router.

        :return: Rainfall [L3/T], signed runoff [L3/T] and evaporation [L/T].
        """
        return np.column_stack((self.rainfall, self.lateral, self.evaporation))

    def hydraulic_reach(self, *, index):
        """Read reach geometry with the current Manning and bed K values.

        :param index: Zero-based reach index.
        :return: Reach parameters for the current physical equation.
        """
        reach = self.network.reaches[index]
        table = None if self.cross_sections is None else self.cross_sections[index]
        if self.manning_values is None and self.bed_k_values is None and table is None:
            return reach
        width, points = reach.width, reach.cross_section
        if table is not None:
            width, points = (table[0][0], ()) if len(table) == 1 else (reach.width, table)
        return replace(reach,
            manning_n=reach.manning_n if self.manning_values is None else self.manning_values[index],
            bed_k=reach.bed_k if self.bed_k_values is None else self.bed_k_values[index],
            width=width, cross_section=points)

    def hydraulic_geometry(self):
        """Build an upload table for current reach roughness and conductivity.

        :return: Reach geometry in the router's column order.
        """
        geometry = self.network.geometry.copy()
        if self.cross_sections is not None:
            geometry[:, 1] = [self.hydraulic_reach(index=i).width for i in range(len(geometry))]
        if self.manning_values is not None:
            geometry[:, 6] = self.manning_values
        if self.bed_k_values is not None:
            geometry[:, 4] = self.bed_k_values
        return geometry

    def packed_sections(self):
        """Return static-shape cross-section arrays for the current stress period.

        :return: Packed three-column geometry and per-reach offsets.
        """
        if self.cross_sections is None:
            return self.network.section_points, self.network.section_offsets
        reaches = tuple(self.hydraulic_reach(index=i) for i in range(len(self.network.reaches)))
        return self.network.pack_sections(reaches=reaches)

    def router_inputs(self, *, mapping, section_points, section_offsets, edge_weights):
        """Assemble the immutable and current inputs to the Warp SFR router.

        :param mapping: Owning groundwater cell per reach, or -1.
        :param section_points: Packed cross-section geometry.
        :param section_offsets: Per-reach offsets in the packed section table.
        :param edge_weights: Current ordinary connection weights.
        :return: Keyword arguments shared by production and recovery routers.
        """
        network = self.network
        return dict(geometry=self.hydraulic_geometry(), levels=network.levels,
            predecessors=network.predecessors, mapping=mapping, inflow=self.inflow,
            surface_forcing=self.surface_forcing(), unit_conversion=self.unit_conversion,
            depth_tolerance=self.depth_tolerance, max_iterations=self.max_iterations,
            storage_weight=1. if self.storage_weight is None else self.storage_weight,
            max_picard=self.max_picard, diversion_values=self.diversion_values,
            diversion_offsets=network.diversion_offsets, diversion_priorities=network.diversion_priorities,
            section_points=section_points, section_offsets=section_offsets, reach_status=self.reach_status,
            constant_stage=self.constant_stage, edge_weights=edge_weights,
            diversion_targets=np.asarray([target for source, target, priority in network.diversions], dtype=np.int32))

    def evaluate(self, *, head, active, fixed, device=None, linearize=False):
        """Route the complete package at a groundwater trial or endpoint.

        :param head: Groundwater head field.
        :param active: Active-cell mask.
        :param fixed: Prescribed-head mask.
        :param device: Optional Warp device for standalone network evaluation.
        :param linearize: Also compute MF6 local perturbation derivatives in bulk.
        :return: Individual reach and aggregated groundwater budgets.
        :raises RuntimeError: If a reach fails to converge.
        """
        return self.network._route(heads=head, inflow=self.inflow, lateral=self.lateral,
            active=active, fixed=fixed, unit_conversion=self.unit_conversion,
            depth_tolerance=self.depth_tolerance, max_iterations=self.max_iterations, previous=self.previous,
            timestep=self.timestep, storage_weight=self.storage_weight, max_picard=self.max_picard,
            diversion_values=self.diversion_values, reach_status=self.reach_status, constant_stage=self.constant_stage,
            edge_weights=self.connection_weights(), device=device, rainfall=self.rainfall, evaporation=self.evaporation,
            linearize=linearize,
            hydraulic_reaches=tuple(self.hydraulic_reach(index=i) for i in range(len(self.network.reaches))))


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
        result = package.evaluate(head=head, active=active, fixed=fixed, device='cpu', linearize=True)
        reach_rates.append(result.exchange)
        outflow -= result.groundwater_rhs
        cells = package.network.groundwater_mapping(active=active, fixed=fixed)
        selected = np.flatnonzero((cells >= 0) & (package.reach_status != 0))
        np.add.at(gross.ravel(), cells[selected], np.abs(result.exchange[selected]))
        np.add.at(slope.ravel(), cells[selected], result.tangent[selected])
    return outflow, slope, gross, np.concatenate(reach_rates)


@dataclass(frozen=True)
class RoutedRestraint:
    """Component exchange sensitivities and jointly floating head modes."""

    labels: np.ndarray
    component_exchange_response: np.ndarray
    modes: np.ndarray

    @property
    def floating(self):
        """Return labels that can move along a verified nullspace mode."""
        return set(self.labels[np.any(self.modes != 0., axis=1)])

    @property
    def restrained(self):
        """Return independently constrained labels."""
        return set(self.labels) - self.floating


def _routed_exchange(*, packages, mapping, head, active, fixed, device, cells):
    """Route the same backend and accumulate net and absolute exchange at each occupied cell."""
    exchange = np.zeros(cells.size)
    gross = np.zeros(cells.size)
    for package, (reaches, indices) in zip(packages, mapping, strict=True):
        result = package.evaluate(head=head, active=active, fixed=fixed, device=device)
        rates = result.exchange[reaches]
        np.add.at(exchange, indices, rates)
        np.add.at(gross, indices, np.abs(rates))
    return exchange, gross


def sfr_routed_restraint(*, packages, head, active, fixed, labels, candidate_labels, device='cpu'):
    """Find joint nullspaces of fully routed exchange for SFR-only components.

    :param packages: Current SFR settings and accepted channel history.
    :param head: Candidate groundwater head field.
    :param active: Active groundwater cells.
    :param fixed: Prescribed-head groundwater cells.
    :param labels: Current hydraulic component labels in cell order.
    :param candidate_labels: Components without independent hydraulic restraint.
    :param device: Warp backend used for the baseline and all perturbations.
    :return: Exchange response at component level and verified joint datum modes.
    :raises SFRConvergenceError: If a perturbed reach does not converge.
    """
    if len(candidate_labels) == 0:
        return RoutedRestraint(labels=np.empty(0, dtype=int), component_exchange_response=np.empty((0, 0)),
                               modes=np.empty((0, 0)))
    label_field = np.asarray(labels).ravel()
    occupied = set()
    mapped_reaches = []
    for package in packages:
        cells = package.network.groundwater_mapping(active=active, fixed=fixed)
        conductivity = package.hydraulic_geometry()[:, 4]
        eligible = (cells >= 0) & (package.reach_status != 0) & (conductivity > 0.)
        occupied.update(label_field[cells[eligible]])
        mapped_reaches.append((np.flatnonzero(eligible), cells[eligible]))
    candidates = np.asarray(sorted(set(candidate_labels) & occupied), dtype=int)
    count = candidates.size
    if not count:
        return RoutedRestraint(labels=candidates, component_exchange_response=np.empty((0, 0)),
                               modes=np.empty((0, 0)))
    cells = np.unique(np.concatenate([indices for _, indices in mapped_reaches]))
    mapping = [(reaches, np.searchsorted(cells, indices)) for reaches, indices in mapped_reaches]
    options = dict(packages=packages, mapping=mapping, active=active, fixed=fixed, device=device, cells=cells)
    baseline, gross = _routed_exchange(head=head, **options)
    component_cells = [np.flatnonzero((label_field == label) & np.asarray(active).ravel())
                       for label in candidates]
    epsilon = np.finfo(np.float64).eps
    step = max(1.e-4, 32. * epsilon * np.max(np.abs(head.ravel()[np.concatenate(component_cells)])))
    forward = np.empty((cells.size, count))
    backward = np.empty_like(forward)
    noise = np.zeros(cells.size)
    for column, indices in enumerate(component_cells):
        trial = head.copy()
        trial.flat[indices] += step
        positive, positive_gross = _routed_exchange(head=trial, **options)
        trial.flat[indices] = head.flat[indices] - step
        negative, negative_gross = _routed_exchange(head=trial, **options)
        forward[:, column] = positive - baseline
        backward[:, column] = baseline - negative
        np.maximum(noise, 32. * epsilon * (gross + np.maximum(positive_gross, negative_gross)), out=noise)
    cell_response = 0.5 * (forward + backward) / step
    component_response = np.zeros((count, count))
    row_labels = label_field[cells]
    selected = np.isin(row_labels, candidates)
    np.add.at(component_response, np.searchsorted(candidates, row_labels[selected]), cell_response[selected])

    # Use both sides of the perturbation so a branch switch cannot cancel a
    # genuine restraint. Retain cell rows to catch redistribution within a
    # component even when its total exchange is unchanged.
    scale = np.maximum.reduce((np.max(np.abs(forward), axis=1), np.max(np.abs(backward), axis=1), noise))
    informative = scale > 0.
    if np.any(informative):
        scale = scale[informative, None]
        response = np.concatenate((forward[informative] / scale, backward[informative] / scale))
        if response.shape[0] < count:
            response = np.pad(response, ((0, count - response.shape[0]), (0, 0)))
        _, singular, vectors = np.linalg.svd(response, full_matrices=False)
        uncertainty = np.linalg.norm(noise[informative, None] / scale) * np.sqrt(2. * count)
        threshold = max(uncertainty, 32. * epsilon * max(response.shape) * singular[0])
        possible_modes = vectors[singular <= threshold].T
    else:
        possible_modes = np.eye(count)

    # Verify the actual combined perturbation as well as the linear response.
    # Columns are mode amplitudes in head units, not per-cell flow weights.
    verified = []
    for mode in possible_modes.T:
        mode = np.where(np.abs(mode) > 32. * epsilon * count, mode, 0.)
        mode /= np.max(np.abs(mode))
        for direction in (1., -1.):
            trial = head.copy()
            for indices, amplitude in zip(component_cells, mode, strict=True):
                trial.flat[indices] += direction * step * amplitude
            exchange, trial_gross = _routed_exchange(head=trial, **options)
            if np.any(np.abs(exchange - baseline) > 32. * epsilon * (gross + trial_gross)):
                break
        else:
            verified.append(mode)
    modes = np.column_stack(verified) if verified else np.empty((count, 0))
    return RoutedRestraint(labels=candidates, component_exchange_response=component_response, modes=modes)


def _section_endpoint(*, flow, reach, unit_conversion):
    """Independently invert Manning flow and calculate endpoint depth and area.

    :param flow: Nonnegative endpoint discharge.
    :param reach: Streambed and cross-section data.
    :param unit_conversion: Combined Manning conversion factor.
    :return: Manning depth and corresponding wetted area.
    """
    if not reach.cross_section:
        factor = unit_conversion * reach.width * math.sqrt(reach.slope) / reach.manning_n
        depth = (max(0., flow) / factor) ** 0.6
        return depth, reach.width * depth
    if flow <= 0.:
        return 0., 0.
    low, high = 0., 1.
    while manning_flow(depth=high, reach=reach, unit_conversion=unit_conversion) < flow:
        high *= 2.
    for iteration in range(60):
        midpoint = 0.5 * (low + high)
        if manning_flow(depth=midpoint, reach=reach, unit_conversion=unit_conversion) < flow:
            low = midpoint
        else:
            high = midpoint
    depth = 0.5 * (low + high)
    _, area, _ = _tabular_geometry(depth=depth, table=reach.cross_section)
    return depth, float(area.sum())


def audit_stream_endpoint(*, package, result, head, active, fixed, absolute, relative):
    """Check the actual production reach outputs with independent physical equations.

    :param package: Current reach settings and accepted preceding channel state.
    :param result: Production channel endpoint arrays.
    :param head: Candidate groundwater heads.
    :param active: Active groundwater mask.
    :param fixed: Prescribed-head mask.
    :param absolute: Absolute volumetric flow tolerance.
    :param relative: Relative tolerance applied to the local gross flow scale.
    :return: Acceptance flag and maximum, RMS and signed-sum residuals.
    """
    network = package.network
    cells = network.groundwater_mapping(active=active, fixed=fixed)
    count = len(cells)
    connected = cells >= 0
    working = package.reach_status != 0
    source = np.where(working, package.inflow, 0.)
    incoming = np.add.reduceat(np.r_[result.connection_flows, 0.], network.connection_offsets[:-1])
    incoming[np.diff(network.connection_offsets) == 0] = 0.
    outgoing = np.bincount(network.connection_sources, weights=result.connection_flows, minlength=count)
    continuity = np.zeros(count)
    exchange = np.zeros(count)
    storage = np.zeros(count)
    branch_failures = 0
    manning_bracket_failures = 0
    depth_error = np.zeros(count)
    volume_error = np.zeros(count)
    expected_edges = np.zeros_like(result.connection_flows)
    expected_diversions = np.zeros_like(result.diversion)
    remaining = result.outflow.copy()
    for index, (origin, target, priority) in enumerate(network.diversions):
        if not working[origin] or not working[target]:
            continue
        available = remaining[origin]
        requested = package.diversion_values[index]
        if priority == 'EXCESS':
            allocated = max(available - requested, 0.)
        elif priority == 'FRACTION':
            allocated = requested * available
        elif priority == 'THRESHOLD':
            allocated = requested if available >= requested else 0.
        else:
            allocated = min(available, requested)
        expected_diversions[index] = allocated
        remaining[origin] -= allocated
    edge_weights = package.connection_weights()
    expected_rainfall = np.where(working, package.rainfall, 0.)
    expected_runoff = np.where(working, np.maximum(package.lateral, -result.upstream - expected_rainfall), 0.)
    expected_evaporation = np.zeros_like(expected_runoff)
    for index in range(count):
        reach = package.hydraulic_reach(index=index)
        if not working[index]:
            continue
        for edge, (origin, fraction, diversion) in enumerate(network.predecessors[index], network.connection_offsets[index]):
            expected_edges[edge] = (expected_diversions[diversion] if diversion >= 0 else
                                    remaining[origin] * edge_weights[edge])
        qu, qd, lat = result.upstream[index], result.outflow[index], result.lateral[index]
        gain = result.exchange[index]
        depth = result.depth[index]
        volume_error[index] = result.storage_volume[index] - _wetted_surface_area(reach=reach, depth=depth) * depth
        available = qu + lat
        expected_depth = max(package.constant_stage[index] - reach.bed_top, 0.) if package.reach_status[index] < 0 else depth
        potential = package.evaporation[index]
        surface_supply = max(qu + expected_rainfall[index] + expected_runoff[index], 0.)
        demand = potential * _wetted_surface_area(reach=reach, depth=expected_depth) if potential > 0. else 0.
        loss = min(surface_supply, demand)
        uncapped = groundwater_exchange(depth=expected_depth, head=head.ravel()[cells[index]] if connected[index] else 0.,
                                        reach=reach, connected=bool(connected[index]))
        fixed_stage_depleted = package.reach_status[index] < 0 and uncapped < -(surface_supply - loss)
        if fixed_stage_depleted:
            loss = 0.
        expected_evaporation[index] = loss
        if fixed_stage_depleted:
            uncapped = -surface_supply
        exchange[index] = gain - max(uncapped, -available)
        if package.timestep is None or package.reach_status[index] < 0:
            continuity[index] = qd - qu - lat - gain
            if package.reach_status[index] < 0:
                depth_error[index] = depth - (0. if fixed_stage_depleted else expected_depth)
            elif not (available > 0. and gain <= -available):
                # MF6 may accept a bracketed depth at a supply-limited endpoint.
                target = qu + 0.5 * (lat + gain)
                if not reach.cross_section and (not connected[index] or reach.bed_k == 0.):
                    expected_depth = _section_endpoint(flow=target, reach=reach, unit_conversion=package.unit_conversion)[0]
                    depth_error[index] = depth - expected_depth
                else:
                    target = max(target, 0.)
                    increment = package.depth_tolerance
                    qmin = manning_flow(depth=max(depth - increment, 0.), reach=reach, unit_conversion=package.unit_conversion)
                    qmax = manning_flow(depth=depth + increment, reach=reach, unit_conversion=package.unit_conversion)
                    roundoff = 8. * np.finfo(float).eps * target
                    if not qmin - roundoff <= target <= qmax + roundoff:
                        manning_bracket_failures += 1
                        depth_error[index] = depth - _section_endpoint(flow=target, reach=reach,
                                                                        unit_conversion=package.unit_conversion)[0]
        else:
            qa, qb = package.previous.upstream[index], package.previous.downstream[index]
            da, aa = _section_endpoint(flow=qa, reach=reach, unit_conversion=package.unit_conversion)
            db, ab = _section_endpoint(flow=qb, reach=reach, unit_conversion=package.unit_conversion)
            dc, ac = _section_endpoint(flow=qu, reach=reach, unit_conversion=package.unit_conversion)
            dd, ad = _section_endpoint(flow=qd, reach=reach, unit_conversion=package.unit_conversion)
            initial_discharge = qb if qb else 0.5 * (qu + qb)
            initial_depth = 0.5 * (dc + _section_endpoint(flow=initial_discharge, reach=reach,
                unit_conversion=package.unit_conversion)[0])
            initial_exchange = groundwater_exchange(depth=initial_depth, reach=reach,
                head=head.ravel()[cells[index]] if connected[index] else 0., connected=bool(connected[index]))
            wave_flow = qu + lat + max(initial_exchange, -(qu + lat))
            courant = 0.
            if wave_flow > 0.:
                perturbation = 0.999 * package.depth_tolerance
                area = _section_endpoint(flow=wave_flow, reach=reach, unit_conversion=package.unit_conversion)[1]
                shifted = _section_endpoint(flow=wave_flow + perturbation, reach=reach,
                                            unit_conversion=package.unit_conversion)[1]
                if shifted > area:
                    courant = perturbation / (shifted - area) * package.timestep / reach.length
            branch_failures += (courant > 1.) != (result.courant[index] > 1.)
            if courant > 1.:
                numerical_release = -(ac - aa) * reach.length / package.timestep
                flow_difference = qd - qu
            else:
                numerical_release = -0.5 * (ad - ab + ac - aa) * reach.length / package.timestep
                weight = package.storage_weight
                flow_difference = weight * (qd - qu) + (1. - weight) * (qb - qa)
            depth_error[index] = depth - 0.5 * (dc + dd)
            storage[index] = result.storage[index] - numerical_release
            continuity[index] = flow_difference - lat - gain - numerical_release
    incoming_error = result.upstream - source - incoming
    outgoing_error = result.outflow - outgoing - result.outlet
    surface_error = np.maximum.reduce((np.abs(result.rainfall - expected_rainfall),
        np.abs(result.runoff - expected_runoff), np.abs(result.evaporation - expected_evaporation)))
    ground = result.groundwater_rhs.ravel()
    expected_ground = -np.bincount(cells[connected], weights=result.exchange[connected], minlength=head.size)
    tolerance = absolute + relative * (np.abs(result.upstream) + np.abs(result.outflow)
        + np.abs(result.lateral) + np.abs(result.exchange) + np.abs(result.storage))
    edge_tolerance = absolute + relative * np.maximum(np.abs(expected_edges), np.abs(result.connection_flows))
    diversion_tolerance = absolute + relative * np.maximum(np.abs(expected_diversions), np.abs(result.diversion))
    network_error = math.fsum(continuity) + math.fsum(incoming_error) - math.fsum(outgoing_error)
    magnitude = np.abs(continuity)
    scaled_continuity = np.divide(magnitude, tolerance, out=np.where(magnitude == 0., 0., np.inf),
                                 where=tolerance > 0.)
    continuity_rms = float(np.sqrt(np.mean(continuity ** 2)))
    scaled_rms = float(np.sqrt(np.mean(scaled_continuity ** 2)))
    volume_tolerance = absolute + relative * np.abs(result.storage_volume)
    check = (np.all(np.isfinite(result.depth) & (result.depth >= 0.) & (result.outflow >= 0.))
        and np.all(np.isfinite(result.courant) & (result.courant >= 0.)) and branch_failures == 0
        and manning_bracket_failures == 0
        and np.all(scaled_continuity <= 1.) and scaled_rms <= 1.
        and np.all(np.abs(exchange) <= tolerance)
        and np.all(np.abs(storage) <= tolerance) and np.all(np.abs(depth_error) <= package.depth_tolerance)
        and np.all(np.abs(volume_error) <= volume_tolerance)
        and np.all(np.abs(incoming_error) <= tolerance) and np.all(np.abs(outgoing_error) <= tolerance)
        and np.all(np.abs(surface_error) <= tolerance)
        and np.all(np.abs(result.connection_flows - expected_edges) <= edge_tolerance)
        and np.all(np.abs(result.diversion - expected_diversions) <= diversion_tolerance)
        and np.all(np.abs(ground - expected_ground) <= absolute + relative * np.abs(expected_ground))
        and abs(network_error) <= math.fsum(tolerance))
    return dict(accepted=bool(check), continuity_max=float(np.max(np.abs(continuity))),
        continuity_rms=continuity_rms, continuity_scaled_rms=scaled_rms, exchange_max=float(np.max(np.abs(exchange))),
        network_residual=float(network_error), storage_max=float(np.max(np.abs(storage))),
        storage_volume_max=float(np.max(np.abs(volume_error))), surface_max=float(np.max(surface_error)),
        courant_branch_failures=int(branch_failures),
        depth_max=float(np.max(np.abs(depth_error))), exchange_balance_max=float(np.max(np.abs(ground - expected_ground))))
