# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native implicit derivatives of accepted SFR solves.

Only reach-local slopes are retained. The same DAG as the physical solve
propagates inlet perturbations downstream and outlet cotangents upstream.
The Newton preconditioner includes local leakage, not this routed coupling.
"""
from contextlib import contextmanager

import numpy as np
import warp as wp

from ..physics.sfr_kernels import (
    ChannelData, ReachConnections, ReachModes, SurfaceWater, _depth, _exchange,
    _reach_hydraulics,
)
from ..physics.sfr_xsections import PackedSections, ReachHydraulics, section_terms
from .npf662_kernels import stream_cell

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@contextmanager
def entry_channel(workspace):
    """Bind physical entry histories for re-evaluation, always restore acceptance."""
    if len(workspace.sfr_routers) != 1:
        raise ValueError("Native SFR derivatives require a single routing package")
    package, router = next(iter(workspace._sfr_geometry.values()))
    if router.host_router is not None:
        raise ValueError("SFR derivatives require the device route")
    accepted = router.resident_state
    try:
        router.update_channel(previous=package.previous, timestep=package.timestep)
        yield package, router
    finally:
        router.update_channel(previous=accepted, timestep=package.timestep)


@wp.kernel
def _remove_local(source: wp.array(dtype=wp.float64), cells: wp.array(dtype=wp.vec4d),
                  slots: wp.array(dtype=wp.int32), target: wp.array(dtype=wp.float64)):
    i = wp.tid()
    target[i] = source[i]-stream_cell(i, cells, slots)[1]


@wp.func
def _section_slopes(d: wp.float64, reach: ReachHydraulics, discharge: wp.float64):
    """Depth derivatives of area, wetted perimeter, top width and Manning flow.

    Each segment's area derivative is its wet horizontal length. Include
    vertical walls in adjacent segment conveyance as in section_terms.
    """
    zero = wp.float64(0.)
    one = wp.float64(1.)
    a = wp.float64(2.)/wp.float64(3.)
    if reach.last-reach.first < 2:
        return wp.vec4d(reach.width, zero, zero, (one+a)*discharge/d)
    slope = wp.vec4d(wp.float64(0.))
    for j in range(reach.first, reach.last-1):
        left, right = reach.points[j], reach.points[j+1]
        bottom, top = wp.min(left[1], right[1]), wp.max(left[1], right[1])
        width = right[0]-left[0]
        dw = wp.float64(0.)
        if d <= bottom:
            width = zero
        elif d < top:
            dw = width/(top-bottom)
            width = dw*(d-bottom)
        submerged = wp.max(wp.min(d, top)-bottom, zero)
        face = wp.sqrt(width*width+submerged*submerged)
        df = wp.float64(0.)
        if bottom < d and d < top:
            df = face/(d-bottom)
        if j > reach.first:
            prior = reach.points[j-1]
            if prior[0] == left[0] and prior[1] > left[1]:
                face += wp.min(d, prior[1])-left[1]
                if d < prior[1]:
                    df += one
        if j < reach.last-2:
            following = reach.points[j+2]
            if following[0] == right[0] and following[1] > right[1]:
                face += wp.min(d, following[1])-right[1]
                if d < following[1]:
                    df += one
        area = width*(wp.max(d-top, zero)+wp.float64(.5)*submerged)
        dq = wp.float64(0.)
        if face > zero and area > zero:
            dq = reach.manning*(area/face)**a*((one+a)*width-a*area*df/face)/left[2]
        slope += wp.vec4d(width, df, dw, dq)
    return slope


@wp.func
def _endpoint(q: wp.float64, reach: ReachHydraulics, rough: wp.float64,
              tolerance: wp.float64, limit: int):
    """Depth and area derivatives in endpoint discharge and Manning n."""
    if q == wp.float64(0.):
        # A dry initial condition is fixed. The inverse at zero has no
        # finite derivative for a perturbation into the wet branch.
        return wp.vec4d(wp.float64(0.))
    d = _depth(q, reach, tolerance, limit)
    if d <= wp.float64(1.e-5):
        return wp.vec4d(wp.float64(-1.))
    slopes = _section_slopes(d, reach, q)
    dq = wp.float64(1.)/slopes[3]
    dn = dq*q/rough
    return wp.vec4d(dq, dn, slopes[0]*dq, slopes[0]*dn)


@wp.struct
class ReachLinearization:
    # Partial of (depth, downstream discharge, groundwater exchange)
    # wrt (head, inlet, runoff, rain, bed K, n, old inlet, old outlet, ET, stage).
    partial: wp.array2d(dtype=wp.vec3d)
    advance: wp.array(dtype=wp.int32)
    fixed_history: wp.array(dtype=wp.int32)
    diversion: wp.array(dtype=wp.vec2d)


@wp.kernel
def _prepare(geometry: wp.array2d(dtype=wp.float64), mapping: wp.array(dtype=wp.int32),
             head: wp.array(dtype=wp.float64), depth: wp.array(dtype=wp.float64),
             inlet: wp.array(dtype=wp.float64), outlet: wp.array(dtype=wp.float64),
             surface: SurfaceWater, errors: wp.array(dtype=wp.int32),
             diagnostics: wp.array(dtype=wp.vec3d), channel: ChannelData,
             sections: PackedSections, modes: ReachModes, links: ReachConnections,
             units: wp.float64, tolerance: wp.float64, limit: int, op: ReachLinearization,
             invalid: wp.array(dtype=wp.int32)):
    i = wp.tid()
    zero, one, half = wp.float64(0.), wp.float64(1.), wp.float64(.5)
    status = modes.status[i]
    d, u, q = depth[i], inlet[i], outlet[i]
    if status == 0:
        return
    if errors[i] != 0 or d <= wp.float64(1.e-5):
        wp.atomic_max(invalid, 0, i+1)
        return

    # Sequential diversion priorities apply to remaining, not total flow.
    remaining = q
    for j in range(links.diversion_offsets[i], links.diversion_offsets[i+1]):
        if modes.status[links.diversion_targets[j]] != 0:
            priority = links.diversion_priorities[j]
            target = links.diversion_values[j]
            if priority == 2:
                op.diversion[j] = wp.vec2d(target, remaining)
            elif priority == 1 and remaining > target:
                op.diversion[j] = wp.vec2d(one, -one)
            elif priority == 4 and remaining < target:
                op.diversion[j] = wp.vec2d(one, zero)
            elif priority >= 3 and remaining >= target:
                op.diversion[j] = wp.vec2d(zero, one)
            remaining -= links.diversion_rates[j]

    length = geometry[i, 0]
    rough = geometry[i, 6]
    reach = _reach_hydraulics(i, geometry, mapping[i] >= 0, units, sections)
    terms = section_terms(d, reach, True)
    slopes = _section_slopes(d, reach, terms[3])
    forcing = surface.forcing[i]
    surface_supply = wp.max(u+forcing[0]+forcing[1], zero)
    exhausted = surface_supply <= forcing[2]*length*terms[2]
    lateral_d = wp.float64(0.)
    if not exhausted:
        lateral_d = -forcing[2]*length*slopes[2]
    capped = _exchange(d, head[i], reach) < -(surface_supply-surface.budget[i][2])
    gain_h, gain_k, gain_d = zero, zero, zero
    if capped:
        gain_d = -lateral_d
    elif mapping[i] >= 0:
        drop = wp.max(head[i], reach.top-reach.thickness)-reach.top-d
        if head[i] > reach.top-reach.thickness:
            gain_h = reach.bed_factor*terms[1]
        gain_k = length/reach.thickness*terms[1]*drop
        gain_d = reach.bed_factor*(slopes[1]*drop-terms[1])

    # Eliminate depth and discharge from the implicit continuity equation.
    # These coefficients are evaluated once per accepted step, never in Krylov.
    coupled = lateral_d+gain_d
    transient = status == 1 and channel.dt[0] > zero
    di, do, dn = zero, zero, zero
    ci, co, ca, cb, cn = zero, zero, zero, zero, zero
    denominator = wp.float64(1.)
    if transient:
        op.advance[i] = 1
        if channel.upstream[i] == zero:
            op.fixed_history[i] = 1
            wp.atomic_max(invalid, 1, i+1)
        a = _endpoint(channel.upstream[i], reach, rough, tolerance, limit)
        c = _endpoint(u, reach, rough, tolerance, limit)
        e = _endpoint(q, reach, rough, tolerance, limit)
        if a[0] < zero or c[0] <= zero or e[0] <= zero:
            wp.atomic_max(invalid, 0, i+1)
            return
        di, do, dn = half*c[0], half*e[0], half*(c[1]+e[1])
        scale = length/channel.dt[0]
        if diagnostics[i][2] > one:
            ci, co, ca = -one+scale*c[2], one, -scale*a[2]
            cn = scale*(c[3]-a[3])
        else:
            if channel.downstream[i] == zero:
                op.fixed_history[i] += 2
                wp.atomic_max(invalid, 1, i+1)
            b = _endpoint(channel.downstream[i], reach, rough, tolerance, limit)
            if b[0] < zero:
                wp.atomic_max(invalid, 0, i+1)
                return
            weight = channel.weight
            ci = -weight+half*scale*c[2]
            co = weight+half*scale*e[2]
            ca = weight-one-half*scale*a[2]
            cb = one-weight-half*scale*b[2]
            cn = half*scale*(c[3]+e[3]-a[3]-b[3])
        denominator = co-do*coupled
    elif status == 1:
        denominator = slopes[3]-half*coupled
        if wp.abs(terms[3]-half*(u+q)) > wp.float64(4.)*wp.abs(denominator)*tolerance+wp.float64(1.e-12):
            wp.atomic_max(invalid, 0, i+1)
            return
    if denominator <= zero or not wp.isfinite(denominator):
        wp.atomic_max(invalid, 0, i+1)
        return

    for col in range(10):
        du = wp.float64(col == 1)
        dm = wp.float64(col == 5)
        lateral = wp.float64(col == 2 or col == 3)-wp.float64(col == 8)*length*terms[2]
        if exhausted:
            lateral = -du
        gain = gain_h*wp.float64(col == 0)+gain_k*wp.float64(col == 4)
        if capped:
            gain = -du-lateral
        source = lateral+gain
        dd, dq = zero, zero
        if transient:
            dd = di*du+dn*dm
            rhs = source-ci*du-ca*wp.float64(col == 6)-cb*wp.float64(col == 7)-cn*dm
            dq = (rhs+coupled*dd)/denominator
            dd += do*dq
        else:
            dd = wp.float64(col == 9)
            if status == 1:
                dd = (du+half*source+terms[3]*dm/rough)/denominator
            dq = du+source+coupled*dd
        op.partial[i, col] = wp.vec3d(dd, dq, gain+gain_d*dd)


@wp.kernel
def _check_fixed_history(mask: wp.array(dtype=wp.int32), direction: wp.array2d(dtype=wp.float64),
                         invalid: wp.array(dtype=wp.int32)):
    i = wp.tid()
    if (((mask[i] & 1) != 0 and direction[i, 0] != wp.float64(0.)) or
            ((mask[i] & 2) != 0 and direction[i, 1] != wp.float64(0.))):
        wp.atomic_max(invalid, 0, i+1)


@wp.struct
class RoutingBuffers:
    control: wp.array2d(dtype=wp.float64)
    previous: wp.array2d(dtype=wp.float64)
    evaporation: wp.array(dtype=wp.float64)
    stage: wp.array(dtype=wp.float64)
    diversion: wp.array(dtype=wp.float64)
    flux: wp.array2d(dtype=wp.float64)
    endpoint: wp.array2d(dtype=wp.float64)
    routed: wp.array(dtype=wp.float64)
    diverted: wp.array(dtype=wp.float64)


# Modes 0, 1, 2 are the physical operator, the negative parameter
# residual and the observation operator respectively.
@wp.kernel
def _tangent(order: wp.array(dtype=wp.int32), mapping: wp.array(dtype=wp.int32),
             links: ReachConnections, op: ReachLinearization,
             free: wp.array(dtype=wp.int32), scale: wp.array(dtype=wp.float64),
             b: RoutingBuffers, x: wp.array(dtype=wp.float64),
             y: wp.array(dtype=wp.float64), mode: int):
    i = order[wp.tid()]
    cell = mapping[i]
    upstream = wp.float64(0.)
    for j in range(links.offsets[i], links.offsets[i+1]):
        diversion = links.diversion_indices[j]
        if diversion >= 0:
            upstream += b.diverted[diversion]
        else:
            upstream += links.fractions[j]*b.routed[links.parents[j]]
    result = wp.vec3d(wp.float64(0.))
    if cell >= 0 and (mode != 0 or free[cell] != 0):
        result = op.partial[i, 0]*x[cell]
    if mode != 0:
        upstream += b.control[i, 0]
        for col in range(1, 5):
            result += op.partial[i, col+1]*b.control[i, col]
        if b.previous.shape[0] > 0:
            result += op.partial[i, 6]*b.previous[i, 0]+op.partial[i, 7]*b.previous[i, 1]
        result += op.partial[i, 8]*b.evaporation[i]+op.partial[i, 9]*b.stage[i]
    result += op.partial[i, 1]*upstream
    remaining = result[1]
    for j in range(links.diversion_offsets[i], links.diversion_offsets[i+1]):
        diverted = op.diversion[j][0]*remaining
        if mode != 0:
            diverted += op.diversion[j][1]*b.diversion[j]
        b.diverted[j] = diverted
        remaining -= diverted
    b.routed[i] = remaining
    if mode == 2:
        b.flux[i, 0] = result[0]
        b.flux[i, 1] = result[1]
        b.flux[i, 2] = result[2]
        if b.previous.shape[0] > 0:
            b.endpoint[i, 0] = wp.where(op.advance[i] == 1, upstream, b.previous[i, 0])
            b.endpoint[i, 1] = result[1]
    elif cell >= 0 and free[cell] != 0:
        if mode == 0:
            wp.atomic_add(y, cell, result[2]/scale[cell])
        else:
            wp.atomic_sub(y, cell, result[2])


@wp.kernel
def _reverse(order: wp.array(dtype=wp.int32), mapping: wp.array(dtype=wp.int32),
             links: ReachConnections, op: ReachLinearization,
             free: wp.array(dtype=wp.int32), scale: wp.array(dtype=wp.float64),
             b: RoutingBuffers, x: wp.array(dtype=wp.float64),
             y: wp.array(dtype=wp.float64), mode: int):
    i = order[order.shape[0]-1-wp.tid()]
    cell = mapping[i]
    out_bar = b.routed[i]
    for j in range(links.diversion_offsets[i+1]-1, links.diversion_offsets[i]-1, -1):
        diverted_bar = b.diverted[j]-out_bar
        out_bar += op.diversion[j][0]*diverted_bar
        if mode != 0:
            b.diversion[j] += op.diversion[j][1]*diverted_bar
    bar = wp.vec3d(wp.float64(0.), out_bar, wp.float64(0.))
    inlet_bar = wp.float64(0.)
    if mode == 2:
        bar += wp.vec3d(b.flux[i, 0], b.flux[i, 1], b.flux[i, 2])
        if b.previous.shape[0] > 0:
            bar[1] += b.endpoint[i, 1]
            if op.advance[i] == 1:
                inlet_bar = b.endpoint[i, 0]
            else:
                b.previous[i, 0] += b.endpoint[i, 0]
    elif cell >= 0 and free[cell] != 0:
        bar[2] = wp.where(mode == 0, x[cell], -x[cell])
    inlet_bar += wp.dot(op.partial[i, 1], bar)
    for j in range(links.offsets[i], links.offsets[i+1]):
        diversion = links.diversion_indices[j]
        if diversion >= 0:
            wp.atomic_add(b.diverted, diversion, inlet_bar)
        else:
            wp.atomic_add(b.routed, links.parents[j], links.fractions[j]*inlet_bar)
    if mode != 0:
        b.control[i, 0] += inlet_bar
        for col in range(1, 5):
            b.control[i, col] += wp.dot(op.partial[i, col+1], bar)
        if b.previous.shape[0] > 0:
            b.previous[i, 0] += wp.dot(op.partial[i, 6], bar)
            b.previous[i, 1] += wp.dot(op.partial[i, 7], bar)
        b.evaporation[i] += wp.dot(op.partial[i, 8], bar)
        b.stage[i] += wp.dot(op.partial[i, 9], bar)
    if cell >= 0:
        head_bar = wp.dot(op.partial[i, 0], bar)
        if mode != 0:
            wp.atomic_add(y, cell, head_bar)
        elif free[cell] != 0:
            wp.atomic_add(y, cell, head_bar/scale[cell])


class ReachState:
    """Inputs to local implicit differentiation at one accepted endpoint.

    A checkpoint owns the time-varying device fields. Referenced immutable
    graph topology and level schedules are shared across checkpoints.
    """

    def __init__(self, package, router, *, snapshot=False):
        self.memory_bytes = 0

        def keep(array):
            if not snapshot or not array.size:
                return array
            result = wp.clone(array)
            self.memory_bytes += result.capacity
            return result

        self.count = router.count
        self.levels = package.network.levels
        self.storage = package.previous is not None
        self.fixed_stage = np.any(package.reach_status < 0)
        self.mapping = router.mapping
        surface = SurfaceWater()
        surface.forcing = keep(router.surface.forcing)
        surface.budget = keep(router.surface.budget)
        sections = PackedSections()
        sections.points = keep(router.sections.points)
        sections.offsets = keep(router.sections.offsets)
        modes = ReachModes()
        modes.status = keep(router.modes.status)
        modes.stage = keep(router.modes.stage)
        channel = ChannelData()
        channel.upstream = keep(router.channel.upstream)
        channel.downstream = keep(router.channel.downstream)
        channel.dt = keep(router.channel.dt)
        channel.weight = router.channel.weight
        channel.max_picard = router.channel.max_picard
        edges = router.connections
        self.connections = links = ReachConnections()
        links.offsets = edges.offsets
        links.parents = edges.parents
        links.diversion_indices = edges.diversion_indices
        links.diversion_offsets = edges.diversion_offsets
        links.diversion_targets = edges.diversion_targets
        links.diversion_priorities = edges.diversion_priorities
        links.fractions = keep(edges.fractions)
        links.diversion_values = keep(edges.diversion_values)
        links.diversion_rates = keep(edges.diversion_rates)
        self.outflow = keep(router.outflow)
        self.inputs = [keep(router.inputs[0]), self.mapping, keep(router.head), keep(router.depth),
                       keep(router.upstream), self.outflow, surface, keep(router.errors), keep(router.diagnostics),
                       channel, sections, modes, links, package.unit_conversion, package.depth_tolerance,
                       package.max_iterations]


class StreamActions:
    def __init__(self, op, state, *, restored=False):
        w = op.w
        dev = self.device = wp.get_device(w.device)
        n = state.count
        partial = ReachLinearization()
        partial.partial = wp.zeros((n, 10), dtype=wp.vec3d, device=dev)
        partial.advance = wp.zeros(n, dtype=wp.int32, device=dev)
        partial.fixed_history = wp.zeros(n, dtype=wp.int32, device=dev)
        partial.diversion = wp.zeros(state.connections.diversion_rates.size, dtype=wp.vec2d, device=dev)
        invalid = wp.zeros(2, dtype=wp.int32, device=dev)
        wp.launch(_prepare, dim=n, device=dev, inputs=[*state.inputs, partial, invalid])
        failure, fixed = map(int, invalid.numpy())
        self.fixed_history = partial.fixed_history if fixed else None
        self.invalid = invalid
        if failure:
            raise ValueError(f"SFR requires wet, converged reaches with nonsingular slopes. Check reach {failure-1}")
        # CPU Warp executes the ordered lanes serially as in SFRRouter.
        # CUDA dependencies require a launch boundary between graph levels.
        levels = state.levels
        if dev.is_cpu:
            levels = [np.concatenate(levels)]
        self.order = [wp.array(level, dtype=wp.int32, device=dev) for level in levels]
        b = self.buffers = RoutingBuffers()
        b.flux = wp.zeros((n, 3), dtype=wp.float64, device=dev)
        b.routed = wp.empty_like(state.outflow)
        b.diverted = wp.empty_like(state.connections.diversion_rates)
        b.control = wp.zeros((n, 5), dtype=wp.float64, device=dev)
        b.evaporation = wp.zeros_like(state.outflow)
        b.stage = wp.zeros_like(state.outflow)
        b.diversion = wp.zeros_like(state.connections.diversion_rates)
        b.previous = wp.zeros((n if state.storage else 0, 2), dtype=wp.float64, device=dev)
        b.endpoint = wp.zeros_like(b.previous)
        self.outputs = {"sfr": b.flux}
        op.fields["sfr"] = b.control
        op.fields["sfr_evaporation"] = b.evaporation
        if state.fixed_stage:
            op.fields["sfr_stage"] = b.stage
        if b.diversion.size:
            op.fields["sfr_diversion"] = b.diversion
        if b.previous.size:
            op.fields["sfr_previous"] = b.previous
            self.outputs["sfr_state"] = b.endpoint
        self.inputs = [state.mapping, state.connections, partial, w.free, w.scale, b]
        if restored:
            return
        op.diagonal = wp.empty_like(w.operator_tangent)
        wp.launch(_remove_local, dim=w.n, device=dev,
                  inputs=[w.operator_tangent, w.sfr_cells, w.sfr_slots, op.diagonal])

    def apply(self, x, y, *, mode, reverse):
        if mode == 1 and not reverse and self.fixed_history is not None:
            self.invalid.zero_()
            wp.launch(_check_fixed_history, dim=self.fixed_history.size, device=self.device,
                      inputs=[self.fixed_history, self.buffers.previous, self.invalid])
            failure = int(self.invalid.numpy()[0])
            if failure:
                raise ValueError(f"Cannot perturb dry SFR history at reach {failure-1}")
        if reverse:
            self.buffers.routed.zero_()
            self.buffers.diverted.zero_()
        for order in reversed(self.order) if reverse else self.order:
            wp.launch(_reverse if reverse else _tangent, dim=order.size, device=self.device,
                      inputs=[order, *self.inputs, x, y, mode])
