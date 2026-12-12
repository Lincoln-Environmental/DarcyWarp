# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native implicit derivatives of accepted SFR solves.

Only reach-local slopes are retained. The same DAG as the physical solve
propagates inlet perturbations downstream and outlet cotangents upstream.
The Newton preconditioner includes local leakage, not this routed coupling.
"""
from contextlib import ExitStack, contextmanager

import numpy as np
import warp as wp

from ..physics.sfr_kernels import (
    ChannelData, ReachConnections, ReachModes, SurfaceWater, _depth, _exchange,
    _reach_hydraulics, _smooth, _surface_wetting,
)
from ..physics.sfr_xsections import PackedSections, ReachHydraulics, section_terms
from .npf662_kernels import stream_cell

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@contextmanager
def entry_channel(workspace):
    """Bind physical entry histories for re-evaluation, always restore acceptance."""
    pairs = tuple(workspace._sfr_geometry.values())
    if tuple(router for package, router in pairs) != workspace.sfr_routers:
        raise RuntimeError("Routing workspace package order changed")
    with ExitStack() as restore:
        for package, router in pairs:
            if router.host_router is not None:
                raise ValueError("SFR derivatives require the device route")
            restore.callback(router.update_channel, previous=router.resident_state, timestep=package.timestep)
            router.update_channel(previous=package.previous, timestep=package.timestep)
        yield pairs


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
def _bed_width(reach: ReachHydraulics):
    """Right derivative of area at the first wetted depth."""
    if reach.last-reach.first < 2:
        return reach.width
    width = wp.float64(0.)
    for j in range(reach.first, reach.last-1):
        left, right = reach.points[j], reach.points[j+1]
        if left[1] == wp.float64(0.) and right[1] == wp.float64(0.):
            width += right[0]-left[0]
    return width


@wp.func
def _smooth_slope(d: wp.float64):
    """Derivative of the SFR bed and discharge wetting function."""
    threshold = wp.float64(1.e-5)
    if d > threshold-wp.float64(1.e-14):
        return wp.float64(0.)
    return wp.float64(2.)*(wp.float64(1.)-d/threshold)/threshold


@wp.func
def _surface_slope(d: wp.float64):
    """Derivative of the distinct evaporation width interpolation."""
    threshold = wp.float64(1.e-5)
    interval = threshold*wp.float64(1.e-5)
    if d <= wp.float64(0.) or d >= threshold:
        return wp.float64(0.)
    if interval <= d and d < threshold-interval:
        return wp.float64(1.)/threshold
    x = wp.min(d, threshold-d)/interval
    return x*(wp.float64(4.)-wp.float64(3.)*x)


@wp.func
def _endpoint(q: wp.float64, reach: ReachHydraulics, rough: wp.float64,
              tolerance: wp.float64, limit: int):
    """Depth and area derivatives in endpoint discharge and Manning n."""
    if q == wp.float64(0.):
        # Hold a dry endpoint fixed in discharge coordinates. Depth
        # coordinates instead use the right derivative of its wetted area.
        return wp.vec4d(wp.float64(0.))
    d = _depth(q, reach, tolerance, limit)
    if d <= wp.float64(0.):
        return wp.vec4d(wp.float64(-1.))
    slopes = _section_slopes(d, reach, q)
    rating = slopes[3]
    # _depth uses the unsmoothed closed form for wide sections and
    # inverts the smoothed Manning equation for tabular sections.
    if reach.last-reach.first >= 2 and d <= wp.float64(1.e-5):
        rating = _smooth(d)*rating+_smooth_slope(d)*section_terms(d, reach, True)[3]
    if rating <= wp.float64(0.):
        return wp.vec4d(wp.float64(-1.))
    dq = wp.float64(1.)/rating
    dn = dq*q/rough
    return wp.vec4d(dq, dn, slopes[0]*dq, slopes[0]*dn)


@wp.struct
class ReachLinearization:
    # Partial of (depth, downstream discharge, groundwater exchange)
    # wrt (head, inlet, runoff, rain, bed K, n, old inlet, old outlet, ET, stage,
    #  previous inlet depth, previous outlet depth).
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
    if errors[i] != 0 or d < zero or not wp.isfinite(d):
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
    slopes = wp.vec4d(wp.float64(0.))
    if d > zero:
        slopes = _section_slopes(d, reach, terms[3])
    forcing = surface.forcing[i]
    supply = wp.max(u+forcing[0]+forcing[1], zero)
    wet = _surface_wetting(d)
    surface_area = length*terms[2]*wet
    exhausted = supply <= forcing[2]*surface_area
    lateral_d = wp.float64(0.)
    if not exhausted:
        lateral_d = -forcing[2]*length*(slopes[2]*wet+terms[2]*_surface_slope(d))

    # A fixed-stage reach can be dry either because its specified stage
    # lies below the bed or because leakage depleted the entire supply.
    # Only the latter consumes all available inflow and cancels evaporation.
    depleted_stage = status < 0 and d == zero and modes.stage[i] > reach.top
    capped = depleted_stage or _exchange(d, head[i], reach) < -(supply-surface.budget[i][2])
    gain_h, gain_k, gain_d = zero, zero, zero
    bed_wetting = _smooth(d)
    if capped:
        gain_d = -lateral_d
    elif mapping[i] >= 0 and d > zero:
        drop = wp.max(head[i], reach.top-reach.thickness)-reach.top-d
        if head[i] > reach.top-reach.thickness:
            gain_h = reach.bed_factor*terms[1]*bed_wetting
        gain_k = length/reach.thickness*terms[1]*drop*bed_wetting
        perimeter_d = slopes[1]*bed_wetting+terms[1]*_smooth_slope(d)
        gain_d = reach.bed_factor*(perimeter_d*drop-terms[1]*bed_wetting)

    # A zero inlet is a prescribed dry endpoint. A perturbation through
    # zero discharge has no finite inverse Manning derivative. Record
    # restricted directions and check them in the routed tangent sweep.
    transient = status == 1 and channel.dt[0] > zero
    if status == 1 and (transient or d == zero) and u == zero:
        op.fixed_history[i] = 4
    if status == 1 and d == zero:
        if u != zero or q != zero:
            wp.atomic_max(invalid, 0, i+1)
            return
        if forcing[0]+forcing[1] == zero:
            op.fixed_history[i] += 8
        if not transient:
            wp.atomic_max(invalid, 1, i+1)
            return
    if op.fixed_history[i] != 0:
        wp.atomic_max(invalid, 1, i+1)

    # Eliminate depth and discharge from the implicit continuity equation.
    # These coefficients are evaluated once per accepted step, never in Krylov.
    coupled = lateral_d+gain_d
    di, do, dn = zero, zero, zero
    ci, co, ca, cb, cn = zero, zero, zero, zero, zero
    old_di, old_do = zero, zero
    discharge = terms[3]
    denominator = wp.float64(1.)
    if transient:
        op.advance[i] = 1
        if channel.upstream[i] == zero:
            op.fixed_history[i] += 1
            wp.atomic_max(invalid, 1, i+1)
        a = _endpoint(channel.upstream[i], reach, rough, tolerance, limit)
        c = _endpoint(u, reach, rough, tolerance, limit)
        e = _endpoint(q, reach, rough, tolerance, limit)
        if a[0] < zero or c[0] < zero or e[0] < zero:
            wp.atomic_max(invalid, 0, i+1)
            return
        di, do, dn = half*c[0], half*e[0], half*(c[1]+e[1])
        scale = length/channel.dt[0]
        area_scale = scale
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
            area_scale = half*scale
            weight = channel.weight
            ci = -weight+area_scale*c[2]
            co = weight+area_scale*e[2]
            ca = weight-one-area_scale*a[2]
            cb = one-weight-area_scale*b[2]
            cn = area_scale*(c[3]+e[3]-a[3]-b[3])
            old_do = -area_scale*_bed_width(reach)
            if b[0] > zero:
                old_do = cb/b[0]
        old_di = -area_scale*_bed_width(reach)
        if a[0] > zero:
            old_di = ca/a[0]
        if q == zero:
            # Solve in downstream depth at a dry outlet. Q'(0+) = 0,
            # yet the area term generally has a finite positive slope.
            do = half
            co = zero
            if diagnostics[i][2] <= one:
                co = area_scale*_bed_width(reach)
            if d == zero and (co == zero or (reach.bed_factor > zero and head[i] > reach.top)):
                # A pointed dry bed or unstable groundwater emergence has
                # no regular depth root. Stay on the dormant branch.
                op.fixed_history[i] += 16
                return
        denominator = co-do*coupled
    elif status == 1:
        rating = slopes[3]
        if reach.last-reach.first >= 2 or (reach.bed_factor > zero and not capped):
            discharge = terms[3]*bed_wetting
            rating = slopes[3]*bed_wetting+terms[3]*_smooth_slope(d)
        denominator = rating-half*coupled
        if wp.abs(discharge-half*(u+q)) > wp.float64(4.)*wp.abs(denominator)*tolerance+wp.float64(1.e-12):
            wp.atomic_max(invalid, 0, i+1)
            return
    if denominator <= zero or not wp.isfinite(denominator):
        wp.atomic_max(invalid, 0, i+1)
        return

    for col in range(12):
        du = wp.float64(col == 1)
        dm = wp.float64(col == 5)
        lateral = wp.float64(col == 2 or col == 3)-wp.float64(col == 8)*surface_area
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
            rhs -= old_di*wp.float64(col == 10)+old_do*wp.float64(col == 11)
            change = (rhs+coupled*dd)/denominator
            dd += do*change
            if q > zero:
                dq = change
        else:
            dd = wp.float64(col == 9 and d > zero)
            if status == 1:
                dd = (du+half*source+discharge*dm/rough)/denominator
            dq = du+source+coupled*dd
        op.partial[i, col] = wp.vec3d(dd, dq, gain+gain_d*dd)


@wp.struct
class RoutingBuffers:
    control: wp.array2d(dtype=wp.float64)
    previous: wp.array2d(dtype=wp.float64)
    previous_depth: wp.array2d(dtype=wp.float64)
    invalid: wp.array(dtype=wp.int32)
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
        mask = op.fixed_history[i]
        if mask != 0 and mode == 1:
            zero = wp.float64(0.)
            if ((mask & 4) != 0 and upstream != zero) or (
                    (mask & 8) != 0 and b.control[i, 1]+b.control[i, 2] != zero):
                wp.atomic_max(b.invalid, 0, i+1)
            if b.previous.shape[0] > 0:
                if ((mask & 1) != 0 and b.previous[i, 0] != zero) or (
                        (mask & 2) != 0 and b.previous[i, 1] != zero):
                    wp.atomic_max(b.invalid, 0, i+1)
                if (mask & 16) != 0 and (b.previous_depth[i, 0] != zero or b.previous_depth[i, 1] != zero):
                    wp.atomic_max(b.invalid, 0, i+1)
        for col in range(1, 5):
            result += op.partial[i, col+1]*b.control[i, col]
        if b.previous.shape[0] > 0:
            result += op.partial[i, 6]*b.previous[i, 0]+op.partial[i, 7]*b.previous[i, 1]
            result += op.partial[i, 10]*b.previous_depth[i, 0]+op.partial[i, 11]*b.previous_depth[i, 1]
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
    if (op.fixed_history[i] & 4) != 0:
        inlet_bar = wp.float64(0.)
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
            b.previous_depth[i, 0] += wp.dot(op.partial[i, 10], bar)
            b.previous_depth[i, 1] += wp.dot(op.partial[i, 11], bar)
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
        self.transient = package.timestep is not None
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


class StreamState:
    """The entry channel histories belong to the same groundwater step."""

    def __init__(self, pairs, *, snapshot=False):
        self.packages = tuple(ReachState(package, router, snapshot=snapshot) for package, router in pairs)
        self.memory_bytes = sum(state.memory_bytes for state in self.packages)


class _NetworkActions:
    """One network sweep using views into the shared packed controls."""

    def __init__(self, op, state, buffers, package_index):
        self.package_index = package_index
        w = op.w
        dev = self.device = wp.get_device(w.device)
        n = state.count
        partial = ReachLinearization()
        partial.partial = wp.zeros((n, 12), dtype=wp.vec3d, device=dev)
        partial.advance = wp.zeros(n, dtype=wp.int32, device=dev)
        partial.fixed_history = wp.zeros(n, dtype=wp.int32, device=dev)
        partial.diversion = wp.zeros(state.connections.diversion_rates.size, dtype=wp.vec2d, device=dev)
        invalid = wp.zeros(2, dtype=wp.int32, device=dev)
        wp.launch(_prepare, dim=n, device=dev, inputs=[*state.inputs, partial, invalid])
        failure, fixed = map(int, invalid.numpy())
        self.fixed_history = partial.fixed_history if fixed else None
        self.invalid = invalid
        if failure:
            raise ValueError(f"SFR needs a converged, nonsingular root in package {package_index}, reach {failure-1}")
        # CPU Warp executes the ordered lanes serially as in SFRRouter.
        # CUDA dependencies require a launch boundary between graph levels.
        levels = state.levels
        if dev.is_cpu:
            levels = [np.concatenate(levels)]
        self.order = [wp.array(level, dtype=wp.int32, device=dev) for level in levels]
        self.buffers = buffers
        buffers.invalid = self.invalid
        buffers.routed = wp.empty_like(state.outflow)
        buffers.diverted = wp.empty_like(state.connections.diversion_rates)
        self.inputs = [state.mapping, state.connections, partial, w.free, w.scale, buffers]

    def apply(self, x, y, *, mode, reverse):
        check = mode == 1 and not reverse and self.fixed_history is not None
        if check:
            self.invalid.zero_()
        if reverse:
            self.buffers.routed.zero_()
            self.buffers.diverted.zero_()
        for order in reversed(self.order) if reverse else self.order:
            wp.launch(_reverse if reverse else _tangent, dim=order.size, device=self.device,
                      inputs=[order, *self.inputs, x, y, mode])
        if check:
            failure = int(self.invalid.numpy()[0])
            if failure:
                raise ValueError(f"Cannot perturb dry SFR history at reach {failure-1} in package {self.package_index}")


class StreamActions:
    """All networks share one aquifer operator and a single Krylov solve.

    Reach, diversion and storage tables are each packed in package order.
    A package without channel storage contributes no rows to the history table.
    """

    def __init__(self, op, state, *, restored=False):
        w = op.w
        dev = w.device
        n = sum(part.count for part in state.packages)
        nh = sum(part.count for part in state.packages if part.storage)
        nd = sum(part.connections.diversion_rates.size for part in state.packages)
        control = wp.zeros((n, 5), dtype=wp.float64, device=dev)
        evaporation = wp.zeros(n, dtype=wp.float64, device=dev)
        stage = wp.zeros_like(evaporation)
        diversion = wp.zeros(nd, dtype=wp.float64, device=dev)
        previous = wp.zeros((nh, 2), dtype=wp.float64, device=dev)
        previous_depth = wp.zeros_like(previous)
        endpoint = wp.zeros_like(previous)
        flux = wp.zeros((n, 3), dtype=wp.float64, device=dev)
        self.outputs = {"sfr": flux}
        op.fields["sfr"] = control
        op.fields["sfr_evaporation"] = evaporation
        if any(part.fixed_stage for part in state.packages):
            op.fields["sfr_stage"] = stage
        if nd:
            op.fields["sfr_diversion"] = diversion
        if nh:
            op.fields["sfr_previous"] = previous
            if any(part.transient for part in state.packages):
                op.fields["sfr_previous_depth"] = previous_depth
            self.outputs["sfr_state"] = endpoint

        self.networks = []
        start = history = edge = 0
        for index, part in enumerate(state.packages):
            stop = start+part.count
            count = part.connections.diversion_rates.size
            b = RoutingBuffers()
            b.control = control[start:stop]
            b.evaporation = evaporation[start:stop]
            b.stage = stage[start:stop]
            b.flux = flux[start:stop]
            b.diversion = diversion[edge:edge+count] if count else op.empty
            if part.storage:
                end = history+part.count
                b.previous = previous[history:end]
                b.previous_depth = previous_depth[history:end]
                b.endpoint = endpoint[history:end]
                history = end
            else:
                empty = wp.empty((0, 2), dtype=wp.float64, device=dev)
                b.previous = empty
                b.previous_depth = empty
                b.endpoint = empty
            self.networks.append(_NetworkActions(op, part, b, index))
            start = stop
            edge += count
        self.fixed_dry = any(network.fixed_history is not None for network in self.networks)
        if restored:
            return
        # stream_cell contains *all* packages' local slopes. Remove them
        # once before applying the fully routed actions in the Krylov loop.
        op.diagonal = wp.empty_like(w.operator_tangent)
        wp.launch(_remove_local, dim=w.n, device=dev,
                  inputs=[w.operator_tangent, w.sfr_cells, w.sfr_slots, op.diagonal])

    def apply(self, x, y, *, mode, reverse):
        for network in self.networks:
            network.apply(x, y, mode=mode, reverse=reverse)
