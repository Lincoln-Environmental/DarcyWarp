# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native routed actions for wetted rectangular SFR without channel storage.

Use the implicit midpoint balance at the accepted depths. The local slope
used for Newton preconditioning does not include upstream propagation.
"""
import numpy as np
import warp as wp

from ..physics.sfr_kernels import ReachConnections
from .npf662_kernels import stream_cell

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.kernel
def _remove_local(source: wp.array(dtype=wp.float64), cells: wp.array(dtype=wp.vec4d),
                  slots: wp.array(dtype=wp.int32), target: wp.array(dtype=wp.float64)):
    i = wp.tid()
    target[i] = source[i]-stream_cell(i, cells, slots)[1]


@wp.kernel
def _prepare(geometry: wp.array2d(dtype=wp.float64), mapping: wp.array(dtype=wp.int32),
             head: wp.array(dtype=wp.float64), depth: wp.array(dtype=wp.float64),
             inlet: wp.array(dtype=wp.float64), outlet: wp.array(dtype=wp.float64),
             forcing: wp.array(dtype=wp.vec3d), errors: wp.array(dtype=wp.int32),
             units: wp.float64, tolerance: wp.float64, partial: wp.array2d(dtype=wp.float64),
             invalid: wp.array(dtype=wp.int32)):
    i = wp.tid()
    d = depth[i]
    lateral = forcing[i][0]+forcing[i][1]
    if (errors[i] != 0 or d <= wp.float64(1.e-5) or inlet[i]+lateral <= wp.float64(0.)
            or outlet[i] <= wp.float64(0.)):
        wp.atomic_max(invalid, 0, i+1)
        return
    width, top, bed = geometry[i, 1], geometry[i, 2], geometry[i, 3]
    rough = geometry[i, 6]
    c = wp.float64(0.)
    dk = wp.float64(0.)
    dh = wp.float64(0.)
    if mapping[i] >= 0:
        area = width*geometry[i, 0]/bed
        c = area*geometry[i, 4]
        dk = area*(wp.max(head[i], top-bed)-top-d)
        if head[i] > top-bed:
            dh = c
    q = units*wp.sqrt(geometry[i, 5])*width*wp.pow(d, (wp.float64(5.)/wp.float64(3.)))/rough
    denom = (wp.float64(5.)/wp.float64(3.))*q/d+wp.float64(.5)*c
    if wp.abs(q-wp.float64(.5)*(inlet[i]+outlet[i])) > wp.float64(4.)*denom*tolerance+wp.float64(1.e-12):
        wp.atomic_max(invalid, 0, i+1)
    partial[i, 0] = c
    partial[i, 1] = dh
    partial[i, 2] = dk
    partial[i, 3] = q/rough
    partial[i, 4] = wp.float64(1.)/denom


# Modes 0, 1, 2 are the physical operator, the negative parameter
# residual and the observation operator respectively.
@wp.kernel
def _tangent(order: wp.array(dtype=wp.int32), mapping: wp.array(dtype=wp.int32),
             links: ReachConnections, p: wp.array2d(dtype=wp.float64),
             free: wp.array(dtype=wp.int32), scale: wp.array(dtype=wp.float64),
             control: wp.array2d(dtype=wp.float64), flux: wp.array2d(dtype=wp.float64),
             routed: wp.array(dtype=wp.float64), x: wp.array(dtype=wp.float64),
             y: wp.array(dtype=wp.float64), mode: int):
    i = order[wp.tid()]
    cell = mapping[i]
    upstream = wp.float64(0.)
    for j in range(links.offsets[i], links.offsets[i+1]):
        upstream += links.fractions[j]*routed[links.parents[j]]
    raw = wp.float64(0.)
    if cell >= 0 and (mode != 0 or free[cell] != 0):
        raw = p[i, 1]*x[cell]
    lateral = wp.float64(0.)
    resistance = wp.float64(0.)
    if mode != 0:
        upstream += control[i, 0]
        lateral = control[i, 1]+control[i, 2]
        raw += p[i, 2]*control[i, 3]
        resistance = p[i, 3]*control[i, 4]
    dd = p[i, 4]*(upstream+wp.float64(.5)*(lateral+raw)+resistance)
    gain = raw-p[i, 0]*dd
    routed[i] = upstream+lateral+gain
    if mode == 2:
        flux[i, 0] = dd
        flux[i, 1] = routed[i]
        flux[i, 2] = gain
    elif cell >= 0 and free[cell] != 0:
        if mode == 0:
            wp.atomic_add(y, cell, gain/scale[cell])
        else:
            wp.atomic_sub(y, cell, gain)


@wp.kernel
def _reverse(order: wp.array(dtype=wp.int32), mapping: wp.array(dtype=wp.int32),
             links: ReachConnections, p: wp.array2d(dtype=wp.float64),
             free: wp.array(dtype=wp.int32), scale: wp.array(dtype=wp.float64),
             control: wp.array2d(dtype=wp.float64), flux: wp.array2d(dtype=wp.float64),
             routed: wp.array(dtype=wp.float64), x: wp.array(dtype=wp.float64),
             y: wp.array(dtype=wp.float64), mode: int):
    i = order[order.shape[0]-1-wp.tid()]
    cell = mapping[i]
    out_bar = routed[i]
    gain_bar = wp.float64(0.)
    depth_bar = wp.float64(0.)
    if mode == 2:
        depth_bar = flux[i, 0]
        out_bar += flux[i, 1]
        gain_bar = flux[i, 2]
    elif cell >= 0 and free[cell] != 0:
        gain_bar = x[cell]
        if mode == 1:
            gain_bar = -gain_bar
    gain_bar += out_bar
    midpoint_bar = p[i, 4]*(depth_bar-p[i, 0]*gain_bar)
    raw_bar = gain_bar+wp.float64(.5)*midpoint_bar
    inlet_bar = out_bar+midpoint_bar
    for j in range(links.offsets[i], links.offsets[i+1]):
        wp.atomic_add(routed, links.parents[j], links.fractions[j]*inlet_bar)
    if mode != 0:
        control[i, 0] += inlet_bar
        control[i, 1] += out_bar+wp.float64(.5)*midpoint_bar
        control[i, 2] += out_bar+wp.float64(.5)*midpoint_bar
        control[i, 3] += p[i, 2]*raw_bar
        control[i, 4] += p[i, 3]*midpoint_bar
    if cell >= 0:
        if mode != 0:
            wp.atomic_add(y, cell, p[i, 1]*raw_bar)
        elif free[cell] != 0:
            wp.atomic_add(y, cell, p[i, 1]*raw_bar/scale[cell])


class StreamActions:
    def __init__(self, op):
        w = op.w
        if len(w.sfr_routers) != 1:
            raise ValueError("Native SFR derivatives require a single routing package")
        router = w.sfr_routers[0]
        package = op.solver._session.sfr_packages[0]
        if (package.storage_weight is not None or router.sections.points.size or package.network.diversions
                or router.has_evaporation or router.host_router is not None or np.any(package.reach_status != 1)):
            raise ValueError("Require active rectangular device-routed SFR without storage, evaporation or diversions")
        dev = self.device = wp.get_device(w.device)
        n = router.count
        partial = wp.empty((n, 5), dtype=wp.float64, device=dev)
        invalid = wp.zeros(1, dtype=wp.int32, device=dev)
        wp.launch(_prepare, dim=n, device=dev, inputs=[router.inputs[0], router.mapping,
                  router.head, router.depth, router.upstream, router.outflow, router.surface.forcing,
                  router.errors, package.unit_conversion, package.depth_tolerance, partial, invalid])
        failure = int(invalid.numpy()[0])
        if failure:
            raise ValueError(f"SFR requires wet reaches with unconstrained outflow. Check reach {failure-1}")
        # CPU Warp executes the ordered lanes serially as in SFRRouter.
        # CUDA dependencies require a launch boundary between graph levels.
        levels = package.network.levels
        if dev.is_cpu:
            levels = [np.concatenate(levels)]
        self.order = [wp.array(level, dtype=wp.int32, device=dev) for level in levels]
        self.flow = wp.zeros((n, 3), dtype=wp.float64, device=dev)
        self.routed = wp.empty_like(router.outflow)
        op.fields["sfr"] = wp.zeros_like(partial)
        self.inputs = [router.mapping, router.connections, partial, w.free, w.scale,
                       op.fields["sfr"], self.flow, self.routed]
        op.diagonal = wp.empty_like(w.operator_tangent)
        wp.launch(_remove_local, dim=w.n, device=dev,
                  inputs=[w.operator_tangent, w.sfr_cells, w.sfr_slots, op.diagonal])

    def apply(self, x, y, *, mode, reverse):
        if reverse:
            self.routed.zero_()
        for order in reversed(self.order) if reverse else self.order:
            wp.launch(_reverse if reverse else _tangent, dim=order.size, device=self.device,
                      inputs=[order, *self.inputs, x, y, mode])
