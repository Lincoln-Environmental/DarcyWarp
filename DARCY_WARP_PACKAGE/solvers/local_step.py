# SPDX-License-Identifier: AGPL-3.0-or-later
"""Device-resident Newton trials on extruded rectangular leaf grids."""

import numpy as np
import warp as wp

from .head_boundary import boundary_rate, boundary_rows
from .npf662_kernels import saturation_pair


@wp.kernel(enable_backward=False)
def _begin(
    base: wp.array(dtype=wp.float64),
    trial: wp.array(dtype=wp.float64),
    free: wp.array(dtype=wp.int32),
    bottom: wp.array(dtype=wp.float64),
    dz: wp.array(dtype=wp.float64),
    types: wp.array(dtype=wp.int32),
    forcing: wp.array(dtype=wp.vec4d),
    old_sat: wp.array(dtype=wp.float64),
):
    # Both alternating buffers need the same fixed heads. Cache the old
    # saturation once with exactly the same arithmetic as the trial state.
    row = wp.tid()
    trial[row] = base[row]
    if row < old_sat.shape[0]:
        i = free[row]
        data = forcing[row]
        if types[i] != 0 and (data[2] > wp.float64(0.0) or data[3] > wp.float64(0.0)):
            old_sat[row] = saturation_pair(data[1], bottom[i], dz[i], types[i])[0]


@wp.kernel(enable_backward=False)
def _trial(
    base: wp.array(dtype=wp.float64),
    trial: wp.array(dtype=wp.float64),
    delta: wp.array(dtype=wp.float64),
    factor: wp.float64,
    free: wp.array(dtype=wp.int32),
    bottom: wp.array(dtype=wp.float64),
    dz: wp.array(dtype=wp.float64),
    types: wp.array(dtype=wp.int32),
    forcing: wp.array(dtype=wp.vec4d),
    old_sat: wp.array(dtype=wp.float64),
    rhs: wp.array(dtype=wp.float64),
    tangent: wp.array(dtype=wp.float64),
):
    row = wp.tid()
    zero = wp.float64(0.0)
    # The first evaluation uses the supplied head with no correction.
    i = free[row]
    h = base[i]
    if factor > zero:
        h += factor * delta[row]
        trial[i] = h
    data = forcing[row]
    q = data[0]
    prev = data[1]
    ss = data[2]
    sy = data[3]
    slope = zero
    if ss > zero or sy > zero:
        if types[i] == 0:
            q -= ss * (h - prev)
            slope = ss
        else:
            pair = saturation_pair(h, bottom[i], dz[i], types[i])
            old = old_sat[row]
            s = pair[0]
            ds = pair[1]
            change = s - old
            q -= ss * (
                s * (h - prev) + change * (prev - bottom[i] - wp.float64(0.5) * dz[i] * (s + old))
            )
            q -= sy * change
            slope = ss * (s + ds * (h - bottom[i] - dz[i] * s)) + sy * ds
    rhs[row] = q
    tangent[row] = slope


@wp.kernel(enable_backward=False)
def _balance(
    head: wp.array(dtype=wp.float64),
    free: wp.array(dtype=wp.int32),
    offsets: wp.array(dtype=wp.int32),
    edges: wp.array(dtype=wp.int32),
    flow: wp.array(dtype=wp.float64),
    starts: wp.array(dtype=wp.int32),
    boundaries: wp.array(dtype=wp.vec4d),
    slots: wp.array(dtype=wp.int32),
    streams: wp.array(dtype=wp.vec4d),
    rhs: wp.array(dtype=wp.float64),
    tangent: wp.array(dtype=wp.float64),
    partials: wp.array(dtype=wp.float64),
    lanes: int,
):
    # One free row per thread. Each subface is gathered with opposite signs
    # and coincident RIV/DRN entries retain their individual thresholds.
    row = wp.tid()
    q = wp.float64(0.0)
    if row < free.shape[0]:
        i = free[row]
        h = head[i]
        q = rhs[row]
        slope = tangent[row]
        for k in range(starts[row], starts[row + 1]):
            b = boundaries[k]
            flow_bc = boundary_rate(b, h)
            q += flow_bc[0]
            slope += flow_bc[1]
        if slots.shape[0] > 0:
            slot = slots[i]
            if slot >= 0:
                q -= streams[slot][0]
                slope += streams[slot][1]
        for p in range(offsets[row], offsets[row + 1]):
            edge = edges[p]
            if edge > 0:
                q -= flow[edge - 1]
            else:
                q += flow[-edge - 1]
        tangent[row] = slope
        rhs[row] = q
    if lanes == 1:
        partials[row] = q * q
    else:
        wp.tile_store(partials, wp.tile_sum(wp.tile(q * q)), offset=row // lanes)


@wp.kernel(enable_backward=False)
def _check_components(
    offsets: wp.array(dtype=wp.int32),
    rows: wp.array(dtype=wp.int32),
    tangent: wp.array(dtype=wp.float64),
    flags: wp.array(dtype=wp.int32),
    lanes: int,
):
    # Each connected component without a prescribed head needs at least
    # one positive local derivative from storage or boundary exchange.
    thread = wp.tid()
    group = thread // lanes
    lane = thread % lanes
    found = int(0)  # noqa: RUF046, UP018 - Warp loop state must be a dynamic variable.
    for j in range(offsets[group] + lane, offsets[group + 1], lanes):
        if tangent[rows[j]] > wp.float64(0.0):
            found = 1
            break
    if lanes > 1:
        count = wp.tile_sum(wp.tile(found))
        found = count[0]
    if lane == 0 and found == 0:
        wp.atomic_max(flags, 2, 1)


@wp.kernel(enable_backward=False)
def _report(
    partials: wp.array(dtype=wp.float64),
    flags: wp.array(dtype=wp.int32),
    report: wp.array(dtype=wp.float64),
    lanes: int,
):
    thread = wp.tid()
    square = wp.float64(0.0)
    for i in range(thread, partials.shape[0], lanes):
        square += partials[i]
    if lanes > 1:
        reduced = wp.tile_sum(wp.tile(square))
        square = reduced[0]
    if thread == 0:
        report[0] = wp.sqrt(square)
        report[1] = wp.float64(flags[0])
        report[2] = wp.float64(flags[1])
        report[3] = wp.float64(flags[2])


@wp.kernel(enable_backward=False)
def _pack_stream(
    depth: wp.array(dtype=wp.float64),
    upstream: wp.array(dtype=wp.float64),
    outflow: wp.array(dtype=wp.float64),
    exchange: wp.array(dtype=wp.float64),
    tangent: wp.array(dtype=wp.float64),
    diagnostics: wp.array(dtype=wp.vec3d),
    surface: wp.array(dtype=wp.vec3d),
    diversion: wp.array(dtype=wp.float64),
    edges: wp.array(dtype=wp.float64),
    packed: wp.array(dtype=wp.float64),
):
    """Collect a complete endpoint for one device-to-host transfer."""
    i = wp.tid()
    n = depth.shape[0]
    if i < n:
        packed[i] = depth[i]
        packed[n + i] = upstream[i]
        packed[2 * n + i] = outflow[i]
        packed[3 * n + i] = exchange[i]
        packed[4 * n + i] = tangent[i]
        for j in range(3):
            packed[(5 + j) * n + i] = diagnostics[i][j]
            packed[(8 + j) * n + i] = surface[i][j]
    if i < diversion.shape[0]:
        packed[11 * n + i] = diversion[i]
    if i < edges.shape[0]:
        packed[11 * n + diversion.shape[0] + i] = edges[i]


class LocalStep:
    """Mesh-owned trial buffers. Only small convergence reports leave the hot loop."""

    def __init__(self, linear, free):
        self.linear = linear
        self.device = linear.head.device
        self.lanes = 256 if self.device.is_cuda else 1
        n = linear.rhs.size
        self.partials = wp.empty(
            (n + self.lanes - 1) // self.lanes, dtype=wp.float64, device=self.device
        )
        self.report = wp.empty(4, dtype=wp.float64, device=self.device)
        self.components = None
        self.other = wp.empty_like(linear.head)
        self.old_sat = wp.empty(0 if linear.confined else n, dtype=wp.float64, device=self.device)
        self.forcing = wp.empty(n, dtype=wp.vec4d, device=self.device)
        self.starts = wp.zeros(n + 1, dtype=wp.int32, device=self.device)
        self.boundaries = wp.empty(0, dtype=wp.vec4d, device=self.device)
        self.reduced = np.full(free.size, -1, dtype=np.int32)
        self.reduced[free] = np.arange(n)
        self.packages = ()
        self.routers = ()
        self.sfr2 = None
        self.endpoints = ()
        self.slots = wp.empty(0, dtype=wp.int32, device=self.device)
        self.streams = wp.empty(0, dtype=wp.vec4d, device=self.device)

    def prepare_boundaries(self, ghb, rivers, drains, evt=None):
        if evt is None:
            evt = (np.array([], dtype=int),) * 4
        ids, values = boundary_rows(ghb, rivers, drains, evt)
        n = len(ids)
        if not n and not self.boundaries.size:
            return
        if self.boundaries.size != n:
            self.boundaries = wp.empty(n, dtype=wp.vec4d, device=self.device)
        if not n:
            self.starts.zero_()
            return
        rows = self.reduced[ids]
        self.boundaries.assign(values[np.argsort(rows, kind="stable")])
        counts = np.bincount(rows, minlength=self.forcing.size)
        self.starts.assign(np.r_[0, counts.cumsum()].astype(np.int32))

    def prepare_streams(self, packages, streams, sfr2=None):
        if sfr2 is not None:
            if packages:
                raise ValueError("Choose one stream formulation per local solve")
            if self.sfr2 is not sfr2:
                self.sfr2 = sfr2
                self.packages = self.routers = self.endpoints = ()
                self.slots, self.streams = sfr2.bind(self.reduced)
            return
        if self.sfr2 is not None:
            self.packages = None
            self.sfr2 = None
        # Original SFRPackage objects own immutable geometry and forcing.
        # Step-specific copies carry the new accepted storage checkpoint.
        if self.packages != packages:
            from ..physics.sfr_kernels import SFRRouter

            routers = []
            slots = np.full(self.reduced.size, -1, dtype=np.int32)
            for package, mapping in streams:
                points, offsets = package.packed_sections()
                inputs = package.router_inputs(
                    mapping=mapping,
                    section_points=points,
                    section_offsets=offsets,
                    edge_weights=package.connection_weights(),
                )
                router = SFRRouter(device=self.device, use_graph=package.use_graph, **inputs)
                if package.routing_backend == "cpu" and self.device.is_cuda:
                    router.enable_host_routing(
                        router=SFRRouter(device="cpu", use_graph=False, **inputs)
                    )
                routers.append(router)
                slots[mapping[mapping >= 0]] = 0
            connected = slots == 0
            slots[connected] = np.arange(connected.sum())
            self.slots = wp.array(slots if streams else [], dtype=wp.int32, device=self.device)
            self.streams = wp.empty(int(connected.sum()), dtype=wp.vec4d, device=self.device)
            self.routers = tuple(routers)
            self.endpoints = tuple(
                (
                    wp.empty(r.count, dtype=wp.float64, device=self.device),
                    wp.empty(
                        11 * r.count
                        + r.connections.diversion_rates.size
                        + r.connections.edge_rates.size,
                        dtype=wp.float64,
                        device=self.device,
                    ),
                )
                for r in routers
            )
            self.packages = packages
        for router, (package, _) in zip(self.routers, streams, strict=True):
            router.update_channel(previous=package.previous, timestep=package.timestep)

    def stream_results(self, streams, shape):
        """Read the accepted trial without rebuilding or rerunning the stream network."""
        for router, (tangent, packed), (package, cells) in zip(
            self.routers, self.endpoints, streams, strict=True
        ):
            router.publish_host_endpoint()
            diversion = router.connections.diversion_rates
            edges = router.connections.edge_rates
            n = router.count
            wp.launch(
                _pack_stream,
                dim=max(n, diversion.size, edges.size),
                device=self.device,
                inputs=[
                    router.depth,
                    router.upstream,
                    router.outflow,
                    router.exchange,
                    tangent,
                    router.diagnostics,
                    router.surface.budget,
                    diversion,
                    edges,
                    packed,
                ],
            )
            values = packed.numpy()
            if self.device.is_cpu:
                values = values.copy()  # The next solve will overwrite the CPU view.
            data = values[: 11 * n].reshape(11, n)
            split = 11 * n + diversion.size
            geometry = None
            if package.cross_sections is not None:
                geometry = tuple(package.hydraulic_reach(index=i) for i in range(n))
            yield package.network.assemble_result(
                head_shape=shape,
                cells=cells,
                status=package.reach_status,
                depth=data[0],
                upstream=data[1],
                outflow=data[2],
                exchange=data[3],
                tangent=data[4],
                storage=data[5],
                residual=data[6],
                courant=data[7],
                rainfall=data[8],
                runoff=data[9],
                evaporation=data[10],
                diversion=values[11 * n : split],
                edge_flows=values[split:],
                hydraulic_reaches=geometry,
            )

    def _prepare_components(self, model):
        """Group free rows once for meshes with state-dependent head restraints."""
        labels = model._labels
        free = labels[model.free]
        fixed = np.bincount(labels[model.fixed.ravel()], minlength=len(labels))
        rows = np.flatnonzero(fixed[free] == 0)
        rows = rows[np.argsort(free[rows], kind="stable")]
        offsets = np.r_[0, np.flatnonzero(np.diff(free[rows])) + 1, len(rows)]
        self.components = (
            wp.array(offsets, dtype=wp.int32, device=self.device),
            wp.array(rows, dtype=wp.int32, device=self.device),
        )

    def evaluate(self, base, head, factor, anchored):
        linear = self.linear
        wp.launch(
            _trial,
            dim=linear.rhs.size,
            device=self.device,
            inputs=[
                base,
                head,
                linear.x,
                factor,
                linear.rows[0],
                *linear.material,
                self.forcing,
                self.old_sat,
                linear.rhs,
                linear.tangent,
            ],
        )
        linear.fluxes(head)
        if self.sfr2 is not None:
            self.sfr2.assemble(head, self.streams, linear.flags)
        if self.routers:
            self.streams.zero_()
            for router, (tangent, _) in zip(self.routers, self.endpoints, strict=True):
                router.assemble(
                    head=head,
                    cells=self.streams,
                    slots=self.slots,
                    failed=linear.flags,
                    reach_tangent=tangent,
                )
        wp.launch(
            _balance,
            dim=self.partials.size * self.lanes,
            device=self.device,
            block_dim=256,
            inputs=[
                head,
                *linear.rows,
                linear.flow,
                self.starts,
                self.boundaries,
                self.slots,
                self.streams,
                linear.rhs,
                linear.tangent,
                self.partials,
                self.lanes,
            ],
        )
        if not anchored:
            groups = self.components[0].size - 1
            wp.launch(
                _check_components,
                dim=groups * self.lanes,
                device=self.device,
                block_dim=256,
                inputs=[*self.components, linear.tangent, linear.flags, self.lanes],
            )
        wp.launch(
            _report,
            dim=self.lanes,
            device=self.device,
            block_dim=256,
            inputs=[self.partials, linear.flags, self.report, self.lanes],
        )
        norm, failed, dry, ungrounded = self.report.numpy()
        if failed:
            from ..physics.sfr import SFRConvergenceError

            raise SFRConvergenceError("Local SFR reach or its head perturbation failed")
        return norm, dry, ungrounded

    def solve(self, model, head, forcing, anchored, atol, max_outer, maxiter):
        linear = self.linear
        linear.head.assign(head)
        self.forcing.assign(forcing)
        accepted, count, outer = self.solve_device(model, anchored, atol, max_outer, maxiter)
        return accepted.numpy().copy(), count, outer

    def solve_device(self, model, anchored, atol, max_outer, maxiter):
        """Use device-resident initial head and forcing. Return the accepted buffer."""
        linear = self.linear
        base, trial = linear.head, self.other
        if linear.confined:
            wp.copy(dest=trial, src=base)
        else:
            wp.launch(
                _begin,
                dim=base.size,
                device=self.device,
                inputs=[base, trial, linear.rows[0], *linear.material, self.forcing, self.old_sat],
            )
        count = 0
        if not anchored and self.components is None:
            self._prepare_components(model)
        norm, dry, ungrounded = self.evaluate(base, base, 0.0, anchored)
        for outer in range(max_outer + 1):
            if ungrounded:
                raise ValueError(
                    "Ungrounded local component. Supply a head boundary or active storage"
                )
            if dry:
                # Closed faces can split components. Recompute connectivity
                # only for this exceptional topology change.
                tangent = np.zeros(model.free.size)
                tangent[model.free] = linear.tangent.numpy()
                model._check_datum(tangent, linear.variables[0].numpy())
            if norm <= atol:
                return base, count, outer
            if not np.isfinite(norm) or outer == max_outer:
                break
            count += linear.solve_device(norm, atol * 0.05, maxiter)
            for cuts in range(14):
                candidate, dry, ungrounded = self.evaluate(base, trial, 2.0 ** (-cuts), anchored)
                if candidate < norm:
                    base, trial = trial, base
                    norm = candidate
                    break
            else:
                break
        raise RuntimeError(f"Local flow failed after {outer} updates, free-cell residual {norm}")
