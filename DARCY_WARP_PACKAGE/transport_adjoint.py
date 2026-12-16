# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native transport products, including an accepted 3-D NPF water solve."""

from __future__ import annotations

import numpy as np
from DARCY_WARP_PACKAGE.grid import cell_area, areas_at
import warp as wp

from ._transport_core.transport.adjoint import NativeProducts, TransportStep, _advective_interval
from .physics.recharge_3d import surface_recharge_cells
from .solvers.npf662_adjoint import NPFLinearization
from .transport.native import darcywarp_transport_interval

__all__ = ["TransportStep", "NPFTransportStep"]


@wp.kernel
def _signed_entries(
    cells: wp.array(dtype=wp.int32), indices: wp.array(dtype=wp.int32),
    rates: wp.array(dtype=wp.float64), factors: wp.array(dtype=wp.float64),
    direction: wp.array(dtype=wp.float64), parts: wp.array2d(dtype=wp.float64),
):
    j = wp.tid()
    cell = cells[j]
    change = direction[indices[j]] * factors[wp.min(j, factors.shape[0]-1)]
    # Preserve the signs of individual entries even for a zero net source.
    if rates[j] >= wp.float64(0.0):
        wp.atomic_add(parts, cell, 0, change)
    else:
        wp.atomic_add(parts, cell, 1, -change)


@wp.kernel
def _net(parts: wp.array2d(dtype=wp.float64), source: wp.array(dtype=wp.float64)):
    i = wp.tid()
    source[i] = parts[i, 0] - parts[i, 1]


@wp.kernel
def _transfer(
    order: wp.array(dtype=wp.int32), faces: wp.array2d(dtype=wp.int32), reverse_rows: int,
    scale: wp.float64, flux: wp.array2d(dtype=wp.float64), flow: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    j = order[i]
    flow[faces[j, 1]] = scale * flux[i, 0]
    if reverse_rows == 0:
        flow[faces[j, 3]] = scale * flux[i, 1]
    else:
        flow[faces[j, 2]] = -scale * flux[i, 1]
    flow[faces[j, 4]] = -scale * flux[i, 2]


@wp.kernel
def _receipt(
    order: wp.array(dtype=wp.int32), left: wp.array2d(dtype=wp.int32),
    fixed: wp.array(dtype=wp.int32), chd: wp.array(dtype=wp.float64),
    volume: wp.array(dtype=wp.float64), water: wp.array(dtype=wp.float64),
    initial: wp.array(dtype=wp.float64), injected: wp.array(dtype=wp.float64),
    extracted: wp.array(dtype=wp.float64), concentration: wp.array(dtype=wp.float64),
    evap: wp.array(dtype=wp.float64), rate_scale: wp.float64, dt: wp.float64,
    flux: wp.array2d(dtype=wp.float64), forcing: wp.array2d(dtype=wp.float64),
    boundaries: wp.array2d(dtype=wp.float64),
    dpor: wp.array(dtype=wp.float64), dc: wp.array(dtype=wp.float64),
    din: wp.array(dtype=wp.float64), dload: wp.array(dtype=wp.float64),
    devap: wp.array(dtype=wp.float64), dw: wp.array(dtype=wp.float64),
    dm: wp.array(dtype=wp.float64), ds: wp.array(dtype=wp.float64),
    de: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    j = order[i]
    entering = forcing[i, 0] + boundaries[i, 0]
    leaving = forcing[i, 1] + boundaries[i, 1]
    if fixed[i] != 0:
        # Mirror attach_water_receipt: a fixed-head cell makes up the
        # remaining imbalance after every other source and sink is counted.
        reaction = leaving - entering
        for axis in range(3):
            reaction += flux[i, axis]
            neighbour = left[i, axis]
            if neighbour >= 0:
                reaction -= flux[neighbour, axis]
        if chd[i] >= wp.float64(0.0):
            entering += reaction
        else:
            leaving -= reaction
    change = volume[i] * dpor[i]
    dw[j] = change
    dm[j] = initial[j] * change + water[j] * dc[i]
    ds[j] = rate_scale * (entering * concentration[j] + injected[i] * din[i]) + dload[i] / dt
    de[j] = rate_scale * ((wp.float64(1.0) - evap[i]) * leaving - extracted[i] * devap[i])


def _map(kernel, count, fixed, inputs, outputs, reverse):
    if not count:
        return
    options = {}
    if reverse:
        options = dict(adjoint=True, adj_inputs=[None] * len(fixed) + [v.grad for v in inputs],
                       adj_outputs=[v.grad for v in outputs])
    wp.launch(kernel, dim=count, device=outputs[0].device,
              inputs=fixed + inputs, outputs=outputs, **options)


@wp.kernel(enable_backward=False)
def _mask_head(free: wp.array(dtype=wp.int32), fixed: wp.array(dtype=wp.int32), head: wp.array(dtype=wp.float64)):
    i = wp.tid()
    if free[i] == 0 and fixed[i] == 0:
        head[i] = wp.float64(0.0)


class NPFTransportStep(NativeProducts):
    """Link a steady confined NPF solve with one native mobile-water step.

    Enable water receipts before solving. Supply a matching, initialised Warp
    tracer and the accepted head and info from the latest solve. All inputs
    use native DIS order, including source and concentration fields. Outputs
    use transport order except optional head, which uses DIS order. Source means the volumetric RHS before wells
    and areal recharge. Mass loading is cell mass over the interval. Pressure
    controls and boundary records follow NPFLinearization. Keep both solvers
    unchanged until close(). The currently supported receipt has no dispersion.
    """

    def __init__(self, model, tracer, *, head, info, effective_porosity, steady_duration,
                 time_unit_seconds, row_order="increasing_y", injection_concentration=0.0,
                 mass_loading=0.0, evaporation_fraction=0.0, transport_checkpoint_budget=4, include_head=False):
        receipt = model.accepted_water_receipt(head=head, info=info)
        if (model.formulation != "mf6_6_6_2_npf" or receipt.dimension != 3
                or receipt.dt is not None or np.any(receipt.cell_type[receipt.active] != 0)):
            raise NotImplementedError("Requires steady confined 3-D NPF")
        if tracer.backend_name != "warp" or tracer.backend is None:
            raise ValueError("Initialise the native Warp transport solver before binding")
        packet = darcywarp_transport_interval(
            tracer.grid, receipt, effective_porosity=effective_porosity, start_time=tracer.current_time,
            time_unit_seconds=time_unit_seconds, steady_duration=steady_duration, row_order=row_order,
            evaporation_fraction=evaporation_fraction, injection_concentration=injection_concentration,
            mass_loading=mass_loading, water_balance_atol=tracer.water_balance_atol,
            water_balance_rtol=tracer.water_balance_rtol,
        )
        self.transport = _advective_interval(tracer, packet, transport_checkpoint_budget)
        self.include_head = include_head
        self.values = dict(self.transport.values)
        self.n, self.device = self.transport.n, self.transport.device
        self.hydraulic = NPFLinearization(model)
        try:
            self._bind(receipt, tracer, packet, row_order, time_unit_seconds, evaporation_fraction)
        except BaseException:
            self.close()
            raise

    def _array(self, field, dtype=wp.float64):
        return wp.array(np.asarray(field).ravel(), dtype=dtype, device=self.device)

    def _vector(self, shape):
        return wp.zeros(shape, dtype=wp.float64, device=self.device, requires_grad=True)

    def _bind(self, r, tracer, packet, row_order, seconds, evap):
        op = self.hydraulic
        w = op.w
        if op.device != self.device or op.shape != r.shape:
            raise ValueError("Hydraulic and transport grids must match on the same device")
        if not np.array_equal(w.head.numpy().reshape(r.shape)[r.active], r.head_end[r.active]):
            raise ValueError("The receipt must belong to the latest native hydraulic solve")
        self.inputs = {}
        self.forcing = self._vector((self.n, 2))
        self.boundaries = self._vector((self.n, 2))
        self.net = self._vector(self.n)
        self.head_seed = wp.zeros(self.n, dtype=wp.float64, device=self.device)
        if self.include_head:
            self.values["head"] = self._head(wp.clone(w.head))
        self.flux = self._vector((self.n, 3))
        self.external = {}
        self.boundary = {}
        self.controls = {"conductivity", "fixed"}
        if op.balance_inputs[-2].size:
            self.controls.update(("ghb_head", "ghb_conductance"))
            ghb = r.source_components["ghb"]
            rate = (ghb.injection_rate - ghb.extraction_rate).ravel()
            self._entries("ghb", np.arange(self.n), rate, -1.0, boundary=True)
        if "hfb" in op.fields:
            self.controls.add("hfb")
        for name in ("drn", "riv", "evt", "reducing_wel"):
            if name not in r.package_entries:
                continue
            entries = r.package_entries[name]
            if name not in op.stress.records or op.stress.flows[name].size != entries.cells.size:
                raise NotImplementedError(f"Requires packed {name} records in native entry order")
            cells = np.repeat(np.arange(self.n), np.diff(op.stress.records[name][1].numpy()))
            if not np.array_equal(cells, entries.cells):
                raise ValueError(f"Hydraulic and receipt {name} entries use distinct ordering")
            self._entries(name, cells, entries.rates, -1.0, boundary=True)
            self.controls.add(name)
        if "sfr" in r.package_entries:
            # The routed aquifer exchange is positive out of the aquifer,
            # opposite to the receipt sign. Preserve the packed reach index
            # even when a disconnected reach contributes no aquifer water.
            entries = r.package_entries["sfr"]
            n = entries.cells.size
            if op.streams is None or op.streams.outputs["sfr"].shape != (n, 3):
                raise ValueError("Hydraulic and receipt SFR reach layouts differ")
            linked = np.flatnonzero(entries.cells >= 0)
            self._entries("sfr", entries.cells[linked], entries.rates[linked], -1.0,
                          boundary=True, size=(n, 3), indices=3 * linked + 2)
            self.controls.update(k for k in op.fields if k == "sfr" or k.startswith("sfr_"))
        for name in self.controls:
            self.inputs[name] = self._vector(op.fields[name].shape)
        raw = r.source_components["volumetric"]
        cells = np.flatnonzero(r.active)
        self._entries("source", cells, (raw.injection_rate - raw.extraction_rate).ravel()[cells],
                      1.0, size=self.n, indices=cells)
        recharge = r.source_components["recharge"]
        cells = surface_recharge_cells(r.active, r.prescribed)
        columns = r.shape[1] * r.shape[2]
        self._entries("recharge", cells,
                      (recharge.injection_rate - recharge.extraction_rate).ravel()[cells],
                      areas_at(r.dx, r.dy, (cells % columns) // r.shape[2], cells % r.shape[2]),
                      size=columns, indices=cells % columns)
        if "wel" in r.package_entries:
            wells = r.package_entries["wel"]
            self._entries("wel", wells.cells, wells.rates, 1.0)
        ids = np.arange(self.n).reshape(r.shape)[::-1]
        flip = row_order == "decreasing_y"
        if flip:
            ids = ids[:, ::-1]
        order = self._array(ids, wp.int32)
        duration = packet.end_time - packet.start_time
        scale = wp.float64(1.0 / float(seconds))
        chd = r.source_components["chd"]
        self.transfer = [order, tracer.backend.cell_faces, int(flip), scale]
        self.fixed = [
            order, w.left, w.fixed, self._array(chd.injection_rate - chd.extraction_rate),
            self._array(np.where(r.active, r.saturated_thickness_start * cell_area(r.dx, r.dy, r.shape), 0.0)),
            tracer.backend.water, tracer.backend.accepted, self._array(r.injection_rate),
            self._array(r.extraction_rate), self._array(packet.injection_concentration),
            self._array(np.broadcast_to(evap, r.shape)), scale, wp.float64(duration),
        ]
        self.tracer_names = ("effective_porosity", "initial_concentration", "injection_concentration",
                             "mass_loading", "evaporation_fraction")
        for name in self.tracer_names:
            self.inputs[name] = self._vector(self.n)
        self.cell_fields = [self._vector(self.n) for _ in range(4)]
        self.flow = self._vector(tracer.backend.n_faces)
        dw, dm, ds, de = self.cell_fields
        self.mapped = dict(water=dw, candidate_water=dw, mass=dm)
        for prefix in ("start_", "end_"):
            if prefix + "source" in self.transport.inputs:
                self.mapped[prefix + "source"] = ds
                self.mapped[prefix + "extraction"] = de
                self.mapped[prefix + "water_flow"] = self.flow

    def _head(self, field):
        w = self.hydraulic.w
        wp.launch(_mask_head, dim=self.n, device=self.device, inputs=[w.free, w.fixed, field])
        return field

    def _entries(self, name, cells, rates, factor, *, boundary=False, size=None, indices=None):
        fixed = [self._array(cells, wp.int32),
                 self._array(np.arange(len(cells)) if indices is None else indices, wp.int32),
                 self._array(rates), self._array(factor)]
        vector = self._vector(len(cells) if size is None else size)
        if boundary:
            self.boundary[name] = (fixed, vector)
        else:
            self.external[name] = (fixed, vector)
            self.inputs[name] = vector

    def _scatter(self, parts, entries, reverse):
        if not reverse:
            parts.zero_()
        for fixed, values in entries.values():
            _map(_signed_entries, fixed[0].size, fixed, [values.flatten()], [parts], reverse)

    def _project(self, reverse):
        _map(_transfer, self.n, self.transfer, [self.flux], [self.flow], reverse)
        controls = [self.inputs[name] for name in self.tracer_names]
        _map(_receipt, self.n, self.fixed, [self.flux, self.forcing, self.boundaries, *controls],
             self.cell_fields, reverse)

    def jvp(self, directions):
        self._assign(self.inputs, directions)
        self._scatter(self.forcing, self.external, False)
        _map(_net, self.n, [], [self.forcing], [self.net], False)
        hydro = {k: self.inputs[k] for k in self.controls}
        hydro["source"] = self.net
        head, faces, boundaries = self.hydraulic.jvp(
            hydro, face_flows=True, boundary_flows=True, device=True,
        )
        wp.copy(self.flux, faces)
        for name, (_, vector) in self.boundary.items():
            wp.copy(vector, boundaries[name])
        self._scatter(self.boundaries, self.boundary, False)
        self._project(False)
        tracer = self.transport.jvp(self.mapped)
        if self.include_head:
            return dict(tracer, head=self._head(head))
        return tracer

    def vjp(self, weights):
        if self.include_head:
            weights = dict(weights)
            if "head" in weights:
                self._assign({"head": self.head_seed}, {"head": weights.pop("head")})
                self._head(self.head_seed)
            else:
                self.head_seed.zero_()
        grads = self.transport.vjp(weights)
        for field in (*self.inputs.values(), self.forcing, self.boundaries, self.flux,
                      *self.cell_fields, self.flow):
            field.grad.zero_()
        for _, vector in self.boundary.values():
            vector.grad.zero_()
        for key, target in self.mapped.items():
            wp.launch(_add, dim=target.size, inputs=[target.grad, grads[key]], device=self.device)
        self._project(True)
        self._scatter(self.boundaries, self.boundary, True)
        hydro = self.hydraulic.vjp(
            self.head_seed,
            face_forcing=self.flux.grad, fields=[*self.controls, "source"],
            boundary_forcing={name: v.grad for name, (_, v) in self.boundary.items()}, device=True,
        )
        wp.copy(self.net.grad, hydro["source"])
        _map(_net, self.n, [], [self.forcing], [self.net], True)
        self._scatter(self.forcing, self.external, True)
        return {name: hydro[name] if name in self.controls else v.grad for name, v in self.inputs.items()}

    def close(self):
        self.hydraulic.close()


@wp.kernel
def _add(target: wp.array(dtype=wp.float64), value: wp.array(dtype=wp.float64)):
    i = wp.tid()
    target[i] += value[i]
