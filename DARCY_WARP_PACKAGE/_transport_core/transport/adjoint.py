# SPDX-License-Identifier: AGPL-3.0-only
"""Native differential of one fixed SSPRK2 or backward Euler transport step.

The linear graph uses forward-stage fields and signed face coefficients. Warp
transposes the *linear* kernels. No time tape or spatial derivative probes are
needed. Device results are borrowed until the next call to the same product.
"""
from __future__ import annotations

import numpy as np

from .implicit_adjoint import ImplicitAction
from .warp_backend import _face_flux, _slopes, wp
from .warp_transient import (
    WarpTransientTransportBackend,
    _mass_donor_factors,
)


@wp.kernel
def _concentration(
    c: wp.array(dtype=wp.float64), w: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    dm: wp.array(dtype=wp.float64), dw: wp.array(dtype=wp.float64),
    dc: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    result = wp.float64(0.0)
    if active[i] != 0 and w[i] > wp.float64(0.0):
        result = (dm[i] - c[i] * dw[i]) / w[i]
    dc[i] = result


@wp.func
def _trace_slope(
    i: int, a: int, c: wp.array(dtype=wp.float64),
    neighbours: wp.array2d(dtype=wp.int32), centres: wp.array2d(dtype=wp.float64),
    widths: wp.array2d(dtype=wp.float64), dc: wp.array(dtype=wp.float64),
):
    lo = neighbours[i, 2 * a]
    hi = neighbours[i, 2 * a + 1]
    zero = wp.float64(0.0)
    if lo < 0 or hi < 0:
        return zero
    # Differentiate the selected branch of the MC limiter and the subsequent
    # positivity bound. At a flat/sign-changing trace the slope stays zero.
    width = widths[i, a]
    twice = wp.float64(2.0) / width
    distance = centres[hi, a] - centres[lo, a]
    backward = (c[i] - c[lo]) / width
    forward = (c[hi] - c[i]) / width
    centred = (c[hi] - c[lo]) / distance
    if backward * forward <= zero or backward * centred <= zero:
        return zero
    magnitude = wp.min(wp.float64(2.0) * wp.abs(backward), wp.abs(centred))
    magnitude = wp.min(magnitude, wp.float64(2.0) * wp.abs(forward))
    if c[i] <= zero:
        return zero
    if wp.float64(2.0) * c[i] / width < magnitude:
        return wp.sign(backward) * twice * dc[i]
    if magnitude == wp.float64(2.0) * wp.abs(backward):
        return twice * (dc[i] - dc[lo])
    if magnitude == wp.abs(centred):
        return (dc[hi] - dc[lo]) / distance
    return twice * (dc[hi] - dc[i])


@wp.kernel
def _flux(
    c: wp.array(dtype=wp.float64), slopes: wp.array2d(dtype=wp.float64),
    widths: wp.array2d(dtype=wp.float64), left: wp.array(dtype=wp.int32),
    right: wp.array(dtype=wp.int32), axes: wp.array(dtype=wp.int32),
    flow: wp.array(dtype=wp.float64), inflow: wp.array(dtype=wp.float64),
    ptr: wp.array(dtype=wp.int32), indices: wp.array(dtype=wp.int32),
    coefficients: wp.array(dtype=wp.float64), neighbours: wp.array2d(dtype=wp.int32),
    centres: wp.array2d(dtype=wp.float64), muscl: int,
    dc: wp.array(dtype=wp.float64), dq: wp.array(dtype=wp.float64),
    din: wp.array(dtype=wp.float64), dk: wp.array(dtype=wp.float64),
    doffset: wp.array(dtype=wp.float64), df: wp.array(dtype=wp.float64),
):
    j = wp.tid()
    donor = left[j]
    sign = wp.float64(1.0)
    if flow[j] < wp.float64(0.0):
        donor = right[j]
        sign = wp.float64(-1.0)
    trace = inflow[j]
    dtrace = din[j]
    if donor >= 0:
        trace = c[donor]
        dtrace = dc[donor]
        if muscl != 0:
            axis = axes[j]
            h = sign * wp.float64(0.5) * widths[donor, axis]
            trace = trace + h * slopes[donor, axis]
            dtrace = dtrace + h * _trace_slope(donor, axis, c, neighbours, centres, widths, dc)
    value = dq[j] * trace + flow[j] * dtrace + doffset[j]
    for k in range(ptr[j], ptr[j + 1]):
        value += dk[k] * c[indices[k]] + coefficients[k] * dc[indices[k]]
    df[j] = value


@wp.kernel
def _factors(
    c: wp.array(dtype=wp.float64), mass: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32), faces: wp.array2d(dtype=wp.int32),
    source: wp.array(dtype=wp.float64), extraction: wp.array(dtype=wp.float64),
    flux: wp.array(dtype=wp.float64), dt: wp.float64, safety: wp.float64,
    dc: wp.array(dtype=wp.float64), dm: wp.array(dtype=wp.float64),
    ds: wp.array(dtype=wp.float64), de: wp.array(dtype=wp.float64),
    df: wp.array(dtype=wp.float64), dr: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    zero = wp.float64(0.0)
    result = zero
    if active[i] != 0:
        outflow = extraction[i] * c[i]
        dout = de[i] * c[i] + extraction[i] * dc[i]
        for side in range(6):
            j = faces[i, side]
            sign = wp.float64(1.0)
            if side % 2 == 0:
                sign = wp.float64(-1.0)
            if sign * flux[j] > zero:
                outflow += sign * flux[j]
                dout += sign * df[j]
        available = mass[i] + dt * source[i]
        demand = dt * outflow
        if available > zero and available < demand:
            result = safety * (dm[i] + dt * ds[i] - (available / demand) * dt * dout) / demand
    dr[i] = result


@wp.kernel
def _scaled(
    flux: wp.array(dtype=wp.float64), factors: wp.array(dtype=wp.float64),
    left: wp.array(dtype=wp.int32), right: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    df: wp.array(dtype=wp.float64), dr: wp.array(dtype=wp.float64),
    scaled: wp.array(dtype=wp.float64),
):
    j = wp.tid()
    donor = left[j]
    if flux[j] < wp.float64(0.0):
        donor = right[j]
    value = df[j]
    if donor >= 0 and active[donor] != 0:
        value = factors[donor] * df[j] + flux[j] * dr[donor]
    scaled[j] = value


@wp.kernel
def _euler(
    c: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32),
    faces: wp.array2d(dtype=wp.int32), extraction: wp.array(dtype=wp.float64),
    factors: wp.array(dtype=wp.float64), dt: wp.float64,
    dc: wp.array(dtype=wp.float64), dm: wp.array(dtype=wp.float64),
    ds: wp.array(dtype=wp.float64), de: wp.array(dtype=wp.float64),
    dr: wp.array(dtype=wp.float64), df: wp.array(dtype=wp.float64),
    output: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    value = wp.float64(0.0)
    if active[i] != 0:
        div = wp.float64(0.0)
        for a in range(3):
            div += df[faces[i, 2 * a + 1]] - df[faces[i, 2 * a]]
        sink = (de[i] * c[i] + extraction[i] * dc[i]) * factors[i] + extraction[i] * c[i] * dr[i]
        value = dm[i] + dt * (ds[i] - sink - div)
    output[i] = value


@wp.kernel
def _blend(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
           out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = wp.float64(0.5) * (a[i] + b[i])


@wp.kernel
def _residual(
    values: wp.array(dtype=wp.float64), target: wp.array(dtype=wp.float64),
    weights: wp.array(dtype=wp.float64), gradient: wp.array(dtype=wp.float64),
    squares: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    r = weights[i] * (values[i] - target[i])
    gradient[i] = r * weights[i]
    squares[i] += r * r


class NativeProducts:
    """Common product interface for a fixed set of native endpoint fields."""

    @staticmethod
    def _assign(fields, values):
        extra = set(values).difference(fields)
        if extra:
            raise KeyError(f"Unsupported derivative fields {sorted(extra)}")
        for name, field in fields.items():
            if name not in values:
                field.zero_()
                continue
            value = values[name]
            if isinstance(value, wp.array):
                if value.device != field.device or value.dtype != field.dtype or value.shape != field.shape:
                    raise ValueError(f"Expected same-device FP64 array of shape {field.shape} for {name}")
                wp.copy(field, value)
            else:
                shape = (field.size, 3) if field.dtype == wp.vec3d else field.shape
                field.assign(np.asarray(value, dtype=np.float64).reshape(shape))


    def objective_gradient(self, targets, weights):
        """Return half the squared weighted error and its device gradient.

        Targets and weights are dictionaries with the same selected field
        names. Use zero weights for unobserved cells and finite target values.
        """
        if not targets or set(targets) != set(weights) or set(targets).difference(self.values):
            raise ValueError("Targets and weights must name matching supported output fields")
        data = wp.empty(self.n, dtype=wp.float64, device=self.device)
        scale = wp.empty_like(data)
        squares = wp.zeros_like(data)
        seeds = {}
        for key, target in targets.items():
            self._assign({key: data}, {key: target})
            self._assign({key: scale}, {key: weights[key]})
            seeds[key] = wp.empty_like(data)
            wp.launch(_residual, dim=self.n, device=self.device,
                      inputs=[self.values[key], data, scale], outputs=[seeds[key], squares])
        objective = 0.5 * float(wp.utils.array_sum(squares))
        if not np.isfinite(objective):
            raise ArithmeticError("Nonfinite weighted transport residual")
        return objective, self.vjp(seeds)


class TransportStep(NativeProducts):
    """Linearise a prepared native transport trial without accepting it.

    Independent controls are the entering solute inventory, endpoint water
    volumes, and the prepared stage fields. The step clock, geometry, sparse
    dispersion pattern and active set are fixed. Stage controls represent
    *rates*. For SSPRK2 an interval-constant control must be passed at both
    stages and its two reverse contributions summed. Backward Euler uses
    only end-stage controls. No derivative of coefficient
    assembly or of the hydraulic solver is implied.
    """

    backend_type = WarpTransientTransportBackend

    @classmethod
    def from_interval(cls, solver, interval):
        """Prepare a single accepted step, rejecting any required subdivision."""
        if solver.backend_name != "warp" or solver.backend is None:
            raise NotImplementedError("TransportStep requires the native Warp backend")
        prepared = solver._prepare_interval(interval)
        if prepared.start_time != solver.current_time:
            raise ValueError("Interval must start at the accepted solver time")
        if getattr(prepared, "device_resident", False):
            start = prepared.problem_at(prepared.start_time, role="start")
            end = prepared.problem_at(prepared.end_time, role="end")
        else:
            start = prepared.problem_at(prepared.start_time)
            end = prepared.problem_at(prepared.end_time)
        dt = prepared.end_time - prepared.start_time
        if getattr(prepared, "device_resident", False):
            rate = max(start.maximum_explicit_rate, end.maximum_explicit_rate)
            water = end.maximum_water
        else:
            rate = max(float(np.max(start.explicit_rate)), float(np.max(end.explicit_rate)))
            water = end.water_volume
        solver.backend.prepare_step(start, end)
        event = solver.backend._changes_dry_status
        method = "backward_euler" if event else solver.method
        cfl_retry = method == "ssprk2" and dt * rate > solver.cfl * (1.0 + 8.0 * np.finfo(float).eps)
        if dt > solver.maximum_time_step or cfl_retry:
            raise _SubstepsRequired("Requires one accepted step without subdivision")
        result = cls(solver.backend, dt, method=method, advection="upwind" if event else solver.advection,
                     **solver.linear_options)
        reason = solver._trial_reason(result.metrics, water)
        if reason:
            raise ArithmeticError(f"Unacceptable transport trial: {reason}")
        return result

    def __init__(self, backend, dt, *, advection, method="ssprk2", **options):
        if not wp.config.enable_backward:
            raise RuntimeError("Native Warp reverse kernels must be enabled")
        if type(backend) is not self.backend_type:
            raise TypeError("Choose the differential for this specific native transport backend")
        if backend.dtype != np.dtype(np.float64):
            raise NotImplementedError("Requires FP64 concentration")
        self.dt = wp.float64(dt)
        self.device = backend._device
        self.n = backend.size
        self.muscl = int(advection == "muscl")
        self.inputs = {}
        self.outputs = {}
        self._ops = []
        self._commands = {}
        self.method = method
        self.metrics = backend.trial_step(dt, method=method, advection=advection, **options)
        if not self.metrics["linear_converged"]:
            raise ArithmeticError(f"Transport forward FGMRES failed with residual {self.metrics['linear_residual']}")
        if not self.metrics["finite"]:
            raise ArithmeticError("Cannot linearise an invalid transport trial")
        self.values = {
            "mass": wp.clone(backend.candidate_mass),
            "concentration": wp.clone(backend.candidate),
        }
        water = wp.clone(backend.water)
        final_water = wp.clone(backend.candidate_water)
        dw = self._input("water", water)
        dw1 = self._input("candidate_water", final_water)
        dm = self._input("mass", backend.mass)
        mass, c, dm = self._before(backend, water, dm, dw)
        self.implicit = None
        if self.method == "backward_euler":
            self.implicit = ImplicitAction(backend, final_water, options)
            dblended = self.implicit.build(self, backend, _flux, dm, dw1)
        else:
            dc = self._op(_concentration, self.n, [c, water, backend.active], [dm, dw])
            dfirst = self._stage(backend, "start", backend._start_arrays, c, mass, dc, dm)
            stage = wp.clone(backend.stage_one)
            dc1 = self._op(_concentration, self.n, [stage, final_water, backend.active], [dfirst, dw1])
            dsecond = self._stage(backend, "end", backend._end_arrays, stage,
                                  wp.clone(backend.stage_one_mass), dc1, dfirst)
            dblended = self._op(_blend, self.n, [], [dm, dsecond])
        dfinal = self._after(backend, mass, final_water, dblended, dw1)
        self.outputs["mass"] = dfinal
        self.outputs["concentration"] = self._op(
            _concentration, self.n, [self.values["concentration"], final_water, backend.active],
            [dfinal, dw1],
        )

    def _before(self, backend, water, dm, dw):
        return wp.clone(backend.mass), wp.clone(backend.accepted), dm

    def _after(self, backend, mass, water, dm, dw):
        return dm

    def _input(self, name, field):
        self.inputs[name] = wp.zeros_like(field, requires_grad=True)
        return self.inputs[name]

    def _op(self, kernel, n, fixed, inputs, count=1):
        outputs = [wp.zeros(n, dtype=wp.float64, device=self.device, requires_grad=True)
                   for _ in range(count)]
        self._ops.append((kernel, n, fixed, inputs, outputs))
        if count == 1:
            return outputs[0]
        return outputs

    def _stage(self, b, prefix, arrays, c, mass, dc, dm):
        names = ("source", "extraction", "water_flow", "inflow", "coefficients", "offset")
        ds, de, dq, din, dk, doffset = [
            self._input(prefix + "_" + key, arrays[key]) for key in names
        ]
        s, e, q, inflow, coeff = [wp.clone(arrays[key]) for key in names[:-1]]
        ptr, indices = wp.clone(arrays["indptr"]), wp.clone(arrays["indices"])
        slopes = wp.empty_like(b.slopes) if self.muscl else b.slopes
        if self.muscl:
            wp.launch(_slopes, dim=(self.n, 3), device=self.device,
                      inputs=[c, b.active, b.neighbours, b.centres, b.widths, slopes])
        flux = wp.empty_like(b.flux)
        args = [c, slopes, b.widths, b.left, b.right, b.axes, q, inflow, ptr, indices, coeff]
        wp.launch(_face_flux, dim=b.n_faces, device=self.device,
                  inputs=args + [arrays["offset"], self.muscl, 1, flux])
        df = self._op(_flux, b.n_faces, args + [b.neighbours, b.centres, self.muscl],
                      [dc, dq, din, dk, doffset])
        factors = wp.empty_like(b.factors)
        args = [c, mass, b.active, b.cell_faces, s, e, flux]
        wp.launch(_mass_donor_factors, dim=self.n, device=self.device,
                  inputs=args + [b.timestep, wp.float64(b.safety), factors])
        dr = self._op(_factors, self.n, args + [self.dt, wp.float64(b.safety)],
                      [dc, dm, ds, de, df])
        scaled = self._op(_scaled, b.n_faces, [flux, factors, b.left, b.right, b.active], [df, dr])
        return self._op(_euler, self.n, [c, b.active, b.cell_faces, e, factors, self.dt],
                        [dc, dm, ds, de, dr, scaled])

    def _apply(self, reverse):
        operations = reversed(self._ops) if reverse else self._ops
        for index, (kernel, n, fixed, inputs, outputs) in enumerate(operations):
            if kernel is self.implicit:
                if reverse:
                    kernel.solve(outputs[0].grad, inputs[0].grad, transpose=True)
                else:
                    kernel.solve(inputs[0], outputs[0], transpose=False)
                continue
            key = (reverse, index)
            if key not in self._commands:
                options = {}
                if reverse:
                    options = dict(adjoint=True,
                                   adj_inputs=[None] * len(fixed) + [v.grad for v in inputs],
                                   adj_outputs=[v.grad for v in outputs])
                self._commands[key] = wp.launch(
                    kernel, dim=n, device=self.device, inputs=fixed + inputs, outputs=outputs,
                    record_cmd=True, **options,
                )
            self._commands[key].launch()

    def jvp(self, directions):
        """Return borrowed device tangents. Unspecified directions are zero."""
        self._assign(self.inputs, directions)
        self._apply(False)
        return self.outputs

    def vjp(self, weights):
        """Return borrowed device cotangents for any scalar-weighted output."""
        for field in self.inputs.values():
            field.grad.zero_()
        for _, _, _, _, outputs in self._ops:
            for field in outputs:
                field.grad.zero_()
        self._assign({key: value.grad for key, value in self.outputs.items()}, weights)
        self._apply(True)
        return {key: value.grad for key, value in self.inputs.items()}


class _SubstepsRequired(NotImplementedError):
    """Accepted interval needs more than one native transport update."""


def _advective_interval(solver, interval, checkpoint_budget):
    """Internal bridge for advective water receipts with constant rates."""
    if type(checkpoint_budget) is not int or not 1 <= checkpoint_budget <= 256:
        raise ValueError("Use 1 to 256 transport checkpoints")
    try:
        return TransportStep.from_interval(solver, interval)
    except _SubstepsRequired:
        return _AdvectiveSubcycles(solver, interval, checkpoint_budget)


@wp.kernel(enable_backward=False)
def _interpolate(
    a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
    wa: wp.float64, wb: wp.float64, dest: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    dest[i] += wa * a[i] + wb * b[i]


def _accumulate(dest, wa, a, wb, b):
    wp.launch(_interpolate, dim=dest.size, inputs=[a, b, wa, wb, dest], device=dest.device)


def _split(length, slots):
    """Prefix of the binomial checkpoint schedule for equal-cost substeps."""
    from math import comb
    low, high = 0, 1
    while comb(slots + high, slots) < length:
        low, high = high, 2 * high
    while high - low > 1:
        mid = (low + high) // 2
        if comb(slots + mid, slots) < length:
            low = mid
        else:
            high = mid
    return min(comb(slots + high - 1, slots), length - comb(slots + high - 2, slots - 1))


class _AdvectiveSubcycles:
    """Replay the exact accepted transport grid, carrying inventory only.

    The outer hydraulic adapter supplies constant rates and derivatives of
    both endpoint volumes. This private path requires zero dispersion.
    """

    def __init__(self, solver, interval, budget):
        self.solver = solver
        self.b = b = solver.backend
        self.n = b.size
        self.device = b._device
        self.prepared = solver._prepare_interval(interval)
        self.resident = getattr(self.prepared, "device_resident", False)
        entry = solver.checkpoint()
        try:
            report = solver._advance_prepared(self.prepared)
            self.times = report.step_times
            self.values = {"mass": wp.clone(b.mass), "concentration": wp.clone(b.accepted)}
        finally:
            solver.restore(entry)
        self.budget = min(budget, report.accepted_steps)
        self.fractions = (self.times - self.times[0]) / (self.times[-1] - self.times[0])
        self.diagnostics = dict(steps=report.accepted_steps, rejected=report.rejected_steps, prefix_replays=0,
                                checkpoint_budget=budget, peak_saved=1, checkpoint_device_bytes=24 * self.n)
        self.inputs = {"mass", "water", "candidate_water"}
        for prefix in ("start_", "end_"):
            self.inputs.update(prefix + key for key in ("source", "extraction", "water_flow", "inflow"))

    def _trial(self, i, *, differentiate):
        p, s, b = self.prepared, self.solver, self.b
        start, end = self.times[i:i+2]
        if self.resident:
            a = p.problem_at(start, role="start")
            z = p.problem_at(end, role="end")
            scale = p.maximum_inflow_concentration
            water = z.maximum_water
        else:
            a = p.problem_at(start)
            z = p.problem_at(end)
            scale = max(float(np.max(a.inflow)), float(np.max(a.injection_concentration)))
            water = z.water_volume
        s._concentration_scale = max(s._concentration_scale, scale)
        b.prepare_step(a, z)
        event = b._changes_dry_status
        options = dict(method="backward_euler" if event else s.method,
                       advection="upwind" if event else s.advection, **s.linear_options)
        if differentiate:
            step = TransportStep(b, float(end - start), **options)
            metrics = step.metrics
        else:
            metrics = b.trial_step(float(end - start), **options)
        reason = s._trial_reason(metrics, water)
        if reason:
            raise ArithmeticError(f"Accepted transport step {i} failed during replay: {reason}")
        for key, item in s._ledger.items():
            item.add(float(metrics[key]))
        if differentiate:
            return step
        b.accept()
        self.diagnostics["prefix_replays"] += 1

    def jvp(self, directions):
        entry = self.solver.checkpoint()
        inventory = directions["mass"]
        dw0, dw1 = directions["water"], directions["candidate_water"]
        try:
            for i in range(len(self.times) - 1):
                step = self._trial(i, differentiate=True)
                d = {k: v for k, v in directions.items() if k in step.inputs}
                d["mass"] = inventory
                for key, f in zip(("water", "candidate_water"), self.fractions[i:i+2]):
                    d[key] = wp.zeros_like(dw0)
                    _accumulate(d[key], 1.0 - f, dw0, f, dw1)
                result = step.jvp(d)
                inventory = result["mass"]
                self.b.accept()
            return result
        finally:
            self.solver.restore(entry)

    def _reverse(self, start, stop, checkpoint, slots):
        count = self.budget - slots + 1
        self.diagnostics["peak_saved"] = max(count, self.diagnostics["peak_saved"])
        while slots > 1 and stop - start > 1:
            middle = start + _split(stop - start, slots)
            self.solver.restore(checkpoint)
            for j in range(start, middle):
                self._trial(j, differentiate=False)
            yield from self._reverse(middle, stop, self.solver.checkpoint(), slots - 1)
            stop = middle
        for i in range(stop - 1, start - 1, -1):
            self.solver.restore(checkpoint)
            for j in range(start, i):
                self._trial(j, differentiate=False)
            yield i

    def vjp(self, weights):
        b = self.b
        entry = self.solver.checkpoint()
        self.diagnostics.update(peak_saved=1, prefix_replays=0)
        result = {}
        for name in self.inputs.difference({"mass"}):
            n = b.n_faces if name.endswith(("inflow", "water_flow")) else b.size
            result[name] = wp.zeros(n, dtype=wp.float64, device=self.device)
        try:
            for i in self._reverse(0, len(self.times) - 1, entry, self.budget):
                step = self._trial(i, differentiate=True)
                part = step.vjp(weights)
                weights = {"mass": part.pop("mass")}
                a, z = self.fractions[i:i+2]
                dw0, dw1 = part.pop("water"), part.pop("candidate_water")
                _accumulate(result["water"], 1.0 - a, dw0, 1.0 - z, dw1)
                _accumulate(result["candidate_water"], a, dw0, z, dw1)
                for key, change in part.items():
                    if key in result:
                        _accumulate(result[key], 1.0, change, 0.0, change)
            result.update(weights)
            return result
        finally:
            self.solver.restore(entry)
