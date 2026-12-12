"""Native differential of one fixed SSPRK2 transport step.

The linear graph uses forward-stage fields and signed face coefficients. Warp
transposes the *linear* kernels. No time tape or spatial derivative probes are
needed. Device results are borrowed until the next call to the same product.
"""
from __future__ import annotations

import numpy as np

from .warp_backend import _face_flux, _slopes, wp
from .warp_transient import (
    WarpTransientTransportBackend,
    _concentration_from_mass,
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
    twice = wp.float64(2.0) / widths[i, a]
    distance = centres[hi, a] - centres[lo, a]
    backward = twice * (c[i] - c[lo])
    forward = twice * (c[hi] - c[i])
    centred = (c[hi] - c[lo]) / distance
    if backward * forward <= zero or backward * centred <= zero:
        return zero
    magnitude = wp.min(wp.abs(backward), wp.min(wp.abs(centred), wp.abs(forward)))
    if c[i] <= zero:
        return zero
    if twice * c[i] < magnitude:
        return wp.sign(backward) * twice * dc[i]
    if magnitude == wp.abs(backward):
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


class TransportStep:
    """Linearise a prepared native transport trial without accepting it.

    Independent controls are the entering solute inventory, endpoint water
    volumes, and the prepared stage fields. The step clock, geometry, sparse
    dispersion pattern and active set are fixed. Stage controls represent
    *rates*. An interval-constant control must be passed at both stages and
    its two reverse contributions summed. No derivative of coefficient
    assembly or of the hydraulic solver is implied.
    """

    backend_type = WarpTransientTransportBackend

    @classmethod
    def from_interval(cls, solver, interval):
        """Prepare one prescribed step, bypassing adaptive subdivision."""
        if solver.backend_name != "warp" or solver.method != "ssprk2":
            raise NotImplementedError("TransportStep requires native Warp SSPRK2")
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
        if dt > solver.maximum_time_step or dt * rate > solver.cfl * (1.0 + 8.0 * np.finfo(float).eps):
            raise NotImplementedError("Requires one accepted SSPRK2 step without subdivision")
        solver.backend.prepare_step(start, end)
        result = cls(solver.backend, dt, advection=solver.advection)
        reason = solver._trial_reason(result.metrics, water)
        if reason:
            raise ArithmeticError(f"Unacceptable transport trial: {reason}")
        return result

    def __init__(self, backend, dt, *, advection):
        if not wp.config.enable_backward:
            raise RuntimeError("Native Warp reverse kernels must be enabled")
        if type(backend) is not self.backend_type:
            raise TypeError("Choose the differential for this specific native transport backend")
        if backend.dtype != np.dtype(np.float64) or backend._changes_dry_status:
            raise NotImplementedError("Requires FP64 concentration and no implicit wet/dry event")
        self.dt = wp.float64(dt)
        self.device = backend._device
        self.n = backend.size
        self.muscl = int(advection == "muscl")
        self.inputs = {}
        self.outputs = {}
        self._ops = []
        self.metrics = backend.trial_step(dt, method="ssprk2", advection=advection)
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

    def _assign(self, fields, values):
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
                field.assign(np.asarray(value, dtype=np.float64).reshape(field.shape))

    def jvp(self, directions):
        """Return borrowed device tangents. Unspecified directions are zero."""
        self._assign(self.inputs, directions)
        for kernel, n, fixed, inputs, outputs in self._ops:
            wp.launch(kernel, dim=n, device=self.device, inputs=fixed + inputs, outputs=outputs)
        return self.outputs

    def vjp(self, weights):
        """Return borrowed device cotangents for any scalar-weighted output."""
        for field in self.inputs.values():
            field.grad.zero_()
        for _, _, _, _, outputs in self._ops:
            for field in outputs:
                field.grad.zero_()
        self._assign({key: value.grad for key, value in self.outputs.items()}, weights)
        for kernel, n, fixed, inputs, outputs in reversed(self._ops):
            wp.launch(kernel, dim=n, device=self.device, inputs=fixed + inputs, outputs=outputs,
                      adjoint=True, adj_inputs=[None] * len(fixed) + [v.grad for v in inputs],
                      adj_outputs=[v.grad for v in outputs])
        return {key: value.grad for key, value in self.inputs.items()}
