# SPDX-License-Identifier: AGPL-3.0-or-later
"""Device-resident confined pumping periods with upwind solute and sensible heat."""

from dataclasses import dataclass

import numpy as np
import warp as wp

from ._heat_krylov import _reduce
from .local_flow import _field
from .solvers.local_faces import LeafFaces
from .solvers.resident_transport import _check, _commit
from .solvers.transport_faces import ScalarEquation, _balance, _transfer


@dataclass(frozen=True)
class PumpingPeriod:
    """Native flow duration, WEL and GHB lists, and inflow values by package.

    Use chd, ghb and wel as keys. Each package uses one scalar inflow
    concentration and temperature per period. CHD heads remain fixed.
    """

    dt: float
    wel_entries: object
    ghb_entries: object
    concentration: dict
    temperature: dict


@dataclass(frozen=True)
class SeriesResult:
    head: np.ndarray
    concentration: np.ndarray
    temperature: np.ndarray
    observations: np.ndarray
    water_residual: np.ndarray
    mass_error: np.ndarray
    energy_error_w: np.ndarray


@wp.kernel(enable_backward=False)
def _set_wells(
    index: wp.array(dtype=wp.int32),
    rates: wp.array(dtype=wp.vec2d),
    target: wp.array(dtype=wp.vec2d),
):
    j = wp.tid()
    target[index[j]] = rates[j]


@wp.kernel(enable_backward=False)
def _period(
    head: wp.array(dtype=wp.float64),
    free: wp.array(dtype=wp.int32),
    wells: wp.array(dtype=wp.vec2d),
    cap: wp.array(dtype=wp.float64),
    dt: wp.float64,
    forcing: wp.array(dtype=wp.vec4d),
):
    row = wp.tid()
    i = free[row]
    forcing[row] = wp.vec4d(wells[i][0] - wells[i][1], head[i], cap[i] / dt, wp.float64(0.0))


@wp.kernel(enable_backward=False)
def _rates(q: wp.array(dtype=wp.float64), unit: wp.float64, si: wp.array(dtype=wp.float64)):
    i = wp.tid()
    si[i] = q[i] / unit


@wp.kernel(enable_backward=False)
def _couple(
    head: wp.array(dtype=wp.float64),
    forcing: wp.array(dtype=wp.vec4d),
    reduced: wp.array(dtype=wp.int32),
    wells: wp.array(dtype=wp.vec2d),
    starts: wp.array(dtype=wp.int32),
    boundary: wp.array(dtype=wp.vec4d),
    cells: wp.array(dtype=wp.int32),
    ptr: wp.array(dtype=wp.int32),
    edges: wp.array(dtype=wp.int32),
    q: wp.array(dtype=wp.float64),
    capacity: wp.array(dtype=wp.vec2d),
    cin: wp.vec3d,
    tin: wp.vec3d,
    unit: wp.float64,
    dt: wp.float64,
    salt: wp.array(dtype=wp.vec3d),
    heat: wp.array(dtype=wp.vec3d),
    error: wp.array(dtype=wp.float64),
    invalid: wp.array(dtype=wp.int32),
):
    row = wp.tid()
    i = cells[row]
    j = reduced[i]
    zero = wp.float64(0.0)
    div = zero
    for k in range(ptr[row], ptr[row + 1]):
        e = edges[k]
        if e > 0:
            div += q[e - 1]
        else:
            div -= q[-e - 1]
    source = wp.vec3d(zero, zero, wells[i][0])
    sink = wells[i][1]
    storage = zero
    if j < 0:
        source[0] = wp.max(zero, div)
        sink = wp.max(zero, -div)
    else:
        data = forcing[j]
        storage = data[2] * (head[i] - data[1])
        for k in range(starts[j], starts[j + 1]):
            b = boundary[k]
            flow = b[0] * (b[1] - head[i])
            source[1] += wp.max(zero, flow)
            sink += wp.max(zero, -flow)
    residual = source[0] + source[1] + source[2] - sink - storage - div
    if wp.abs(residual) > wp.float64(1.0e-12) * unit or not wp.isfinite(residual):
        wp.atomic_max(invalid, 0, 1)
    # MF6 reconstructs V_old from final saturation and accepted STO-SS.
    if capacity[i][0] - storage * dt < zero:
        wp.atomic_max(invalid, 0, 1)
    error[row] = residual * residual
    salt[row] = wp.vec3d(
        wp.dot(source, cin) / unit, (sink + storage) / unit, (capacity[i][0] / dt + sink) / unit
    )
    heat[row] = wp.vec3d(
        wp.dot(source, tin) / unit, (sink + storage) / unit, (capacity[i][1] / dt + sink) / unit
    )


@wp.kernel(enable_backward=False)
def _sample(
    head: wp.array(dtype=wp.float64),
    c: wp.array(dtype=wp.float64),
    temp: wp.array(dtype=wp.float64),
    cells: wp.array(dtype=wp.int32),
    j: int,
    history: wp.array(dtype=wp.vec3d),
):
    k = wp.tid()
    i = cells[k]
    history[j * cells.shape[0] + k] = wp.vec3d(head[i], c[i], temp[i])


def _advance(eq, lanes, blocks, partial, stats):
    a = eq.linear

    def flux(rebuild):
        if a.flow.size:
            wp.launch(
                _transfer,
                dim=a.flow.size,
                device=eq.device,
                inputs=[
                    a.head,
                    eq.diffusivity,
                    eq.water,
                    eq.fraction,
                    *a.ends,
                    *a.stencil,
                    *a.variables,
                    a.flow,
                    rebuild,
                ],
            )

    flux(1)
    wp.launch(
        _balance,
        dim=a.rhs.size,
        device=eq.device,
        inputs=[a.head, *a.rows, a.flow, eq.forcing, a.rhs, a.tangent],
    )
    a.assemble()
    result = eq.gmres.solve_zero(a.rhs, eq._apply, eq._precondition, 1.0e-12, 1.0e-24, 2000)
    if not result.converged:
        raise RuntimeError("Pumping series scalar solve failed")
    wp.launch(
        _commit, dim=a.rhs.size, device=eq.device, inputs=[a.head, a.rows[0], eq.gmres.solution]
    )
    flux(0)
    wp.launch(
        _check,
        dim=lanes * blocks,
        block_dim=lanes,
        device=eq.device,
        inputs=[
            a.head,
            *a.rows,
            a.flow,
            eq.forcing,
            eq.gmres.solution,
            a.rhs,
            partial,
            blocks,
            lanes,
        ],
    )
    wp.launch(
        _reduce,
        dim=6 * lanes,
        block_dim=lanes,
        device=eq.device,
        inputs=[partial, blocks, lanes, stats],
    )
    totals = stats.numpy()
    r2, _, _, _, error, scale = map(float, totals)
    if not np.isfinite(totals).all() or max(np.sqrt(r2), abs(error)) > 1.0e-10 * max(
        1.0e-13, np.sqrt(scale)
    ) * np.sqrt(a.rhs.size):
        raise RuntimeError("Pumping series scalar balance failed")
    return error


def solve_series(
    model,
    initial_head,
    periods,
    *,
    ss,
    thermal,
    initial_concentration,
    initial_temperature,
    dispersion_m2_s=0.0,
    time_unit_seconds,
    observations=(),
    atol=1.0e-10,
):
    """Run confined CHD, WEL, GHB and STO-SS periods entirely on the local flow device.

    The mobile porosity equals thermal.porosity. Use native (layer,leaf)
    observations. Output has axes (period,observation,head/concentration/°C).
    Diagnostics are the hydraulic residual norm in model volume/time,
    integrated mass imbalance and energy imbalance in W.
    """
    if model.convertible.any():
        raise ValueError("Confined series requires cell_type=0")
    periods = tuple(periods)
    unit = float(time_unit_seconds)
    if not periods or not np.isfinite([unit, atol]).all() or min(unit, atol) <= 0.0:
        raise ValueError("Check periods, time units and tolerance")
    a = model.linear
    step = model._step
    device = a.device

    def upload(x, t=wp.float64):
        return wp.array(x, dtype=t, device=device)

    def field(x):
        return _field(x, model.shape, "series input").ravel()

    phi = field(thermal.porosity)
    bulk = (model._thickness * model.grid.areas).ravel()
    cw = float(thermal.water_capacity)
    sc = field(thermal.solid_capacity)
    d = field(dispersion_m2_s)
    conductivity = field(thermal.saturated_conductivity)
    dh = field(thermal.dispersion_m2_s)
    if (
        not np.isfinite(cw)
        or cw <= 0.0
        or (phi <= 0.0).any()
        or (phi >= 1.0).any()
        or (field(ss) < 0.0).any()
        or (sc <= 0.0).any()
        or (d < 0.0).any()
        or (dh < 0.0).any()
        or (conductivity <= 0.0).any()
        or (field(initial_concentration) < 0.0).any()
    ):
        raise ValueError("Invalid storage or material field")
    sto = upload(bulk * field(ss))
    capacity = upload(np.column_stack([phi * bulk, (phi + (1.0 - phi) * sc / cw) * bulk]), wp.vec2d)
    one = np.ones(model.shape)
    f = LeafFaces(model.grid, model._idomain, model._thickness, one, one, one, unit_stencil=True)

    def scalar(x, k):
        eq = ScalarEquation(
            f, model.active, device, matrix_layout=model.matrix_layout, restart=24, use_graph=True
        )
        eq.linear.head.assign(np.where(model.active.ravel(), field(x), 0.0))
        eq.diffusivity.assign(k)
        return eq

    c = scalar(initial_concentration, phi * d)
    t = scalar(initial_temperature, conductivity / cw + phi * dh)
    t.water = c.water
    cells = np.array([np.ravel_multi_index(i, model.shape) for i in observations], dtype=int)
    if not model.active.ravel()[cells].all():
        raise ValueError("Observation in an inactive cell")
    probes = upload(cells, wp.int32)
    obs = wp.empty(len(cells) * len(periods), dtype=wp.vec3d, device=device)
    reduced = upload(step.reduced, wp.int32)
    wells = wp.zeros(len(phi), dtype=wp.vec2d, device=device)
    lanes = step.lanes
    n = c.linear.rhs.size
    blocks = (n + lanes - 1) // lanes
    error = wp.empty(n, dtype=wp.float64, device=device)
    invalid = wp.empty(1, dtype=wp.int32, device=device)
    partial = wp.empty(6 * blocks, dtype=wp.float64, device=device)
    stats = wp.empty(6, dtype=wp.float64, device=device)
    step.prepare_streams((), ())
    empty = np.array([], int)
    a.head.assign(np.where(model.active.ravel(), field(initial_head), 0.0))
    balance = []
    for j, p in enumerate(periods):
        dt = float(p.dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("Require positive period durations")
        w, rates = model._entries(p.wel_entries, "WEL", 1)
        ghb = model._entries(p.ghb_entries, "GHB", 2)
        required = (model.fixed.any(), len(ghb[0]) > 0, (rates > 0.0).any())

        def values(data, solute, required=required):
            v = [
                float(data[name]) if need else 0.0
                for name, need in zip(("chd", "ghb", "wel"), required, strict=True)
            ]
            if not np.isfinite(v).all() or (solute and min(v) < 0.0):
                raise ValueError("Invalid package scalar")
            return wp.vec3d(*v)

        cin, tin = values(p.concentration, True), values(p.temperature, False)
        wells.zero_()
        if w.size:
            unique, inverse = np.unique(w, return_inverse=True)
            gross = np.column_stack(
                [
                    np.bincount(inverse, weights=np.maximum(sign * rates, 0.0))
                    for sign in [1.0, -1.0]
                ]
            )
            wp.launch(
                _set_wells,
                dim=len(unique),
                device=device,
                inputs=[upload(unique, wp.int32), upload(gross, wp.vec2d), wells],
            )
        grounded = (field(ss) > 0.0) & model.free
        grounded[ghb[0][ghb[1] > 0.0]] = True
        if not model._anchored(model._labels, grounded):
            raise ValueError("Ungrounded pumping period")
        step.prepare_boundaries(ghb, (empty,) * 4, (empty,) * 3)
        wp.launch(
            _period,
            dim=a.rhs.size,
            device=device,
            inputs=[a.head, a.rows[0], wells, sto, dt, step.forcing],
        )
        head, _, _ = step.solve_device(model, True, atol, 60, 5000)
        if head is not a.head:
            wp.copy(dest=a.head, src=head)
        invalid.zero_()
        wp.launch(
            _couple,
            dim=n,
            device=device,
            inputs=[
                a.head,
                step.forcing,
                reduced,
                wells,
                step.starts,
                step.boundaries,
                *c.linear.rows,
                a.flow,
                capacity,
                cin,
                tin,
                unit,
                dt,
                c.forcing,
                t.forcing,
                error,
                invalid,
            ],
        )
        wp.launch(
            _reduce, dim=lanes, block_dim=lanes, device=device, inputs=[error, n, lanes, stats]
        )
        residual = np.sqrt(float(stats.numpy()[0]))
        if invalid.numpy()[0] or not np.isfinite(residual) or residual > atol:
            raise RuntimeError("Pumping series water balance or starting volume failed")
        if a.flow.size:
            wp.launch(_rates, dim=a.flow.size, device=device, inputs=[a.flow, unit, c.water])
        mass = _advance(c, lanes, blocks, partial, stats) * unit * dt
        heat = _advance(t, lanes, blocks, partial, stats) * cw
        balance.append((residual, mass, heat))
        if len(cells):
            wp.launch(
                _sample,
                dim=len(cells),
                device=device,
                inputs=[a.head, c.linear.head, t.linear.head, probes, j, obs],
            )
    return SeriesResult(
        *(e.head.numpy().reshape(model.shape).copy() for e in (a, c.linear, t.linear)),
        obs.numpy().reshape(len(periods), len(cells), 3).copy(),
        *np.array(balance).T,
    )
