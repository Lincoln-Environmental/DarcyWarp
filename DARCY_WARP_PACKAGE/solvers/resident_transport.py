# SPDX-License-Identifier: AGPL-3.0-or-later
"""Advance repeated upwind solves without staging the cell or face fields per step."""

from dataclasses import replace

import numpy as np
import warp as wp

from .._heat_krylov import _block_sum, _reduce
from .resident_limiter import ResidentLimiter
from .transport_faces import _balance, _transfer


@wp.kernel(enable_backward=False)
def _commit(
    field: wp.array(dtype=wp.float64),
    rows: wp.array(dtype=wp.int32),
    delta: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    field[rows[i]] += delta[i]


@wp.kernel(enable_backward=False)
def _check(
    field: wp.array(dtype=wp.float64),
    free: wp.array(dtype=wp.int32),
    offsets: wp.array(dtype=wp.int32),
    faces: wp.array(dtype=wp.int32),
    flow: wp.array(dtype=wp.float64),
    forcing: wp.array(dtype=wp.vec3d),
    delta: wp.array(dtype=wp.float64),
    rhs: wp.array(dtype=wp.float64),
    partial: wp.array(dtype=wp.float64),
    blocks: int,
    lanes: int,
):
    # Reconstruct the endpoint residual from accepted rates, independently
    # of the sparse matrix. Its steady part is also the next increment RHS.
    i = wp.tid()
    block = i // lanes
    norm = wp.float64(0.0)
    change = wp.float64(0.0)
    exit_rate = wp.float64(0.0)
    inventory = wp.float64(0.0)
    error = wp.float64(0.0)
    scale = wp.float64(0.0)
    if i < free.shape[0]:
        data = forcing[i]
        state = field[free[i]]
        exit_rate = data[1] * state
        cap = data[2] - data[1]
        change = cap * delta[i]
        inventory = cap * state
        error = change + exit_rate - data[0]
        residual = data[0] - exit_rate
        size = wp.abs(data[0]) + wp.abs(exit_rate) + wp.abs(change)
        for k in range(offsets[i], offsets[i + 1]):
            edge = faces[k]
            rate = flow[wp.abs(edge) - 1]
            if edge > 0:
                residual -= rate
            else:
                residual += rate
            size += wp.abs(rate)
        rhs[i] = residual
        norm = (residual - change) * (residual - change)
        scale = size * size
    _block_sum(norm, partial, block, lanes)
    _block_sum(change, partial, block + blocks, lanes)
    _block_sum(exit_rate, partial, block + 2 * blocks, lanes)
    _block_sum(inventory, partial, block + 3 * blocks, lanes)
    _block_sum(error, partial, block + 4 * blocks, lanes)
    _block_sum(scale, partial, block + 5 * blocks, lanes)


def repeat(solver, water, count, seconds, forcing):
    """One initial full audit, then only Krylov and six balance scalars per interval."""
    if water.dt is not None or seconds is None:
        raise ValueError("Repeated steps require steady water and duration_s")
    if any(
        forcing.get(k) is not None
        for k in ("temperature_boundaries", "heat_flux", "dispersion_boundaries")
    ):
        raise ValueError("Use individual advances for exterior scalar boundaries")
    saved = solver.checkpoint()
    retained = solver._retained.any()
    try:
        first = solver.advance(water, duration_s=seconds, **forcing)
        if retained or np.any((solver._inventory + solver.solid)[solver.active] <= 0.0):
            raise ValueError("Use individual advances while drying or rewetting")
        reports = [first]
        if count == 1:
            return reports
        eq = solver.equation
        a = eq.linear
        device = eq.device
        lanes = 256 if device.is_cuda else 1
        blocks = (a.rhs.size + lanes - 1) // lanes
        partial = wp.empty(6 * blocks, dtype=wp.float64, device=device)
        totals = wp.empty(6, dtype=wp.float64, device=device)
        factor = getattr(solver, "cw", 1.0)
        limited = ResidentLimiter(solver) if solver.bounded else None

        def flux():
            if a.flow.size:
                wp.launch(
                    _transfer,
                    dim=a.flow.size,
                    device=device,
                    inputs=[
                        a.head,
                        eq.diffusivity,
                        eq.water,
                        eq.fraction,
                        *a.ends,
                        *a.stencil,
                        *a.variables,
                        a.flow,
                        0,
                    ],
                )

        for step in range(count):
            if step:
                result = eq.gmres.solve_zero(
                    a.rhs, eq._apply, eq._precondition, 1.0e-12, 1.0e-24, solver.maximum_iterations
                )
                if not result.converged:
                    raise RuntimeError("Resident transport GMRES failed")
            if limited is not None:
                wp.copy(dest=limited.old, src=a.head)
            wp.launch(
                _commit,
                dim=a.rhs.size,
                inputs=[a.head, a.rows[0], eq.gmres.solution],
                device=device,
            )
            flux()
            if limited is not None:
                limited.correct(solver)
            wp.launch(
                _check,
                dim=blocks * lanes,
                block_dim=lanes,
                device=device,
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
            if limited is not None and step + 1 < count:
                # Corrected rates close this interval. Restart the next
                # low-order predictor at the limited endpoint.
                flux()
                wp.launch(
                    _balance,
                    dim=a.rhs.size,
                    device=device,
                    inputs=[a.head, *a.rows, a.flow, eq.forcing, a.rhs, a.tangent],
                )
            if not step:
                continue
            wp.launch(
                _reduce,
                dim=6 * lanes,
                block_dim=lanes,
                device=device,
                inputs=[partial, blocks, lanes, totals],
            )
            summary = totals.numpy()
            r2, uptake, extracted, amount, err, scale = map(float, summary)
            norm = np.sqrt(r2)
            if not np.isfinite(summary).all() or max(norm, abs(err)) > 1.0e-10 * max(
                1.0e-13, np.sqrt(scale)
            ) * np.sqrt(a.rhs.size):
                raise RuntimeError(f"Resident transport balance failed at step {step + 1}")
            if hasattr(solver, "cw"):
                magnitude = (
                    abs(uptake * factor)
                    + abs(extracted * factor)
                    + abs(first.advective_in_w)
                    + abs(first.applied_w)
                )
                if abs(err * factor) > 1.0e-8 + 1.0e-9 * magnitude:
                    raise RuntimeError("Resident energy budget failed")
                budget = replace(
                    first,
                    storage_w=uptake * factor,
                    advective_out_w=extracted * factor,
                    error_w=err * factor,
                    residual_w=norm * factor,
                    iterations=result.iterations,
                )
            else:
                initial = reports[-1].final_mass
                final = amount * seconds
                removed = extracted * seconds
                error = final - initial - first.injection - first.loading + removed
                magnitude = max(initial + first.injection + first.loading, final + removed)
                if abs(error) > 1.0e-12 + 1.0e-9 * magnitude:
                    raise RuntimeError("Resident mass budget failed")
                budget = replace(
                    first,
                    initial_mass=initial,
                    final_mass=final,
                    extraction=removed,
                    mass_error=error,
                    relative_mass_error=error / magnitude if magnitude else 0.0,
                )
            reports.append(budget)
        solver._state = a.head.numpy().reshape(solver.shape).copy()
        solver.face_flux = a.flow.numpy() * factor
        solver.budget = reports[-1]
        solver.iterations = result.iterations
        solver.time_s = saved[1] + count * seconds
        return reports
    except Exception:
        solver.restore(saved)
        raise
