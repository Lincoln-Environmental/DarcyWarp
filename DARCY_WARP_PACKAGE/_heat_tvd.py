"""Fully implicit, limited linear reconstruction for passive heat advection.

Along a logical grid line, the face increment is the harmonic mean of the
two one-sided increments over half the donor width. On a uniform line this
is the van Leer TVD flux. Each interior face contributes equal and opposite
power to its neighbours. The exterior/package fluxes remain first order.
"""

import numpy as np
import warp as wp


@wp.struct
class _Grid:
    mf6: int
    strongest: wp.array(dtype=wp.int32)
    active: wp.array(dtype=wp.int32)
    left: wp.array(dtype=wp.int32)
    right: wp.array(dtype=wp.int32)
    cell_faces: wp.array2d(dtype=wp.int32)
    axis: wp.array(dtype=wp.int32)
    cell_widths: wp.array2d(dtype=wp.float64)


@wp.func
def _neighbour(g: _Grid, cell: int, side: int):
    f = g.cell_faces[cell, side]
    if side % 2 == 0:
        return g.left[f]
    return g.right[f]


@wp.kernel
def _strongest_inflow(g: _Grid, flow: wp.array(dtype=wp.float64)):
    """MF6 TVD uses the donor's largest inflow from another active cell."""
    i = wp.tid()
    best = wp.float64(0.0)
    selected = wp.int32(-1)
    for side in range(6):
        neighbour = _neighbour(g, i, side)
        if neighbour >= 0:
            inward = wp.float64(1 - 2 * (side % 2)) * flow[g.cell_faces[i, side]]
            if inward > best and g.active[neighbour] != 0:
                best = inward
                selected = side
    g.strongest[i] = selected


@wp.func
def _limited(
    back: wp.float64,
    ahead: wp.float64,
    left_scale: wp.float64,
    right_scale: wp.float64,
    supply: wp.float64,
    mf6: int,
):
    """Return correction and its derivatives w.r.t. the two temperature jumps."""
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if not ((back > zero and ahead > zero) or (back < zero and ahead < zero)):
        return wp.vec3d(zero, zero, zero)
    a = left_scale * back
    b = right_scale * ahead
    if a + b == zero:
        return wp.vec3d(zero, zero, zero)
    fraction = a / (a + b)
    complement = b / (a + b)
    value = wp.float64(2.0) * a * complement
    # Keep the trace between donor and receiver. Also limit outgoing
    # antidiffusion by the actual upstream inflow at a source or a split.
    if mf6 == 0 and wp.abs(value) >= wp.min(wp.abs(ahead), supply * wp.abs(back)):
        if wp.abs(ahead) < supply * wp.abs(back):
            return wp.vec3d(ahead, zero, one)
        return wp.vec3d(supply * back, supply, zero)
    return wp.vec3d(
        value,
        wp.float64(2.0) * left_scale * complement * complement,
        wp.float64(2.0) * right_scale * fraction * fraction,
    )


@wp.kernel
def _linearize(
    g: _Grid,
    flow: wp.array(dtype=wp.float64),
    cw: wp.float64,
    old: wp.array(dtype=wp.float64),
    delta: wp.array(dtype=wp.float64),
    terms: wp.array(dtype=wp.vec3d),
):
    f = wp.tid()
    zero = wp.float64(0.0)
    terms[f] = wp.vec3d(zero, zero, zero)
    q = flow[f]
    donor = g.left[f]
    receiver = g.right[f]
    if donor < 0 or receiver < 0 or q == zero:
        return
    axis = g.axis[f]
    side = 2 * axis
    if q < zero:
        donor = g.right[f]
        receiver = g.left[f]
        side += 1
    if g.mf6 != 0:
        side = g.strongest[donor]
        if side < 0:
            return
    upstream = _neighbour(g, donor, side)
    if upstream < 0:
        return
    if g.active[upstream] == 0 or g.active[donor] == 0 or g.active[receiver] == 0:
        return
    width = g.cell_widths[donor, axis]
    forward_length = width + g.cell_widths[receiver, axis]
    back_axis = side // 2
    back_length = g.cell_widths[donor, back_axis] + g.cell_widths[upstream, back_axis]
    supply = wp.float64(1.0)
    if g.mf6 != 0:
        # MF6 interpolates to the midpoint of the donor-receiver centres.
        width = wp.float64(0.5) * forward_length
    else:
        upstream_flow = flow[g.cell_faces[donor, side]]
        supply = wp.min(supply, upstream_flow / q)
        if supply <= zero:
            return
    # Difference the increments separately to retain sub-ulp temperature changes.
    back = (old[donor] - old[upstream]) + (delta[donor] - delta[upstream])
    ahead = (old[receiver] - old[donor]) + (delta[receiver] - delta[donor])
    limited = _limited(
        back, ahead, width / back_length, width / forward_length, supply, g.mf6
    )
    terms[f] = limited * (cw * q)


@wp.kernel
def _defect(
    g: _Grid,
    terms: wp.array(dtype=wp.vec3d),
    rhs: wp.array(dtype=wp.float64),
    result: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    residual = rhs[i] - result[i]
    if g.active[i] != 0:
        for axis in range(3):
            residual += (
                terms[g.cell_faces[i, 2 * axis]][0]
                - terms[g.cell_faces[i, 2 * axis + 1]][0]
            )
    result[i] = residual


@wp.kernel
def _add_jacobian(
    g: _Grid,
    terms: wp.array(dtype=wp.vec3d),
    x: wp.array(dtype=wp.float64),
    result: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    if g.active[i] == 0:
        return
    value = result[i]
    for side in range(6):
        face = g.cell_faces[i, side]
        weights = terms[face]
        if weights[1] != wp.float64(0.0) or weights[2] != wp.float64(0.0):
            donor = g.left[face]
            receiver = g.right[face]
            back = 2 * g.axis[face]
            # Both limiter derivatives are nonnegative before multiplication
            # by cw*q. Their sign carries the current direction across replays.
            if weights[1] < wp.float64(0.0) or weights[2] < wp.float64(0.0):
                donor = g.right[face]
                receiver = g.left[face]
                back += 1
            if g.mf6 != 0:
                back = g.strongest[donor]
            upstream = _neighbour(g, donor, back)
            flux = weights[1] * (x[donor] - x[upstream]) + weights[2] * (
                x[receiver] - x[donor]
            )
            value += wp.float64(2 * (side % 2) - 1) * flux
    result[i] = value


@wp.kernel
def _correct(
    diag: wp.array(dtype=wp.float64),
    rhs: wp.array(dtype=wp.float64),
    action: wp.array(dtype=wp.float64),
    out: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    out[i] += (rhs[i] - action[i]) / diag[i]


class ImplicitTVD:
    """Damped Newton corrections to the conservative upwind heat residual."""

    def __init__(self, eq, axis, widths, workspace, maximum_iterations, mf6):
        geometry = _Grid()
        geometry.mf6 = int(mf6)
        geometry.strongest = wp.empty(
            workspace.size if mf6 else 0, dtype=wp.int32, device=workspace.device
        )
        geometry.active = eq.active
        geometry.left, geometry.right = eq.left, eq.right
        geometry.cell_faces = eq.faces
        geometry.axis, geometry.cell_widths = axis, widths
        self.geometry = geometry
        self.maximum_iterations = int(maximum_iterations)
        if self.maximum_iterations < 1:
            raise ValueError("maximum_nonlinear_iterations must be positive")
        self.device = workspace.device
        self.terms = wp.empty(geometry.left.size, dtype=wp.vec3d, device=self.device)
        self.delta = workspace.vectors.zeros()
        self.trial = workspace.vectors.zeros()
        self.residual = workspace.vectors.zeros()
        # Candidate and trial temperatures rotate on commit. A captured
        # preconditioner must never write through one of those old addresses.
        self.action = workspace.vectors.zeros()

    def _evaluate(self, heat, delta):
        heat._apply(delta, self.residual)
        wp.launch(
            _linearize,
            self.terms.size,
            inputs=[
                self.geometry,
                heat.eq.flow,
                heat.eq.cw,
                heat._temperature,
                delta,
                self.terms,
            ],
            device=self.device,
        )
        wp.launch(
            _defect,
            delta.size,
            inputs=[self.geometry, self.terms, heat._rhs, self.residual],
            device=self.device,
        )
        norm = heat._solver._norm(self.residual)
        if not np.isfinite(norm):
            raise RuntimeError("Non-finite TVD heat residual")
        return norm

    def solve(self, heat):
        solver = heat._solver

        def apply_jacobian(x, result):
            heat._apply(x, result)
            wp.launch(
                _add_jacobian,
                x.size,
                inputs=[self.geometry, self.terms, x, result],
                device=self.device,
            )

        def precondition(x, result):
            # Two upwind Jacobi sweeps pass information across one face
            # without a reduction.
            heat._precondition(x, result)
            heat._apply(result, self.action)
            wp.launch(
                _correct,
                x.size,
                inputs=[heat._diagonal, x, self.action, result],
                device=self.device,
            )

        if self.geometry.mf6:
            wp.launch(
                _strongest_inflow,
                solver.size,
                inputs=[self.geometry, heat.eq.flow],
                device=self.device,
            )
        self.delta.zero_()
        initial = norm = self._evaluate(heat, self.delta)
        target = 1.0e-11 * max(initial, 1.0)
        iterations = 0
        updates = 0
        while norm > target:
            if updates >= self.maximum_iterations:
                raise RuntimeError(
                    f"TVD heat solve failed after {updates} updates, residual {norm} W"
                )
            # Tighter inner solves near the root. Each accepted trial refreshes
            # both fluxes and derivatives at the new temperature.
            step = heat._solve_increment(
                self.residual,
                apply_jacobian,
                precondition,
                min(0.03, 0.1 * np.sqrt(norm / initial)),
                0.25 * target,
                norm,
            )
            iterations += step.iterations
            if not step.converged:
                raise RuntimeError(
                    f"TVD heat linear solve failed, residual {step.residual} W"
                )
            factor = 1.0
            for _ in range(12):
                solver.vectors.linear_combination(
                    self.delta, 1.0, solver.solution, factor, self.trial
                )
                trial_norm = self._evaluate(heat, self.trial)
                if trial_norm <= target or trial_norm < norm * (1.0 - 1.0e-4 * factor):
                    break
                factor *= 0.5
            else:
                raise RuntimeError(f"TVD heat line search failed, residual {norm} W")
            self.delta, self.trial = self.trial, self.delta
            norm = trial_norm
            updates += 1
        return self.delta, iterations, norm, updates
