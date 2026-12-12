# SPDX-License-Identifier: AGPL-3.0-only
"""Matrix-free backward Euler differential at the converged auxiliary state.

The production operator and diagonal preconditioner are used verbatim. The
transpose applies Warp reverse kernels in reverse order, including the full
face dispersion stencil. FGMRES convergence is checked in both directions.
"""

from __future__ import annotations

from .warp_backend import _face_flux, wp
from .warp_transient import _transient_action, _transient_precondition


@wp.kernel
def _forcing(
    auxiliary: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32),
    retained: wp.array(dtype=wp.int32), faces: wp.array2d(dtype=wp.int32),
    dt: wp.float64,
    dm: wp.array(dtype=wp.float64), dw: wp.array(dtype=wp.float64),
    ds: wp.array(dtype=wp.float64), de: wp.array(dtype=wp.float64),
    df: wp.array(dtype=wp.float64), output: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    value = wp.float64(0.0)
    if active[i] != 0 and retained[i] == 0:
        div = wp.float64(0.0)
        for axis in range(3):
            div += df[faces[i, 2 * axis + 1]] - df[faces[i, 2 * axis]]
        value = dm[i] - dw[i] * auxiliary[i] + dt * (ds[i] - de[i] * auxiliary[i] - div)
    output[i] = value


@wp.kernel
def _inventory(
    auxiliary: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32),
    retained: wp.array(dtype=wp.int32), faces: wp.array2d(dtype=wp.int32),
    dt: wp.float64, water: wp.array(dtype=wp.float64), extraction: wp.array(dtype=wp.float64),
    dm: wp.array(dtype=wp.float64), dw: wp.array(dtype=wp.float64),
    ds: wp.array(dtype=wp.float64), de: wp.array(dtype=wp.float64),
    dc: wp.array(dtype=wp.float64), df: wp.array(dtype=wp.float64),
    output: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    value = wp.float64(0.0)
    if active[i] != 0:
        value = water[i] * dc[i] + dw[i] * auxiliary[i]
        if retained[i] != 0:
            div = wp.float64(0.0)
            for axis in range(3):
                div += df[faces[i, 2 * axis + 1]] - df[faces[i, 2 * axis]]
            value = dm[i] + dt * (ds[i] - de[i] * auxiliary[i] - extraction[i] * dc[i] - div)
    output[i] = value


class ImplicitAction:
    """One transient operator, sharing the owning solver's Krylov workspace."""

    def __init__(self, backend, water, options):
        b = backend
        self.device = b._device
        self.size = b.size
        self.n_faces = b.n_faces
        self.krylov = b._krylov
        self.options = dict(relative_tolerance=1e-10, absolute_tolerance=1e-12, maximum_iterations=300)
        self.options.update(options)
        self.options.pop("restart", None)
        self.active = b.active
        self.water = water
        self.retained = wp.clone(b.retained_rows)
        self.dt = wp.clone(b.timestep)
        self.extraction = wp.clone(b.extraction)
        self.diagonal = wp.clone(b.diagonal)
        self.face_args = [
            b.slopes, b.widths, b.left, b.right, b.axes, wp.clone(b.water_flow), wp.clone(b.inflow),
            wp.clone(b.indptr), wp.clone(b.indices), wp.clone(b.coefficients),
        ]
        self.faces = b.cell_faces
        # Affine and MUSCL terms are disabled in the production implicit action.
        self.matrix_args = self.face_args + [b.offset, 0, 0]
        self.flux = wp.empty_like(b.flux)
        self.zero_flux = wp.zeros_like(b.flux)
        self.zero = b.zero
        self.info = {}

    def _apply(self, values, output):
        wp.launch(_face_flux, dim=self.n_faces, device=self.device,
                  inputs=[values, *self.matrix_args], outputs=[self.flux])
        wp.launch(_transient_action, dim=self.size, device=self.device,
                  inputs=[values, self.active, self.retained, self.faces, self.water,
                          self.extraction, self.flux, self.dt], outputs=[output])

    def _transpose(self, values, output):
        output.zero_()
        self.flux.zero_()
        # Both kernels are linear in concentration. Supply zero primal input
        # for reverse mode. The face cotangent is assembled by the first call.
        wp.launch(_transient_action, dim=self.size, device=self.device,
                  inputs=[self.zero, self.active, self.retained, self.faces, self.water,
                          self.extraction, self.zero_flux, self.dt], outputs=[self.zero], adjoint=True,
                  adj_inputs=[output, None, None, None, None, None, self.flux, None],
                  adj_outputs=[values])
        wp.launch(_face_flux, dim=self.n_faces, device=self.device,
                  inputs=[self.zero, *self.matrix_args], outputs=[self.zero_flux], adjoint=True,
                  adj_inputs=[output] + [None] * len(self.matrix_args), adj_outputs=[self.flux])

    def _precondition(self, values, output):
        wp.launch(_transient_precondition, dim=self.size, device=self.device,
                  inputs=[values, self.active, self.retained, self.water, self.diagonal, self.dt],
                  outputs=[output])

    def solve(self, rhs, output, *, transpose):
        result = self.krylov.solve(
            rhs=rhs, initial=self.zero,
            apply_operator=self._transpose if transpose else self._apply,
            apply_preconditioner=self._precondition, **self.options,
        )
        key = "adjoint" if transpose else "tangent"
        self.info[key] = result
        if not result.converged:
            raise ArithmeticError(
                f"Transport {key} FGMRES failed after {result.iterations} iterations "
                f"with true residual {result.residual}"
            )
        wp.copy(output, self.krylov.solution)

    def build(self, graph, b, flux_kernel, dm, dw):
        c = wp.clone(self.krylov.solution)
        names = ("source", "extraction", "water_flow", "inflow", "coefficients", "offset")
        ds, de, dq, din, dk, doffset = [
            graph._input("end_" + key, b._end_arrays[key]) for key in names
        ]
        geometry = [c, *self.face_args, b.neighbours, b.centres, 0]
        fixed = [c, self.active, self.retained, self.faces, graph.dt]
        controls = [dm, dw, ds, de]
        # Hold the auxiliary state fixed for the implicit forcing. Use a
        # zero direction because its cotangent is intentionally discarded.
        df = graph._op(flux_kernel, self.n_faces, geometry,
                       [self.zero, dq, din, dk, doffset])
        rhs = graph._op(_forcing, self.size, fixed, controls + [df])
        dc = graph._op(self, self.size, [], [rhs])
        total = graph._op(flux_kernel, self.n_faces, geometry,
                          [dc, dq, din, dk, doffset])
        return graph._op(_inventory, self.size, fixed + [self.water, self.extraction],
                         controls + [dc, total])
