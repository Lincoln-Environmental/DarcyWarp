# SPDX-License-Identifier: AGPL-3.0-or-later
"""Implicit upstream advection and isotropic XT3D diffusion on shared subfaces."""

import numpy as np
import warp as wp

from .._heat_krylov import HeatGMRES
from .local_krylov import SparseRows, _row
from .local_linear import FaceMatrix


@wp.kernel(enable_backward=False)
def _transfer(
    field: wp.array(dtype=wp.float64),
    diffusivity: wp.array(dtype=wp.float64),
    water: wp.array(dtype=wp.float64),
    fraction: wp.array(dtype=wp.float64),
    left: wp.array(dtype=wp.int32),
    right: wp.array(dtype=wp.int32),
    offsets: wp.array(dtype=wp.int32),
    neighbours: wp.array(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    scale: wp.array(dtype=wp.float64),
    advective: wp.array(dtype=wp.float64),
    donor: wp.array(dtype=wp.int32),
    flow: wp.array(dtype=wp.float64),
    rebuild: int,
):
    f = wp.tid()
    a, b = left[f], right[f]
    if rebuild != 0:
        q = water[f]
        upstream = a
        if q < wp.float64(0.0):
            upstream = b
        donor[f] = upstream
        # The derivative with respect to the donor retains the oriented sign.
        advective[f] = q
        kl, kr = diffusivity[a], diffusivity[b]
        scale[f] = wp.float64(0.0)
        if kl > wp.float64(0.0) and kr > wp.float64(0.0):
            p = fraction[f]
            scale[f] = wp.float64(1.0) / (p / kl + (wp.float64(1.0) - p) / kr)
    value = advective[f] * field[donor[f]]
    k = scale[f]
    if k > wp.float64(0.0):
        drop = wp.float64(0.0)
        for j in range(offsets[f], offsets[f + 1]):
            edge = neighbours[j]
            drop += weights[j] * (field[left[edge]] - field[right[edge]])
        value += k * drop
    flow[f] = value


@wp.kernel(enable_backward=False)
def _balance(
    field: wp.array(dtype=wp.float64),
    free: wp.array(dtype=wp.int32),
    offsets: wp.array(dtype=wp.int32),
    faces: wp.array(dtype=wp.int32),
    flow: wp.array(dtype=wp.float64),
    forcing: wp.array(dtype=wp.vec3d),
    rhs: wp.array(dtype=wp.float64),
    tangent: wp.array(dtype=wp.float64),
):
    row = wp.tid()
    data = forcing[row]
    value = data[0] - data[1] * field[free[row]]
    for j in range(offsets[row], offsets[row + 1]):
        edge = faces[j]
        if edge > 0:
            value -= flow[edge - 1]
        else:
            value += flow[-edge - 1]
    rhs[row] = value
    tangent[row] = data[2]


@wp.kernel(enable_backward=False)
def _product(a: SparseRows, source: wp.array(dtype=wp.float64), dest: wp.array(dtype=wp.float64)):
    row = wp.tid()
    dest[row] = _row(a, row, source)


@wp.kernel(enable_backward=False)
def _scale(
    inverse: wp.array(dtype=wp.float64),
    source: wp.array(dtype=wp.float64),
    dest: wp.array(dtype=wp.float64),
):
    row = wp.tid()
    dest[row] = source[row] * inverse[row]


class ScalarEquation:
    """One persistent sparsity pattern and GMRES graph per transport mesh.

    The flow Jacobian already assembles a scaled XT3D flux plus a one-sided
    derivative. Here these are the diffusive conductance and upstream water
    rate. Every active cell, including a prescribed groundwater head, is an
    unknown for transport.
    """

    def __init__(self, faces, active, device, *, matrix_layout, restart, use_graph):
        self.device = wp.get_device(device)
        self.faces = faces
        self.active = active.ravel()
        self.linear = linear = FaceMatrix(
            faces, self.active, constant=False, device=self.device, matrix_layout=matrix_layout
        )
        self._coefficients = None
        self.fraction = wp.array(faces.fraction, dtype=wp.float64, device=self.device)
        self.diffusivity = wp.empty_like(linear.head)
        self.water = wp.empty_like(linear.flow)
        self.forcing = wp.empty(linear.rhs.size, dtype=wp.vec3d, device=self.device)
        self.gmres = HeatGMRES(
            size=linear.rhs.size,
            device=self.device,
            restart=min(restart, linear.rhs.size),
            use_graph=use_graph,
        )

    def _apply(self, source, dest):
        wp.launch(
            _product, dim=source.size, inputs=[self.linear.matrix, source, dest], device=self.device
        )

    def _precondition(self, source, dest):
        wp.launch(
            _scale, dim=source.size, inputs=[self.linear.inverse, source, dest], device=self.device
        )

    def increment(self, old, q, diffusivity, source, removal, diagonal, maximum_iterations):
        """Return a trial increment. The owner commits only after independent balance checks."""
        a = self.linear
        a.head.assign(old)
        self.forcing.assign(
            np.column_stack((source[self.active], removal[self.active], diagonal[self.active]))
        )
        # Source values can change independently of the matrix. Reuse its
        # coefficients and Jacobi inverse for repeated steady-water steps.
        coefficients = (q, diffusivity, diagonal)
        rebuild = self._coefficients is None or any(
            not np.array_equal(previous, current)
            for previous, current in zip(self._coefficients, coefficients, strict=True)
        )
        if a.flow.size:
            if rebuild:
                self.diffusivity.assign(diffusivity)
                self.water.assign(q)
            wp.launch(
                _transfer,
                dim=a.flow.size,
                device=self.device,
                inputs=[
                    a.head,
                    self.diffusivity,
                    self.water,
                    self.fraction,
                    *a.ends,
                    *a.stencil,
                    *a.variables,
                    a.flow,
                    int(rebuild),
                ],
            )
        wp.launch(
            _balance,
            dim=a.rhs.size,
            device=self.device,
            inputs=[a.head, *a.rows, a.flow, self.forcing, a.rhs, a.tangent],
        )
        if rebuild:
            a.assemble()
            self._coefficients = coefficients
        status = self.gmres.solve_zero(
            a.rhs, self._apply, self._precondition, 1.0e-12, 1.0e-24, maximum_iterations
        )
        if not status.converged:
            raise RuntimeError(
                f"Transport GMRES failed after {status.iterations} iterations, residual {status.residual}"
            )
        delta = np.zeros_like(old)
        delta[self.active] = self.gmres.solution.numpy()
        return delta, status.iterations
