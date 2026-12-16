# SPDX-License-Identifier: AGPL-3.0-or-later
"""Warp sparse Newton corrections for extruded, locally refined grids."""

import numpy as np
import warp as wp
from warp import sparse as ws
from warp.optim import linear

from .npf662_kernels import saturation_pair


@wp.kernel(enable_backward=False)
def _linearize(
    head: wp.array(dtype=wp.float64),
    bottom: wp.array(dtype=wp.float64),
    dz: wp.array(dtype=wp.float64),
    convertible: wp.array(dtype=wp.int32),
    left: wp.array(dtype=wp.int32),
    right: wp.array(dtype=wp.int32),
    horizontal_count: int,
    offsets: wp.array(dtype=wp.int32),
    edges: wp.array(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    scale: wp.array(dtype=wp.float64),
    extra: wp.array(dtype=wp.float64),
    donor: wp.array(dtype=wp.int32),
):
    # Differentiate s(upstream) * sum_j W[f,j] * (h_left[j]-h_right[j]).
    # Vertical faces and confined donors keep the static stencil.
    f = wp.tid()
    i = right[f]
    if head[left[f]] > head[i]:
        i = left[f]
    donor[f] = i
    scale[f] = wp.float64(1.0)
    extra[f] = wp.float64(0.0)
    if f < horizontal_count and convertible[i] != 0:
        pair = saturation_pair(head[i], bottom[i], dz[i], convertible[i])
        scale[f] = pair[0]
        if pair[1] != wp.float64(0.0):
            rate = wp.float64(0.0)
            for p in range(offsets[f], offsets[f + 1]):
                j = edges[p]
                rate += weights[p] * (head[left[j]] - head[right[j]])
            extra[f] = pair[1] * rate


@wp.kernel(enable_backward=False)
def _assemble(
    offsets: wp.array(dtype=wp.int32),
    signed_faces: wp.array(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    column: wp.array(dtype=wp.int32),
    scale: wp.array(dtype=wp.float64),
    extra: wp.array(dtype=wp.float64),
    donor: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.float64),
):
    # One writer per matrix entry. Adjacent cells gather the same subface
    # derivative with opposite signs, even when the donor changes sides.
    entry = wp.tid()
    value = wp.float64(0.0)
    for p in range(offsets[entry], offsets[entry + 1]):
        f = wp.abs(signed_faces[p]) - 1
        value += scale[f] * weights[p]
        if donor[f] == column[entry]:
            if signed_faces[p] > 0:
                value += extra[f]
            else:
                value -= extra[f]
    values[entry] = value


@wp.kernel(enable_backward=False)
def _diagonal(
    positions: wp.array(dtype=wp.int32),
    fixed_part: wp.array(dtype=wp.float64),
    tangent: wp.array(dtype=wp.float64),
    values: wp.array(dtype=wp.float64),
    inverse: wp.array(dtype=wp.float64),
    confined: int,
):
    i = wp.tid()
    pos = positions[i]
    base = values[pos]
    if confined != 0:
        base = fixed_part[i]
    value = base + tangent[i]
    values[pos] = value
    inverse[i] = wp.float64(1.0) / value if value != wp.float64(0.0) else wp.float64(1.0)


class LocalLinear:
    """Keep sparsity, Krylov vectors and preconditioner on the selected device."""

    def __init__(self, faces, free, convertible, bottom, dz, device):
        self.device = device
        n = int(np.count_nonzero(free))
        self.confined = not convertible.any()
        self._solver = self._controls = None
        self.dynamic = None

        def upload(values, dtype=wp.int32):
            return wp.array(values, dtype=dtype, device=device)

        # Rows are cell balances and columns are head increments. Fixed
        # heads still enter the residual, but have no increment.
        incidence = faces.incidence[:, free]
        flux = (faces.weights @ incidence).tocsr()
        if self.confined:
            matrix = (incidence.T @ flux).tocsr()
            matrix.setdiag(matrix.diagonal())
            matrix.sort_indices()
            # Retain structurally zero diagonals for storage-only cells.
            row = np.repeat(np.arange(n), np.diff(matrix.indptr))
            col, data = matrix.indices, matrix.data
            base = matrix.diagonal()
        else:
            # Cache the terms in each entry of B.T @ diag(scale) @ flux.
            # Keep both donor positions even if static coefficients cancel.
            pattern = abs(incidence) + abs(flux)
            f, j = pattern.nonzero()
            coeff = np.asarray(flux[f, j]).ravel() if len(f) else np.empty(0)
            reduced = np.full(len(free), -1, dtype=int)
            reduced[free] = np.arange(n)
            i = reduced[np.r_[faces.left[f], faces.right[f]]]
            use = i >= 0
            key = i[use].astype(np.int64) * n + np.tile(j, 2)[use]
            edge = np.r_[f + 1, -f - 1][use]
            terms = np.r_[coeff, -coeff][use]
            order = np.argsort(key, kind="stable")
            unique = np.union1d(key, np.arange(n, dtype=np.int64) * (n + 1))
            row, col = np.divmod(unique, n)
            offsets = np.r_[np.searchsorted(key[order], unique), len(key)]
            self.dynamic = [
                upload(offsets),
                upload(edge[order]),
                upload(terms[order], wp.float64),
                upload(np.flatnonzero(free)[col]),
            ]
            self.head = wp.empty(len(free), dtype=wp.float64, device=device)
            self.face_data = [
                upload(bottom, wp.float64),
                upload(dz, wp.float64),
                upload(convertible),
                upload(faces.left),
                upload(faces.right),
                int(np.count_nonzero(faces.axis != 2)),
                upload(faces.weights.indptr),
                upload(faces.weights.indices),
                upload(faces.weights.data, wp.float64),
            ]
            self.variables = [
                wp.empty(len(faces.left), dtype=dtype, device=device)
                for dtype in (wp.float64, wp.float64, wp.int32)
            ]
            data, base = np.ones(len(row)), np.zeros(n)
        self.nnz = len(row)
        self.matrix = ws.bsr_from_triplets(
            n, n, upload(row), upload(col), upload(data, wp.float64), prune_numerical_zeros=False
        )
        self.positions = upload(np.flatnonzero(row == col))
        self.base = upload(base, wp.float64)
        self.rhs = wp.empty(n, dtype=wp.float64, device=device)
        self.x = wp.empty_like(self.rhs)
        self.tangent = wp.empty_like(self.rhs)
        self.inverse = wp.empty_like(self.rhs)

    def solve(self, residual, diagonal, head, atol, maxiter):
        if self.dynamic is not None:
            # One head vector replaces three host-to-device face transfers.
            self.head.assign(head)
            if self.variables[0].size:
                wp.launch(
                    _linearize,
                    dim=self.variables[0].size,
                    device=self.device,
                    inputs=[self.head, *self.face_data, *self.variables],
                )
            wp.launch(
                _assemble,
                dim=self.nnz,
                device=self.device,
                inputs=[*self.dynamic, *self.variables, self.matrix.values],
            )
        self.tangent.assign(diagonal)
        wp.launch(
            _diagonal,
            dim=self.rhs.size,
            device=self.device,
            inputs=[
                self.positions,
                self.base,
                self.tangent,
                self.matrix.values,
                self.inverse,
                int(self.confined),
            ],
        )
        self.rhs.assign(residual)
        self.x.zero_()
        if self._controls != (atol, maxiter):
            self._solver = linear.bicgstab(
                self.matrix,
                self.rhs,
                self.x,
                M=self.inverse,
                tol=1.0e-12,
                atol=atol,
                maxiter=maxiter,
                use_cuda_graph=True,
                run=False,
            )
            self._controls = (atol, maxiter)
        count, error, threshold = self._solver()
        if not np.isfinite(error) or error > threshold:
            raise RuntimeError(f"Local BiCGSTAB failed after {count} iterations, residual {error}")
        return self.x.numpy(), count
