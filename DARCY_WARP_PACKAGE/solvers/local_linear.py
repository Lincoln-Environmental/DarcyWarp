# SPDX-License-Identifier: AGPL-3.0-or-later
"""Warp sparse Newton corrections for extruded, locally refined grids."""

import numpy as np
import warp as wp

from .local_krylov import LocalKrylov, SparseRows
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
    flow: wp.array(dtype=wp.float64),
    flags: wp.array(dtype=wp.int32),
):
    # Reuse each conservative exchange in both balances and in the
    # saturation derivative. Only split faces have a transverse stencil.
    f = wp.tid()
    start = offsets[f]
    stop = offsets[f + 1]
    rate = wp.float64(0.0)
    if stop == start + 1 and edges[start] == f:
        rate = weights[start] * (head[left[f]] - head[right[f]])
    else:
        for p in range(start, stop):
            j = edges[p]
            rate += weights[p] * (head[left[j]] - head[right[j]])
    if donor.shape[0] > 0:
        i = right[f]
        if head[left[f]] > head[i]:
            i = left[f]
        donor[f] = i
        sat = wp.float64(1.0)
        ds = wp.float64(0.0)
        if f < horizontal_count and convertible[i] != 0:
            pair = saturation_pair(head[i], bottom[i], dz[i], convertible[i])
            sat = pair[0]
            ds = pair[1]
            if sat == wp.float64(0.0):
                wp.atomic_max(flags, 1, 1)
        scale[f] = sat
        extra[f] = ds * rate
        rate *= sat
    flow[f] = rate


@wp.kernel(enable_backward=False)
def _assemble(
    offsets: wp.array(dtype=wp.int32),
    signed_faces: wp.array(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    column: wp.array(dtype=wp.int32),
    locations: wp.array(dtype=wp.int32),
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
    slot = entry
    if locations.shape[0]:
        slot = locations[entry]
    values[slot] = value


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


def _pack_rows(n, row, col, data, hybrid):
    """Pack common stencil entries for coalesced loads by adjacent CUDA threads.

    Keep the natural cell order and sum each row in the original order.
    Bound padding to 10% of the nonzeros, including pitch alignment.
    """
    lengths = np.bincount(row, minlength=n)
    pitch = (n + 31) // 32 * 32
    width = min(8, int(np.median(lengths))) if hybrid else 0
    while width and pitch * width - np.minimum(lengths, width).sum() > len(row) // 10:
        width -= 1
    offsets = np.r_[0, lengths.cumsum()]
    if not width:
        return 0, pitch, offsets, col, data, np.empty(0, dtype=np.int32)
    position = np.arange(len(row)) - offsets[row]
    tail = width * pitch + np.r_[0, np.maximum(lengths - width, 0).cumsum()]
    locations = np.where(position < width, position * pitch + row, tail[row] + position - width)
    columns = np.full(tail[-1], -1, dtype=np.int32)
    values = np.zeros(tail[-1])
    columns[locations] = col
    values[locations] = data
    return width, pitch, tail, columns, values, locations


class FaceMatrix:
    """Shared scalar operator with a scaled face stencil and a donor derivative."""

    def __init__(self, faces, free, *, constant, device, matrix_layout):
        self.device = wp.get_device(device)
        if matrix_layout not in ("auto", "csr", "hybrid"):
            raise ValueError("matrix_layout must be auto, csr or hybrid")
        hybrid = self.device.is_cuda if matrix_layout == "auto" else matrix_layout == "hybrid"
        n = int(np.count_nonzero(free))
        self.constant = constant
        self.dynamic = None

        def upload(values, dtype=wp.int32):
            return wp.array(values, dtype=dtype, device=device)

        # Rows are cell balances and columns are head increments. Fixed
        # heads still enter the residual, but have no increment.
        incidence = faces.incidence[:, free]
        flux = (faces.weights @ incidence).tocsr()
        if self.constant:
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
            data, base = np.ones(len(row)), np.zeros(n)
        self.head = wp.empty(len(free), dtype=wp.float64, device=device)
        self.ends = (upload(faces.left), upload(faces.right))
        self.stencil = [
            upload(faces.weights.indptr),
            upload(faces.weights.indices),
            upload(faces.weights.data, wp.float64),
        ]
        self.variables = [
            wp.empty(0 if self.constant else len(faces.left), dtype=dtype, device=device)
            for dtype in (wp.float64, wp.float64, wp.int32)
        ]
        self.flow = wp.empty(len(faces.left), dtype=wp.float64, device=device)
        owners = incidence.T.tocsr()
        self.rows = [
            upload(np.flatnonzero(free)),
            upload(owners.indptr),
            upload((owners.indices + 1) * owners.data),
        ]
        self.nnz = len(row)
        # Entries already have canonical CSR ordering. Avoid a second sort
        # and the temporary GPU workspace of a triplet-to-BSR conversion.
        width, pitch, offsets, columns, values, locations = _pack_rows(n, row, col, data, hybrid)
        self.matrix = SparseRows()
        self.matrix.width = width
        self.matrix.pitch = pitch
        self.matrix.offsets = upload(offsets)
        self.matrix.columns = upload(columns)
        self.matrix.values = upload(values, wp.float64)
        self.layout = "hybrid" if width else "csr"
        if self.dynamic is not None:
            self.dynamic.append(upload(locations))
        diag = np.flatnonzero(row == col)
        self.positions = upload(locations[diag] if width else diag)
        self.base = upload(base, wp.float64)
        self.rhs = wp.empty(n, dtype=wp.float64, device=device)
        self.tangent = wp.empty_like(self.rhs)
        self.inverse = wp.empty_like(self.rhs)

    def assemble(self):
        """Bind shared face derivatives and cell tangents to the sparse operator."""
        if self.dynamic is not None:
            wp.launch(
                _assemble,
                dim=self.nnz,
                device=self.device,
                inputs=[*self.dynamic, *self.variables, self.matrix.values],
            )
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
                int(self.constant),
            ],
        )


class LocalLinear(FaceMatrix):
    """Groundwater Newton corrections with a persistent BiCGSTAB graph."""

    def __init__(self, faces, free, convertible, bottom, dz, device, matrix_layout="auto"):
        self.confined = not convertible.any()
        super().__init__(faces, free, constant=self.confined, device=device, matrix_layout=matrix_layout)
        self.material = [
            wp.array(bottom, dtype=wp.float64, device=device),
            wp.array(dz, dtype=wp.float64, device=device),
            wp.array(convertible, dtype=wp.int32, device=device),
        ]
        self.face_data = [
            *self.material,
            *self.ends,
            int(np.count_nonzero(faces.axis != 2)),
            *self.stencil,
        ]
        self.flags = wp.empty(3, dtype=wp.int32, device=device)
        self.x = wp.empty_like(self.rhs)
        self.krylov = LocalKrylov(self.matrix, self.rhs, self.x, self.inverse)

    def fluxes(self, head):
        self.flags.zero_()
        if self.flow.size:
            wp.launch(
                _linearize,
                dim=self.flow.size,
                device=self.device,
                inputs=[head, *self.face_data, *self.variables, self.flow, self.flags],
            )

    def solve_device(self, norm, atol, maxiter):
        """Leave the correction on the device for the line search."""
        self.assemble()
        return self.krylov.solve(norm, atol, maxiter)

    def solve(self, residual, diagonal, head, atol, maxiter):
        """Standalone linearised solve for a supplied host right hand side."""
        if not self.confined:
            self.head.assign(head)
            self.fluxes(self.head)
        self.rhs.assign(residual)
        self.tangent.assign(diagonal)
        count = self.solve_device(np.linalg.norm(residual), atol, maxiter)
        return self.x.numpy().copy(), count
