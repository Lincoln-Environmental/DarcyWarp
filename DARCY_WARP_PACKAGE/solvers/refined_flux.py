# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tensor diffusion, limited reconstruction and pairwise flux correction.

The gradient operators map oriented centre differences to physical x,y,z
derivatives. A split face always has just one rate, shared by both cells.
"""

from functools import cached_property

import numpy as np
import warp as wp
from scipy import sparse


def tensor_field(tensor, shape):
    """Validate a symmetric positive semidefinite material tensor in physical axes."""
    if tensor is None:
        return None
    a = np.broadcast_to(np.asarray(tensor, float), (*shape, 3, 3)).copy()
    if not np.isfinite(a).all() or not np.allclose(a, a.swapaxes(-1, -2), rtol=1.0e-12, atol=0.0):
        raise ValueError("Expected a finite symmetric 3 by 3 tensor")
    eig = np.linalg.eigvalsh(a)
    if np.any(eig[..., 0] < -1.0e-13 * eig[..., 2]):
        raise ValueError("Expected positive semidefinite diffusivity")
    return a


class Reconstruction:
    def __init__(self, domain):
        self.faces = f = domain.faces
        self.size = domain.active.size
        l, r, ax = f.left, f.right, f.axis
        plan = domain.plan
        dz = domain.volume.reshape(-1, plan.n) / plan.areas
        centre = np.column_stack(
            (np.tile(plan.centres, (len(dz), 1)), (dz / 2 - np.cumsum(dz, axis=0)).ravel())
        )
        self.delta = centre[r] - centre[l]
        # Following XT3D on a layered grid, treat horizontal connections
        # as in-layer, even on a sloping layer.
        self.delta[ax != 2, 2] = 0.0
        self.normal = np.sign(self.delta[np.arange(len(l)), ax])
        self.length = np.abs(self.delta[np.arange(len(l)), ax])
        self.area = plan.areas[l % plan.n].copy()
        self.offset = self.delta * 0.5
        for k in (0, 1):
            take = ax == k
            a, b = l[take] % plan.n, r[take] % plan.n
            wa, wb = plan.widths[a], plan.widths[b]
            self.area[take] = (
                np.minimum(wa[:, 1 - k], wb[:, 1 - k])
                * (dz.ravel()[l[take]] + dz.ravel()[r[take]])
                * 0.5
            )
            self.offset[take, k] = 0.5 * wa[:, k] * self.normal[take]
            self.offset[take, 1 - k] = np.where(
                wa[:, 1 - k] > wb[:, 1 - k], self.delta[take, 1 - k], 0.0
            )
        self.offset[ax == 2, 2] = -0.5 * dz.ravel()[l[ax == 2]]
        self.two_point = self.area / self.length

    @cached_property
    def gradients(self):
        # Weighted least squares with a minimum-norm derivative in unresolved
        # directions (one-row, single layer, or a disconnected cell).
        f = self.faces
        d = self.delta
        w = d / np.sum(d * d, axis=1)[:, None]
        h = np.zeros((self.size, 3, 3))
        for i in (f.left, f.right):
            np.add.at(h, i, d[:, :, None] * w[:, None, :])
        inv = np.linalg.pinv(h, hermitian=True, rcond=1.0e-12)
        cells = np.r_[f.left, f.right]
        coeff = -np.einsum("ijk,ik->ij", inv[cells], np.tile(w, (2, 1)))
        return tuple(
            sparse.csr_matrix(
                (u, (cells, np.tile(np.arange(len(d)), 2))), shape=(self.size, len(d))
            )
            for u in coeff.T
        )

    def operator(self, material):
        """Eliminate face values by matching the two normal half-cell fluxes."""
        f = self.faces
        l, r, k = f.left, f.right, f.axis
        if material.ndim == 1:
            a, b = material[l], material[r]
        else:
            a, b = material[l, k, k], material[r, k, k]
        p = f.fraction
        scale = np.divide(a * b, p * b + (1 - p) * a, out=np.zeros_like(a), where=(a > 0) & (b > 0))
        low = self.two_point * scale
        high = f.weights.multiply(scale[:, None]).tocsr()
        if material.ndim != 1:
            # Transverse part of n.D.grad(C) at the interface. Use geometric
            # half lengths and the normal resistances on each side.
            geom = abs(self.offset[np.arange(len(l)), k]) / self.length
            for j in range(3):
                for i, h, u in ((l, geom, a), (r, 1.0 - geom, b)):
                    cross = material[i, k, j]
                    v = np.divide(cross, u, out=np.zeros_like(u), where=(k != j) & (u > 0))
                    if v.any():
                        factor = -self.area * self.normal * scale * h * v
                        high += self.gradients[j][i].multiply(factor[:, None])
        high.eliminate_zeros()
        return low, high

    def correction(self, state, q, high, low, muscl):
        f = self.faces
        drop = f.incidence @ state
        correction = high @ drop - low * drop
        if muscl:
            grad = np.column_stack([g @ drop for g in self.gradients])
            left = q >= 0
            up = np.where(left, f.left, f.right)
            face = np.where(left[:, None], self.offset, self.offset - self.delta)
            change = np.einsum("ij,ij->i", grad[up], face)
            # Limit the reconstructed donor to the adjacent pair. Reversing
            # a flow changes both the donor and the distance to the subface.
            jump = np.where(left, -drop, drop)
            correction += q * np.clip(change, np.minimum(jump, 0.0), np.maximum(jump, 0.0))
        return correction


@wp.kernel(enable_backward=False)
def _allowance(
    offsets: wp.array(dtype=wp.int32),
    edges: wp.array(dtype=wp.int32),
    left: wp.array(dtype=wp.int32),
    right: wp.array(dtype=wp.int32),
    old: wp.array(dtype=wp.float64),
    state: wp.array(dtype=wp.float64),
    diag: wp.array(dtype=wp.float64),
    raw: wp.array(dtype=wp.float64),
    ratios: wp.array(dtype=wp.vec2d),
):
    i = wp.tid()
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    lower = wp.min(old[i], state[i])
    upper = wp.max(old[i], state[i])
    plus = zero
    minus = zero
    for j in range(offsets[i], offsets[i + 1]):
        sign = edges[j]
        f = wp.abs(sign) - 1
        other = left[f]
        amount = raw[f]
        if sign > 0:
            other = right[f]
            amount = -amount
        plus += wp.max(zero, amount)
        minus += wp.max(zero, -amount)
        upper = wp.max(upper, wp.max(old[other], state[other]))
        lower = wp.min(lower, wp.min(old[other], state[other]))
    gain = one
    loss = one
    if plus > zero:
        gain = wp.min(one, diag[i] * (upper - state[i]) / plus)
    if minus > zero:
        loss = wp.min(one, diag[i] * (state[i] - lower) / minus)
    # Leave a few ulps of slack on active bounds so rounding of the
    # divergence cannot use more mass than the smaller allowance.
    ratios[i] = wp.vec2d(gain, loss) * wp.float64(0.99999999999999)


@wp.kernel(enable_backward=False)
def _limit(
    left: wp.array(dtype=wp.int32),
    right: wp.array(dtype=wp.int32),
    ratios: wp.array(dtype=wp.vec2d),
    raw: wp.array(dtype=wp.float64),
):
    f = wp.tid()
    a = ratios[left[f]]
    b = ratios[right[f]]
    if raw[f] > wp.float64(0.0):
        raw[f] *= wp.min(a[1], b[0])
    else:
        raw[f] *= wp.min(a[0], b[1])


class FluxLimiter:
    """Zalesak cell allowances followed by one common limiter per subface."""

    def __init__(self, faces, equation):
        self.device = equation.device
        incidence = faces.incidence.T.tocsr()
        self.mesh = [
            wp.array(a, dtype=wp.int32, device=self.device)
            for a in (incidence.indptr, (incidence.indices + 1) * incidence.data)
        ]
        self.ends = equation.linear.ends
        self.ratios = wp.empty(incidence.shape[0], dtype=wp.vec2d, device=self.device)
        self.data = [
            wp.empty(n, dtype=wp.float64, device=self.device)
            for n in [incidence.shape[0]] * 3 + [incidence.shape[1]]
        ]

    def limit(self, old, state, diagonal, raw):
        if not raw.size:
            return raw
        for buf, x in zip(self.data, (old, state, diagonal, raw), strict=True):
            buf.assign(x)
        wp.launch(
            _allowance,
            dim=len(old),
            inputs=[*self.mesh, *self.ends, *self.data, self.ratios],
            device=self.device,
        )
        wp.launch(
            _limit,
            dim=len(raw),
            inputs=[*self.ends, self.ratios, self.data[-1]],
            device=self.device,
        )
        return self.data[-1].numpy().copy()
