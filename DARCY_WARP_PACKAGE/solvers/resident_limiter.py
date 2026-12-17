# SPDX-License-Identifier: AGPL-3.0-or-later
"""Persistent subface corrections for repeated bounded transport steps."""

import numpy as np
import warp as wp
from scipy import sparse

from .refined_flux import _allowance, _limit


@wp.kernel(enable_backward=False)
def _raw(
    left: wp.array(dtype=wp.int32),
    right: wp.array(dtype=wp.int32),
    state: wp.array(dtype=wp.float64),
    q: wp.array(dtype=wp.float64),
    ptr: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    flux: wp.array(dtype=wp.float64),
    muscl: int,
):
    f = wp.tid()
    zero = wp.float64(0.0)
    diff = zero
    for j in range(ptr[f], ptr[f + 1]):
        edge = cols[j]
        diff += weights[j] * (state[left[edge]] - state[right[edge]])
    if muscl != 0:
        change = zero
        offset = f + flux.shape[0]
        for j in range(ptr[offset], ptr[offset + 1]):
            edge = cols[j]
            change += weights[j] * (state[left[edge]] - state[right[edge]])
        jump = state[right[f]] - state[left[f]]
        if q[f] < zero:
            jump = -jump
        diff += q[f] * wp.clamp(change, wp.min(zero, jump), wp.max(zero, jump))
    flux[f] = diff


@wp.kernel(enable_backward=False)
def _apply(
    ids: wp.array(dtype=wp.int32),
    ptr: wp.array(dtype=wp.int32),
    edges: wp.array(dtype=wp.int32),
    correction: wp.array(dtype=wp.float64),
    diagonal: wp.array(dtype=wp.float64),
    old: wp.array(dtype=wp.float64),
    delta: wp.array(dtype=wp.float64),
    state: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    cell = ids[i]
    net = wp.float64(0.0)
    for j in range(ptr[i], ptr[i + 1]):
        e = edges[j]
        if e > 0:
            net -= correction[e - 1]
        else:
            net += correction[-e - 1]
    delta[i] += net / diagonal[cell]
    state[cell] = old[cell] + delta[i]


@wp.kernel(enable_backward=False)
def _add(flow: wp.array(dtype=wp.float64), correction: wp.array(dtype=wp.float64)):
    i = wp.tid()
    flow[i] += correction[i]


class ResidentLimiter:
    def __init__(self, solver):
        eq = solver.equation
        limiter = solver.limiter
        self.old, _, self.diagonal, self.raw = limiter.data
        recon = solver.reconstruction
        self.muscl = int(solver.advection != "upwind")
        q, _, d = eq._coefficients
        self.diagonal.assign(d)
        op = solver._high - sparse.diags(solver._low, shape=solver._high.shape)
        if self.muscl:
            up = np.where(q >= 0.0, recon.faces.left, recon.faces.right)
            offsets = recon.offset - (q < 0.0)[:, None] * recon.delta
            slopes = sum(g[up].multiply(offsets[:, j, None]) for j, g in enumerate(recon.gradients))
            op = sparse.vstack((op, slopes), format="csr")
        op.eliminate_zeros()
        self.stencil = [
            wp.array(x, dtype=t, device=eq.device)
            for x, t in zip(
                (op.indptr, op.indices, op.data), (wp.int32, wp.int32, wp.float64), strict=True
            )
        ]

    def correct(self, solver):
        eq = solver.equation
        a = eq.linear
        limit = solver.limiter
        if not self.raw.size:
            return
        wp.launch(
            _raw,
            dim=a.flow.size,
            device=eq.device,
            inputs=[*a.ends, a.head, eq.water, *self.stencil, self.raw, self.muscl],
        )
        wp.launch(
            _allowance,
            dim=a.head.size,
            device=eq.device,
            inputs=[*limit.mesh, *a.ends, self.old, a.head, self.diagonal, self.raw, limit.ratios],
        )
        wp.launch(
            _limit, dim=a.flow.size, device=eq.device, inputs=[*a.ends, limit.ratios, self.raw]
        )
        wp.launch(
            _apply,
            dim=a.rhs.size,
            device=eq.device,
            inputs=[*a.rows, self.raw, self.diagonal, self.old, eq.gmres.solution, a.head],
        )
        wp.launch(_add, dim=a.flow.size, device=eq.device, inputs=[a.flow, self.raw])
