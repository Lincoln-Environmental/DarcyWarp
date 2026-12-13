"""Transient head sensitivities for full-resolution isotropic log K."""

import numpy as np
from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
from scipy import sparse
from scipy.spatial import cKDTree

from direct import same_step
from run_dw import saved_head, simulation


def basis(m):
    # Local smooth component, per-cell residual and layer bias. One row per
    # active cell in C order. Normalize rows to equal marginal prior variance.
    layers, rows, cols = np.nonzero(m.active)
    blocks = []
    for layer in range(3):
        mask = layers == layer
        coords = np.column_stack([rows[mask], cols[mask]])
        knots = np.unique(np.rint(coords / 5), axis=0) * 5
        kernel = (
            cKDTree(coords)
            .sparse_distance_matrix(cKDTree(knots), 15, output_type="coo_matrix")
            .tocsr()
        )
        kernel.data = np.exp(-0.5 * (kernel.data / 5) ** 2)
        blocks.append(
            sparse.diags(np.asarray(kernel.power(2).sum(axis=1)).ravel() ** (-0.5))
            @ kernel
        )
    return sparse.hstack(
        [
            0.12 * sparse.eye(len(layers)),
            0.45 * sparse.block_diag(blocks),
            0.15 * sparse.csr_matrix(np.eye(3)[layers]),
        ],
        format="csr",
    )


def schedule(start, stop):
    # Start right after the last saved timestep. The endpoint is inclusive.
    assert 1 <= start <= stop <= 258
    if start > 1:
        yield (start - 1, 5)
        yield (start - 1, 6)
    for p in range(start, stop + 1):
        for s in range(5 if p == stop else 7):
            yield p, s


def evaluate(model, logk, obs, start, stop, *, derivatives=False, initial=None):
    """Hold starting state fixed. Advance every original intermediate time step."""
    m = model.model
    a = m.active
    hk = m.kx.copy()
    hk[a] *= np.exp(logk)
    if initial is None:
        initial = saved_head(start - 1)
    index = tuple(obs[["k", "i", "j"]].to_numpy(int).T)
    endpoint = obs.nper.to_numpy(int)
    assert a[index].all() and endpoint.min() >= start and endpoint.max() <= stop
    result = np.full(len(obs), np.nan)
    wet = np.zeros(len(obs), bool)
    op = None
    states = []
    stats = []
    with simulation(model, initial, hk) as (solver, advance):
        try:
            for p, s in schedule(start, stop):
                h, d = advance(p, s)
                stats.append(d)
                if s == 4:
                    select = endpoint == p
                    result[select] = h[index][select]
                    wet[select] = (
                        (m.cell_type[index] == 0) | (h[index] > m.interfaces[1:][index])
                    )[select]
                if derivatives:
                    if op is None:
                        op = NPFLinearization(solver)
                    else:
                        op.refresh(conductivity_changed=False)
                    states.append((p, s, op.checkpoint()))
            if not np.isfinite(result).all():
                raise RuntimeError("Missing or invalid endpoint")
            if not derivatives:
                return result, wet, stats
            deriv = np.zeros((len(obs), a.sum()))
            seed = np.zeros_like(deriv)
            ids = np.full(m.shape, -1)
            ids[a] = np.arange(a.sum())
            cells = ids[index]
            full = np.zeros(m.shape)
            for p, s, state in reversed(states):
                op.restore(state)
                if s == 4:
                    add = np.flatnonzero(endpoint == p)
                    seed[add, cells[add]] += 1.0
                with same_step(op):
                    for i in np.flatnonzero(
                        (endpoint > p) | ((endpoint == p) & (s <= 4))
                    ):
                        full[a] = seed[i]
                        g = op.vjp(full, fields=("conductivity", "previous"))
                        deriv[i] += hk[a] * g["conductivity"][a].sum(axis=1)
                        seed[i] = g["previous"][a]
            if not np.isfinite(deriv).all():
                raise ArithmeticError("Invalid sensitivity")
            return result, wet, stats, deriv
        finally:
            if op is not None:
                op.close()
