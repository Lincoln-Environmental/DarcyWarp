"""Block reverse differentiation through a cold Hāwea run, including storage, leakage and stresses."""

import time

import numpy as np

from blank_run import WORK, Targets, domain
from history import Solves
from joint_adjoint import subspace
from joint_physics import SCALE


def observation_basis(t, pred):
    q = subspace(t, pred)
    # Add broad time contrasts. The complete residual is already in the basis.
    time = (t.t.nper.to_numpy() - 0.5) / 258
    groups = t.t.group.isin(["h_hf", "h_hf_riv"])
    cols = [q]
    for k in sorted(t.t.loc[groups, "site"].unique()):
        mask = (t.t.site == k).to_numpy()
        for j in (1, 2, 3):
            cols.append((mask * np.cos(j * np.pi * time))[:, None])
    a, s, _ = np.linalg.svd(np.hstack(cols), full_matrices=False)
    q = a[:, s > s[0] * 1e-9]
    r = t.w * (pred - t.y)
    np.testing.assert_allclose(q @ (q.T @ r), r, atol=2.0e-9)
    return q


def reverse(m, t, states, pred, q=None):
    if q is None:
        q = observation_basis(t, pred)
    wq = t.w[:, None] * q
    l = Solves(m)
    gk = np.zeros((m.n, q.shape[1]))
    gy = np.zeros((m.unconf, q.shape[1]))
    gs = np.zeros_like(gk)
    gr = np.zeros((10, q.shape[1]))
    inlet = np.zeros((4, q.shape[1]))
    carry = np.zeros_like(gk)
    mx = 0.0
    start = time.perf_counter()
    u = slice(m.unconf)
    for i in reversed(range(len(m.seq))):
        p, s, _ = m.seq[i]
        h = states[i]
        old = states[max(0, i - 1)]
        d = m.evaluate(h, old, i)
        mx = max(mx, np.max(abs(d.rhs / d.diag)))
        reg, dr = m.regional(h, old, i, d)
        if s == 4:
            ix, v, a, b, c = t.operator(p, h, (d.q, d.dq, d.cross))
            np.testing.assert_allclose(v, pred[ix], rtol=1.0e-10, atol=1.0e-8)
            np.add.at(carry, b, c[:, None] * wq[a])
            for k in t.river.get(p, []):
                lo, hi = t.ranges[int(t.t.reach.iloc[k])]
                gr += dr[lo:hi].sum(0)[:, None] * wq[k]
        lam = l.solve(d, carry, True)
        gk += m.k_matrix(d).T @ lam
        gy += lam[u] * (reg[u, 7] / (SCALE[7] * (1.0 - m.sy[u] / 0.6)))[:, None]
        gs += lam * (reg[:, 8] / SCALE[8])[:, None]
        gr += reg.T @ lam
        for j, ids in enumerate(m.groups):
            inlet[j] += m.period(p).injection[ids] @ lam[ids]
        carry = m.storage_old(old, i)[:, None] * lam
        if i % 100 == 0:
            print(
                "reverse",
                i,
                q.shape[1],
                round(time.perf_counter() - start, 2),
                l.error,
                mx,
                flush=True,
            )
    if mx > 1.01e-8:
        raise ArithmeticError(mx)
    np.testing.assert_allclose(inlet.sum(0), gr[9] / SCALE[9], atol=2.0e-9)
    return {
        "inlet": inlet,
        "k": gk,
        "sy": gy,
        "ss": gs,
        "r": gr / SCALE[:, None],
        "q": q,
        "replay": mx,
        "linear": l.error,
    }


if __name__ == "__main__":
    m = domain(False)
    t = Targets(m)
    with np.load(WORK / "start_coarse.npz") as f:
        np.savez(
            WORK / "zoned_derivatives.npz", **reverse(m, t, f["states"], f["pred"])
        )
