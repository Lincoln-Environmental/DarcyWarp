"""Randomized SVD of the noise-scaled head Jacobian at a saved fit."""

import time
from pathlib import Path

import numpy as np

from .design import MONTHS, SIGMA

ROOT = Path(__file__).parent / "dw_comparison"
RANKS = (64, 160)


def sketch(jvp, vjp, n, m, width=192, checks=12, *, sigma=SIGMA):
    rng = np.random.default_rng(503)
    v = rng.normal(size=n)
    w = rng.normal(size=m)
    jv = jvp(v)
    lhs, rhs = w @ jv, v @ vjp(w)
    err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-15)
    print("dot error", err, flush=True)
    assert err < 1e-6

    def products(k, fn, size):
        rows = []
        for i in range(k):
            rows.append(fn(i) / sigma)
            if (i + 1) % 48 == 0:
                print(i + 1, size, flush=True)
        return np.stack(rows)

    def random_reverse(i):
        return vjp(rng.normal(size=m))

    def projected_forward(i):
        return jvp(q[:, i])

    y = products(width + checks, random_reverse, "reverse")
    q = np.linalg.qr(y[:width].T, mode="reduced")[0]
    b = products(width, projected_forward, "forward")
    u, s, _ = np.linalg.svd(b, full_matrices=False)
    return {
        "s": s,
        "basis": u.T @ q.T,
        "probes": y[width:],
        "dot": err,
        "v": v,
        "jv": jv,
    }


def contract(x, s, basis):
    return x + ((x @ basis.T) * (1 / np.hypot(1, s) - 1)) @ basis


def run(p, z=None):
    from freyberg.adjoint import Inverse

    inv = Inverse()
    if z is None:
        z = np.load(ROOT / "fits.npz")[f"adj_fixed_{p}"]
    ix = inv.d.select(p)
    y = inv.ref[MONTHS][:, ix]
    t = time.process_time()

    def decompose(f, g):
        return sketch(f, g, z.size, y.size)

    result = inv.solve(z, (ix, y), linear=decompose)
    cost = time.process_time() - t
    np.savez(f"sketch{p}.npz", **result, cpu=cost)

    def f(step):
        return inv.solve(z + step * result["v"])[MONTHS][:, ix].ravel()

    fd = (f(1e-4) - f(-1e-4)) / 2e-4
    err = np.linalg.norm(fd - result["jv"]) / np.linalg.norm(fd)
    print("fd", err, "cpu", cost, flush=True)
    assert err < 1e-4
    np.savez(f"verified{p}.npz", **result, cpu=cost, fd=err)


if __name__ == "__main__":
    import sys

    run(int(sys.argv[1]))
