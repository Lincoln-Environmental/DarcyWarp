"""Randomized SVD of the noise-scaled head Jacobian at a saved fit."""

import time
from pathlib import Path

import numpy as np

from freyberg.design import MONTHS, SIGMA

ROOT = Path(__file__).parent / "dw_comparison"
RANKS = (64, 160)


def sketch(jvp, vjp, n, m, width=192, checks=12):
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
            rows.append(fn(i) / SIGMA)
            if (i + 1) % 48 == 0:
                print(i + 1, size, flush=True)
        return np.stack(rows)

    y = products(width + checks, lambda i: vjp(rng.normal(size=m)), "reverse")
    q = np.linalg.qr(y[:width].T, mode="reduced")[0]
    b = products(width, lambda i: jvp(q[:, i]), "forward")
    u, s, _ = np.linalg.svd(b, full_matrices=False)
    return {
        "s": s,
        "basis": u.T @ q.T,
        "probes": y[width:],
        "dot": err,
        "v": v,
        "jv": jv,
    }


def run(p, z=None):
    from freyberg.adjoint import Inverse

    inv = Inverse()
    if z is None:
        z = np.load(ROOT / "fits.npz")[f"adj_fixed_{p}"]
    ix = inv.d.select(p)
    y = inv.ref[MONTHS][:, ix]
    t = time.process_time()
    result = inv.solve(z, (ix, y), linear=lambda f, g: sketch(f, g, z.size, y.size))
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
