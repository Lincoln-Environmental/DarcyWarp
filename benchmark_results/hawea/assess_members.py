"""Extend the existing continuous Hāwea randomised fits without reordering draws."""

import sys
import time

import numpy as np

from assess_tangent import TAG, WORK
from joint_hybrid import Hybrid


def hybrid():
    h = Hybrid(TAG)
    with np.load(WORK / "draws.npz") as d:
        h.delta = d["extra"]
        h.prior = d["prior"]
        h.noise = d["noise"]
    with np.load(WORK / "tangent.npz") as t:
        k = t["A"][:, 42:]
    np.testing.assert_allclose(k[:, :32], h.extra, rtol=1e-8, atol=2e-7)
    k[:, :32] = h.extra
    h.extra = k
    return h


def paired(h, i):
    a = h.fit
    cached = any(
        (h.folder / f"{i:03d}_{s}.npz").exists() for s in ["linear", "corrected"]
    )
    start = time.perf_counter()
    cpu = time.process_time()
    z = h.initial(i)
    first = h.trial(i, z, "linear")
    dz = a.solve(z, first["pred"], h.J, h.prior[i], h.noise[i]) - z
    alpha = min(0.8, 3 / max(np.linalg.norm(dz), 1e-15))
    trial = h.trial(i, z + alpha * dz, "corrected")
    ok = bool(trial["loss"] < first["loss"])
    np.savez(
        h.folder / f"{i:03d}_choice.npz",
        accept=ok,
        alpha=alpha,
        increment=dz,
        seconds=time.perf_counter() - start,
        cpu=np.nan if cached else time.process_time() - cpu,
    )
    print("finished", i, ok, time.perf_counter() - start, time.ctime(), flush=True)


if __name__ == "__main__":
    h = hybrid()
    for i in map(int, sys.argv[1:]):
        paired(h, i)
