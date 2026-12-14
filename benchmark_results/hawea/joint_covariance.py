"""Low-rank local curvature and estimates of K variance left outside the search."""

import numpy as np

from joint_adjoint import CACHE
from joint_physics import Joint
from joint_prior import Smooth


def tail_variance(count=512):
    d = Joint()
    space = np.load(CACHE / "space.npz")
    V = space["V"]
    s = Smooth(d, float(space["edge_sd"]))
    rng = np.random.default_rng(187266)
    var = np.zeros((2, d.n))
    for i in range(count):
        sample = s.sample(rng)
        v = V.T @ s.precision(sample)
        tail = s.B @ (sample - V @ v)
        var[i % 2] += tail**2
        if i % 128 == 0:
            print(i, flush=True)
    np.savez(CACHE / "tail_variance.npz", halves=var * 2 / count, count=count)
    print("tail variance", np.quantile(var.sum(axis=0) / count, [0, 0.5, 1]))


def curvature(fit, J):
    G = fit.w[:, None] * J
    H = G.T @ G + np.eye(J.shape[1])
    C = np.linalg.solve(H, np.eye(H.shape[0]))
    v = np.load(CACHE / "tail_variance.npz")["halves"].mean(axis=0)
    proj = fit.D
    prior = v + (proj**2).sum(axis=1)
    post = v + (proj @ C[: fit.n, : fit.n] * proj).sum(axis=1)
    assert np.all((post > 0) & (post <= prior + 1e-12))
    return C, np.sqrt(prior), np.sqrt(post)


if __name__ == "__main__":
    tail_variance()
