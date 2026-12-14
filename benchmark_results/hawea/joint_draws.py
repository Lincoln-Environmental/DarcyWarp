"""Initial noise shared by the conditional Laplace and hybrid RML runs."""

import numpy as np

from joint_adjoint import CACHE
from joint_physics import SCALE, Joint, Targets
from joint_prior import Smooth


def make(n=32, seed=622017):
    dom = Joint()
    t = Targets(dom)
    space = np.load(CACHE / "space.npz")
    V = space["V"]
    s = Smooth(dom, float(space["edge_sd"]))
    rng = np.random.default_rng(seed)
    e = np.column_stack([s.sample(rng) for _ in range(n)])
    u = V.T @ s.precision(e)
    tail = e - V @ u
    np.testing.assert_allclose(V.T @ s.precision(tail), 0.0, atol=2.0e-10)
    prior = np.column_stack([u.T, rng.standard_normal((n, len(SCALE)))])
    noise = rng.standard_normal((n, t.number))
    noise[:, t.w == 0] = 0.0
    delta = s.B @ tail
    np.savez(CACHE / "draws.npz", delta=delta, prior=prior, noise=noise, seed=seed)
    print(delta.shape, np.std(delta), np.std(prior))


if __name__ == "__main__":
    make()
