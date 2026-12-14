"""Re-evaluate the projected sensitivity at the nonlinear trial field."""

import argparse
import time

import numpy as np

from full_fit import Fit
from history import WORK, Solves, progress


def jacobian(tag):
    fit = Fit()
    domain = fit.domain
    t = fit.targets
    u = np.load(WORK / f"{tag}_params.npy")
    domain.change(fit.D @ u)
    states = np.load(WORK / f"{tag}_states.npy", mmap_mode="r")
    linear = Solves(domain)
    x = np.zeros_like(fit.D)
    J = np.zeros((t.number, x.shape[1]))
    pred = np.full(t.number, np.nan)
    start = time.perf_counter()
    for step, (p, s, _) in enumerate(domain.seq):
        h = states[step]
        old = states[max(0, step - 1)]
        d = domain.evaluate(h, old, step)
        assert np.max(abs(d.rhs / d.diag)) < 1.0e-8
        rhs = domain.storage_old(old, step)[:, None] * x + domain.k_matrix(d) @ fit.D
        x = linear.solve(d, rhs)
        if s == 4:
            ix, y, i, j, v = t.operator(p, h, (d.q, d.dq, d.cross))
            pred[ix] = y
            np.add.at(J, i, v[:, None] * x[j])
        progress(step, start, linear)
    assert np.isfinite(pred).all()
    np.savez(WORK / f"{tag}_tangent.npz", J=J, err=linear.error, pred=pred)
    delta = fit.step(u, pred, J)
    print(
        "phi",
        fit.phi(pred),
        "objective",
        fit.loss(u, pred),
        "norm",
        np.linalg.norm(delta),
        "linear estimate",
        fit.loss(u + delta, pred + J @ delta),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    jacobian(parser.parse_args().tag)
