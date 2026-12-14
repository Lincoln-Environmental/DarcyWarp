"""Independent first-year evaluation of fixed start and calibrated fields."""

import sys
import time

import numpy as np
import pandas as pd

from assess_audit import observed
from assess_run import history
from blank_fit import Design
from blank_run import OUT, WORK, Stepper, budget, domain, indices
from joint_physics import Joint, Targets
from run_dw import saved_head


def original_end():
    """Continue the unchanged converted model from its bundled week 247 checkpoint."""
    m = Joint()
    t = Targets(m)
    h = saved_head(247)[m.active]
    table = pd.read_csv("results/joint/observations.csv").baseline.to_numpy()
    solver = Stepper(m)
    differences = []
    for i in range(7 * 247 - 1, len(m.seq)):
        h, state = solver.advance(h, i, tol=1.0e-8)
        p, s, _ = m.seq[i]
        if s == 4:
            ix, y, *_ = t.operator(p, h, (state.q, state.dq, state.cross))
            differences.extend(y - table[ix])
    error = np.max(np.abs(differences))
    print("checkpoint replay", len(differences), error)
    if error > 1.0e-4:
        raise ArithmeticError(error)
    np.savez_compressed(
        OUT / "baseline_replay.npz", differences=differences, trace=solver.stats, end=h
    )
    return m, t, h


def evaluate(tag, scale=1.0, weeks=52):
    if tag == "baseline":
        m, t, old = original_end()
    else:
        d = Design(domain())
        m, t = d.m, d.t
        with np.load(OUT / f"{tag}.npz") as fit:
            d.apply(fit["z"])
            old = fit["end"].copy()
    history(m, "later")
    m.pumping = scale
    ids = indices(t)
    solver = Stepper(m)
    start = time.perf_counter()
    means = []
    rates = []
    for p in range(1, weeks + 1):
        heads = []
        flux = []
        weights = []
        for i in range(7 * p - 6, 7 * p + 1):
            h, state = solver.advance(old, i, tol=1.0e-8)
            flux.append(budget(m, h, state, p))
            weights.append(1 / m.seq[i][2])
            heads.append((old[ids] + h[ids]) * 0.5)
            old = h
        means.append(np.average(heads, weights=weights, axis=0))
        rates.append(np.average(flux, weights=weights, axis=0))
        if p % 10 == 0:
            print(tag, p, time.perf_counter() - start, flush=True)
    v = np.array(means)
    if scale == 1:
        err = v - observed().to_numpy()[:weeks]
        print("hindcast", tag, np.sqrt(np.nanmean(err**2)), np.nanmean(err), flush=True)
    np.savez_compressed(
        OUT / f"{tag}_{round(100 * scale)}.npz",
        means=v,
        flux=np.asarray(rates),
        trace=np.asarray(solver.stats),
        retries=np.asarray(solver.retries, dtype=int),
    )


def save_start():
    with np.load(WORK / "start_fine.npz") as f:
        keep = {k: f[k] for k in f.files if k not in ("states", "elapsed")}
    np.savez_compressed(OUT / "start.npz", z=np.zeros(134), **keep)


if __name__ == "__main__":
    if sys.argv[1] == "start":
        save_start()
    evaluate(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
