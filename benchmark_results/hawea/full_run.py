"""Re-solve all 1,807 nonlinear steps for a changed cellwise log K field."""

import argparse
import time

import numpy as np
import pandas as pd

from history import WORK, Domain, Solves, Targets, basis, progress


def candidate(domain, logk, tag, store=False, fd=False):
    domain.change(logk)
    previous = np.load(WORK / "states.npy", mmap_mode="r")
    targets = Targets(domain)
    linear = Solves(domain)
    trace = []
    path = WORK / f"{tag}_states.npy"
    if store:
        saved = np.lib.format.open_memmap(
            path, mode="w+", dtype="float64", shape=previous.shape
        )
    start = time.perf_counter()
    out = np.full(targets.number, np.nan)
    old = previous[0]
    for step, (p, s, _) in enumerate(domain.seq):
        # The finite-difference pair can start Newton close to the prior solution.
        # The fitted runs advance from the preceding fitted head. All storage
        # terms use the preceding head from this trajectory exclusively.
        h = previous[step].copy() if fd else old.copy()
        for n in range(45):
            d = domain.evaluate(h, old, step)
            error = np.max(abs(d.rhs / d.diag))
            if n and error < 1e-10:
                break
            update = linear.solve(d, d.rhs)
            if n >= 8 or np.max(abs(update)) > 100.0:
                # Avoid cycling across the saturation or well cutoffs.
                for j in range(13):
                    attempt = h + update * (0.5**j)
                    test = domain.evaluate(attempt, old, step)
                    if np.linalg.norm(test.rhs / d.diag) < np.linalg.norm(
                        d.rhs / d.diag
                    ):
                        h = attempt
                        break
                else:
                    raise ArithmeticError(("No Newton descent", step, error))
            else:
                h += update
        else:
            raise ArithmeticError(("Newton failure", step, error, np.max(abs(update))))
        if not np.isfinite(h).all() or np.max(abs(h)) > 1e5:
            raise ValueError("Invalid head")
        trace.append([p, s, n, error, np.max(abs(d.rhs))])
        if store:
            saved[step] = h
        if s == 4:
            ix, y, *_ = targets.operator(p, h, (d.q, d.dq, d.cross))
            out[ix] = y
        old = h
        progress(step, start, linear)
    if store:
        saved.flush()
    assert np.isfinite(out).all()
    phi = np.sum((targets.w * (out - targets.y)) ** 2)
    pd.DataFrame(
        trace,
        columns=[
            "period",
            "step",
            "iterations",
            "max_diagonal_scaled_residual_m",
            "max_abs_flow_residual_m3_day",
        ],
    ).to_csv(WORK / f"{tag}_steps.csv", index=False)
    np.savez(WORK / f"{tag}.npz", pred=out, phi=phi, logk=logk, error=linear.error)
    print(tag, phi, np.mean(np.asarray(trace)[:, 2]), flush=True)
    return out


def perturb(sign):
    domain = Domain()
    B = basis(domain.model)
    direction = np.random.default_rng(12544).normal(size=B.shape[1])
    candidate(
        domain,
        sign * 1.0e-4 * (B @ direction),
        "positive" if sign > 0 else "negative",
        fd=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sign", type=int, choices=[-1, 1])
    perturb(parser.parse_args().sign)
