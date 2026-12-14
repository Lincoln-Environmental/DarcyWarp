"""Certify every fitted head with the prepared DW solver and native SFR routing."""

import argparse
import time

import numpy as np
import pandas as pd

from export_field import write_setup
from full_fit import Fit
from history import WORK
from run_dw import setup, simulation, steady_seed


def start_check(tag):
    """Start from the steady seed independently of the cached trajectory."""
    model = setup(WORK / f"{tag}.dw")
    m = model.model
    states = np.load(WORK / f"{tag}_states.npy", mmap_mode="r")
    steps = []
    with simulation(model, steady_seed(), m.kx) as (_, advance):
        for p, (_, lengths) in enumerate(m.periods[:2]):
            for s in range(len(lengths)):
                h, metrics = advance(p, s)
                diff = h[m.active] - states[len(steps)]
                metrics["max_abs_head_difference_m"] = np.max(np.abs(diff))
                metrics["head_rmse_m"] = np.sqrt(np.mean(diff**2))
                steps.append(metrics)
    frame = pd.DataFrame(steps)
    if len(steps) != 8 or not frame.max_abs_head_difference_m.max() < 1e-3:
        raise ArithmeticError("Fitted steady and first week check failed")
    frame.to_csv(WORK / f"{tag}_start.csv", index=False, float_format="%.12g")
    print(frame.abs().max())


def verify(tag):
    fit = Fit()
    domain = fit.domain
    t = fit.targets
    m = domain.model
    a = m.active
    u = np.load(WORK / f"{tag}_params.npy")
    hk = m.kx.copy()
    hk[a] *= np.exp(fit.D @ u)
    prepared = write_setup(domain.prepared, hk, WORK / f"{tag}.dw")
    states = np.load(WORK / f"{tag}_states.npy", mmap_mode="r")
    outputs = np.full(t.number, np.nan)
    t0 = time.perf_counter()
    guess = m.initial.copy()
    trace = []
    with simulation(prepared, steady_seed(), prepared.model.kx) as (solver, advance):
        for step, (p, s, _) in enumerate(domain.seq):
            guess[a] = states[step]
            if not np.isfinite(guess[a]).all() or not np.any(guess[a]):
                raise ArithmeticError("No complete Newton guess for this step")
            # This calls the native acceptance checks with the preceding native
            # head in the storage equation. The guess is never imposed as a BC.
            h, metrics = advance(p, s, guess=guess)
            err = np.max(abs(h[a] - states[step]))
            metrics["max_abs_head_difference_m"] = err
            w = solver._session._npf662_workspace_holder["workspace"]
            assert len(w.sfr_routers) == 1
            q = -w.sfr_routers[0].exchange.numpy().copy()
            f = domain.period(p)
            stream = domain.leakage(f, h[a])
            metrics["max_abs_stream_difference_m3_day"] = np.max(np.abs(q - stream[0]))
            if s == 4:
                ix, y, *_ = t.operator(p, h[a], (q, stream[1], stream[2]))
                outputs[ix] = y
            trace.append(metrics)
            if step % 50 == 0 or step == 1806:
                print(
                    step,
                    round(time.perf_counter() - t0, 2),
                    err,
                    metrics["max_abs_stream_difference_m3_day"],
                    flush=True,
                )
    assert np.isfinite(outputs).all()
    frame = pd.DataFrame(trace)
    frame.to_csv(WORK / f"{tag}_balance.csv", index=False, float_format="%.12g")
    print(frame.abs().max())
    print("Native phi", fit.phi(outputs))
    if (
        len(frame) != 1807
        or frame.relative_imbalance.max() > 2e-6
        or frame.head_residual.max() > 1e-6
    ):
        raise ArithmeticError("Independent acceptance failed")
    np.testing.assert_allclose(frame.max_abs_stream_difference_m3_day, 0.0, atol=1e-6)
    np.testing.assert_allclose(frame.max_abs_head_difference_m, 0.0, atol=1e-6)
    start_check(tag)
    np.save(WORK / f"{tag}_verified.npy", outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    verify(parser.parse_args().tag)
