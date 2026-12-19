"""Validate a continuous Hāwea trajectory and compare matching saved states."""

import argparse
import json
from pathlib import Path

import flopy
import numpy as np
import pandas as pd
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup


def check_heads(h):
    if h.shape != (32436,) or not np.isfinite(h).all() or abs(h).max() >= 1e5:
        raise ValueError("Expected a complete finite head vector over active cells")
    return h


def steps_for(run, model):
    steps = pd.read_csv(
        run / "steps.csv", float_precision="round_trip", dtype={"retries": "string"}
    )
    expected = [
        (p, s) for p, (_, ts) in enumerate(model.periods) for s in range(len(ts))
    ]
    if len(expected) != 1807 or list(zip(steps.period, steps.step)) != expected:
        raise ValueError("Missing, out-of-order or repeated time step")
    if "native_accepted" in steps:
        from run_rust import verify_replay

        verify_replay(run)
    elif "fgmres" in steps and "independent_accepted" not in steps:
        raise ValueError("Missing iterative acceptance diagnostics")
    if "independent_accepted" in steps:
        if not steps.independent_accepted.eq(True).all():
            raise ValueError("Independent acceptance failed")
        if "sparse_solves" in steps and not steps.sparse_solves.eq(0).all():
            raise ValueError("Unexpected sparse solve")
        if not steps.fgmres.gt(0).all():
            raise ValueError("Missing Krylov iterations")
        np.testing.assert_allclose(
            steps.dt_days, [dt for _, ts in model.periods for dt in ts], rtol=1e-12
        )
        np.testing.assert_array_equal(np.load(run / "active.npy"), model.active)
    if not np.isfinite(steps.select_dtypes(include="number")).all().all():
        raise ValueError("Non-finite step statistic")
    return steps


def metrics(row, h, other, label):
    delta = h - check_heads(other)
    row[label + "_rmse_m"] = np.sqrt(np.mean(delta**2))
    row[label + "_max_m"] = abs(delta).max()


def compare(run, inputs, model_dir, reference):
    model = PreparedSetup(path=(inputs / "model.dw").resolve()).model
    active = model.active
    steps = steps_for(run, model)
    if reference is not None:
        steps_for(reference, model)
    budget = pd.read_csv(model_dir / "hawea.bud.csv")
    times = np.cumsum([dt for _, ts in model.periods for dt in ts])
    np.testing.assert_allclose(budget.time, times, rtol=0, atol=1e-7)
    if not np.isfinite(budget.PERCENT_DIFFERENCE).all():
        raise ValueError("Invalid MODFLOW budget")
    records = [(0, 0)] + [(4, p) for p in range(1, 259)]
    with (
        flopy.utils.HeadFile(str(model_dir / "hawea.hds"), precision="double") as heads,
        np.load(inputs / "restarts.npz") as old,
    ):
        if heads.get_kstpkper() != records:
            raise ValueError("Unexpected MODFLOW output schedule")
        np.testing.assert_allclose(
            heads.get_times(), times[[0, *range(5, 1807, 7)]], rtol=0, atol=1e-7
        )
        np.testing.assert_array_equal(old["active"], active)
        if sum(k.startswith("p") for k in old.files) != 23:
            raise ValueError("Incomplete restart reference")
        count = int(active[0].sum())
        bed = model.interfaces[1][active[0]]
        rows = []
        for (s, p), day in zip(records, heads.get_times()):
            filename = f"p{p:03}.npy"
            h = check_heads(np.load(run / filename))
            mf = heads.get_data(kstpkper=(s, p))[active]
            row = {
                "period": p,
                "step": s,
                "day": day,
                "wet_mismatch": np.count_nonzero(
                    (h[:count] > bed) != (mf[:count] > bed)
                ),
            }
            metrics(row, h, mf, "mf6")
            if reference is not None:
                metrics(row, h, np.load(reference / filename), "warp")
            if f"p{p}" in old:
                metrics(row, h, old[f"p{p}"], "restart")
            rows.append(row)

    weekly = pd.DataFrame(rows)
    result = {
        "steps": len(steps),
        "periods": len(weekly),
        "active_cells": int(active.sum()),
        "newton": int(steps.newton.sum()),
        "max_relative_imbalance": float(steps.relative_imbalance.max()),
        "mf6_max_abs_budget_pct": float(budget.PERCENT_DIFFERENCE.abs().max()),
        "mf6_wet_mismatch": int(weekly.wet_mismatch.sum()),
    }
    if "independent_accepted" in steps:
        result.update(
            independent_accepted=int(steps.independent_accepted.sum()),
            fgmres=int(steps.fgmres.sum()),
            max_audit_imbalance=float(steps.audit_imbalance.max()),
            max_head_residual_m=float(steps.head_residual_m.max()),
        )
    if "native_accepted" in steps:
        result.update(
            native_accepted=int(steps.native_accepted.sum()),
            fgmres=int(steps.fgmres.sum()),
            replay_matched=True,
        )
    if "native_s" in steps:
        result["native_s"] = float(steps.native_s.sum())
    if "max_exchange_error_m3_day" in steps:
        result["max_exchange_error_m3_day"] = float(
            steps.max_exchange_error_m3_day.max()
        )
    if "retries" in steps:
        result.update(
            retried_steps=int(steps.retries.notna().sum()),
            sparse_solves=int(steps.sparse_solves.sum()),
        )
    for name in ("mf6", "warp", "restart"):
        if name + "_rmse_m" not in weekly:
            continue
        rms = weekly[name + "_rmse_m"].dropna()
        result[name + "_values"] = int(len(rms) * active.sum())
        result[name + "_rmse_m"] = float(np.sqrt(np.mean(rms**2)))
        result[name + "_max_m"] = float(weekly[name + "_max_m"].max())
    weekly.to_csv(run / "weekly.csv", index=False)
    (run / "comparison.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


def pack(run, target):
    """Store the complete native trajectory at the two saved times per week."""
    target.mkdir(parents=True, exist_ok=False)
    for start in range(0, 259, 40):
        end = min(259, start + 40)
        block = {
            f"{stem}{p:03}": check_heads(np.load(run / f"{stem}{p:03}.npy"))
            for p in range(start, end)
            for stem in ("p", "end")
        }
        path = target / f"heads_{start:03}_{end - 1:03}.npz"
        np.savez_compressed(path, active=np.load(run / "active.npy"), **block)
        with np.load(path) as saved:
            for name, vector in block.items():
                np.testing.assert_array_equal(saved[name], vector)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("dw_output/rust"))
    parser.add_argument("--inputs", type=Path, default=Path("."))
    parser.add_argument("--model-dir", type=Path, default=Path("model"))
    parser.add_argument("--warp", type=Path, help="Original run_dw.py output directory")
    parser.add_argument(
        "--pack", type=Path, help="New directory for lossless native snapshots"
    )
    args = parser.parse_args()
    print(
        json.dumps(compare(args.run, args.inputs, args.model_dir, args.warp), indent=2)
    )
    if args.pack:
        pack(args.run, args.pack)
