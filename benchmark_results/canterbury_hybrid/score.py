"""Post-fit scoring only. No optimiser imports this module."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .fields import Cells, Pilots, split
from .hydraulics import OUT, case_data

COST = ["forward", "adjoint", "tangent", "wall", "numerical"]
FLUX = ["river", "coast", "gaining", "losing"]
HORIZONS = (60, 300, 900, 1800)


def gaussian_abs(x, sd):
    z = x / sd
    return sd * np.sqrt(2 / np.pi) * np.exp(-0.5 * z * z) + x * (2 * ndtr(z) - 1)


def interval(pred, sd, p):
    lower = pred.min(axis=0) - 9.0 * sd
    upper = pred.max(axis=0) + 9.0 * sd
    for _ in range(36):
        mid = (lower + upper) / 2.0
        left = ndtr((mid - pred) / sd).mean(axis=0) < p
        lower = np.where(left, mid, lower)
        upper = np.where(left, upper, mid)
    return (lower + upper) / 2.0


def forecast(pred, y, sd):
    """Empirical latent distribution and observation-error Gaussian mixture."""
    delta = pred[:, None] - pred[None, :]
    crps = np.mean(abs(pred - y)) - 0.5 * np.mean(abs(delta))
    mixture = np.mean(gaussian_abs(pred - y, sd)) - 0.5 * np.mean(
        gaussian_abs(delta, np.sqrt(2) * sd)
    )
    lo, hi = np.quantile(pred, [0.1, 0.9], axis=0)
    a, b = interval(pred, sd, 0.1), interval(pred, sd, 0.9)
    return {
        "latent_crps": crps,
        "latent_width": (hi - lo).mean(),
        "latent_coverage": np.mean((lo <= y) & (y <= hi)),
        "crps": mixture,
        "width": (b - a).mean(),
        "coverage": np.mean((a <= y) & (y <= b)),
    }


@lru_cache(maxsize=1)
def observations():
    return split(case_data())


def rmse(x):
    return np.mean(x * x) ** 0.5


def scores(pred):
    _, xy, y, w, test = observations()
    r = pred - y
    _, ids, counts = np.unique(
        xy[test] // 50, axis=0, return_inverse=True, return_counts=True
    )
    mse = np.bincount(ids, r[test] ** 2) / counts
    outside = r[test][ids != counts.argmax()]
    return {
        "train_rmse": rmse(r[~test]),
        "holdout_rmse": rmse(r[test]),
        "equal_block_rmse": np.sqrt(mse.mean()),
        "outside_dense_rmse": rmse(outside),
        "dense_rmse": np.sqrt(mse[counts.argmax()]),
        "bias": r[test].mean(),
        "train_sse": np.sum((w[~test] * r[~test]) ** 2),
    }


def path(stem):
    df = pd.read_csv(OUT / f"{stem}.csv")
    with np.load(OUT / f"{stem}.npz") as f:
        pred = f["pred"]
    if (OUT / f"{stem}_extended.csv").exists():
        extra = pd.read_csv(OUT / f"{stem}_extended.csv")
        df = pd.concat([df, extra], ignore_index=True)
        pred = np.vstack([pred, np.load(OUT / f"{stem}_extended.npz")["pred"]])
    return df, pred


def calibration():
    rows = []
    for file in sorted(OUT.glob("*_*_*.csv")):
        parts = file.stem.split("_")
        if len(parts) != 3 or parts[1] not in ("flat", "tilt"):
            continue
        kind, start, method = parts
        df, pred = path(file.stem)
        calls = df[COST[:3]].sum(axis=1)
        assert np.all(np.diff(calls) > 0)
        for label, eligible in [
            ("initial", calls == calls.iloc[0]),
            ("120 solves", calls <= 120),
            ("end", df.wall > 0),
            *[(str(s), df.wall <= s) for s in HORIZONS],
        ]:
            last = df[eligible].iloc[-1]
            idx = df[eligible].phi.idxmin()
            winner = df.loc[idx]
            metrics = scores(pred[idx])
            np.testing.assert_allclose(metrics["train_sse"], winner.data, rtol=1.0e-9)
            rows.append(
                dict(
                    kind=kind,
                    start=start,
                    method=method,
                    budget=label,
                    chosen=idx,
                    **last[COST].to_dict(),
                    peak_mib=df[eligible].peak_mib.max(),
                    phi=winner.phi,
                    reg=winner.reg,
                    **metrics,
                    **winner[FLUX].to_dict(),
                    max_rms=df[eligible].residual_rms.max(),
                    max_imbalance=df[eligible].imbalance.max(),
                )
            )
    return pd.DataFrame(rows)


def rml_steps(stem, df):
    meta = json.loads((OUT / f"{stem}.json").read_text())
    base = pd.read_csv(OUT / (meta["source"] + ".csv")).iloc[-1]
    shared = base[COST] + pd.Series(meta["sketch"])[COST]
    groups = list(df.groupby("member", sort=True))
    assert len(groups) == meta["members"]
    for step in range(1, meta["pairs"] + 1):
        idx, totals = [], shared.copy()
        for _, group in groups:
            part = group[group[COST[:3]].sum(axis=1) <= 2 * step]
            idx.append(part.phi.idxmin())
            totals += part[COST].iloc[-1]
        yield idx, dict(step=step, **totals.to_dict(), shared_wall=shared.wall)


def ies_steps(stem, saved):
    df = pd.read_csv(OUT / f"{stem}_accepted.csv")
    for row, idx in zip(df.itertuples(), saved["indices"], strict=True):
        yield (
            idx,
            {
                "step": row.step,
                "forward": row.runs,
                "adjoint": 0,
                "tangent": 0,
                "wall": row.wall,
                "numerical": row.numerical,
                "shared_wall": 0.0,
            },
        )


def uncertainty(stem):
    df = pd.read_csv(OUT / f"{stem}.csv")
    _, _, y, w, test = observations()
    with np.load(OUT / f"{stem}.npz") as saved:
        estimates = saved["pred"]
        xs = saved["x"]
        if stem.endswith("ies"):
            steps = list(ies_steps(stem, saved))
        else:
            steps = list(rml_steps(stem, df))
            ies = np.load(OUT / (stem.split("_")[0] + "_ies.npz"))
            np.testing.assert_allclose(
                ies["x"][ies["indices"][0]], saved["prior"], atol=1.0e-7
            )
    rows = []
    for idx, cost in steps:
        pred = estimates[idx]
        metrics = scores(pred.mean(axis=0))
        metrics.update(forecast(pred[:, test], y[test], 1.0 / w[test]))
        for key in FLUX:
            series = df.loc[idx, key]
            for suffix, q in [("10", 0.1), ("50", 0.5), ("90", 0.9)]:
                metrics[key + suffix] = series.quantile(q)
        rows.append(
            dict(
                method=stem,
                n=len(pred),
                **cost,
                **metrics,
                spread=np.mean(xs[idx].std(axis=0, ddof=1)),
                peak_mib=df.peak_mib.max(),
                child_mib=df.child_peak_mib.max() if "child_peak_mib" in df else 0,
                max_rms=df.residual_rms.max(),
                max_imbalance=df.imbalance.max(),
            )
        )
    return rows


def fields():
    c = case_data()
    rows = []
    for kind in ("original", "fine", "cells"):
        m = Cells(c) if kind == "cells" else Pilots(c, kind)
        for method in ("baseline", "hybrid"):
            a = None
            for start in ("flat", "tilt"):
                stem = f"{kind}_{start}_{method}"
                f = OUT / f"{stem}.npz"
                if not f.exists():
                    continue
                x = np.load(f)["best"]
                a = x if a is None else a
                z = np.log10(m.field(x))
                grid = np.full(c.active.shape, np.nan)
                grid[c.active == 1] = z
                dx = np.r_[np.diff(grid, axis=0).ravel(), np.diff(grid, axis=1).ravel()]
                q = np.percentile(10.0**z, [5, 50, 95])
                rows.append(
                    {
                        "kind": kind,
                        "method": method,
                        "start": start,
                        "min_pct": 100 * np.mean(z == 2),
                        "max_pct": 100 * np.mean(z == 4),
                        "t05": q[0],
                        "t50": q[1],
                        "t95": q[2],
                        "edge_rms": rmse(dx[np.isfinite(dx)]),
                        "diff_controls": rmse(a - x),
                        "diff_field": rmse(z - np.log10(m.field(a))),
                    }
                )
    return pd.DataFrame(rows)


def robustness():
    """Sensitivity to omitting one held-out block at a time, after fitting."""
    _, xy, y, _, test = observations()
    _, ids = np.unique(xy[test] // 50, axis=0, return_inverse=True)
    rows = []
    for kind in ("original", "fine", "cells"):
        for start in ("flat", "tilt"):
            preds = []
            for method in ("baseline", "hybrid"):
                df, pred = path(f"{kind}_{start}_{method}")
                valid = df[COST[:3]].sum(axis=1) <= 120
                preds.append(pred[df.loc[valid, "phi"].idxmin(), test])
            a, b = preds
            err = []
            for block in np.unique(ids):
                mask = ids != block
                err.append(rmse((b - y[test])[mask]) - rmse((a - y[test])[mask]))
            rows.append(
                {
                    "kind": kind,
                    "start": start,
                    "blocks": len(err),
                    "delta": rmse(b - y[test]) - rmse(a - y[test]),
                    "omit_min": min(err),
                    "omit_max": max(err),
                }
            )
    return pd.DataFrame(rows)


def ensemble_fields():
    rows = []
    c = case_data()
    for kind in ("original", "fine"):
        m = Pilots(c, kind)
        methods = ["ies", "rml_local", "rml_hybrid"] if kind == "original" else ["ies"]
        for method in methods:
            stem = kind + "_" + method
            with np.load(OUT / f"{stem}.npz") as saved:
                if method == "ies":
                    idx = saved["indices"][-1]
                else:
                    df = pd.read_csv(OUT / f"{stem}.csv")
                    idx = df.groupby("member").phi.idxmin().to_numpy()
                for i, x in enumerate(saved["x"][idx]):
                    t = m.field(x)
                    q = np.percentile(t, [5, 50, 95])
                    rows.append(
                        {
                            "method": stem,
                            "member": i,
                            "t05": q[0],
                            "t50": q[1],
                            "t95": q[2],
                            "lo_pct": 100 * np.mean(t == 100.0),
                            "hi_pct": 100 * np.mean(t == 10000.0),
                        }
                    )
    return pd.DataFrame(rows)


def write(frame, name):
    frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    _, xy, _, _, test = observations()
    write(
        pd.DataFrame({"row": xy[:, 0], "column": xy[:, 1], "withheld": test}), "split"
    )
    write(calibration(), "calibration")
    write(fields(), "fields")
    write(robustness(), "robustness")
    write(ensemble_fields(), "ensemble_fields")
    rows = []
    for stem in [
        "original_ies",
        "fine_ies",
        "original_rml_local",
        "original_rml_hybrid",
    ]:
        rows.extend(uncertainty(stem))
    frame = pd.DataFrame(rows)
    write(frame, "uncertainty")
    budgets = []
    for s in HORIZONS:
        for name, group in frame.groupby("method"):
            eligible = group[group.wall <= s]
            if len(eligible):
                budgets.append(dict(seconds=s, **eligible.iloc[-1].to_dict()))
    write(pd.DataFrame(budgets), "budget")
