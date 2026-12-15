"""Pair each extra abstraction scenario with its own reference trajectory."""

import numpy as np
import pandas as pd

from assess_audit import observed
from joint_predictions import modes, statistics
from joint_run import SITES
from twin_collect import array, save, split
from twin_sensitivity import LABELS, OUT, WEEKS

SOURCES = {"parameters": 0, "inputs": 2}
FLOWS = ["extra_pump_lps", "lake_lps", "storage_release_lps", "depletion_lps"]


def series(levels, flux, j):
    delta = (flux[:, j + 1] - flux[:, j]) / 86.4
    drop = 1000 * (levels[:, j] - levels[:, j + 1])
    rates = [delta[..., 2], delta[..., 3], -delta[..., 4], delta[..., 5:11].sum(2)]
    return dict(zip(FLOWS, rates, strict=True)) | {
        k + "_mm": drop[..., i] for i, k in enumerate(SITES)
    }


def summaries(response):
    return {
        ("mean_" + key if key in FLOWS else "peak_" + key): a.mean(1)
        if key in FLOWS
        else a.max(1)
        for key, a in response.items()
    }


def variation(data, values, source):
    """Resample whole matched pairs, retaining both solutions and every week."""
    n = len(data["draw"]) // 2
    rng = np.random.default_rng(20260701)
    ids = rng.integers(0, n, size=(3000, n))
    rows = []
    for key, x in values.items():
        a, b = (x[data["draw"] == d] for d in LABELS)
        shift = b - a
        within = 0.5 * (a.var() + b.var())
        between = shift.mean() ** 2 / 4
        np.testing.assert_allclose(x.var(), within + between, atol=1e-12)
        mixed = np.hstack([a[ids], b[ids]])
        res = {
            "source": source,
            "metric": key,
            "between_fraction": between / x.var(),
            "mean_34_minus14": shift.mean(),
            "count_34_lower": (shift < 0).sum(),
        }
        for name, v in zip(
            ["q10", "median", "q90", "mean_34_minus14"],
            [*np.quantile(mixed, [0.1, 0.5, 0.9], axis=1), shift[ids].mean(1)],
            strict=True,
        ):
            res[name + "_mc10"], res[name + "_mc90"] = np.quantile(v, [0.1, 0.9])
        rows.append(res)
    return rows


def convergence(data, values, folder=OUT):
    n = len(data["draw"]) // 2
    truth = observed().iloc[:WEEKS].to_numpy()
    ok = np.isfinite(truth)
    table = []
    for size in sorted({s for s in [8, 16, n] if s <= n}):
        use = data["member"] < size
        x = data["levels"][use, 2]
        low, high = np.quantile(x[:, ok], [0.1, 0.9], axis=0)
        v = x.reshape(len(x), -1)
        sd = v.std(0)
        keep = sd > 1.0e-9
        singular = np.linalg.svd(
            ((v - v.mean(0))[:, keep] / sd[keep]), compute_uv=False
        )
        row = {
            "pairs": size,
            "rmse_m": np.sqrt(np.mean((x[:, ok].mean(0) - truth[ok]) ** 2)),
            "coverage80": np.mean((low <= truth[ok]) & (truth[ok] <= high)),
            "width_m": np.mean(high - low),
            "level_eof1": singular[0] ** 2 / (singular @ singular),
        }
        for key in ("mean_depletion_lps", "peak_h_g40_0367_mm", "peak_h_g40_0415_mm"):
            for name, stat in statistics(values[key][use]).items():
                row[key + "_" + name] = stat
        table.append(row)
    save(table, "convergence", folder)


def impacts(data, folder=OUT):
    dates = observed().index[:WEEKS]
    records, overall, weeks, contrast = [], [], [], []
    for source, j in SOURCES.items():
        response = series(data["levels"], data["flux"], j)
        values = summaries(response)
        raw = summaries(series(data["raw_levels"], data["raw_flux"], j))
        records.append(
            pd.DataFrame(
                {
                    "source": source,
                    "draw": data["draw"],
                    "member": data["member"],
                    **values,
                    **{"raw_" + k: v for k, v in raw.items()},
                }
            )
        )
        for key, ix in split(data["draw"]):
            tags = {"source": source, "group": key, "members": int(ix.sum())}
            for metric, v in values.items():
                overall.append(
                    {
                        **tags,
                        "metric": metric,
                        **statistics(v[ix]),
                        "raw_median": np.median(raw[metric][ix]),
                    }
                )
            for metric, v in response.items():
                q = np.quantile(v[ix], [0.1, 0.5, 0.9], axis=0)
                weeks.append(
                    pd.DataFrame(
                        {
                            **tags,
                            "metric": metric,
                            "week_ending": dates,
                            "mean": v[ix].mean(axis=0),
                            "q10": q[0],
                            "median": q[1],
                            "q90": q[2],
                        }
                    )
                )
        contrast.extend(variation(data, values, source))
        if source == "inputs":
            convergence(data, values, folder)
            draws = np.stack([response[k + "_mm"] for k in SITES], axis=2)
            sv = [
                modes(a, names, dates, tag, folder=folder)
                for a, names, tag in [
                    (data["levels"][:, j], SITES, "heads"),
                    (draws, SITES, "drawdown"),
                    (
                        response["depletion_lps"][:, :, None],
                        ["depletion_lps"],
                        "depletion",
                    ),
                ]
            ]
            save(pd.concat(sv, ignore_index=True), "spectrum", folder)
    save(pd.concat(records, ignore_index=True), "member_impacts", folder)
    save(pd.concat(weeks, ignore_index=True), "weekly_impacts", folder)
    save(overall, "impacts", folder)
    save(contrast, "impact_variation", folder)


def fidelity(data, folder=OUT):
    rows = []
    w = pd.read_csv("results/blank/observations.csv").weight.to_numpy()[
        : data["noise"].shape[1]
    ]
    fits = pd.read_csv(folder / "members.csv")
    trials = array("trials", folder) if "pred" not in data else data
    for draw in LABELS:
        ref = array(f"fine_{draw}", folder)
        i = np.flatnonzero((data["draw"] == draw) & (data["member"] == 0))[0]
        np.testing.assert_array_equal(data["z"][i], ref["z"])
        k = i if "pred" in data else fits.loc[i, "index"]
        for source, j in SOURCES.items():
            for typ in ["raw_", ""]:
                h = data[typ + "levels"][i]
                f = data[typ + "flux"][i]
                dh = (h - ref["levels"]) * 1000
                dq = (f - ref["flux"]) / 86.4
                loss = (dq[j + 1, :, 5:11] - dq[j, :, 5:11]).sum(1)
                drop = 1000 * (h[j] - h[j + 1])
                ref_drop = 1000 * (ref["levels"][j] - ref["levels"][j + 1])
                a = trials["raw" if typ else "pred"][k]
                rows.append(
                    {
                        "draw": draw,
                        "member": 0,
                        "source": source,
                        "resolution": "weekly" if typ else "anchored",
                        "calibration_weighted_rms": np.sqrt(
                            np.mean(((a - ref["pred"]) * w) ** 2)
                        ),
                        "baseline_rms_mm": np.sqrt(np.mean(dh[j] ** 2)),
                        "max_abs_drawdown_error_mm": abs(drop - ref_drop).max(),
                        "peak_0367_error_mm": drop[:, 2].max() - ref_drop[:, 2].max(),
                        "peak_0415_error_mm": drop[:, 3].max() - ref_drop[:, 3].max(),
                        "mean_depletion_error_lps": loss.mean(),
                        "peak_weekly_depletion_error_lps": abs(loss).max(),
                    }
                )
    save(rows, "fidelity", folder)
