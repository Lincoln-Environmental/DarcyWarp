"""Publish like-for-like forecasts and costs for the complete workflow."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from freyberg.design import HDS, Design, heads
from freyberg.rml_options import interval
from freyberg.rml_score import DENSITIES
from freyberg.score import rmse
from freyberg.validation import scores
from freyberg.workflow import costs
from freyberg.workflow_score import spread

OUT = Path("comparison_results")
STYLES = [
    ("RML", "Adjoint + Laplace + RML (32)", "#00716d", "o"),
    ("IES32", "Localized IES (32)", "#6a53ac", "s"),
    ("IES100", "Localized IES (100)", "#b2511d", "^"),
]


def chart(frame):
    densities = sorted(frame.percent.unique())
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.5))
    fig.subplots_adjust(
        top=0.81, bottom=0.14, left=0.065, right=0.98, wspace=0.26, hspace=0.53
    )
    for ax, (key, title) in zip(
        axes.flat,
        [
            ("future_mm", "Forecast RMSE (mm)"),
            ("future_crps_mm", "Forecast CRPS (mm)"),
            ("coverage80_pct", "Central 80% coverage (%)"),
            ("width80_mm", "Mean interval width (mm)"),
            ("interval_score_mm", "80% interval score (mm)"),
            ("cpu", "Calibration CPU-seconds"),
        ],
        strict=True,
    ):
        for method, label, color, marker in STYLES:
            f = frame[frame.method == method].sort_values("percent")
            ax.plot(
                range(len(densities)),
                f[key],
                c=color,
                marker=marker,
                label=label,
                lw=2.0,
                ms=5,
            )
        if key == "coverage80_pct":
            ax.axhline(80, color="#475365", ls="--", lw=1.3)
            ax.set_ylim(0, 104)
        ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left", pad=9, fontsize=11)
        ax.set_xticks(range(len(densities)), [f"{p}%" for p in densities])
        ax.grid(axis="y", alpha=0.23)
        ax.spines[["right", "top"]].set_visible(False)
    fig.text(
        0.065,
        0.925,
        "Freyberg   /   Full adjoint workflow versus localized IES",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.065,
        0.866,
        "Active cells sampled on each x-axis. Unscaled intervals for months 7–24. The dashed line marks target coverage.",
        fontsize=10.5,
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.02),
    )
    fig.savefig(OUT / "comparison.png", dpi=170)
    plt.close(fig)


def distances(d, p):
    """Horizontal centre distance to a sampled cell, including other layers."""
    xy = np.argwhere(d.active)[:, 1:] * 250.0
    ix = d.select(p)
    observed = np.zeros(d.n, dtype=bool)
    observed[ix] = True
    distance = cKDTree(xy[ix]).query(xy)[0]
    return {
        "sampled cell": observed,
        "same column, other layer": (distance == 0) & ~observed,
        "within 1 cell": (distance > 0) & (distance <= 250),
        "over 1 cell": distance > 250,
    }


def run(densities=DENSITIES, cost_fn=costs, ies_cap=None):
    OUT.mkdir(exist_ok=True)
    d = Design("model")
    ref = heads(Path("model") / HDS)[:, d.active]
    rows, adjusted, monthly, history, comparisons = [], [], [], [], []
    fits, matched = {}, {}
    spatial = []
    for p in densities:
        components = cost_fn(p)
        cap = sum(components.values())
        for n in (0, 32, 100):
            root = Path(f"dw{n}_{p}" if n else f"rml_{p}")
            row = pd.read_csv(root / "score.csv").iloc[0].to_dict()
            method = row["method"]
            with np.load(root / "replay.npz") as a:
                z, sim = a["z"], a["sim"]
            key = f"{method}_{p}"
            fits[key] = z
            fits[key + "_mean"] = sim.mean(axis=0)
            fits[key + "_bounds"] = np.quantile(sim, [0.1, 0.9], axis=0)
            if n:
                info = json.loads((root / "budget.json").read_text())
                row.update(
                    cpu=info["cpu"],
                    spent=info["spent"],
                    updates=info["iteration"],
                    runs=info["used"],
                    attempted=info["runs"],
                    stop=info["reason"],
                )
                phi = pd.read_csv(root / "case.phi.actual.csv")
                for r in phi.itertuples(index=False):
                    if r.iteration <= info["iteration"]:
                        history.append(
                            {
                                "percent": p,
                                "method": method,
                                "iteration": r.iteration,
                                "runs": r.total_runs,
                                "cpu": info["times"][r.total_runs // n - 1],
                                "actual_phi_mean": r.mean,
                            }
                        )
                match = Path(f"match{n}_{p}")
                if (match / "score.csv").exists():
                    comp = pd.read_csv(match / "score.csv").iloc[0].to_dict()
                    comp.update(
                        ies_rmse=row["future_mm"],
                        ies_crps=row["future_crps_mm"],
                        ies_coverage=row["coverage80_pct"],
                    )
                    comparisons.append(comp)
                    with np.load(match / "fit.npz") as a:
                        for field in a.files:
                            matched[key + "_" + field] = a[field]
            else:
                row.update(cpu=cap, spent=cap, stop="eight RML steps", **components)
            row.update(
                cap=ies_cap if n and ies_cap is not None else cap,
                total_cpu=row["spent"] + row["forecast_cpu"],
            )
            rows.append(row)
            for group, mask in distances(d, p).items():
                if mask.any():
                    sample = sim[:, 7:, mask]
                    target = ref[7:, mask]
                    spatial.append(
                        dict(
                            percent=p,
                            method=method,
                            group=group,
                            cells=mask.sum(),
                            rmse_mm=1000 * rmse(sample.mean(axis=0) - target),
                            **interval(sample, target),
                        )
                    )
            scaled, factor = spread(sim, ref, d.select(p))
            alt = scores(d, ref, np.stack([d.properties(x) for x in z]), scaled, p)
            alt.update(interval(scaled[:, 7:], ref[7:]))
            adjusted.append(
                {
                    "method": method,
                    "percent": p,
                    "scale": factor,
                    **{
                        name: alt[name]
                        for name in [
                            "future_mm",
                            "future_crps_mm",
                            "fair_crps_mm",
                            "coverage80_pct",
                            "width80_mm",
                            "interval_score_mm",
                        ]
                    },
                }
            )
            for name, h in [("raw", sim), ("partial", scaled)]:
                for t in range(7, 25):
                    monthly.append(
                        {
                            "percent": p,
                            "month": t,
                            "method": method,
                            "interval": name,
                            "rmse_mm": 1000 * rmse(h[:, t].mean(axis=0) - ref[t]),
                            **interval(h[:, t], ref[t]),
                        }
                    )
    for name, data in [
        ("scores", rows),
        ("adjusted", adjusted),
        ("monthly", monthly),
        ("spatial", spatial),
        ("ies_history", history),
        ("matched", comparisons),
    ]:
        pd.DataFrame(data).to_csv(
            OUT / f"{name}.csv", index=False, float_format="%.10g"
        )
    np.savez_compressed(OUT / "fits.npz", **fits)
    np.savez_compressed(OUT / "matched.npz", **matched)
    pd.concat(
        [
            pd.read_csv(Path(f"dw{n}_{p}") / "best.csv")
            for p in densities
            for n in (32, 100)
        ],
        ignore_index=True,
    ).to_csv(OUT / "best.csv", index=False, float_format="%.10g")
    chart(pd.DataFrame(rows))


if __name__ == "__main__":
    run()
