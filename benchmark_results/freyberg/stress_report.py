"""Publish deterministic and ensemble comparisons separately."""

import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freyberg.repeat import CASES

OUT = Path("robust_results")
PRIMARY = [(2, 0), (3, 0), (2, 8172), (3, 8173)]


def execute():
    """Run from a fresh baseline folder, leaving reference files untouched."""

    def launch(folder, module, *args):
        subprocess.run(
            [sys.executable, "-m", f"freyberg.{module}", *map(str, args)],
            cwd=folder,
            check=True,
        )

    def setup(path):
        path.mkdir()
        shutil.copytree("model", path / "model")
        shutil.copy2("frey.dw", path / "frey.dw")
        return path

    launch(Path("."), "check_robust")
    for p, seed in PRIMARY:
        folder = setup(Path(f"c{p}_{seed}"))
        launch(folder, "stress", p, seed)
        for step in ["init", "map", "gaussian", "ensemble"]:
            launch(folder, "robust", step)
        launch(folder, "stress_score", "fixed", "gaussian", "map", "rml")
        launch(folder, "refine")
        if seed:
            launch(folder, "stress", "ies")
            launch(folder, "stress_score", "ies", "capped")
    for seed in CASES:
        folder = setup(Path(f"v{seed}"))
        launch(folder, "repeat", seed)
        # The final repeat checkpoint contains the targets with gross errors.
        launch(folder, "refine")


def plot(pairs):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.1), sharey=True)
    fig.subplots_adjust(left=0.14, right=0.97, wspace=0.16, top=0.74, bottom=0.21)
    fig.text(
        0.055,
        0.89,
        "Freyberg   /   Sensitivity to observation errors",
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.055,
        0.82,
        "Each row compares the same synthetic truth and sampling locations. Lower forecast RMSE is better.",
        fontsize=10,
    )
    for flag, ax, title in zip(
        (False, True),
        axes,
        ("10 mm Gaussian noise", "Same noise + 5% gross errors"),
        strict=True,
    ):
        subset = pairs[pairs.outliers == flag].sort_values("seed")
        pos = np.arange(len(subset))
        ax.hlines(pos, subset.gaussian, subset["map"], color="#94a3b8", lw=2.4)
        ax.scatter(
            subset.gaussian,
            pos,
            s=64,
            c="#b3521b",
            label="Least squares",
            marker="s",
            zorder=2,
        )
        ax.scatter(
            subset["map"],
            pos,
            s=54,
            c="#00716d",
            label="Robust",
            edgecolor="white",
            lw=0.7,
            zorder=3,
        )
        ax.set_yticks(
            pos,
            [
                f"{r.percent}%  {'clustered' if r.clustered else 'random'}"
                for r in subset.itertuples()
            ],
        )
        ax.set_ylim(len(pos) - 0.5, -0.5)
        ax.set_title(title, loc="left", fontsize=12, pad=9)
        ax.set_xlim(0, 1.09 * pairs[["gaussian", "map"]].max().max())
        ax.set_xlabel("RMSE (mm)")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="x", alpha=0.22)
    fig.legend(
        *axes[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=2
    )
    fig.savefig(OUT / "paired.png", dpi=160)
    plt.close(fig)


def publish():
    OUT.mkdir(exist_ok=True)
    members = []
    scores = []
    archive = {}
    for p, seed in PRIMARY:
        name = f"c{p}_{seed}"
        folder = Path(name)
        with np.load(folder / "truth.npz") as a:
            archive[name + "_reference"] = a["reference"]
            archive[name + "_fields"] = a["fields"]
        with np.load(folder / "data.npz") as a:
            for key in ("ix", "y"):
                archive[name + "_" + key] = a[key]
        members.append(pd.read_csv(folder / "members.csv").assign(seed=seed, percent=p))
        for method in ["fixed", "gaussian", "map", "rml"] + (
            ["ies", "capped"] if seed else []
        ):
            scores.append(pd.read_csv(folder / f"{method}_score.csv").assign(seed=seed))
            with np.load(folder / f"{method}_forecast.npz") as f:
                for key in f.files:
                    if key != "bounds" or method in ("ies", "rml", "capped"):
                        archive[f"{name}_{method}_{key}"] = f[key]
    scores = pd.concat(scores, ignore_index=True)
    scores["total_cpu"] = scores.cpu + scores.forecast_cpu
    scores[scores.method != "capped"].to_csv(
        OUT / "scores.csv", index=False, float_format="%.11g"
    )
    scores[scores.method.isin(["ies", "capped"])].dropna(axis=1, how="all").to_csv(
        OUT / "matched.csv", index=False, float_format="%.11g"
    )
    pd.concat(members).to_csv(OUT / "members.csv", index=False, float_format="%.11g")
    np.savez_compressed(OUT / "forecasts.npz", **archive)
    shutil.copy2("checks.csv", OUT / "checks.csv")
    validation = {}
    records = []
    for seed in CASES:
        folder = Path(f"v{seed}")
        records.append(pd.read_csv(folder / "repeat.csv"))
        with np.load(folder / "repeat.npz") as f:
            for key in f.files:
                validation[f"v{seed}_{key}"] = f[key]
    np.savez_compressed(OUT / "validation.npz", **validation)
    table = pd.concat(records, ignore_index=True)
    table.to_csv(OUT / "validation.csv", index=False, float_format="%.11g")
    folders = [Path(f"c{p}_{seed}") for p, seed in PRIMARY]
    folders.extend(Path(f"v{seed}") for seed in CASES)
    refinements = [
        pd.read_csv(folder / "refined.csv")
        for folder in folders
        if (folder / "refined.csv").is_file()
    ]
    if refinements:
        pd.concat(refinements, ignore_index=True).to_csv(
            OUT / "refined.csv", index=False, float_format="%.11g"
        )
    pairs = table.pivot(
        index=["seed", "percent", "clustered", "outliers"],
        columns="method",
        values="future_mm",
    ).reset_index()
    plot(pairs)
    print(pairs.to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        execute()
    elif sys.argv[1:] != ["report"]:
        raise SystemExit(
            "Specify run for a clean experiment or report to summarize existing trials"
        )
    publish()
