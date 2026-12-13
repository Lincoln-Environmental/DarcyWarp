"""Compare localized forecasts with the archived matched-budget benchmark."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyemu

from freyberg.budget import N
from freyberg.comparison import check_replay
from freyberg.design import DENSITIES, HDS, Design, heads
from freyberg.localizer import geometry
from freyberg.validation import scores


def verify(d, p, root):
    groups, weights = geometry(
        d.active, d.select(p), regional=d.prior.shape[1] == 3 * d.n + 4
    )
    names = [f"tile{i}" for i in range(weights.shape[1])]
    loc = pyemu.Matrix.from_binary(str(root / "local.jcb")).to_dataframe()
    np.testing.assert_allclose(
        loc.loc[[f"h{i}" for i in range(len(weights))], names], weights, atol=1e-12
    )
    par = pd.read_csv(root / "case.par_data.csv", index_col=0)
    np.testing.assert_array_equal(
        par.loc[[f"z{i}" for i in range(len(groups))], "pargp"], np.array(names)[groups]
    )
    assert (
        f"using localized solution with {len(names)} sequential upgrade steps"
        in (root / "case.rec").read_text()
    )
    counts = (weights > 0).sum(axis=0)
    return {"blocks": len(names), "min_heads": counts.min(), "max_heads": counts.max()}


def chart(data, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    fig.subplots_adjust(top=0.72, bottom=0.23, left=0.065, right=0.98, wspace=0.27)
    x = np.arange(len(DENSITIES))
    for ax, key, title in zip(
        axes,
        ["future_mm", "future_crps_mm", "coverage80_pct"],
        [
            "Forecast RMSE (mm)",
            "Forecast CRPS (mm)",
            "Central 80% interval coverage (%)",
        ],
        strict=True,
    ):
        for method, label, color, marker in [
            ("adjoint", "DarcyWarp · 8 fits", "#526470", "^"),
            ("ies", "IES · 100 members", "#ba501c", "o"),
            ("localized", "Localized IES · 100 members", "#00716d", "s"),
        ]:
            ax.plot(
                x,
                data.loc[data.method == method, key],
                label=label,
                color=color,
                lw=2.1,
                marker=marker,
                ms=5,
                ls=":" if method == "adjoint" else "-",
            )
        if key == "coverage80_pct":
            ax.axhline(80, color="#727886", ls="--", lw=1.2)
            ax.set_ylim(0, 100)
        else:
            ax.set_ylim(bottom=0)
        ax.set_xticks(x, [f"{p}%" for p in DENSITIES])
        ax.set_xlabel("Active cells sampled", labelpad=8)
        ax.set_title(title, loc="left", fontsize=11, pad=10)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["right", "top"]].set_visible(False)
    fig.text(
        0.065,
        0.91,
        "Freyberg   /   Spatial localization in PEST++ IES",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.065,
        0.83,
        "Native MODFLOW 6 forecasts for months 7–24. The dashed line marks nominal coverage.",
        fontsize=11,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
    )
    fig.savefig(out / "forecast.png", dpi=165)
    plt.close(fig)


def run():
    out = Path("localized_results")
    out.mkdir(exist_ok=True)
    old = Path(__file__).parent / "matched"
    baseline = pd.read_csv(old / "scores.csv")
    initial = (
        pd.read_csv(old / "ies_history.csv").query("iteration==0").set_index("percent")
    )
    d = Design("model", N)
    ref = heads(Path("model") / HDS)[:, d.active]
    archive, rows, budgets, history = {}, [], [], []
    for p in DENSITIES:
        root = Path(f"big{p}")
        info = json.loads((root / "budget.json").read_text())
        times = info.pop("times")
        info.update(verify(d, p, root))
        phi = pd.read_csv(root / "case.phi.actual.csv")
        np.testing.assert_allclose(
            phi["mean"].iloc[0], initial.loc[p, "mean_actual_phi"], rtol=1e-5
        )
        for r in phi.itertuples(index=False):
            if r.iteration <= info["iteration"]:
                history.append(
                    {
                        "percent": p,
                        "iteration": r.iteration,
                        "runs": r.total_runs,
                        "cpu": times[r.total_runs // N - 1],
                        "mean_actual_phi": r.mean,
                    }
                )
        with np.load(f"ies{p}.npz") as a:
            z, sim, fields = a["z"], a["sim"], a["fields"]
        archive[f"ies{p}"] = z
        info.update(check_replay(d, p, root, info, z, sim))
        budgets.append(info)
        rows.append(
            {
                "method": "localized",
                "members": N,
                "cpu": info["cpu"],
                "evaluations": info["used"],
                **scores(d, ref, fields, sim, p),
            }
        )
    frame = pd.concat(
        [baseline[baseline.method.isin(["ies", "adjoint"])], pd.DataFrame(rows)],
        ignore_index=True,
    )
    for name, data in [
        ("scores", frame),
        ("budgets", budgets),
        ("ies_history", history),
    ]:
        pd.DataFrame(data).to_csv(out / f"{name}.csv", index=False, float_format="%.9g")
    np.savez_compressed(out / "ensembles.npz", **archive)
    chart(frame, out)


if __name__ == "__main__":
    run()
