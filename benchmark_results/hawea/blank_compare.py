"""Compare accepted Hāwea point estimates. Variation across optimiser runs is not a posterior sample."""

import itertools

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from blank_results import CASES, RANDOM, save
from blank_run import OUT
from figures import BLUE, DARK, SLATE, TEAL, plt
from joint_run import SITES

SELECTED = ("standard", *RANDOM)
STYLE = [SLATE, TEAL, BLUE, "#AF5425"]


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def dry_changes():
    """Compare the same target rows on both sides of the observation rule."""
    ledger = read("observations")
    records = []
    for tag in RANDOM:
        mask = ledger.dry_standard != ledger["dry_" + tag]
        changed = ledger[mask]
        for (site, was_dry), group in changed.groupby(["site", "dry_standard"]):
            records.append(
                {
                    "model": tag,
                    "site": site,
                    "change": "dry to wet" if was_dry else "wet to dry",
                    "rows": len(group),
                    "distinct_target_values": group.measured.nunique(),
                    "target_mean_m": group.measured.mean(),
                    "uniform_mean_m": group.standard.mean(),
                    "selected_mean_m": group[tag].mean(),
                    "uniform_phi": (
                        ((group.standard - group.measured) * group.weight) ** 2
                    ).sum(),
                    "selected_phi": (
                        ((group[tag] - group.measured) * group.weight) ** 2
                    ).sum(),
                }
            )
    save(pd.DataFrame(records), "dry_changes")


def transfer():
    """Paired circular resamples of weeks, preserving all co-observed bores."""
    obs = pd.read_csv("later_heads.csv")[SITES].to_numpy()[:52]
    count = np.isfinite(obs).sum(axis=1)
    sums = {}
    for tag in ("baseline", *CASES):
        with np.load(OUT / f"{tag}_100.npz") as f:
            sums[tag] = np.nansum((f["means"] - obs) ** 2, axis=1)
    rows = []
    for length in (4, 13, 26):
        rng = np.random.default_rng(230521 + length)
        ix = (
            rng.integers(0, 52, (10000, (52 + length - 1) // length, 1))
            + np.arange(length)
        ) % 52
        ix = ix.reshape(len(ix), -1)[:, :52]
        n = count[ix].sum(1)
        scores = {tag: np.sqrt(v[ix].sum(1) / n) for tag, v in sums.items()}
        for base, case in itertools.combinations(sums, 2):
            delta = scores[case] - scores[base]
            rows.append(
                {
                    "model": case,
                    "reference": base,
                    "block_weeks": length,
                    "resamples": len(ix),
                    "difference_m": np.sqrt(sums[case].sum() / count.sum())
                    - np.sqrt(sums[base].sum() / count.sum()),
                    "fraction_lower_rmse": (delta < 0).mean(),
                    "p10_m": np.quantile(delta, 0.1),
                    "p90_m": np.quantile(delta, 0.9),
                }
            )
    save(pd.DataFrame(rows), "paired_later")


def compare():
    transfer()
    dry_changes()
    paths = read("trials")
    scores = read("verification").set_index("model")
    hindcast = read("hindcast").query('site == "all"').set_index("model")
    pump = read("pumping")
    parameters = read("parameters").set_index("parameter")
    screen = read("screen").dropna(subset=["selected_rank"]).set_index("selected_rank")
    cells = pd.read_csv(OUT / "cells.csv.gz")
    models = []
    for tag in CASES:
        trials = paths[paths.case == tag]
        accepted = trials[trials.accepted]
        v = scores.loc[tag]
        action = pump[pump.model == tag]
        models.append(
            {
                "model": tag,
                "draw": int(screen.loc[int(tag[-1]), "draw"])
                if tag in RANDOM
                else np.nan,
                "start_loss_weekly": trials.loss.iloc[0],
                "end_loss_weekly": accepted.loss.iloc[-1],
                "accepted_updates": len(accepted) - 1,
                "rejected": len(trials) - len(accepted),
                "recharge": parameters.loc["recharge", tag],
                "median_hk": cells[f"hk_{tag}"].median(),
                "phi": v.phi,
                "penalty": v.penalty,
                "loss": v.loss,
                "regular_rmse_m": v.regular_rmse,
                "regular_bias_m": v.bias,
                "later_rmse_m": hindcast.loc[tag, "rmse_m"],
                "later_bias_m": hindcast.loc[tag, "bias_m"],
                "peak_0367_mm": action.h_g40_0367_drop_mm.max(),
                "pumping_increase_l_s": action.extra_pumping_l_s.mean(),
                "stream_depletion_l_s": action.stream_depletion_l_s.mean(),
            }
        )
    fits = pd.DataFrame(models)
    save(fits, "comparison")
    drops = pump.groupby("model")[[site + "_drop_mm" for site in SITES]].max()
    save(drops.loc[list(CASES)].reset_index(), "peak_drawdown_mm")
    pairs = []
    later = read("later_predictions")
    for left, right in itertools.combinations(CASES, 2):
        a = cells["hk_" + left]
        b = cells["hk_" + right]
        ratio = np.maximum(a / b, b / a)
        c = later[later.model == left].predicted.to_numpy()
        d = later[later.model == right].predicted.to_numpy()
        pairs.append(
            {
                "first": left,
                "second": right,
                "hk_median_factor": ratio.median(),
                "hk_90th_factor": ratio.quantile(0.9),
                "hk_fraction_over_factor_2": (ratio > 2).mean(),
                "later_head_difference_rms_m": np.sqrt(((c - d) ** 2).mean()),
            }
        )
    save(pd.DataFrame(pairs), "paired_fields")
    print(fits.round(4).to_string(index=False))
    return fits.set_index("model"), paths


def plot(fits, paths):
    fig, axes = plt.subplots(
        1, 3, figsize=(11.6, 5.4), gridspec_kw={"width_ratios": [1.28, 1, 1]}
    )
    fig.subplots_adjust(left=0.08, right=0.976, bottom=0.218, top=0.673, wspace=0.35)
    fig.text(
        0.042,
        0.965,
        "Do the best starts lead to the best fits?",
        fontsize=17,
        weight="bold",
        va="top",
    )
    fig.text(
        0.042,
        0.878,
        "Hāwea   ·   100 random starting sets   ·   Top three chosen on five-year loss   ·   All four fits use the 50% recharge floor",
        fontsize=10,
        color=SLATE,
        va="top",
    )
    labels = ["Uniform"] + [f"Draw {int(fits.loc[t, 'draw']):02d}" for t in RANDOM]
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dae4eb", lw=0.7)
        ax.tick_params(length=0, pad=5, labelsize=9)
    ax = axes[0]
    for tag, name, col in zip(SELECTED, labels, STYLE, strict=True):
        a = paths[(paths.case == tag) & paths.accepted]
        ax.plot(a.step, a.loss, label=name, marker="o", ms=4, linewidth=2, color=col)
    ax.set_yscale("log")
    ticks = [20, 50, 100, 300, 1000, 3000]
    ax.set_yticks(ticks, labels=[str(v) for v in ticks])
    ax.tick_params(which="minor", length=0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.set_xlabel("Accepted updates", labelpad=8)
    ax.set_title("Weekly loss, log scale", fontsize=11, pad=12)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.036, 0.817),
        ncol=4,
        frameon=False,
        fontsize=9.5,
    )
    for ax, key, title in zip(
        axes[1:],
        ["regular_rmse_m", "later_rmse_m"],
        ["Calibration RMSE (m)", "Following year RMSE (m)"],
        strict=True,
    ):
        v = fits.loc[list(SELECTED), key].to_numpy()
        b = ax.bar(range(4), v, color=STYLE, width=0.66)
        ax.set_xticks(range(4), labels=[i.replace("Draw ", "") for i in labels])
        ax.set_xlabel("Starting draw", labelpad=8)
        ax.set_ylim(0, 1.21 * max(v))
        ax.set_title(title, fontsize=11, pad=12)
        ax.bar_label(b, fmt="%.3f", fontsize=9, padding=4, color=DARK)
    fig.text(
        0.042,
        0.039,
        "Bars use the original time steps. The five-year score uses 1,020 regular heads. The following year has 187 readings at the same five bores.",
        fontsize=9,
        color=SLATE,
    )
    fig.savefig(
        OUT / "multistart.png",
        dpi=155,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.18,
    )
    plt.close(fig)


if __name__ == "__main__":
    plot(*compare())
