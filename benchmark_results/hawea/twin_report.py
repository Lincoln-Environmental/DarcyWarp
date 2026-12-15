"""Predictive intervals, goodness of fit and variation among and within starting fields."""

import numpy as np
import pandas as pd

from assess_audit import noise_scales, observed
from blank_fit import Design
from blank_run import domain
from joint_predictions import scores
from joint_run import SITES
from twin_collect import array, collect, save, split
from twin_sensitivity import LABELS, OUT, SOURCE, WEEKS


def residuals(folder=OUT):
    """Historical errors at both fine-step point estimates. Later levels play no part."""
    obs = pd.read_csv(SOURCE / "observations.csv")
    obs = obs[obs.group.isin(["h_hf", "h_hf_riv"])].copy()
    delivered = []
    errors = {}
    for draw, label in LABELS.items():
        obs["err"] = obs.measured - obs[label]
        r = obs.pivot(index="nper", columns="site", values="err")[SITES].dropna()
        assert len(r) == 138 and (np.diff(r.index) == 1).all()
        delivered.append(
            {
                "draw": draw,
                "period": r.index.to_numpy(),
                **{key: r[key].to_numpy() for key in SITES},
            }
        )
        errors[draw] = (r - r.mean()).to_numpy()
    save(pd.concat([pd.DataFrame(v) for v in delivered]), "historical_errors", folder)
    return errors


def discrepancy(draw, levels, errors, truth):
    """Exact pointwise mixture over all member × site-residual combinations."""
    points = []
    for j, name in enumerate(SITES):
        values = np.concatenate(
            [
                x[:, j, None] + errors[k][:, j]
                for k, x in zip(draw, levels, strict=True)
            ],
            axis=1,
        )
        values.sort(axis=1)
        lo, hi = np.quantile(values, [0.1, 0.9], axis=1)
        obs = truth[name].to_numpy()
        n = values.shape[1]
        rank = 2 * np.arange(n) + 1 - n
        crps = (
            np.mean(np.abs(values - obs[:, None]), axis=1)
            - (values - values[:, :1]) @ rank / n**2
        )
        points.append(
            pd.DataFrame(
                {
                    "site": name,
                    "week_ending": truth.index,
                    "measured": obs,
                    "mean": values.mean(1),
                    "low80": lo,
                    "high80": hi,
                    "crps_m": crps,
                }
            )
        )
    frame = pd.concat(points, ignore_index=True)
    rows = []
    for key in ("all", *SITES):
        table = frame if key == "all" else frame[frame.site == key]
        a = table.dropna()
        e = a["mean"] - a.measured
        miss = (a.low80 - a.measured).clip(lower=0) + (a.measured - a.high80).clip(
            lower=0
        )
        width = a.high80 - a.low80
        rows.append(
            {
                "site": key,
                "n": len(a),
                "rmse_m": np.sqrt((e**2).mean()),
                "bias_m": e.mean(),
                "inside": (miss == 0).sum(),
                "coverage80": (miss == 0).mean(),
                "width_m": width.mean(),
                "interval_score_m": (width + 10 * miss).mean(),
                "crps_m": a.crps_m.mean(),
            }
        )
    return frame, pd.DataFrame(rows)


def quantify(data, errors, folder=OUT):
    truth = observed().iloc[:WEEKS]
    runs = []
    points = []
    drift = []
    for key, ix in split(data["draw"]):
        arrays = {"parameters": data["levels"][ix, 0], "inputs": data["levels"][ix, 2]}
        w, s = scores(arrays, truth, noise_scales())
        for mode, field in arrays.items():
            a = w[w.scenario == mode].copy()
            b = s[s.scenario == mode].copy()
            points.append(
                a[
                    [
                        "week_ending",
                        "site",
                        "measured",
                        "mean",
                        "model_low80",
                        "model_high80",
                    ]
                ]
                .rename(columns={"model_low80": "low80", "model_high80": "high80"})
                .assign(group=key, source=mode)
            )
            runs.append(
                b[b.interval == "model"]
                .drop(columns=["scenario", "interval"])
                .assign(group=key, source=mode)
            )
            if mode == "inputs":
                points.append(
                    a[
                        [
                            "week_ending",
                            "site",
                            "measured",
                            "mean",
                            "observation_low80",
                            "observation_high80",
                        ]
                    ]
                    .rename(
                        columns={
                            "observation_low80": "low80",
                            "observation_high80": "high80",
                        }
                    )
                    .assign(group=key, source="sigma")
                )
                runs.append(
                    b[b.interval == "observation"]
                    .drop(columns=["scenario", "interval"])
                    .assign(group=key, source="sigma")
                )
                q, stats = discrepancy(data["draw"][ix], field, errors, truth)
                points.append(
                    q.drop(columns="crps_m").assign(group=key, source="residuals")
                )
                runs.append(stats.assign(group=key, source="residuals"))
        for mode, idx in (("parameters", 0), ("inputs", 2)):
            for label in ("raw_levels", "levels"):
                field = data[label][ix, idx]
                e = field.mean(0) - truth.to_numpy()
                drift.append(
                    {
                        "group": key,
                        "source": mode,
                        "type": label,
                        "rmse_m": np.sqrt(np.nanmean(e**2)),
                        "bias_m": np.nanmean(e),
                    }
                )
    save(drift, "time_step_effect", folder)
    save(pd.concat(points, ignore_index=True), "weekly_heads", folder)
    table = pd.concat(runs, ignore_index=True)
    save(table, "scores", folder)
    print(table[table.site == "all"].round(4).to_string(index=False))


def controls(data, folder=OUT):
    """K contrasts and the share of log-K variance associated with the centre."""
    d = Design(domain(False))
    ix = np.argwhere(d.m.active)
    table = pd.DataFrame(ix, columns=["layer", "row", "column"])
    table["region"] = d.region
    v = np.log(10.0) + data["z"][:, : d.a] @ d.k.T
    for key, a in split(data["draw"]):
        table["hk_" + key] = np.exp(np.median(v[a], axis=0))
        table["sd_ln_hk_" + key] = v[a].std(axis=0)
    table["between_fraction"] = 1 - 0.5 * (
        table.sd_ln_hk_14**2 + table.sd_ln_hk_34**2
    ) / np.maximum(1.0e-30, table.sd_ln_hk_both**2)
    table.to_csv(
        folder / "conductivity.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )


def paired(data, folder=OUT):
    """Each paired comparison uses the same perturbations across starting fits."""
    truth = observed().iloc[:WEEKS].to_numpy()
    result = []
    rows = []
    blocks = []
    for name, idx in (("parameters", 0), ("inputs", 2)):
        h = data["levels"][:, idx]
        h14 = h[data["draw"] == 14]
        h34 = h[data["draw"] == 34]
        for j, k in enumerate(("all", *SITES)):
            ok = np.isfinite(truth)
            if j:
                ok &= np.arange(len(SITES)) == j - 1
            full = h[:, ok].var(0).mean()
            within = (h14[:, ok].var(0).mean() + h34[:, ok].var(0).mean()) / 2
            contrast = h14[:, ok].mean(0) - h34[:, ok].mean(0)
            between = (contrast**2).mean() / 4
            np.testing.assert_allclose(full, within + between, atol=1e-12)
            rows.append(
                {
                    "source": name,
                    "site": k,
                    "count": ok.sum(),
                    "rms_spread_m": np.sqrt(full),
                    "rms_centre_gap_m": np.sqrt((contrast**2).mean()),
                    "within_m2": within,
                    "between_m2": between,
                    "between_fraction": between / full,
                }
            )
        # This assesses Monte Carlo variability with the single later record fixed.
        rng = np.random.default_rng(230522)
        n = len(h14)
        mat = rng.multinomial(n, np.ones(n) / n, size=3000) / n

        def rmse(x, mat=mat):
            ok = np.isfinite(truth)
            return np.sqrt(np.mean((mat @ x[:, ok] - truth[ok]) ** 2, axis=1))

        diff = rmse(h34) - rmse(h14)
        result.append(
            {
                "source": name,
                "matched_pairs": n,
                "resamples": len(diff),
                "fraction_34_lower": (diff < 0).mean(),
                "delta34_minus14_p10_m": np.quantile(diff, 0.1),
                "delta34_minus14_p90_m": np.quantile(diff, 0.9),
            }
        )
        # Separately hold all ensemble means fixed and resample monitoring weeks.
        count = np.isfinite(truth).sum(1)
        squared = np.stack(
            [np.nansum((v.mean(0) - truth) ** 2, axis=1) for v in (h14, h34, h)]
        )
        for length in (4, 13, 26):
            gen = np.random.default_rng(230521 + length)
            starts = gen.integers(0, WEEKS, (10000, (WEEKS + length - 1) // length, 1))
            take = ((starts + np.arange(length)) % WEEKS).reshape(len(starts), -1)[
                :, :WEEKS
            ]
            score = np.sqrt(squared[:, take].sum(axis=2) / count[take].sum(axis=1))
            for label, delta in (
                ("34_minus14", score[1] - score[0]),
                ("both_minus14", score[2] - score[0]),
                ("both_minus34", score[2] - score[1]),
            ):
                blocks.append(
                    {
                        "source": name,
                        "contrast": label,
                        "block_weeks": length,
                        "replicates": len(delta),
                        "fraction_lower": (delta < 0).mean(),
                        "rmse_delta_q10_m": np.quantile(delta, 0.1),
                        "rmse_delta_q90_m": np.quantile(delta, 0.9),
                    }
                )
    save(blocks, "time_resampling", folder)
    save(result, "pair_resampling", folder)
    save(rows, "variance", folder)


def report():
    from twin_impacts import fidelity, impacts
    from twin_linear import compare

    collect()
    data = array("ensemble")
    quantify(data, residuals())
    controls(data)
    paired(data)
    impacts(data)
    fidelity(data)
    compare(data)


if __name__ == "__main__":
    report()
