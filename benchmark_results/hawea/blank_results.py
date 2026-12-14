"""Verify selected fits using the full time discretisation and compile the Hāwea comparison."""

import sys

import numpy as np
import pandas as pd

from assess_audit import observed
from blank_fit import Design
from blank_run import OUT, START, WORK, domain, trajectory
from full_report import summary
from joint_run import SITES

UNIFORM = ("standard", "relaxed")
RANDOM = ("rank1", "rank2", "rank3")
CASES = (*UNIFORM, *RANDOM)
REGIONS = [
    "main",
    "terrace",
    "Sandy Point",
    "Maungawera",
    "lake",
    "upper moraine",
    "lower moraine and lake bar",
]


def save(frame, stem):
    frame.to_csv(OUT / (stem + ".csv"), index=False, float_format="%.12g")


def accepted(case):
    path = WORK / case
    tab = pd.read_csv(path / "progress.csv")
    k = int(tab.loc[tab.accepted, "trial"].iloc[-1])
    with np.load(path / f"trial{k:02d}.npz") as f:
        return k, f["z"]


def confirm(case):
    d = Design(domain())
    k, z = accepted(case)
    print("replay", case, k, flush=True)
    d.apply(z)
    r = trajectory(d.m, d.t, unpack=False)
    print("full", case, k, d.score(z, r["pred"]), flush=True)
    if accepted(case)[0] != k:
        raise RuntimeError("Later trial accepted during replay")
    np.savez_compressed(
        OUT / f"{case}.npz",
        z=z,
        trial=k,
        **{key: v for key, v in r.items() if key not in ("states", "elapsed")},
    )


def physical(d, z):
    return np.r_[
        10 * np.exp(z[: d.a]),
        0.6 / (1 + 5 * np.exp(-z[d.a : d.b])),
        1.0e-4 * np.exp(z[d.b : d.c]),
        START[:7] * np.exp(z[d.c : d.c + 7]),
        np.exp(z[-4:]),
    ]


def path_table(d, case):
    folder = WORK / case
    tab = pd.read_csv(folder / "progress.csv")
    values = []
    for trial in tab.trial:
        with np.load(folder / f"trial{trial:02d}.npz") as f:
            values.append(physical(d, f["z"]))
    fields = pd.DataFrame(values, columns=d.names)
    tab["case"] = case
    for key in ["recharge", "hk_mor_l1", "sy_mor_l0", "ss_rest", "riv_h3"]:
        if key in fields:
            tab[key] = fields[key]
    return tab, fields.assign(trial=tab.trial, case=case)


def evaluate_later(case):
    obs = observed().iloc[:52]
    with np.load(OUT / f"{case}_100.npz") as f:
        mean = f["means"]
        assert len(mean) == 52
    pred = pd.DataFrame(mean, index=obs.index, columns=SITES)
    v = pred - obs
    rows = []
    for key in ["all", *SITES]:
        e = (v if key == "all" else v[key]).to_numpy()
        rows.append(
            {
                "model": case,
                "site": key,
                "count": np.isfinite(e).sum(),
                "rmse_m": np.nanmean(e**2) ** 0.5,
                "bias_m": np.nanmean(e),
            }
        )
    table = pd.DataFrame(
        {
            "model": case,
            "site": np.tile(SITES, 52),
            "week_ending": np.repeat(obs.index, 5),
            "measured": obs.to_numpy().ravel(),
            "predicted": mean.ravel(),
        }
    )
    return pd.DataFrame(rows), table


def by_region(fields, m, cases):
    """Compare cell values after calibration. The original arrays enter reporting only."""
    a = fields.copy()
    a["hk_source"] = m.model.kx[m.active]
    a["ss_source"] = m.model.ss[m.active]
    a["sy_source"] = m.model.sy[m.active]
    rows = []
    for prop in ("hk", "sy", "ss"):
        selected = a[a.layer == 0] if prop == "sy" else a
        for zone, cells in [("all", selected), *selected.groupby("zone")]:
            source = cells[prop + "_source"]
            for tag in ("source", "start", *cases):
                x = cells[f"{prop}_{tag}"]
                rows.append(
                    {
                        "property": prop,
                        "zone": zone,
                        "model": tag,
                        "cells": len(cells),
                        "min": x.min(),
                        "p10": x.quantile(0.1),
                        "median": x.median(),
                        "p90": x.quantile(0.9),
                        "max": x.max(),
                        "median_factor_from_source": np.exp(
                            np.median(np.abs(np.log(x / source)))
                        ),
                        "rms_log10_difference": np.sqrt(
                            np.mean(np.log10(x / source) ** 2)
                        ),
                    }
                )
    return pd.DataFrame(rows)


def pumping(tag):
    """Paired 52-week runs. Positive depletion is water lost by the streams."""
    with np.load(OUT / f"{tag}_100.npz") as a, np.load(OUT / f"{tag}_120.npz") as b:
        diff = (b["flux"] - a["flux"]) / 86.4
        changes = pd.DataFrame(
            {
                "model": tag,
                "week_ending": observed().index[:52],
                "extra_pumping_l_s": diff[:, 2],
                "extra_lake_inflow_l_s": diff[:, 3],
                "release_from_storage_l_s": -diff[:, 4],
                "stream_depletion_l_s": diff[:, 5:11].sum(1),
                "closure_l_s": diff[:, -1],
            }
        )
        for i, key in enumerate(SITES):
            changes[key + "_drop_mm"] = 1000 * (a["means"][:, i] - b["means"][:, i])
    return changes


def compile_results(cases=CASES):
    d = Design(domain())
    m = d.m
    t = d.t
    original = pd.read_csv("results/joint/observations.csv")
    ledger = original[
        [
            "name",
            "model_date",
            "group",
            "site",
            "nper",
            "measured",
            "weight",
            "archived",
            "baseline",
            "joint",
            "dry_baseline",
        ]
    ].copy()
    path = []
    pars = []
    base_summary, base_times = evaluate_later("baseline")
    later = [base_summary]
    future = [base_times]
    fields = pd.DataFrame(np.argwhere(m.active), columns=["layer", "row", "column"])
    fields["zone"] = np.asarray(REGIONS)[d.region]
    controls = pd.DataFrame(
        {
            "parameter": d.names,
            "start": physical(d, np.zeros(d.n)),
            "lower": physical(d, d.lower),
            "upper": physical(d, d.upper),
        }
    )
    controls["relaxed_lower"] = controls.lower
    controls.loc[controls.parameter == "recharge", "relaxed_lower"] = 0.25
    stats = []
    for tag in ("start", *cases):
        with np.load(OUT / f"{tag}.npz") as f:
            z = f["z"]
            if tag != "start":
                it, choice = accepted(tag)
                assert f["trial"] == it
                np.testing.assert_allclose(z, choice)
                trace, values = path_table(d, tag)
                path.append(trace)
                pars.append(values)
            controls[tag] = physical(d, z)
            k, y, s = d.apply(z)
            for v, a in [("hk", k), ("sy", y), ("ss", s)]:
                fields[f"{v}_{tag}"] = a
            ledger[tag] = t.complete(f["pred"])
            dry = f["pred"][: len(t.h)] == t.dry
            ledger["dry_" + tag] = np.r_[
                dry, np.zeros(len(ledger) - len(dry), dtype=bool)
            ]
            contribution = ((f["pred"] - t.y) * t.w) ** 2
            stats.append(
                {
                    "model": tag,
                    "steps": len(f["trace"]),
                    "dry_phi": contribution[: len(t.h)][dry].sum(),
                    **d.score(z, f["pred"]),
                    "max_closure": abs(f["flux"][:, -1]).max(),
                    "max_error": f["trace"][:, 3].max(),
                    "retries": len(f["retries"]),
                }
            )
            mf = OUT / f"{tag}_mf6.npz"
            if mf.is_file():
                with np.load(mf) as g:
                    ledger[tag + "_mf6"] = t.complete(g["pred"])
                    stats[-1].update(
                        mf6_phi=d.score(z, g["pred"])["phi"],
                        monitor_rms_mm=1000 * np.sqrt(np.mean(g["monitor_delta"] ** 2)),
                        final_rms_mm=1000 * float(g["final_rms"]),
                        max_balance_percent=np.max(abs(g["water_balance_pct"])),
                    )
            print(tag, stats[-1])
        a, b = evaluate_later(tag)
        later.append(a)
        future.append(b)
    save(by_region(fields, m, cases), "regions")
    save(pd.concat([pumping(tag) for tag in cases]), "pumping")
    save(pd.DataFrame(stats), "verification")
    save(pd.concat(path), "trials")
    save(pd.concat(pars), "trial_controls")
    save(controls, "parameters")
    save(ledger, "observations")
    scores = summary(ledger, ["archived", "baseline", "joint", "start", *cases])
    scores.loc[scores.subset == "fixed_dry", "subset"] = "dry_at_baseline"
    save(scores, "scores")
    save(pd.concat(later), "hindcast")
    save(pd.concat(future), "later_predictions")
    fields.to_csv(
        OUT / "cells.csv.gz",
        index=False,
        float_format="%.11g",
        compression={"method": "gzip", "mtime": 0},
    )
    print(pd.concat(later).query('site == "all"'))


if __name__ == "__main__":
    if sys.argv[1:] == ["uniform"]:
        compile_results(UNIFORM)
    elif len(sys.argv) > 1:
        confirm(sys.argv[1])
    else:
        compile_results()
