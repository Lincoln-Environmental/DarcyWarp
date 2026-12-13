"""Validate all reported forecast masks, predictions, and pairing from archives."""

from pathlib import Path

import numpy as np
import pandas as pd

from freyberg.design import MONTHS
from freyberg.repeat import CASES
from freyberg.stress_report import PRIMARY

OUT = Path(__file__).parent / "dw_comparison" / "robust"


def test_trajectories():
    scores = pd.read_csv(OUT / "scores.csv")
    table = pd.read_csv(OUT / "members.csv")
    assert len(scores) == 18 and len(table) == 128
    assert (table.cost <= table.initial).all()
    assert (scores.replay_max_mm < 0.5).all()
    with np.load(OUT / "forecasts.npz") as f:
        for p, seed in PRIMARY:
            label = f"c{p}_{seed}"
            ref = f[label + "_reference"]
            ix = f[label + "_ix"]
            assert ref.shape == (25, 2118)
            assert len(np.unique(ix)) == len(ix) == round(2118 * p / 100)
            y = f[label + "_y"]
            assert y.shape == (3, len(ix))
            noisy = ref[MONTHS][:, ix] - y
            if seed == 0:
                np.testing.assert_array_equal(noisy, 0.0)
            else:
                assert np.any(noisy != 0.0)
            rows = scores[(scores.percent == p) & (scores.seed == seed)]
            expected = {"fixed", "gaussian", "map", "rml"}
            if seed:
                expected.add("ies")
            assert set(rows.method) == expected
            for row in rows.itertuples():
                key = label + "_" + row.method
                mean = f[key + "_mean"]
                np.testing.assert_allclose(
                    row.future_mm, 1000 * np.mean((mean[7:] - ref[7:]) ** 2) ** 0.5
                )
                np.testing.assert_allclose(
                    row.observed_mm,
                    1000 * np.mean((mean[MONTHS][:, ix] - y) ** 2) ** 0.5,
                )
                z = f[key + "_z"]
                assert z.shape == (row.members, 6354 if row.method == "fixed" else 6358)
                assert np.isfinite(z).all()
                if row.method != "fixed":
                    np.testing.assert_allclose(
                        row.estimate, np.exp(0.20 * z[:, -1]).mean()
                    )
                if row.members > 1:
                    lo, hi = f[key + "_bounds"][:, 7:]
                    np.testing.assert_allclose(row.width80_mm, 1000 * np.mean(hi - lo))
                    np.testing.assert_allclose(
                        row.coverage80_pct,
                        100 * np.mean((lo <= ref[7:]) & (hi >= ref[7:])),
                    )
                if row.method == "rml":
                    members = table[(table.percent == p) & (table.seed == seed)]
                    assert members.member.tolist() == list(range(32))
                    np.testing.assert_allclose(
                        row.cpu, row.setup_cpu + members.cpu.sum()
                    )
                if row.method == "ies":
                    assert row.blocks == 33 and row.members == 100


def test_cost_limited_prefix():
    matched = pd.read_csv(OUT / "matched.csv")
    scores = pd.read_csv(OUT / "scores.csv")
    table = pd.read_csv(OUT / "members.csv")
    assert len(matched) == 4
    with np.load(OUT / "forecasts.npz") as f:
        for p, seed in PRIMARY:
            if not seed:
                continue
            label = f"c{p}_{seed}"
            rows = matched[matched.seed == seed].set_index("method")
            rml = rows.loc["capped"]
            ies = rows.loc["ies"]
            full = scores[(scores.seed == seed) & (scores.method == "rml")].iloc[0]
            costs = full.setup_cpu + table[table.seed == seed].cpu.cumsum()
            n = int((costs <= ies.cpu).sum())
            assert n == rml.members and n >= 2
            np.testing.assert_allclose(rml.cpu, costs.iloc[n - 1])
            np.testing.assert_array_equal(
                f[label + "_capped_z"], f[label + "_rml_z"][:n]
            )
            truth = f[label + "_reference"][7:]
            delta = f[label + "_capped_mean"][7:] - truth
            np.testing.assert_allclose(rml.future_mm, 1000 * np.sqrt(np.mean(delta**2)))
            lo, hi = f[label + "_capped_bounds"][:, 7:]
            np.testing.assert_allclose(
                rml.coverage80_pct, 100 * np.mean((lo <= truth) & (truth <= hi))
            )


def test_paired_cases():
    table = pd.read_csv(OUT / "validation.csv")
    assert len(table) == 24 and set(table.seed) == set(CASES)
    assert np.isfinite(table.future_mm).all() and (table.replay_mm < 0.5).all()
    with np.load(OUT / "validation.npz") as f:
        for seed, (p, clustered, rch) in CASES.items():
            rows = table[table.seed == seed]
            assert len(rows) == 4 and rows.clustered.eq(clustered).all()
            assert rows.percent.eq(p).all() and rows.recharge.eq(rch).all()
            diff = np.abs(f[f"v{seed}_target_1"] - f[f"v{seed}_target_0"])
            assert np.count_nonzero(diff) == round(diff.size * 0.05)
            np.testing.assert_allclose(diff[diff > 0], 0.10)
            for flag in (0, 1):
                for method in ("map", "gaussian"):
                    z = f[f"v{seed}_{method}_{flag}"]
                    assert z.shape == (6358,) and np.max(abs(z)) <= 6
                    item = rows[
                        (rows.outliers == bool(flag)) & (rows.method == method)
                    ].estimate.item()
                    np.testing.assert_allclose(item, np.exp(0.2 * z[-1]))


def test_iteration_sensitivity():
    scores = pd.read_csv(OUT / "scores.csv")
    paired = pd.read_csv(OUT / "validation.csv")
    limited = pd.concat(
        [
            scores[scores.method.isin(["map", "gaussian"]) & scores.steps.eq(30)],
            paired[paired.steps.eq(30)],
        ],
        ignore_index=True,
    )
    refined = pd.read_csv(OUT / "refined.csv")
    assert len(refined) == len(limited)
    keys = ["seed", "percent", "method"]
    audit = limited.merge(refined, on=keys, validate="one_to_one")
    assert len(audit) == len(limited)
    np.testing.assert_allclose(audit.before_mm, audit.future_mm)
    assert (audit.cost <= audit.initial).all()
    assert np.isfinite(audit.after_mm).all() and (audit.nit <= 60).all()


def test_numeric_checks():
    t = pd.read_csv(OUT / "checks.csv")
    assert len(t) == 24 and t.groupby("seed").block.nunique().eq(8).all()
    for key, tol in [
        ("dot", 1.0e-6),
        ("fd", 1.0e-4),
        ("objective_fd", 1.0e-4),
        ("preconditioner_gradient", 1.0e-6),
        ("mf6_max_mm", 0.5),
    ]:
        assert (t[key].abs() < tol).all()
