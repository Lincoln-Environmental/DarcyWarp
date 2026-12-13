"""Full-workflow comparison and budget accounting tests."""

import numpy as np
import pandas as pd

from freyberg.rml_score import DENSITIES
from freyberg.sketch import ROOT
from freyberg.workflow import costs
from freyberg.workflow_match import trajectory
from freyberg.workflow_score import spread

OUT = ROOT / "workflow"


def test_full_cost():
    for p in DENSITIES:
        curve = trajectory(p)
        cap = sum(costs(p).values())
        assert curve.is_monotonic_increasing
        assert curve.index.tolist() == list(range(9))
        np.testing.assert_allclose(curve.iloc[-1], cap)


def test_equal_access():
    rng = np.random.default_rng(507)
    ref = rng.normal(size=(25, 12))
    sim = rng.normal(size=(32, 25, 12))
    ix = np.array([0, 2, 4, 6])
    x, f = spread(sim, ref, ix)
    np.testing.assert_allclose(x.mean(axis=0), sim.mean(axis=0), atol=1e-12)
    assert f > 0
    ref[7:] += 500
    ref[:, 1::2] -= 500
    assert spread(sim, ref, ix)[1] == f


def test_forecast_archive():
    table = pd.read_csv(OUT / "scores.csv")
    history = pd.read_csv(OUT / "ies_history.csv")
    monthly = pd.read_csv(OUT / "monthly.csv")
    truth = np.load(ROOT.parent / "results" / "ensembles.npz")["reference_heads"][7:]
    assert len(table) == 9 and set(table.percent) == set(DENSITIES)
    with np.load(OUT / "fits.npz") as f:
        for p in DENSITIES:
            group = table[table.percent == p]
            assert set(group.method) == {"RML", "IES100", "IES32"}
            np.testing.assert_allclose(group.cap, sum(costs(p).values()))
            assert (group.cpu <= group.cap + 1e-6).all()
            np.testing.assert_allclose(
                group.spent + group.forecast_cpu, group.total_cpu
            )
            for row in group.itertuples():
                key = f"{row.method}_{p}"
                assert f[key].shape == (row.members, 6354)
                assert np.isfinite(f[key]).all()
                a = f[key + "_mean"][7:]
                lo, hi = f[key + "_bounds"][:, 7:]
                np.testing.assert_allclose(
                    row.future_mm, 1000 * np.sqrt(np.mean((a - truth) ** 2))
                )
                np.testing.assert_allclose(
                    row.coverage80_pct, 100 * np.mean((lo <= truth) & (truth <= hi))
                )
                m = monthly[
                    (monthly.method == row.method)
                    & (monthly.percent == p)
                    & (monthly.interval == "raw")
                ]
                assert len(m) == 18
                np.testing.assert_allclose(
                    row.interval_score_mm, m.interval_score_mm.mean()
                )
                if row.method == "RML":
                    np.testing.assert_allclose(
                        row.cpu, row.map_cpu + row.sketch_cpu + row.rml_cpu
                    )
                else:
                    steps = history[
                        (history.percent == p) & (history.method == row.method)
                    ]
                    assert steps.cpu.is_monotonic_increasing
                    assert steps.iteration.iloc[-1] == row.updates
                    assert steps.runs.iloc[-1] == row.runs
                    assert row.replay_rmse_mm < 0.1


def test_matched_cost():
    table = pd.read_csv(OUT / "matched.csv")
    with np.load(OUT / "matched.npz") as f:
        for row in table.itertuples():
            affordable = trajectory(row.percent)
            assert row.step == affordable[affordable <= row.ies_cpu + 1e-6].index[-1]
            np.testing.assert_allclose(row.workflow_cpu, affordable.loc[row.step])
            assert f[f"IES{row.ies_members}_{row.percent}_z"].shape == (32, 6354)


def test_spatial_groups():
    spatial = pd.read_csv(OUT / "spatial.csv")
    for row in pd.read_csv(OUT / "scores.csv").itertuples():
        group = spatial[
            (spatial.percent == row.percent) & (spatial.method == row.method)
        ]
        assert group.cells.sum() == 2118
        assert group[group.group == "sampled cell"].cells.item() == row.sites
        np.testing.assert_allclose(
            np.average(group.rmse_mm**2, weights=group.cells), row.future_mm**2
        )
