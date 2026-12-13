"""Regression tests for the benchmark design and archived evidence."""

from pathlib import Path

import numpy as np
import pandas as pd

from freyberg.design import DENSITIES, MEMBERS, MONTHS, Design
from freyberg.score import metrics

OUT = Path(__file__).parent / "results"


def test_baseline():
    frame = pd.read_csv(OUT / "parity.csv")
    assert frame.period.tolist() == list(range(1, 26))
    assert frame.max_abs_m.max() < 0.001
    np.testing.assert_allclose(
        frame.dw_sfr_net_m3_day, frame.mf6_sfr_net_m3_day, rtol=0.001, atol=0.001
    )


def test_sample_and_spatial_map(tmp_path):
    # A small disconnected active mask also tests the mask order in the smoother.
    for k in range(1, 4):
        for key, val in [
            ("dis_idomain", 1),
            ("npf_k", k),
            ("npf_k33", 0.2),
            ("sto_ss", 1.0e-5),
            ("sto_sy", 0.1),
        ]:
            a = np.full((5, 10), float(val))
            if key == "dis_idomain":
                a[0, 0] = 0
            np.savetxt(tmp_path / f"freyberg6.{key}_layer{k}.txt", a)
    d = Design(tmp_path)
    prev = set()
    for p in DENSITIES:
        now = set(d.select(p))
        assert prev < now
        prev = now
    assert len(prev) == d.n == 147
    np.testing.assert_allclose(d.L.multiply(d.L).sum(axis=1), 0.35**2)
    z = np.zeros(d.prior.shape[1])
    z[0] = 1
    dx = d.properties(z) - d.center
    assert dx[0, 0] > 0 and dx[0, 1] > 0
    assert not dx[:, 49:].any() and not dx[1:].any()


def test_forecast_split_and_crps():
    class Small:
        n = 3
        truth = np.zeros((3, 3))

        @staticmethod
        def select(p):
            return np.array([0, 1])

    truth = np.zeros((25, 3))
    sim = np.zeros((2, 25, 3))
    sim[:, MONTHS, 2] = 0.01
    sim[0, 7:] = -0.003
    sim[1, 7:] = 0.003
    result = metrics(Small(), truth, np.zeros((2, 3, 3)), sim, 10)
    assert result["future_mm"] == result["train_mm"] == 0
    assert result["future_range_coverage_pct"] == 100
    np.testing.assert_allclose(
        [result["spatial_mm"], result["future_crps_mm"]], [10, 1.5]
    )


def test_archived_trials():
    frame = pd.read_csv(OUT / "scores.csv")
    assert set(frame.method) == {"prior", "ies", "adjoint"}
    with np.load(OUT / "ensembles.npz") as data:
        assert data["reference_heads"].shape == (25, 2118)
        np.testing.assert_array_equal(
            np.sort(data["cell_permutation"]), np.arange(2118)
        )
        for p in DENSITIES:
            sub = frame[frame.percent == p]
            assert (
                len(sub) == 3
                and (sub.observations == len(MONTHS) * round(p * 2118 / 100)).all()
            )
            assert (sub.future_mm > 0).all()
            assert sub.spatial_mm.isna().all() == (p == 100)
            for method in ("adjoint", "ies"):
                z = data[f"{method}{p}"]
                assert z.shape == (MEMBERS, 6354) and np.isfinite(z).all()


def test_ensemble_size_preserves_paired_draws(tmp_path):
    for k in range(1, 4):
        for name in ("dis_idomain", "npf_k", "npf_k33", "sto_ss", "sto_sy"):
            np.savetxt(tmp_path / f"freyberg6.{name}_layer{k}.txt", np.ones((3, 4)))
    small = Design(tmp_path)
    large = Design(tmp_path, 100)
    for key in ("prior", "noise"):
        np.testing.assert_array_equal(
            getattr(small, key), getattr(large, key)[:MEMBERS]
        )
    np.testing.assert_array_equal(small.order, large.order)


def test_interval_and_pairwise_scores():
    from freyberg.validation import scores

    class Sample:
        n = 2
        truth = np.zeros((3, 2))

        @staticmethod
        def select(p):
            return np.arange(2)

    sim = np.random.default_rng(42).normal(size=(13, 25, 2))
    truth = np.zeros((25, 2))
    row = scores(Sample(), truth, np.zeros((13, 3, 2)), sim, 100)
    forecast = sim[:, 7:]
    pairs = np.mean(abs(forecast[:, None] - forecast[None, :]))
    mae = np.mean(abs(forecast))
    np.testing.assert_allclose(row["future_crps_mm"], 1000 * (mae - 0.5 * pairs))
    np.testing.assert_allclose(
        row["fair_crps_mm"], 1000 * (mae - 0.5 * pairs * 13 / 12)
    )
    lo, hi = np.percentile(forecast, [10, 90], axis=0)
    assert row["coverage80_pct"] == 100 * np.mean((lo <= 0) & (hi >= 0))


def test_matched_checkpoints():
    out = OUT.parent / "matched"
    scores = pd.read_csv(out / "scores.csv")
    fits = pd.read_csv(out / "adjoint_fits.csv")
    history = pd.read_csv(out / "ies_history.csv")
    costs = pd.read_csv(out / "budgets.csv").set_index("p")
    assert set(costs.index) == set(DENSITIES)
    with np.load(out / "ensembles.npz") as z:
        for p in DENSITIES:
            batch = history.loc[history.percent == p]
            runs = fits.loc[fits.percent == p]
            sub = scores.loc[scores.percent == p].set_index("method")
            assert set(sub.index) == {"prior8", "prior100", "adjoint", "ies"}
            np.testing.assert_array_equal(batch.runs, 100 * (batch.iteration + 1))
            assert batch.cpu.is_monotonic_increasing
            assert (
                batch.iloc[-1].runs
                == costs.loc[p, "used"]
                == sub.loc["ies", "evaluations"]
            )
            assert len(runs) == MEMBERS and runs.iterations.between(1, 100).all()
            assert runs.evaluations.sum() == sub.loc["adjoint", "evaluations"]
            np.testing.assert_allclose(runs.cpu.sum(), sub.loc["adjoint", "cpu"])
            assert abs(runs.cpu.sum() - batch.cpu.iloc[-1]) < 2
            assert batch.cpu.iloc[-1] <= 200
            assert sub.coverage80_pct.between(0, 100).all()
            for name in ("ies", "adjoint"):
                a = z[f"{name}{p}"]
                assert a.shape == (sub.loc[name, "members"], 6354)
                assert np.isfinite(a).all()
