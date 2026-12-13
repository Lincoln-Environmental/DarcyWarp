"""Check CPU checkpoint selection and the archived same-solver comparison."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from freyberg.design import DENSITIES
from freyberg.dw_score import checkpoint


def test_last_affordable_step():
    times = np.array([4.0, 7.5, 11.0])
    assert checkpoint(times, 7.5) == 1
    assert checkpoint(times, 10.99) == 1
    with pytest.raises(ValueError):
        checkpoint(times, 3)


def test_dw_evidence():
    out = Path(__file__).parent / "dw_comparison"
    scores = pd.read_csv(out / "scores.csv")
    trace = pd.read_csv(out / "trajectory.csv")
    ref = np.load(out.parent / "results" / "ensembles.npz")["reference_heads"]
    with np.load(out / "fits.npz") as fits:
        for p in DENSITIES:
            rows = scores[scores.percent == p]
            steps = trace[trace.percent == p]
            assert steps.cpu.is_monotonic_increasing
            assert len(rows) == 5
            assert (np.diff(steps.objective) <= 1e-10).all()
            for row in rows.itertuples():
                pair = row.comparison
                if row.method == "adjoint":
                    key = f"adj_{pair}_{p}"
                    cap = (
                        200
                        if pair == "fixed"
                        else rows.loc[
                            (rows.method == "ies") & (rows.comparison == pair), "cpu"
                        ].item()
                    )
                    i = checkpoint(steps.cpu.to_numpy(), cap)
                    assert i + 1 == row.iterations and row.cpu <= cap
                    assert fits[key].shape == (6354,)
                else:
                    key = f"{pair}_{p}"
                    assert row.iterations >= 1
                    assert row.evaluations == row.members * (row.iterations + 1)
                    assert fits[key].shape == (row.members, 6354)
                    assert row.replay_rmse_mm < 0.1
                assert np.isfinite(fits[key]).all()
                h = fits[key + "_heads"]
                np.testing.assert_allclose(
                    1000 * np.mean((h[7:] - ref[7:]) ** 2) ** 0.5,
                    row.future_mm,
                    rtol=1e-6,
                )


def test_laplace_covariance():
    from freyberg.design import SIGMA
    from freyberg.laplace import shrink

    j = np.random.default_rng(4).normal(size=(4, 12)) * SIGMA
    factor, _ = shrink(j, np.eye(12))
    np.testing.assert_allclose(
        factor.T @ factor, np.linalg.inv(np.eye(12) + j.T @ j / SIGMA**2), atol=1e-12
    )
