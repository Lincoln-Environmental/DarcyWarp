"""Spatial localization and archived Freyberg experiment checks."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from freyberg.design import DENSITIES
from freyberg.localizer import geometry, taper


def test_gaspari_cohn():
    w = taper(np.linspace(0, 11, 1101))
    np.testing.assert_allclose(w[[0, 500, 1000]], [1, 5 / 24, 0])
    assert (np.diff(w) <= 0).all()
    assert (w[1000:] == 0).all()


def test_block_layout():
    active = np.ones((3, 5, 15), bool)
    # Central cell of each tile in the upper layer plus one in layer 2.
    g, w = geometry(active, [32, 37, 42, 107])
    assert w.shape == (12, 3)
    assert g.shape == (3 * active.sum(),)
    for block in g.reshape((3, 3, 5, 15)).reshape(-1, 15):
        np.testing.assert_array_equal(block, np.repeat([0, 1, 2], 5))
    for rows in w.reshape(3, 4, 3):
        np.testing.assert_allclose(rows[0], [1, 5 / 24, 0])
        np.testing.assert_array_equal(rows[0], rows[3])
    with pytest.raises(ValueError, match="Unconnected"):
        geometry(active, [32])


def test_localized_fits():
    out = Path(__file__).parent / "localized"
    scores = pd.read_csv(out / "scores.csv")
    budgets = pd.read_csv(out / "budgets.csv").set_index("p")
    history = pd.read_csv(out / "ies_history.csv")
    assert set(budgets.index) == set(DENSITIES)
    with np.load(out / "ensembles.npz") as fits:
        for p in DENSITIES:
            b = budgets.loc[p]
            assert b.blocks == 32 and b.min_heads > 0 and b.iteration > 0
            assert b.cpu <= 200 and b.replay_rmse_mm < 0.1
            row = scores[(scores.method == "localized") & (scores.percent == p)].iloc[0]
            batch = history[history.percent == p]
            assert batch.cpu.is_monotonic_increasing
            assert batch.iloc[-1].runs == b.used == row.evaluations
            assert 0 <= row.coverage80_pct <= 100 and row.future_mm > 0
            z = fits[f"ies{p}"]
            assert z.shape == (100, 6354) and np.isfinite(z).all()
