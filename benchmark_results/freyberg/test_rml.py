"""Numerical and archival checks for Freyberg RML."""

import numpy as np
import pandas as pd

from freyberg.rank_test import contract
from freyberg.rml_confirm import choose
from freyberg.rml_score import DENSITIES
from freyberg.sketch import ROOT


def test_rml_limit():
    paths = np.zeros((3, 12, 13))
    paths[:, :, 0] = 1
    paths[:, :, 1:5] = 0.04
    paths[2, :, 1:5] = 0.06
    assert choose(paths)[0] == 8


def test_transformed_rml_gradient():
    rng = np.random.default_rng(86)
    n = 21
    prior, center, u, v = rng.normal(size=(4, n))
    b = np.linalg.qr(rng.normal(size=(n, 6)))[0].T
    s = np.arange(1, 7)

    def value(x):
        z = center + contract(x, s, b)
        diff = z - prior
        return 0.5 * (diff @ diff + np.sum(np.sin(z) ** 2)), contract(
            diff + np.sin(z) * np.cos(z), s, b
        )

    fd = (value(u + 1e-5 * v)[0] - value(u - 1e-5 * v)[0]) / 2e-5
    np.testing.assert_allclose(value(u)[1] @ v, fd, rtol=1e-7)


def test_rml_evidence():
    out = ROOT / "rml"
    scores = pd.read_csv(out / "scores.csv")
    pilot = pd.read_csv(out / "pilot.csv")
    fits = pd.read_csv(out / "fits.csv")
    truth = np.load(ROOT.parent / "results" / "ensembles.npz")["reference_heads"][7:]
    chosen = pilot.groupby("step").median_fraction.min()
    step = chosen[chosen >= 0.95].index.min()
    assert len(scores) == 6 and set(scores.percent) == set(DENSITIES)
    assert set(scores.step) == {0, step}
    assert set(fits[fits.phase == "pilot"].member) == set(range(12))
    assert set(fits[fits.phase == "confirmation"].member) == set(range(12, 44))
    for _, rows in fits.groupby(["percent", "member"]):
        assert rows.cost.is_monotonic_decreasing and rows.cpu.is_monotonic_increasing
    with np.load(out / "paired.npz") as a:
        for row in scores.itertuples():
            key = f"{row.method}_{row.percent}"
            assert a[key].shape == (32, 6354) and np.max(abs(a[key])) <= 6
            lo, hi = a[key + "_bounds"][:, 7:]
            mean = a[key + "_mean"][7:]
            np.testing.assert_allclose(
                100 * np.mean((lo <= truth) & (truth <= hi)), row.coverage80_pct
            )
            np.testing.assert_allclose(
                1000 * np.sqrt(np.mean((mean - truth) ** 2)), row.future_mm
            )


def test_hindcast_ignores_forecast_and_unsampled_cells():
    from freyberg.rml_options import calibration

    rng = np.random.default_rng(555)
    truth = rng.normal(size=(25, 7))
    sims = rng.normal(size=(32, 25, 7))
    ix = np.array([0, 2, 4])
    scale = calibration(sims, truth, ix)
    truth[7:] += 999
    truth[:, 1::2] -= 888
    sims[:, 7:] -= 77
    assert calibration(sims, truth, ix) == scale


def test_confirmation_intervals():
    out = ROOT / "rml"
    rows = pd.read_csv(out / "options.csv").query("phase=='confirmation'")
    monthly = pd.read_csv(out / "options_monthly.csv")
    ref = np.load(ROOT.parent / "results" / "ensembles.npz")["reference_heads"][7:]
    with np.load(out / "early.npz") as a:
        for row in rows.itertuples():
            name = f"{row.step} steps"
            if row.adjustment != "none":
                name += f" + {row.adjustment} scaling"
            group = monthly[(monthly.method == name) & (monthly.percent == row.percent)]
            assert len(group) == 18
            np.testing.assert_allclose(group.coverage80_pct.mean(), row.coverage80_pct)
            np.testing.assert_allclose(
                group.interval_score_mm.mean(), row.interval_score_mm
            )
            if row.step in (3, 4):
                key = f"step{row.step}_{row.percent}"
                lo, hi = a[key + "_bounds"][:, 7:]
                np.testing.assert_allclose(
                    100 * np.mean((lo <= ref) & (ref <= hi)), row.coverage80_pct
                )
