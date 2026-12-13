"""Check sparse sampling, calibration costs and native forecast summaries."""

import numpy as np
import pandas as pd

from freyberg.sketch import ROOT

OUT = ROOT / "sparse"


def test_masks_and_posterior():
    with np.load(OUT / "posterior.npz") as a:
        order = np.random.default_rng(1003).permutation(2118)
        for p, n in [(2, 42), (3, 64)]:
            np.testing.assert_array_equal(a[f"ix{p}"], np.sort(order[:n]))
            k = min(160, 3 * n)
            v = a[f"basis{p}"]
            assert v.shape == (k, 6354)
            np.testing.assert_allclose(v @ v.T, np.eye(k), atol=1e-10)
            assert np.isfinite(a[f"center{p}"]).all()
            assert (np.diff(a[f"s{p}"]) <= 0).all()


def test_native_scores():
    scores = pd.read_csv(OUT / "scores.csv")
    spatial = pd.read_csv(OUT / "spatial.csv")
    truth = np.load(ROOT.parent / "results" / "ensembles.npz")["reference_heads"][7:]
    assert len(scores) == 6
    with np.load(OUT / "fits.npz") as a:
        for p in (2, 3):
            assert set(scores[scores.percent == p].method) == {"RML", "IES32", "IES100"}
        for row in scores.itertuples():
            key = f"{row.method}_{row.percent}"
            assert (
                row.observations == 3 * row.sites == 3 * round(2118 * row.percent / 100)
            )
            assert a[key].shape == (row.members, 6354)
            assert np.isfinite(a[key]).all()
            mean = a[key + "_mean"][7:]
            lo, hi = a[key + "_bounds"][:, 7:]
            np.testing.assert_allclose(
                1000 * np.sqrt(np.mean((mean - truth) ** 2)), row.future_mm
            )
            np.testing.assert_allclose(
                100 * np.mean((truth >= lo) & (truth <= hi)), row.coverage80_pct
            )
            group = spatial[
                (spatial.percent == row.percent) & (spatial.method == row.method)
            ]
            assert group.cells.sum() == 2118
            np.testing.assert_allclose(
                np.average(group.rmse_mm**2, weights=group.cells), row.future_mm**2
            )
            if row.method.startswith("IES"):
                assert row.cpu <= row.cap == 870
                assert row.max_difference_mm < 0.5
                assert row.blocks == 32


def test_cpu_checkpoints():
    scores = pd.read_csv(OUT / "scores.csv")
    matched = pd.read_csv(OUT / "matched.csv")
    steps = pd.read_csv(OUT / "steps.csv")
    assert (steps.fd < 1e-4).all() and (steps["dot"] < 1e-6).all()
    with np.load(OUT / "matched.npz") as a:
        for row in scores.itertuples():
            group = steps[steps.percent == row.percent]
            assert group.step.tolist() == list(range(9))
            cost = group.map_cpu + group.sketch_cpu + group.rml_cpu
            assert cost.is_monotonic_increasing and group.map_cpu.max() <= 200
            if row.method == "RML":
                np.testing.assert_allclose(cost.iloc[-1], row.cpu)
                continue
            match = matched[
                (matched.percent == row.percent) & (matched.ies_members == row.members)
            ]
            within = cost[cost <= row.cpu + 1e-6]
            if within.empty:
                assert match.empty
                continue
            assert match.step.item() == len(within) - 1
            np.testing.assert_allclose(match.workflow_cpu.item(), within.iloc[-1])
            assert a[f"{row.method}_{row.percent}_z"].shape == (32, 6354)
