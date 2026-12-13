"""Verify the published comparison without rerunning the transient solves."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

ROOT = Path("results")


class TestResults(unittest.TestCase):
    def test_transfer(self):
        budget = pd.read_csv(ROOT / "balance.csv")
        self.assertEqual(len(budget), 1807)
        self.assertTrue(np.isfinite(budget.to_numpy()).all())
        self.assertLessEqual(budget.relative_imbalance.max(), 2e-6)
        self.assertLess(abs(budget.mf6_budget_error_pct).max(), 0.02)
        w = pd.read_csv(ROOT / "weekly.csv")
        np.testing.assert_array_equal(w.period, np.arange(259))
        self.assertLess(np.sqrt((w.dw_mf6_rmse**2).mean()), 1e-3)
        with np.load(ROOT / "transfer.npz") as maps:
            n = maps["count"]
            self.assertEqual(w.common_wet.sum(), n.sum())
            np.testing.assert_allclose(
                np.nansum(n * maps["rmse"] ** 2),
                np.sum(w.common_wet * w.mf6_nwt_rmse**2),
                rtol=1.0e-8,
            )
        well = pd.read_csv(ROOT / "abstraction.csv")
        self.assertEqual(len(well), 6)
        self.assertLess(abs(well.mf6_m3_day / well.nwt_m3_day - 1).max(), 0.05)
        self.assertLess(
            pd.read_csv(ROOT / "reducing_well_gradient.csv").relative_l2.max(), 0.01
        )

    def test_objective_and_derivatives(self):
        for folder in ("temporal", "spatial"):
            d = ROOT / folder
            a = pd.read_csv(d / "iterations.csv")
            self.assertTrue((np.diff(a.objective) < 0).all())
            pred = pd.read_csv(d / "predictions.csv").query("split=='fit'")
            np.testing.assert_allclose(
                a.rmse_m.iloc[-1],
                np.sqrt(np.mean((pred.fitted - pred.measured) ** 2)),
                atol=1e-6,
            )
            suffixes = ["fitted", "prior"] if folder == "temporal" else ["fitted"]
            for s in suffixes:
                fd = pd.read_csv(d / f"derivatives_{s}.csv")
                self.assertEqual(len(fd), 6 if folder == "temporal" else 2)
                self.assertTrue((fd.relative_l2 < 0.01).all())
            field = pd.read_csv(d / "cell_k.csv.gz")
            self.assertEqual(len(field), 32436)
            np.testing.assert_allclose(
                field.initial_k_m_day * np.exp(field.delta_log_k),
                field.fitted_k_m_day,
                rtol=1.0e-7,
            )
            self.assertTrue(field.post_sd_log_k.between(0, field.prior_sd_log_k).all())

    def test_predictive_spread(self):
        for folder in ("temporal", "spatial"):
            d = ROOT / folder
            table = pd.read_csv(d / "predictions.csv", index_col="name").query(
                "split!='fit'"
            )
            for label in ("prior", "fitted"):
                modes = pd.read_csv(d / f"{label}_modes.csv", index_col="name").loc[
                    table.index
                ]
                marginal = np.linalg.norm(modes.values, axis=1)
                np.testing.assert_allclose(
                    marginal, table[label + "_head_sd"], atol=1e-7
                )
                radius = ndtri(0.9) * np.hypot(marginal, table.sigma)
                for sign, key in [(-1, "low80"), (1, "high80")]:
                    np.testing.assert_allclose(
                        table[label] + sign * radius,
                        table[label + "_" + key],
                        rtol=0,
                        atol=1.0e-6,
                    )
        pairs = pd.read_csv(ROOT / "temporal/paired_draws.csv")
        self.assertEqual(pairs.shape, (40, 10))
        self.assertTrue(np.isfinite(pairs.to_numpy()).all())

    def test_same_continuous_forecast(self):
        d = ROOT / "temporal"
        a = pd.read_csv(d / "rollout.csv").set_index("name")
        b = pd.read_csv(d / "rollout_half.csv").set_index("name")
        self.assertEqual(len(a), 260)
        self.assertTrue(a.index.is_unique)
        pd.testing.assert_frame_equal(a.drop(columns="fitted"), b.drop(columns="half"))
        baseline = pd.read_csv(ROOT / "head_targets.csv").set_index("name")
        np.testing.assert_allclose(
            a.prior, baseline.loc[a.index, "dw"], rtol=0, atol=1e-6
        )
        for suffix in ["", "_half"]:
            budget = pd.read_csv(d / f"rollout{suffix}_balance.csv")
            self.assertEqual(len(budget), 364)
            self.assertLessEqual(budget.relative_imbalance.max(), 2e-6)


if __name__ == "__main__":
    unittest.main()
