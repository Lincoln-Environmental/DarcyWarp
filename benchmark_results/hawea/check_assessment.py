"""Check the archived Hāwea assessment without rerunning the calibration."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from joint_adjoint import RESULT
from joint_physics import HIGH, LOW
from joint_run import SITES, Stepper

ROOT = Path("results/assessment")


def read(key):
    return pd.read_csv(ROOT / (key + ".csv"))


def load(key):
    with np.load(ROOT / (key + ".npz")) as q:
        return dict(q)


class TestAssessment(unittest.TestCase):
    def test_inputs(self):
        a = read("overlap")
        self.assertEqual(len(a), 52)
        for col, tolerance in [
            ("max_stage_m", 3e-5),
            ("lake_m", 3e-5),
            ("rch", 0.041),
            ("wel_l1", 0.002),
        ]:
            self.assertLess(a[col].abs().max(), tolerance)
        data = read("forcing")
        self.assertEqual(len(data), 86)
        np.testing.assert_array_equal(data.lake_river_recharge, np.arange(86) < 78)
        np.testing.assert_array_equal(data.well_hill_race, np.arange(86) < 52)
        with np.load("later_forcing.npz") as q:
            self.assertEqual(q["recharge"].shape, (86, 10812))
            self.assertEqual(q["well"].shape, (86, 32436))
            self.assertEqual(q["stage"].shape, (86, 419))
            np.testing.assert_allclose(
                q["recharge"].sum(1), data.recharge_m3_day, atol=1e-6
            )
            np.testing.assert_allclose(
                q["well"].sum(1), data.net_well_m3_day, atol=1e-6
            )
            self.assertTrue(all(np.isfinite(x).all() for x in q.values()))
        d = read("recharge_years")
        self.assertEqual(d.loc[d.volume_m3.idxmin(), "period"], 51)

    def test_observations(self):
        a = pd.read_csv(RESULT / "observations.csv")
        self.assertEqual(len(a), 1872)
        self.assertEqual((a.weight > 0).sum(), 1574)
        self.assertEqual(a.loc[a.weight > 0, "nper"].nunique(), 258)
        b = read("gaugings")
        np.testing.assert_allclose(b.rebuilt_m3_day, b.archived_m3_day, atol=1e-6)
        t = read("exchange_timing")
        np.testing.assert_allclose(t.fifth, b.model_m3_day, atol=1e-6)
        self.assertTrue(t.loc[(t.group == 3) & (t.period == 115), "minimum"].item() > 0)
        d = read("dry")
        self.assertEqual(
            (len(d), d.site.nunique(), d.obs_above_bottom.sum()), (32, 4, 26)
        )
        np.testing.assert_allclose(
            (d.weight * np.maximum(d.measured - d.bottom, 0)) ** 2,
            d.lower_bound_phi,
            atol=1.0e-8,
        )
        self.assertTrue((d.lower_bound_phi <= d.published_phi + 1e-8).all())

    def test_hindcast(self):
        later = pd.read_csv("later_heads.csv")
        np.testing.assert_array_equal(read("forcing").end, later.week_ending)
        counts = [
            later.iloc[a:b][SITES].count().sum()
            for a, b in [(0, 52), (52, 78), (78, 86)]
        ]
        self.assertEqual(counts, [187, 78, 24])
        tab = read("hindcast_scores")
        q = tab[(tab.period == "complete") & (tab.site == "all")].set_index("scenario")
        self.assertLess(q.loc["actual_end", "rmse_m"], q.loc["repeat_end", "rmse_m"])
        self.assertAlmostEqual(q.loc["actual_mean", "rmse_m"], 0.468586, places=4)
        scores = read("scores")
        x = load("ensemble")
        obs = later[SITES].values[:52]
        ok = np.isfinite(obs)
        for name, key in [
            ("hybrid", "predicted"),
            ("hybrid_forcing", "predicted_forcing"),
        ]:
            e = x[key][:, :52]
            r = scores[
                (scores.period == "complete")
                & (scores.site == "all")
                & (scores.interval == "model")
                & (scores.scenario == name)
            ].iloc[0]
            self.assertAlmostEqual(
                r.rmse_m, np.nanmean((e.mean(0) - obs) ** 2) ** 0.5, places=7
            )
            lo, hi = np.quantile(e, [0.1, 0.9], axis=0)
            self.assertEqual(r.inside, ((lo <= obs) & (hi >= obs) & ok).sum())
            self.assertAlmostEqual(r.width_m, (hi - lo)[ok].mean(), places=7)
        raw = load("nonlinear")
        np.testing.assert_allclose(
            x["predicted"],
            raw["hybrid_head"] + (raw["fine"] - raw["centre"]),
            atol=1.0e-9,
        )
        self.assertEqual(raw["ies_head"].shape, (16, 86, 5))
        self.assertEqual(raw["global_head"].shape, (16, 86, 5))
        self.assertEqual(raw["hybrid_head"].shape, (128, 86, 5))

    def test_calibration_pairs(self):
        m = read("members")
        self.assertEqual(len(m), 128)
        self.assertLess(m.worst_closure.max(), 0.5)
        self.assertLess(m.worst_residual.max(), 1.01e-8)
        np.testing.assert_allclose(
            m.loss_kept, np.minimum(m.loss_start, m.loss_trial), rtol=1e-8
        )
        np.testing.assert_array_equal(m.accepted, m.loss_trial < m.loss_start)
        x = load("ensemble")
        o = pd.read_csv(RESULT / "observations.csv").iloc[:1609]
        for name in [
            "start",
            "hybrid",
            "ies16",
            "global16",
            "laplace",
            "correlated_linear",
        ]:
            q = x[name][:, 31:]
            self.assertTrue(np.all(q >= LOW - 1.0e-8) and np.all(q <= HIGH + 1.0e-8))
        for k, col in [("start_y", "phi_start"), ("hybrid_y", "phi_kept")]:
            e = x[k] - o.measured.values
            np.testing.assert_allclose(
                ((e * o.weight.values) ** 2).sum(1), m[col], rtol=1e-7
            )
        z = read("methods")
        v = z[z.method == "ies_stage2"].iloc[0]
        err = (x["ies_y"] - o.measured.values) * o.weight.values
        self.assertAlmostEqual(np.median((err**2).sum(1)), v.median_phi, places=5)
        first = pd.read_csv(RESULT / "members.csv")
        np.testing.assert_allclose(m.phi_kept[:16], first.phi_selected, rtol=1e-7)
        a = read("timing")
        self.assertEqual(
            set(a.loc[a.forward_calls == 48, "method"]), {"hybrid", "ies", "global"}
        )
        self.assertEqual(len(read("ies_timing")), 96)

    def test_budget(self):
        times = read("timing")
        pairs = read("members")
        predicted = load("ensemble")["predicted"][:, :52]
        obs = pd.read_csv("later_heads.csv")[SITES].values[:52]
        budgets = read("budget_match")
        self.assertEqual(len(budgets), 6)
        for b in budgets.itertuples():
            jobs = times[(times.workers == b.workers) & (times.method != "hybrid")]
            self.assertAlmostEqual(b.budget_s, jobs.scheduled_s.min(), places=4)
            n = b.members
            self.assertEqual(b.forward_calls, 2 * n)
            if not n:
                self.assertTrue(np.isnan(b.later_rmse_m))
                continue
            self.assertLessEqual(b.scheduled_s, b.budget_s + 1.0e-5)
            self.assertAlmostEqual(b.median_phi, pairs.phi_kept[:n].median(), places=5)
            error = predicted[:n].mean(axis=0) - obs
            self.assertAlmostEqual(
                b.later_rmse_m, np.sqrt(np.nanmean(error**2)), places=6
            )

    def test_discrepancy(self):
        from assess_residuals import marginal

        values = np.array([[2.0, 2.1], [1.0, 1.5]])
        past = np.array([-0.1, 0.0, 0.1])
        obs = np.array([1.5, 2.3])
        result = marginal(values, past, obs)
        raw = np.vstack([values + v for v in past])
        crps = abs(raw - obs).mean(0) - 0.5 * abs(raw[None] - raw[:, None]).mean((0, 1))
        np.testing.assert_allclose(result.crps_m, crps)
        np.testing.assert_allclose(result["mean"], values.mean(0))
        t = read("marginal_scores")
        ref = read("scores")
        for item in t[t.site == "all"].itertuples():
            self.assertEqual((item.n, item.histories), (187, 138))
            key = item.method.replace("128", "") + "_forcing"
            check = ref[
                (ref.scenario == key)
                & (ref.interval == "model")
                & (ref.period == "complete")
                & (ref.site == "all")
            ].iloc[0]
            self.assertAlmostEqual(item.rmse_m, check.rmse_m, places=7)

    def test_cases(self):
        t = read("trials")
        for _, values in t[t.accepted.eq(True)].groupby("case"):
            self.assertTrue((np.diff(values.loss) < 0).all())
        v = read("variants")
        self.assertTrue((v.n == 187).all())
        self.assertLess(v.max_closure.max(), 0.5)
        self.assertEqual(
            set(v[v.resolution == "fine"].case),
            {"joint", "continuation", "low_floor", "zoned", "correlated"},
        )
        self.assertGreaterEqual(
            v.loc[v.case == "continuation", "recharge"].min(), 0.5 - 1e-8
        )

    def test_tangents(self):
        a = read("derivatives").iloc[0]
        self.assertEqual((a.n_steps, a["columns"], a.n_draws), (1807, 170, 128))
        self.assertLess(max(a.max_J_difference, a.max_tail_difference), 2e-7)
        r = read("response_checks")
        self.assertEqual(len(r), 18)
        self.assertLess(r.closure.max(), 0.5)
        self.assertLess(r.dclosure.max(), 0.01)
        self.assertLess(r.max_linear_error.max(), 1e-8)
        t = load("forecast_test")
        for k, d, tol in [
            ("means", "dmean", 0.001),
            ("ends", "dhead", 0.001),
            ("flux", "dflux", 0.01),
        ]:
            self.assertLess(np.linalg.norm(t[k] - t[d]) / np.linalg.norm(t[d]), tol)

    def test_impacts(self):
        a = read("impacts")
        x = load("paired")
        d = load("nonlinear")
        change = a[(a.kind == "later") & (a.scale == 120) & (a.metric == "stress_mean")]
        for k, b, field in [
            ("combined", x, "net_stream"),
            ("parameters", d, "hybrid_stream"),
        ]:
            v = b[field][:, :52].mean(1)
            q = change[
                (change.uncertainty == k) & (change.quantity == "net_stream")
            ].iloc[0]
            np.testing.assert_allclose(
                np.quantile(v, [0.1, 0.5, 0.9]), [q.q10, q["median"], q.q90], atol=1e-6
            )
        # Added withdrawal must be balanced by streams, lake and storage.
        err = x["pumped"] - x["net_stream"] - x["lake"] + x["storage"]
        self.assertLess(np.abs(err).max(), 0.01)
        s = read("penetration")
        self.assertEqual(len(s), 3 * 6 * 2 * 5 * 3)
        self.assertTrue((s.added_events <= s.exceed_count).all())
        self.assertTrue((s[s.scale == 100].added_events == 0).all())
        self.assertTrue((s.members == 128).all())
        f = read("exceedance")
        self.assertTrue(f.fraction.between(0, 1).all())
        for _, group in f.groupby(["kind", "uncertainty", "scale", "quantity"]):
            self.assertTrue(group.sort_values("level").fraction.is_monotonic_decreasing)

    def test_modes(self):
        table = read("spectrum")
        for name, t in table.groupby("output"):
            a = load(name + "_modes")
            self.assertAlmostEqual(t.cumulative.iloc[-1], 1.0, places=7)
            np.testing.assert_allclose(
                np.linalg.norm(a["load"], axis=1), a["sd"], atol=1.0e-7
            )
            if name in ("drawdown", "levels"):
                x = (
                    load("paired")["drawdown"]
                    if name == "drawdown"
                    else load("ensemble")["predicted_forcing"]
                )
                y = a["mean"] + a["scores"] @ a["load"].T
                np.testing.assert_allclose(
                    y, x.reshape(len(x), -1), atol=1.0e-7, rtol=0.0
                )

    def test_retry_retains_original_step(self):
        class TestStepper(Stepper):
            def __init__(self):
                self.dom = SimpleNamespace(seq=[(3, 4, 100.0)])
                self.retries = []
                self.stats = []
                self.history = []

            def _newton(self, old, step, guess, tol, limited=False):
                self.history.append((self.dom.seq[step][2], old, tol))
                if len(self.history) == 1:
                    raise ArithmeticError(("step descent", step))
                self.stats.append(self.dom.seq[step])
                return old + 1, None

        x = TestStepper()
        x.advance(11.0, 0, tol=1e-8)
        self.assertEqual(x.retries, [0])
        self.assertEqual(x.stats, [(3, 4, 100.0)])
        self.assertEqual(x.dom.seq, [(3, 4, 100.0)])
        self.assertEqual(x.history[-1], (100.0, 11.0, 1e-8))


if __name__ == "__main__":
    unittest.main()
