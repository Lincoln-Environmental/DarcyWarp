"""Fast independent checks of the published joint Hāwea calibration and ensemble."""

import unittest

import numpy as np
import pandas as pd
from scipy.special import ndtri

from joint_adjoint import RESULT
from joint_physics import BASE, NAMES, RID, SCALE, Joint, Targets
from joint_predictions import intervals, scores
from joint_prior import Smooth
from joint_run import SITES
from run_dw import setup, simulation, steady_seed


def read(name):
    return pd.read_csv(RESULT / (name + ".csv"))


class TestJoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dom = Joint()
        cls.targets = Targets(cls.dom)
        cls.saved = setup(RESULT / "fitted.dw")
        with np.load(RESULT / "local.npz") as f:
            cls.info = dict(f)
        cls.field = read("observations")
        cls.params = read("parameters")
        cls.smooth = Smooth(cls.dom, float(cls.info["edge_sd"]))

    def test_ledger(self):
        obs = self.field
        src = pd.read_csv("results/continuous/observations.csv")
        self.assertEqual(len(obs), 1872)
        self.assertEqual(obs.positive.sum(), 1574)
        self.assertEqual(len(obs[obs.group == "riv"]), 6)
        self.assertEqual(obs.loc[obs.positive, "nper"].nunique(), 258)
        for col in ("name", "group", "weight", "measured", "archived", "baseline"):
            pd.testing.assert_series_equal(src[col], obs[col])
        np.testing.assert_allclose(
            obs.joint, self.targets.complete(obs.joint.values[:1609]), atol=1e-7
        )
        self.assertEqual(obs.dry_joint.sum(), 32)
        np.testing.assert_allclose(
            obs.weighted_residual, obs.weight * (obs.joint - obs.measured), atol=1e-8
        )
        q = read("objective").set_index("field")
        for k in q.index:
            self.assertAlmostEqual(
                ((obs[k] - obs.measured) * obs.weight).pow(2).sum(),
                q.loc[k, "phi"],
                places=6,
            )
        self.assertLess(q.loc["joint", "total"], q.loc["k_only", "total"])
        self.assertLess(q.loc["joint", "homogeneity"], q.loc["k_only", "homogeneity"])

    def test_preference_and_covariance(self):
        s = self.smooth
        v = self.info
        V, z, C = v["V"], v["z"], v["C"]
        n = V.shape[1]
        np.testing.assert_allclose(V.T @ s.precision(V), np.eye(n), atol=1.0e-9)
        np.testing.assert_allclose(
            s.precision(v["origin"]), -s.MT @ (s.ref / s.sd), atol=2e-8
        )
        controls = v["origin"] + V @ z[:n]
        m = self.dom
        lk = np.log(self.saved.model.kx[m.active])
        np.testing.assert_allclose(lk - np.log(m.kt), s.B @ controls, atol=1.0e-10)
        edge = (lk[s.i] - lk[s.j]) / s.sd
        item = read("objective").iloc[-1]
        self.assertEqual(len(edge), item.edges)
        self.assertAlmostEqual(
            v["scale"] ** 2 * (edge @ edge), item.homogeneity, places=7
        )
        self.assertAlmostEqual(
            item.total,
            item.phi
            + v["scale"] ** 2 * (controls @ controls + edge @ edge + z[n:] @ z[n:]),
            places=7,
        )
        G = v["J"] * (self.targets.w / v["scale"])[:, None]
        np.testing.assert_allclose(
            C @ (np.eye(len(z)) + G.T @ G), np.eye(len(z)), atol=1e-9
        )
        table = pd.read_csv(RESULT / "cells.csv.gz")
        D = s.B @ V
        used = (D @ (np.eye(n) - C[:n, :n]) * D).sum(axis=1)
        np.testing.assert_allclose(
            used, table.prior_sd_lnK**2 - table.local_sd_lnK**2, atol=1e-8
        )
        np.testing.assert_allclose(table.K_fitted, np.exp(lk), rtol=1e-9)
        np.testing.assert_array_equal(table[["k", "i", "j"]], np.argwhere(m.active))

    def test_physics(self):
        t = self.params
        self.assertEqual(list(t.parameter), NAMES)
        self.assertTrue(t.fitted.between(t.low, t.high).all())
        np.testing.assert_allclose(
            t.fitted, BASE * np.exp(self.info["z"][-len(NAMES) :] * SCALE)
        )
        a = self.dom.active
        sy = self.dom.model.sy[a]
        np.testing.assert_allclose(
            self.saved.model.sy[a],
            sy
            * t.change_factor.iloc[7]
            / (1 + (t.change_factor.iloc[7] - 1) * sy / 0.6),
        )
        np.testing.assert_allclose(
            self.saved.model.ss[a], self.dom.model.ss[a] * t.change_factor.iloc[8]
        )
        check = Joint()
        check.prepared = self.saved
        for p in (0, 1, 115, 134, 258):
            f = self.dom.period(p)
            g = check.period(p)
            np.testing.assert_allclose(
                f.conduct * t.change_factor.values[RID], g.conduct, rtol=1e-9
            )
            np.testing.assert_allclose(f.recharge * t.change_factor.iloc[6], g.recharge)
            np.testing.assert_allclose(
                f.injection * t.change_factor.iloc[9], g.injection
            )
            np.testing.assert_array_equal(f.wells, g.wells)
            np.testing.assert_array_equal(f.abstraction, g.abstraction)

    def test_numerics(self):
        check = read("checks").iloc[0]
        self.assertLess(check.reverse_tangent_error, 1.0e-7)
        self.assertLess(check.max_native_difference, 1.0e-5)
        b = read("balance")
        self.assertTrue(np.isfinite(b.values).all())
        np.testing.assert_array_equal(
            b[["period", "step"]], np.array(self.dom.seq)[:, :2]
        )
        self.assertLess(b.relative_imbalance.max(), 2.0e-6)
        self.assertLess(b.max_head_difference.max(), 2.0e-6)
        self.assertLess(b.max_sfr_difference.max(), 1.0e-5)
        fd = read("fd")
        self.assertEqual(len(fd), 70)
        self.assertEqual(set(fd.parameter), set(NAMES))
        self.assertLess(fd.relative_equation_error.max(), 3.0e-5)
        self.assertLess(fd.relative_stream_error.max(), 1.0e-6)
        self.assertLess(read("carry").iloc[:, 1:].max().max(), 1.0e-3)
        f = read("budget")
        np.testing.assert_allclose(
            f.recharge
            + f.injection
            - f.pumped
            + f.lake
            - f.storage
            + f.iloc[:, 8:14].sum(axis=1),
            f.closure,
            atol=3e-6,
        )
        self.assertLess(f.closure.abs().max(), 0.1)
        self.assertAlmostEqual(f.days.iloc[1:].sum(), 1806.0, places=6)

    def test_startup(self):
        m = self.saved.model
        with simulation(self.saved, steady_seed(), m.kx) as (_, advance):
            advance(0, 0)
            for s in range(7):
                h, _ = advance(1, s)
                if s == 4:
                    rows = self.field[self.field.nper == 1]
                    self.assertGreater(len(rows), 0)
                    predicted = h[tuple(rows[["k", "i", "j"]].to_numpy(int).T)]
                    np.testing.assert_allclose(rows.joint, predicted, atol=1e-4, rtol=0)

    def test_recharge_profile(self):
        p = read("recharge_profile")
        for _, s in p.groupby("case"):
            self.assertAlmostEqual(s.recharge.min(), 0.5)
            self.assertTrue(s.change.is_monotonic_increasing)
        self.assertLess(
            p[p.case == "profiled"].change.max(), p[p.case == "fixed"].change.max()
        )

    def test_penalty_strength(self):
        p = read("preference")
        self.assertEqual(p.iloc[0].divisor, "off")
        self.assertTrue(p.rms_log_k_difference.is_monotonic_decreasing)
        self.assertTrue(p.linear_phi.is_monotonic_increasing)
        self.assertTrue(p.prior_centre_median_abs_dlnK.is_monotonic_increasing)
        v = p[p.divisor == "3"].iloc[0]
        self.assertAlmostEqual(
            v.rms_log_k_difference,
            read("objective").iloc[-1].rms_log_k_difference,
            places=7,
        )

    def test_mixture(self):
        x = np.ones((9, 2, 3))
        sd = np.array([0.1, 0.2, 0.3])
        a, b = intervals(x, sd)
        for t, q in [(a, 0.1), (b, 0.9)]:
            np.testing.assert_allclose(t, x[0] + ndtri(q) * sd, atol=1e-11)
        a, b = intervals(x, None)
        np.testing.assert_allclose(b - a, 0.0)


class TestIndependentRun(unittest.TestCase):
    def test_mf6(self):
        t = read("mf6_targets")
        f = read("mf6_checks")
        self.assertEqual(len(f), 259)
        self.assertEqual(len(t), 1872)
        self.assertTrue(np.isfinite(f.values).all())
        self.assertLess(f.max_imbalance_pct.max(), 0.1)
        self.assertLess(np.sqrt((f.head_rmse**2).mean()), 0.01)
        self.assertLess(abs(t.phi.sum() - read("objective").iloc[-1].phi), 0.05)


class TestBounds(unittest.TestCase):
    def test_local_limits(self):
        b = read("bounded_local").set_index("parameter")
        p = read("parameters").set_index("parameter")
        self.assertTrue((b.q10 > p.low).all() and (b.q90 < p.high).all())
        self.assertTrue((b.q10 < b["median"]).all() and (b["median"] < b.q90).all())
        self.assertTrue((b.split_rhat < 1.01).all())
        self.assertGreater(b.loc["recharge", "sd"], 0)
        np.testing.assert_allclose(b.fitted, p.fitted)

    def test_truncation(self):
        from scipy.stats import truncnorm

        from joint_bounds import truncated_normal

        rng = np.random.default_rng(18)
        for mu, a, b in [(0.0, -1.3, 2.7), (-5.0, 0.0, 1.0), (5.0, -1.0, 0.0)]:
            v = truncated_normal(rng, np.full(50000, mu), 1.0, a, b)
            theory = truncnorm(a - mu, b - mu, loc=mu)
            self.assertTrue(((v >= a) & (v <= b)).all())
            self.assertLess(
                abs(v.mean() - theory.mean()), 5 * theory.std() / np.sqrt(len(v))
            )


class TestEnsemble(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(RESULT / "paired.npz", allow_pickle=False) as data:
            cls.data = dict(data)
        cls.members = read("members")
        cls.n = len(cls.members)

    def test_samples(self):
        m, data = self.members, self.data
        self.assertEqual(self.n, 16)
        np.testing.assert_array_equal(m.member, np.arange(self.n))
        self.assertTrue(all(np.isfinite(x).all() for x in data.values()))
        np.testing.assert_array_equal(m.accepted, m.loss_proposal < m.loss_start)
        np.testing.assert_allclose(
            m.loss_selected, np.minimum(m.loss_proposal, m.loss_start)
        )
        t = read("observations").iloc[:1609]
        np.testing.assert_array_equal(data["noise"][:, t.weight == 0], 0)
        with np.load(RESULT / "local.npz") as local:
            for output, controls, loss in [
                ("start_prediction", "initial", "loss_start"),
                ("trial_prediction", "proposed", "loss_proposal"),
                ("selected_prediction", "selected", "loss_selected"),
            ]:
                w = t.weight.to_numpy() / local["scale"]
                dif = (data[output] - t.measured.to_numpy()) * w - data["noise"]
                penalty = data[controls] - data["parameter_draw"]
                expected = (dif * dif).sum(axis=1) + (penalty * penalty).sum(axis=1)
                np.testing.assert_allclose(expected, m[loss], rtol=2e-9)
            z = data["initial"] - local["z"]
            pred = t.joint.to_numpy() + z @ local["J"].T + local["extra"][:, : self.n].T
            np.testing.assert_allclose(
                pred, data["linear_prediction"], rtol=1e-9, atol=1e-7
            )
            s = Smooth(Joint(), float(local["edge_sd"]))
            reduced = (
                local["origin"][:, None]
                + local["V"] @ data["selected"][:, : -len(NAMES)].T
            )
            np.testing.assert_allclose(
                (s.B @ reduced).T + data["tail"], data["ln_k_change"], atol=1e-9
            )
        self.assertGreater(np.min(np.std(data["tail"], axis=1)), 0.01)
        np.testing.assert_allclose(
            m[NAMES], BASE * np.exp(SCALE * data["selected"][:, -len(NAMES) :])
        )
        p = read("parameters")
        self.assertTrue((m[NAMES].values >= p.low.values - 1e-8).all())
        self.assertTrue((m[NAMES].values <= p.high.values + 1e-8).all())

    def test_forecast(self):
        q, m = self.data, self.members
        self.assertEqual(q["hybrid_heads"].shape, (self.n, 86, 5))
        np.testing.assert_array_equal(m.analogue_start_period, 51 + 52 * (m.member % 4))
        for kind in ["heads", "flux"]:
            np.testing.assert_array_equal(
                q["hybrid_" + kind][3::4], q["analogue_" + kind][3::4]
            )
        t = pd.read_csv("later_heads.csv", index_col="week_ending")[SITES]
        self.assertEqual(t.count().sum(), 289)
        self.assertEqual(t.index[0], "2020-07-04")
        self.assertEqual(t.index[-1], "2022-02-19")
        cal = read("observations")
        self.assertGreater(t.index[0], cal.model_date.dropna().max())
        sd = (
            pd.read_csv("heads.csv")
            .groupby("site")
            .sigma.median()
            .loc[SITES]
            .to_numpy()
        )
        draws = {k: q[k + "_heads"] for k in ("start", "hybrid", "analogue")}
        frame, table = scores(draws, t, sd)
        pd.testing.assert_frame_equal(read("later_scores"), table, rtol=1e-8, atol=1e-8)
        pd.testing.assert_frame_equal(
            read("later_predictions"), frame, rtol=1e-8, atol=1e-8
        )
        self.assertTrue(table.coverage80.between(0, 1).all())
        self.assertTrue((table.width_m > 0).all())
        self.assertTrue((table.crps_m > 0).all())

    def test_reference(self):
        with np.load(RESULT / "reference.npz") as r:
            self.assertEqual(r["heads"].shape, (4, 86, 5))
            self.assertLess(np.abs(r["flux"][:, :, -1]).max(), 0.2)
            self.assertLess(r["trace"][:, :, 3].max(), 1.1e-8)
            later = pd.read_csv("later_heads.csv")[SITES].values
            diff = r["heads"].mean(axis=0) - later
            tab = read("reference_scores")
            v = tab[(tab.scenario == "four_years") & (tab.site == "all")]
            np.testing.assert_allclose(np.sqrt(np.nanmean(diff**2)), v.rmse_m)
        spread = read("spread")
        s = spread[spread.site == "all"].set_index("case")
        for key in ("hybrid", "analogue", "start"):
            value = self.data[key + "_heads"].var(axis=0).mean() ** 0.5
            self.assertAlmostEqual(value, s.loc[key, "rms_spread_m"], places=7)
        table = read("calibration_intervals")
        self.assertEqual(len(table), 1609)
        np.testing.assert_allclose(
            np.std(self.data["selected_prediction"], axis=0, ddof=1),
            table.selected_sd,
            atol=1e-8,
        )

    def test_effects(self):
        d = self.data
        for key in ["start", "hybrid", "analogue", "pump"]:
            f = d[key + "_flux"]
            self.assertEqual(f.shape, (self.n, 86, 12))
            np.testing.assert_allclose(
                f[:, :, :2].sum(2)
                - f[:, :, 2]
                + f[:, :, 3]
                - f[:, :, 4]
                + f[:, :, 5:11].sum(2),
                f[:, :, 11],
                atol=5e-7,
            )
        self.assertLess(self.members.max_absolute_closure_m3_day.max(), 0.2)
        self.assertLess(self.members.max_head_residual_m.max(), 1.1e-8)
        dif = d["pump_flux"] - d["hybrid_flux"]
        np.testing.assert_allclose(dif[:, :, :2], 0)
        self.assertTrue((dif[:, :, 2].mean(1) > 0).all())
        tab = read("impacts").set_index(["scenario", "quantity"])
        delta = (d["hybrid_heads"] - d["pump_heads"]).mean(1)
        for j, site in enumerate(SITES):
            v = tab.loc[("drawdown", site)]
            np.testing.assert_allclose(
                np.quantile(delta[:, j], [0.1, 0.5, 0.9]),
                v[["q10", "median", "q90"]].values.astype(float),
                rtol=1e-8,
            )
        self.assertAlmostEqual(
            tab.loc[("difference", "net_stream"), "mean"],
            dif[:, :, 5:11].sum(2).mean(),
            places=6,
        )

    def test_modes(self):
        d = self.data
        f = d["hybrid_flux"]
        for key, values in [
            ("heads", d["hybrid_heads"]),
            ("analogue", d["analogue_heads"]),
            ("drawdown", d["hybrid_heads"] - d["pump_heads"]),
            ("stream", f[:, :, 5:11]),
            ("budget", f[:, :, :11]),
            ("budget_change", (d["pump_flux"] - f)[:, :, :11]),
        ]:
            with np.load(RESULT / (key + "_modes.npz")) as arc:
                prediction = arc["scores"] @ arc["load"].T + arc["mean"]
                np.testing.assert_allclose(
                    prediction.reshape(values.shape), values, atol=1e-5, rtol=1e-8
                )
                self.assertLess(arc["scores"].shape[1], self.n)
                np.testing.assert_allclose(
                    arc["scores"].T @ arc["scores"] / (self.n - 1),
                    np.eye(arc["scores"].shape[1]),
                    atol=1e-7,
                )
        np.testing.assert_allclose(
            read("spectrum").groupby("output").fraction.sum(), 1.0
        )

    def test_time_step(self):
        f = read("fidelity")
        self.assertEqual(set(f.member), {-1, 0, 1})
        self.assertTrue(
            np.isfinite(f[["mean_error", "rmse", "max_abs_error"]]).all().all()
        )
        self.assertTrue((f.rmse <= f.max_abs_error + 1e-8).all())
        self.assertEqual(f[f.output == "forecast"].n.tolist(), [430] * 3)
        self.assertEqual(f[f.output == "drawdown"].n.tolist(), [430] * 3)
        self.assertEqual(f[f.output == "net_stream_change"].n.tolist(), [86] * 3)
        self.assertLess(f[f.output == "mean_net_stream_change"].max_abs_error.max(), 5)
        self.assertLess(f[f.output == "mean_drawdown"].max_abs_error.max(), 0.001)
        self.assertLess(f[f.output == "regular_adjusted"].rmse.max(), 0.01)


if __name__ == "__main__":
    unittest.main()
