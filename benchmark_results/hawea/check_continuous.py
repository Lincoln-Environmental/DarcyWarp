"""Audit the observation ledger, physical actions and saved full-record result."""

import unittest

import numpy as np
import pandas as pd
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from scipy.special import ndtri

from all_targets import Targets
from full_fit import scale
from full_operator import Domain
from history import OUT, Solves, basis
from run_dw import saved_head


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


class TestFullRecord(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dom = Domain()
        cls.targets = Targets(cls.dom)
        cls.rows = read("observations")

    def test_weighted_ledger(self):
        t = self.rows
        h = self.targets
        src = pd.concat([h.t, h.seasonal], ignore_index=True)
        self.assertEqual(len(t), 1872)
        self.assertTrue(t.name.is_unique)
        pd.testing.assert_series_equal(t.name, src.name)
        np.testing.assert_allclose(t.weight, src.weight)
        np.testing.assert_allclose(t.measured, src.measured)
        np.testing.assert_allclose(t.archived, src.pest_sim)
        self.assertEqual((t.weight > 0).sum(), 1574)
        self.assertEqual(len(t.query("group=='riv' and weight>0")), 6)
        pd.testing.assert_series_equal(t.group, src.group)
        np.testing.assert_array_equal(t.positive, t.weight > 0)
        np.testing.assert_array_equal(
            np.sort(t[t.positive].nper.unique()), np.arange(1, 259)
        )
        np.testing.assert_array_equal(t.loc[t.positive, "saved_step"], 4)
        np.testing.assert_allclose(
            t.weighted_residual, t.weight * (t.fitted - t.measured), atol=1e-9
        )
        self.assertEqual(t.dry_baseline.sum(), 32)
        self.assertTrue(t.loc[t.dry_baseline, "positive"].all())
        for field in ("archived", "baseline", "fitted"):
            np.testing.assert_allclose(
                t[field],
                h.complete(t[field].to_numpy()[: h.number]),
                atol=0.00011,
                rtol=0.0,
            )
        np.testing.assert_allclose(
            t[t.dry_baseline].archived, t[t.dry_baseline].baseline, atol=0.00011, rtol=0
        )
        dry = t.dry_fitted.iloc[: len(h.h)].to_numpy()
        np.testing.assert_allclose(
            t.fitted.iloc[: len(h.h)].to_numpy()[dry], h.dry[dry], atol=1e-7, rtol=0.0
        )

    def test_score(self):
        t = self.rows
        u = read("scores").set_index("subset")
        trials = read("trials").set_index("field")
        for field in ["archived", *trials.index]:
            phi = np.sum((t.weight * (t[field] - t.measured)) ** 2)
            self.assertAlmostEqual(phi, u.loc["all", field + "_phi"], places=6)
            if field != "archived":
                self.assertAlmostEqual(phi, trials.loc[field, "phi"], places=6)
        self.assertLess(
            trials.loc["fitted", "objective"], trials.loc["baseline", "objective"]
        )
        controls = np.load(OUT / "controls.npy")
        self.assertAlmostEqual(
            scale(self.targets) ** 2 * (controls @ controls),
            trials.loc["fitted", "prior_penalty"],
            places=8,
        )

    def test_all_years_in_fit(self):
        t = self.rows
        scores = read("scores").set_index("subset")
        data = scores[scores.index.str.startswith("regular_jul")]
        self.assertEqual(len(data), 5)
        self.assertEqual(data.n.sum(), 1020)
        np.testing.assert_array_equal(data.positive, data.n)
        self.assertEqual(len(t[t.positive & t.group.str.startswith("h_")]), 1568)
        self.assertEqual(sum(t.group == "h_piezo"), 255)
        self.assertEqual(t[t.group == "h_piezo"].site.nunique(), 51)
        for field in ("archived", "baseline", "fitted"):
            phi = field + "_phi"
            rmse = field + "_rmse"
            self.assertAlmostEqual(
                data[phi].sum(), scores.loc["regular", phi], places=8
            )
            pooled = np.sqrt(np.average(data[rmse] ** 2, weights=data.n))
            self.assertAlmostEqual(pooled, scores.loc["regular", rmse], places=8)

    def test_schedule(self):
        dom = self.dom
        b = read("balance")
        self.assertEqual(len(b), 1807)
        self.assertTrue(np.isfinite(b.to_numpy()).all())
        np.testing.assert_array_equal(b[["period", "step"]], np.array(dom.seq)[:, :2])
        self.assertLessEqual(b.relative_imbalance.max(), 2.0e-6)
        self.assertLessEqual(b.head_residual.max(), 1.0e-6)
        self.assertLess(b.max_abs_head_difference_m.max(), 1.0e-6)
        self.assertLess(b.max_abs_stream_difference_m3_day.max(), 1.0e-6)
        start = read("start")
        np.testing.assert_array_equal(
            start[["period", "step"]], b[["period", "step"]].head(8)
        )
        self.assertTrue((start.newton > 0).all())
        self.assertLess(start.max_abs_head_difference_m.max(), 0.001)
        steps = read("newton")
        np.testing.assert_array_equal(steps[["period", "step"]], b[["period", "step"]])
        self.assertTrue(np.isfinite(steps.to_numpy()).all())
        self.assertLess(steps.max_diagonal_scaled_residual_m.max(), 1.0e-9)

    def test_k_and_covariance(self):
        dom = self.dom
        m = dom.model
        dst = PreparedSetup(path=(OUT / "fitted.dw").resolve()).model
        a = dom.active
        B = basis(m)
        field = pd.read_csv(OUT / "cell_k.csv.gz")
        np.testing.assert_array_equal(np.argwhere(a), field[["k", "i", "j"]])
        with np.load(OUT / "local.npz") as x:
            V, J = x["directions"], x["J"]
            eye = np.eye(V.shape[1])
            np.testing.assert_allclose(V.T @ V, eye, atol=1.0e-12)
            u = V @ x["update"]
            np.testing.assert_allclose(u, np.load(OUT / "controls.npy"), atol=1.0e-12)
            k = m.kx[a] * np.exp(B @ u)
            for quantity in ["kx", "ky", "kz"]:
                np.testing.assert_allclose(getattr(dst, quantity)[a], k, rtol=1.0e-11)
            np.testing.assert_allclose(k, field.fitted_k_m_day, rtol=1.0e-8)
            A = J * (self.targets.w[:, None] / x["scale"])
            C = np.linalg.solve(eye + A.T @ A, eye)
            D = B @ V
            reduction = np.sum(((D @ (eye - C)) * D), axis=1)
            np.testing.assert_allclose(
                field.prior_sd_log_k**2 - field.post_sd_log_k**2, reduction, atol=1.0e-8
            )
            projected = (J @ C * J).sum(axis=1)
            np.testing.assert_allclose(
                self.rows.projected_sd.iloc[: len(projected)] ** 2,
                projected,
                rtol=1.0e-7,
                atol=1.0e-10,
            )

    def test_eof(self):
        t = self.rows.set_index("name")
        modes = pd.read_csv(OUT / "regular_modes.csv", index_col="name")
        self.assertEqual(len(modes), 1020)
        sd = np.linalg.norm(modes, axis=1)
        s = t.loc[modes.index]
        np.testing.assert_allclose(sd, s.projected_sd, rtol=1.0e-8)
        np.testing.assert_allclose(
            s.high80 - s.low80, 2 * ndtri(0.9) * np.hypot(sd, s.sigma), atol=2.0e-8
        )
        spectrum = read("regular_spectrum")
        self.assertAlmostEqual(spectrum.fraction.sum(), 1.0, places=8)
        shares = read("regular_site_shares").set_index("site")
        empirical = modes.div(s.projected_sd, axis=0).pow(2)
        np.testing.assert_allclose(empirical.groupby(s.site).mean(), shares, atol=1e-9)
        np.testing.assert_allclose(empirical.mean(), spectrum.fraction, atol=1e-9)

    def test_actions(self):
        dom = self.dom
        h = saved_head(128)[dom.active]
        old = saved_head(127)[dom.active]
        d = dom.evaluate(h, old, 7 * 128 - 2)
        engine = Solves(dom)
        rng = np.random.default_rng(123)
        force = rng.normal(size=(dom.n, 3))
        v = rng.normal(size=(dom.n, 3))
        z = engine.solve(d, force)
        u = engine.solve(d, v, True)
        np.testing.assert_allclose(u.T @ force, v.T @ z, atol=1.0e-7, rtol=1.0e-9)
        native = read("native_gradient")
        self.assertEqual(len(native), 7)
        self.assertLess(native.relative_k_error.max(), 1.0e-6)
        self.assertLess(native.relative_carry_error.max(), 1.0e-6)
        self.assertLess(read("direction").projected_relative_l2.max(), 0.01)
        self.assertLess(read("direction").relative_error.max(), 0.01)
        self.assertLess(read("verification").adj_tangent_relative_error.max(), 1.0e-7)


if __name__ == "__main__":
    unittest.main()
