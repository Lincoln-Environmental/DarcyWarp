"""Fast algebra, indexing, archive and replay regression tests."""

import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from DARCY_WARP_PACKAGE.solvers.npf662_fgmres import RestartedFGMRES3D
from scipy import sparse
from scipy.optimize import minimize

from direct import stencil
from fit import CUTOFF, objective, proposal
from linearize import basis, schedule
from run_dw import saved_head, setup
from uncertainty import posterior
from windows import Trial, design


class TestBenchmark(unittest.TestCase):
    def test_time(self):
        self.assertEqual(len(list(schedule(1, 258))), 1804)
        self.assertEqual(
            list(schedule(3, 3)), [(2, 5), (2, 6)] + [(3, i) for i in range(5)]
        )
        self.assertEqual(len(list(schedule(211, 215))), 35)
        self.assertEqual(len(list(schedule(131, 182))), 364)

    def test_targets(self):
        t = design("temporal")
        self.assertEqual(t.split.value_counts().to_dict(), {"fit": 28, "later": 50})
        self.assertLess(
            t[t.split == "fit"].nper.max(), t[t.split == "later"].nper.min()
        )
        t = design("spatial")
        self.assertEqual(
            t.split.value_counts().to_dict(),
            {"fit": 42, "other_sites": 12, "dry": 2, "forecast": 20},
        )
        self.assertFalse(
            set(t.loc[t.split == "other_sites", "site"])
            & set(t.loc[t.split == "fit", "site"])
        )
        self.assertEqual(t[t.group == "h_piezo"].site.nunique(), 51)

    def test_packaged_model(self):
        with ZipFile("hawea-mf6.zip") as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(
                len([x for x in z.namelist() if x.startswith("model/")]), 13
            )
            self.assertIn("model/mfsim.nam", z.namelist())
        m = setup().model
        self.assertEqual(m.active.sum(), 32436)
        B = basis(m)
        np.testing.assert_allclose(
            np.asarray(B.power(2).sum(axis=1)), 0.12**2 + 0.45**2 + 0.15**2
        )
        i, j, c = stencil(m.shape, np.flatnonzero(m.active))
        self.assertEqual(len(i), len(np.unique(i * 7 + c[j])))

    def test_local_posterior(self):
        rng = np.random.default_rng(64)
        B = rng.normal(size=(8, 10))
        G = rng.normal(size=(7, 10))
        r = np.arange(7) * 0.45
        sigma = np.linspace(0.2, 2.0, 7)
        fit = np.arange(7) < 4
        covariance, prior, sd = posterior(sparse.csr_matrix(B), G, fit, sigma, r)
        weights = 1 / (sigma**2 * np.hypot(1, r / (CUTOFF * sigma)) ** 3)
        H = np.eye(10) + G[fit].T @ np.diag(weights[fit]) @ G[fit]
        np.testing.assert_allclose(
            covariance, G @ np.linalg.solve(H, G.T), atol=1.0e-12
        )
        np.testing.assert_allclose(
            sd**2, np.diag(B @ np.linalg.solve(H, B.T)), atol=1e-12
        )
        self.assertTrue((sd <= prior).all())

    def test_step(self):
        rng = np.random.default_rng(431)
        G = rng.standard_normal((6, 11))
        d = np.r_[rng.normal(size=5), -20.0]
        sigma = np.linspace(0.6, 1.3, 6)
        z = rng.normal(size=11)
        trial = proposal(z, G @ z, G, d, sigma)
        ref = minimize(
            lambda x: objective(x, G @ x, d, sigma), z, method="BFGS", tol=1.0e-8
        )
        np.testing.assert_allclose(trial, ref.x, atol=3e-6)

    @unittest.skipUnless(Path("restarts.npz").exists(), "requires the saved DW states")
    def test_snapshots(self):
        with np.load("restarts.npz") as f:
            for p in list(range(0, 258, 13)) + [127, 128, 210]:
                h = saved_head(p)
                np.testing.assert_array_equal(f[f"p{p}"], h[f["active"]])

    @unittest.skipUnless(Path("restarts.npz").exists(), "requires the saved DW states")
    def test_native_week(self):
        trial = Trial("temporal", Path("cache/regression"))
        t = trial.t[trial.t.nper == 1]
        method = RestartedFGMRES3D.solve
        y, w, G, _ = trial.simulate(trial.zero, t)
        self.assertIs(method, RestartedFGMRES3D.solve)
        self.assertTrue(w.all())
        self.assertEqual(len(y), 3)
        np.testing.assert_allclose(
            np.sort(y),
            [272.64671425, 319.24925557, 321.95513289],
            rtol=0.0,
            atol=1.0e-5,
        )
        v = np.random.default_rng(345).normal(size=G.shape[1])
        np.testing.assert_allclose(np.linalg.norm(G @ v), 0.14015877, rtol=5.0e-5)


if __name__ == "__main__":
    unittest.main()
