"""Regression tests for the independent Hāwea benchmark, using only the bundled results."""

import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

from blank_export import verify
from blank_fit import Design
from blank_results import CASES, RANDOM, physical
from blank_run import OUT, START, domain, metrics
from joint_physics import BASE, RID
from joint_run import SITES


def table(name):
    return pd.read_csv(OUT / (name + ".csv"))


class CheckBlank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Design(domain())
        cls.t = cls.d.t
        cls.m = cls.d.m

    def test_uniform_start(self):
        d, m = self.d, self.m
        x = np.zeros(d.n)
        hk, sy, ss = d.apply(x)
        np.testing.assert_array_equal(hk, np.full(m.n, 10.0))
        np.testing.assert_allclose(ss, 1.0e-4, atol=0.0, rtol=1.0e-14)
        np.testing.assert_allclose(sy, 0.1, atol=0.0, rtol=1.0e-14)
        np.testing.assert_allclose(BASE * m.mult, START)
        self.assertEqual(d.n, 134)
        self.assertEqual(d.edge.sum(), 62180)
        self.assertEqual(m.n, 32436)
        for p in (0, 1, 115, 134, 258):
            f = m.period(p)
            np.testing.assert_allclose(
                f.recharge, 2 * m.stresses[p].recharge, atol=1.0e-9
            )
            np.testing.assert_allclose(f.injection, m.stresses[p].injection / 1.2)
            np.testing.assert_allclose(f.conduct, START[RID], rtol=1.0e-8)
            np.testing.assert_array_equal(f.abstraction, m.stresses[p].abstraction)
            np.testing.assert_array_equal(f.wells, m.stresses[p].wells)
        with np.load(OUT / "start.npz") as f:
            np.testing.assert_array_equal(f["z"], x)

    def test_masks(self):
        d = self.d
        with np.load("blank_zones.npz") as src:
            self.assertEqual(len(src["point"]), 58)
            self.assertFalse(
                set(src.files)
                - {
                    "point",
                    "names",
                    "terrace_point",
                    "lake",
                    "bar",
                    "moraine",
                    "terrace",
                    "special",
                    "inlet",
                }
            )
        np.testing.assert_array_equal(
            np.bincount(d.region), [15966, 11538, 1515, 2244, 370, 347, 456]
        )
        np.testing.assert_array_equal(
            np.bincount(d.inlet + 1), [31931, 123, 34, 8, 340]
        )
        np.testing.assert_allclose(d.k.sum(1), 1.0, atol=1.0e-10)
        np.testing.assert_allclose(d.s.sum(1), 1.0)
        np.testing.assert_allclose(
            d.y.sum(1), (d.region[: self.m.unconf] != 4).astype(float), atol=1.0e-10
        )
        self.assertLess(table("zone_check").max_relative_error.max(), 1.0e-6)

    def test_ledger(self):
        t = self.t
        self.assertEqual((len(t.t), len(t.seasonal)), (1609, 263))
        self.assertEqual((t.w > 0).sum(), 1574)
        self.assertEqual(len(t.t.loc[t.w > 0, "nper"].unique()), 258)
        other = pd.read_csv("results/joint/observations.csv")
        for key in ("name", "measured", "weight"):
            if key == "name":
                np.testing.assert_array_equal(t.t.name, other.name[: t.number])
            else:
                np.testing.assert_allclose(t.t[key], other[key][: t.number])
        with np.load(OUT / "start.npz") as base:
            self.assertAlmostEqual(
                self.d.score(base["z"], base["pred"])["phi"], 4324.652006, places=3
            )

    def test_adjoint(self):
        self.check_difference("")
        self.check_difference("_step4")

    def check_difference(self, suffix):
        with np.load(OUT / f"difference{suffix}.npz") as g:
            if suffix:
                self.assertLess(g["z"][self.d.a - 1], 0)
                self.assertNotEqual(g["direction"][self.d.a - 1], 0)
            else:
                self.assertTrue((g["z"] == 0).all())
                self.assertEqual(g["direction"][self.d.a - 1], 0)
            for sign in (-1, 1):
                trial = g["z"] + sign * g["step"] * g["direction"]
                self.assertTrue((trial >= self.d.lower).all())
                self.assertTrue((trial <= self.d.upper).all())
            q = g["q"]
            J = g["J"]
            self.assertEqual(J.shape, (44, 134))
            np.testing.assert_allclose(q.T @ q, np.eye(44), atol=1.0e-10)
            finite = q.T @ (
                self.t.w * (g["positive"] - g["negative"]) / (2 * g["step"])
            )
            adj = J @ g["direction"]
            self.assertLess(
                np.linalg.norm(adj - finite) / np.linalg.norm(finite), 1.0e-5
            )
            np.testing.assert_allclose(
                table("derivatives" + suffix).centred_difference, finite, atol=1.0e-9
            )
            np.testing.assert_allclose(
                table("derivatives" + suffix).adjoint, adj, atol=1.0e-9
            )

    def verify_export(self, key):
        with np.load(OUT / f"{key}.npz") as f:
            k, y, s = self.d.apply(f["z"])
            self.assertEqual(len(f["trace"]), 1807)
            self.assertLess(f["trace"][:, 3].max(), 1.01e-8)
            self.assertLess(abs(f["flux"][:, -1]).max(), 0.5)
        with ZipFile(OUT / f"{key}-mf6.zip") as z:
            self.assertIsNone(z.testzip())
            self.assertIn("model/mfsim.nam", z.namelist())
        verify(self.m, k, y, s, (OUT / f"{key}.dw").resolve())

    def test_start_export(self):
        self.verify_export("start")

    def test_fitted_exports(self):
        for tag in CASES:
            self.verify_export(tag)

    def test_fit(self):
        d = self.d
        ledger = table("observations")
        trial = table("trials")
        pars = table("parameters")
        verified = table("verification").set_index("model")
        scores = table("scores").set_index("subset")
        self.assertEqual(len(ledger), 1872)
        np.testing.assert_array_equal(pars.parameter, d.names)
        for tag in CASES:
            rows = trial[trial.case == tag]
            valid = rows[rows.accepted]
            self.assertTrue((np.diff(valid.loss) < 0).all())
            self.assertTrue((rows.accepted == (rows.loss == rows.loss.cummin())).all())
            self.assertLess(rows.max_closure.max(), 0.5)
            self.assertLess(rows.linear.max(), 1.0e-8)
            self.assertLess(rows.replay.max(), 1.01e-8)
            self.assertLess(rows.max_error.max(), 1.01e-8)
            with np.load(OUT / f"{tag}.npz") as f:
                z = f["z"]
                np.testing.assert_allclose(physical(d, z), pars[tag], rtol=1.0e-9)
                floor = pars.relaxed_lower if tag == "relaxed" else pars.lower
                self.assertTrue(((pars[tag] + 1.0e-10) >= floor).all())
                self.assertTrue(((pars[tag] - 1.0e-10) <= pars.upper).all())
                self.assertEqual(f["trial"], valid.trial.iloc[-1])
                np.testing.assert_allclose(
                    ledger[tag], d.t.complete(f["pred"]), atol=1.0e-7
                )
            residual = (ledger[tag] - ledger.measured) * ledger.weight
            phi = np.sum(residual**2)
            dry = ledger["dry_" + tag]
            self.assertEqual(dry.sum(), verified.loc[tag, "dry"])
            self.assertAlmostEqual(
                residual[dry].pow(2).sum(), verified.loc[tag, "dry_phi"], places=6
            )
            self.assertAlmostEqual(verified.loc[tag, "phi"], phi, places=5)
            self.assertAlmostEqual(scores.loc["all", tag + "_phi"], phi, places=5)
            self.assertLess(phi, verified.loc["start", "phi"])

    def test_later(self):
        o = pd.read_csv("later_heads.csv")[SITES].to_numpy()[:52]
        a = table("hindcast")
        self.assertEqual(np.isfinite(o).sum(), 187)
        with np.load(OUT / "baseline_replay.npz") as f:
            self.assertEqual(len(f["differences"]), 69)
            self.assertLess(abs(f["differences"]).max(), 1e-4)
        for tag in ("baseline", "start", *CASES):
            with np.load(OUT / f"{tag}_100.npz") as f:
                e = f["means"] - o
                self.assertEqual(len(f["trace"]), 364)
                self.assertLess(f["trace"][:, 3].max(), 1.0e-8)
                self.assertLess(abs(f["flux"][:, -1]).max(), 0.5)
                v = a[(a.model == tag) & (a.site == "all")].iloc[0]
                self.assertAlmostEqual(np.nanmean(e**2) ** 0.5, v.rmse_m, places=7)

    def test_multistart(self):
        from blank_optimize import selected
        from blank_screen import COUNT, draws

        d = self.d
        screen = table("screen").sort_values("draw").reset_index(drop=True)
        starts = table("starts")
        self.assertEqual(len(screen), COUNT)
        np.testing.assert_array_equal(screen.draw, np.arange(COUNT))
        np.testing.assert_array_equal(starts.draw, screen.draw)
        self.assertLess(screen.max_error.max(), 1.01e-7)
        self.assertLess(screen.max_closure.max(), 0.5)
        with np.load(OUT / "screen.npz") as a:
            z = a["z"]
            v = a["pred"]
        np.testing.assert_allclose(z, draws(d), atol=1e-10)
        self.assertTrue((z >= d.lower).all() and (z <= d.upper).all())
        self.assertEqual(len(np.unique(z, axis=0)), 100)
        np.testing.assert_allclose(
            starts[d.names], np.stack([physical(d, w) for w in z]), rtol=1e-9
        )
        mask = d.t.t.nper.to_numpy()[None, :] <= screen.weeks.to_numpy()[:, None]
        np.testing.assert_array_equal(mask, np.isfinite(v))
        weighted_residuals = d.t.w[None, :] * (v - d.t.y[None, :])
        bound = np.nansum(weighted_residuals**2, axis=1) + np.sum(
            (z @ d.L.T) ** 2, axis=1
        )
        np.testing.assert_allclose(screen.minimum_loss, bound, rtol=1e-9)
        complete = screen.weeks == 258
        self.assertTrue(screen.loss[~complete].isna().all())
        np.testing.assert_allclose(screen.loss[complete], bound[complete], rtol=1e-9)
        indices = np.argsort(bound)[:3]
        self.assertTrue(complete.iloc[indices].all())
        self.assertTrue((bound[~complete] > bound[indices[-1]]).all())
        np.testing.assert_array_equal(screen.selected_rank.iloc[indices], [1, 2, 3])
        path = table("trial_controls")
        fits = table("trials")
        for draw, case in zip(indices, RANDOM, strict=True):
            i0, score = selected(case)
            np.testing.assert_array_equal(z[draw], i0)
            first = path[path.case == case].iloc[0]
            np.testing.assert_allclose(
                first[d.names].to_numpy(float), physical(d, i0), rtol=1e-9
            )
            np.testing.assert_allclose(
                fits[fits.case == case].loss.iloc[0], score, rtol=1e-3
            )

    def test_comparisons(self):
        ledger = table("observations")
        changed = table("dry_changes")
        for tag in RANDOM:
            mask = ledger.dry_standard != ledger["dry_" + tag]
            rows = changed[changed.model == tag]
            self.assertEqual(mask.sum(), rows.rows.sum())
            for key, col in (("standard", "uniform_phi"), (tag, "selected_phi")):
                phi = (
                    (
                        (ledger.loc[mask, key] - ledger.measured[mask])
                        * ledger.weight[mask]
                    )
                    ** 2
                ).sum()
                self.assertAlmostEqual(phi, rows[col].sum(), places=6)
        later = table("hindcast").query('site=="all"').set_index("model").rmse_m
        scores = table("paired_later")
        self.assertEqual(len(scores), 45)
        for row in scores.itertuples():
            self.assertAlmostEqual(
                row.difference_m, later[row.model] - later[row.reference], places=8
            )
            self.assertLessEqual(row.p10_m, row.p90_m)
            self.assertLessEqual(0, row.fraction_lower_rmse)
            self.assertLessEqual(row.fraction_lower_rmse, 1)
        draws = table("peak_drawdown_mm").set_index("model")
        weekly = table("pumping").groupby("model")[draws.columns].max()
        np.testing.assert_allclose(draws, weekly.loc[draws.index])

    def test_pumping(self):
        frame = table("pumping")
        for tag in CASES:
            a = frame[frame.model == tag]
            with (
                np.load(OUT / f"{tag}_100.npz") as f,
                np.load(OUT / f"{tag}_120.npz") as g,
            ):
                self.assertEqual(len(g["trace"]), 364)
                self.assertLess(g["trace"][:, 3].max(), 1.01e-8)
                self.assertLess(abs(g["flux"][:, -1]).max(), 0.5)
                for i, key in enumerate(SITES):
                    np.testing.assert_allclose(
                        a[key + "_drop_mm"],
                        1000 * (f["means"][:, i] - g["means"][:, i]),
                        atol=1e-8,
                    )
                self.assertGreater(a.extra_pumping_l_s.mean(), 0)
                np.testing.assert_allclose(
                    a.extra_pumping_l_s + a.closure_l_s,
                    a.extra_lake_inflow_l_s
                    + a.release_from_storage_l_s
                    + a.stream_depletion_l_s,
                    atol=1e-7,
                )

    def test_mf6(self):
        verification = table("verification").set_index("model")
        for tag in ("start", *CASES):
            with np.load(OUT / f"{tag}_mf6.npz") as f:
                self.assertEqual(f["monitor_delta"].shape, (1807, 5))
                self.assertLess(np.sqrt(np.mean(f["monitor_delta"] ** 2)), 0.002)
                self.assertLess(f["final_rms"], 0.002)
                self.assertLess(f["reach_check"], 1e-5)
                self.assertEqual(len(f["water_balance_pct"]), 1807)
                self.assertLess(abs(f["water_balance_pct"]).max(), 0.01)
                value = metrics(self.t, f["pred"])["phi"]
                self.assertAlmostEqual(
                    value, verification.loc[tag, "mf6_phi"], places=5
                )
                self.assertLess(abs(value / verification.loc[tag, "phi"] - 1.0), 1e-3)


if __name__ == "__main__":
    unittest.main()
