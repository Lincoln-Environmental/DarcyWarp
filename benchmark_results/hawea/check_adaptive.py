"""Verify the adaptive continuation from the published arrays without solver caches."""

import unittest

import numpy as np
import pandas as pd

from adaptive_centre import OUT
from adaptive_collect import original
from adaptive_rml import INITIAL, LIMIT, radius_update
from assess_audit import observed
from blank_fit import Design
from blank_results import physical
from blank_run import domain
from joint_run import SITES
from twin_collect import RUNS, array, offset, split
from twin_rml import N, anchored, innovations
from twin_sensitivity import LABELS, TOL, WEEKS

close = np.testing.assert_allclose


def csv(name):
    return pd.read_csv(OUT / (name + ".csv"))


class CheckAdaptive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Design(domain(False))
        cls.t = cls.d.t
        cls.w = cls.t.w / cls.d.unit
        cls.R = cls.d.L / cls.d.unit
        cls.a = array("ensemble", OUT)
        cls.b = array("trials", OUT)
        cls.old = original(N)
        cls.people = csv("members")
        cls.log = csv("trials")
        cls.obs = observed().iloc[:WEEKS].to_numpy()

    def loss(self, x, y, i):
        r = (y - self.t.y) * self.w - self.old["noise"][i]
        p = x @ self.R.T - self.old["prior"][i]
        return (r * r).sum(axis=-1) + (p * p).sum(axis=-1)

    def test_inputs_and_common_seeds(self):
        self.assertEqual(
            (self.d.n, self.t.number, self.d.edge.sum(), np.sum(self.t.w > 0)),
            (134, 1609, 62180, 1574),
        )
        self.assertEqual(len(self.people), 2 * N)
        self.assertListEqual(list(self.a["scenarios"]), list(RUNS))
        for k in ("draw", "member", "prior", "noise", "shifts"):
            np.testing.assert_array_equal(self.a[k], self.old[k])
        for i in range(N):
            for key, expected in zip(
                ("prior", "noise", "shifts"), innovations(self.d, i), strict=True
            ):
                np.testing.assert_array_equal(self.a[key][i], expected)
                np.testing.assert_array_equal(self.a[key][i + N], expected)

    def test_centres(self):
        baseline = array("ensemble")
        for k in LABELS:
            j = array(f"centre_{k}", OUT)
            c = array(f"direction_{k}", OUT)
            close(j["z"], baseline["z"][baseline["draw"] == k].mean(0))
            close(c["z"], j["z"])
            ref = j["Q"].T @ (self.t.w[:, None] * j["J"])
            self.assertLess(np.linalg.norm(ref - j["adj"]) / np.linalg.norm(ref), 1.e-7)
            fd = (c["plus"] - c["minus"]) / (2 * c["step"])
            rel = np.linalg.norm(self.t.w * (fd - j["J"] @ c["v"])) / np.linalg.norm(self.t.w * fd)
            self.assertLess(rel, 2.e-4)

    def test_member_gradients(self):
        for draw in LABELS:
            a = array(f"gradient_{draw}", OUT)
            i = np.flatnonzero(self.a["draw"] == draw)[0]
            r = self.log[(self.log.draw == draw) & (self.log.member == 0)]
            trial = r.iloc[int(a["trial"]) - 1]
            k = int(trial.origin_trial)
            x = self.old["z"][i] if k == 0 else self.b["z"][r.index[k - 1]]
            close(a["z"], x)
            scores = [
                self.loss(x + sign * a["step"] * a["v"], a[name], i)
                for name, sign in [("plus", 1), ("minus", -1)]
            ]
            numeric = (scores[0] - scores[1]) / (2 * a["step"])
            direct = 2 * self.b["half_gradient"][trial.name] @ a["v"]
            close(direct, a["adjoint"])
            self.assertLess(abs(direct - numeric) / max(1., abs(numeric)), .001)

    def test_trial_outputs(self):
        self.assertTrue(self.people.attempts.between(1, LIMIT).all())
        self.assertEqual(len(self.log), self.people.attempts.sum())
        x = self.b["z"]
        self.assertTrue(np.all((x >= self.d.lower - 1.e-9) & (x <= self.d.upper + 1.e-9)))
        for draw in LABELS:
            j = array(f"jac_{draw}")
            for i in self.log.index[self.log.draw == draw]:
                y = anchored(self.t, self.b["raw"][i], j["weekly"], j["fine"])
                close(self.b["pred"][i], y)
        close(np.sum(((self.b["pred"] - self.t.y) * self.t.w)**2, axis=1), self.log.phi)
        close(np.sum((x @ self.d.L.T)**2, axis=1), self.log.penalty)
        close(csv("parameters")[self.d.names], np.stack([physical(self.d, z) for z in self.a["z"]]))

    def test_acceptance_and_radii(self):
        for i, m in self.people.iterrows():
            frame = self.log[(self.log.draw == m.draw) & (self.log.member == m.member)]
            self.assertEqual(len(frame), m.attempts)
            z, y = self.old["z"][i], self.old["pred"][i]
            cost = self.loss(z, y, i)
            close(cost, m.old_loss)
            radius = INITIAL
            choice = 0
            for row in frame.itertuples():
                j = row.Index
                q = self.b["z"][j]
                u = self.b["pred"][j]
                close(row.radius, radius)
                close(row.step_norm, np.linalg.norm(self.R @ (q - z)))
                self.assertLessEqual(row.step_norm, row.radius + 1.e-7)
                self.assertEqual(row.origin_trial, choice)
                close(row.before, cost)
                p = self.b["projection"][j]
                r = self.w * (y - self.t.y) - self.a["noise"][i]
                prior = self.R @ q - self.a["prior"][i]
                predicted = cost - np.sum((r + p)**2) - prior @ prior
                close(predicted, row.predicted_gain, atol=1.e-7)
                trial_loss = self.loss(q, u, i)
                close(row.loss, trial_loss)
                ratio = (cost - trial_loss) / predicted
                close(row.ratio, ratio, atol=1.e-6)
                self.assertEqual(row.accepted, trial_loss < cost)
                radius = radius_update(row.radius, row.ratio, row.step_norm)
                if row.accepted:
                    z, y, cost, choice = q, u, trial_loss, row.trial
            close(cost, min(m.old_loss, frame.loss.min()))
            close(cost, m.loss)
            self.assertEqual(choice, m.choice)
            close(z, self.a["z"][i])
            close(y, self.a["pred"][i])
            self.assertEqual(m.accepted, frame.accepted.sum())
            self.assertEqual(m["index"], frame.index[choice - 1] if choice else -1)

    def test_physical_diagnostics(self):
        after = self.log[self.log.trial > 1]
        self.assertTrue((after.directions > 0).all())
        self.assertLess(after.gradient_error.max(), 1.e-7)
        self.assertLess(after.adjoint_linear_error.max(), 1.e-8)
        self.assertLessEqual(after.adjoint_replay_m.max(), TOL * 1.01)
        checks = csv("forecast_checks")
        self.assertEqual(len(checks), 8 * N)
        for frame, steps in [(self.log, 259), (checks, 52)]:
            self.assertTrue((frame.steps == steps).all())
            self.assertLess(frame.max_normalised_residual_m.max(), 1.001 * TOL)
            self.assertLess(frame.max_closure_m3_day.max(), .1)
        for field in ("raw_flux", "flux"):
            q = self.a[field]
            self.assertEqual(q.shape, (2 * N, 4, 52, 12))
            self.assertTrue(np.isfinite(q).all())
            total = q[...,0] + q[...,1] - q[...,2] + q[...,3] - q[...,4] + q[...,5:11].sum(-1)
            close(total, q[...,-1], atol=1.e-6)
            close(q[:,::2,:,:2], q[:,1::2,:,:2], atol=1.e-6)

    def test_forecasts_and_resolution(self):
        self.assertEqual(self.a["levels"].shape, (2 * N, 4, 52, 5))
        for k in LABELS:
            dh, dq = offset(k)
            ix = self.a["draw"] == k
            close(self.a["levels"][ix], self.a["raw_levels"][ix] + dh)
            close(self.a["flux"][ix], self.a["raw_flux"][ix] + dq)
            f = array(f"fine_{k}", OUT)
            close(f["z"], self.a["z"][ix][0])
            self.assertEqual(len(f["trace"]), 1807)
            self.assertEqual(f["future_trace"].shape[:2], (4, 364))
            self.assertLessEqual(f["future_trace"][...,3].max(), 1.001 * TOL)
            for key, j in [("parameters", 0), ("inputs", 2)]:
                q = csv("fidelity")
                r = q[(q.draw == k) & (q.source == key) & (q.resolution == "anchored")].iloc[0]
                delta = 1000 * (self.a["levels"][ix][0] - f["levels"])
                close(abs(delta[j] - delta[j+1]).max(), r.max_abs_drawdown_error_mm)
                diff = (self.a["flux"][ix][0] - f["flux"]) / 86.4
                close((diff[j+1,:,5:11] - diff[j,:,5:11]).sum(1).mean(), r.mean_depletion_error_lps)

    def test_levels_and_coverage(self):
        a = csv("scores")
        x = csv("weekly_heads")
        self.assertEqual(np.isfinite(self.obs).sum(), 187)
        for key, ix in split(self.a["draw"]):
            for mode, j in [("parameters", 0), ("inputs", 2), ("sigma", 2), ("residuals", 2)]:
                row = a[(a.group == key) & (a.site == "all") & (a.source == mode)].iloc[0]
                self.assertEqual(row.n, 187)
                levels = self.a["levels"][ix, j]
                points = x[(x.group == key) & (x.source == mode)].sort_values(["week_ending", "site"])
                close(points["mean"].to_numpy(), levels.mean(0).ravel())
                close(points.measured.to_numpy(), self.obs.ravel(), equal_nan=True)
                close(row.rmse_m, np.sqrt(np.nanmean((levels.mean(0) - self.obs)**2)))
                close(row.bias_m, np.nanmean(levels.mean(0) - self.obs))
                self.assertEqual(row.inside, points.measured.between(points.low80, points.high80).sum())
                close(row.coverage80, row.inside / row.n)
                if mode in ("parameters", "inputs"):
                    close(np.quantile(levels,[.1,.9],axis=0).reshape(2,-1), points[["low80","high80"]].to_numpy().T)
                self.assertGreater(row.crps_m, 0)
        hist = csv("historical_errors")
        self.assertEqual(len(hist), 276)

    def test_impact_contrasts(self):
        table = csv("pumping_change")
        for key, ix in split(self.a["draw"]):
            for source, j in [("parameters", 0), ("inputs", 2)]:
                tab = table[(table.group == key) & (table.source == source)].set_index("metric")
                for typ, data in [("old", self.old), ("new", self.a)]:
                    rates = (data["flux"][ix,j+1] - data["flux"][ix,j]) / 86.4
                    depletion = rates[:,:,5:11].sum(-1).mean(1)
                    close(rates[:,:,2].mean(1), depletion+rates[:,:,3].mean(1)-rates[:,:,4].mean(1), atol=.002)
                    response = 1000 * (data["levels"][ix,j] - data["levels"][ix,j+1]).max(1)
                    for name, val in [("mean_depletion_lps", depletion)] + [
                        ("peak_" + s + "_mm", response[:,i]) for i,s in enumerate(SITES)
                    ]:
                        cols = [typ+"_q10", typ+"_median", typ+"_q90"]
                        close(np.quantile(val, [.1,.5,.9]), tab.loc[name,cols].to_numpy(dtype=float))
                        close(val.std(ddof=1), tab.loc[name,typ+"_sd"], atol=1.e-10)

    def test_points(self):
        table = csv("points")
        self.assertEqual(len(table), 4)
        for draw in LABELS:
            point = array(f"point_{draw}", OUT)
            row = table[(table.draw==draw) & (table.method=="continued")].iloc[0]
            close(row.penalised, min(point["old_loss"][0], point["loss"].min()) * self.d.unit**2)
            self.assertEqual(row.accepted, point["accepted"].sum())

    def test_reconstruct_modes(self):
        x, q = self.a["levels"], self.a["flux"]
        for key, actual in [
            ("heads", x[:,2]),
            ("drawdown", 1000*(x[:,2]-x[:,3])),
            ("depletion", (q[:,3,:,5:11]-q[:,2,:,5:11]).sum(-1)/86.4),
        ]:
            a = array(key+"_modes", OUT)
            close(actual.reshape(len(x),-1), a["mean"]+a["scores"]@a["load"].T, atol=1.e-6)
            close(np.linalg.norm(a["load"],axis=1), a["sd"], atol=1.e-7)


if __name__ == "__main__":
    unittest.main()
