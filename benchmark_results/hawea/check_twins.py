"""Verify the Hāwea paired uncertainty study from its published arrays only."""

import unittest

import numpy as np
import pandas as pd

from assess_audit import observed
from blank_fit import Design
from blank_results import physical
from blank_run import domain
from joint_run import SITES
from twin_collect import RUNS, array, offset, split
from twin_rml import N, anchored, innovations
from twin_sensitivity import LABELS, OUT, SOURCE, TOL, WEEKS

close = np.testing.assert_allclose


def table(key):
    return pd.read_csv(OUT / (key + ".csv"))


class CheckTwins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Design(domain(False))
        cls.t = cls.d.t
        cls.a = array("ensemble")
        cls.b = array("trials")
        cls.members = table("members")
        cls.trials = table("trials")
        cls.jac = {k: array(f"jac_{k}") for k in LABELS}
        cls.truth = observed().iloc[:WEEKS]

    def test_design_and_checked_gradients(self):
        t = self.t
        self.assertEqual(
            (self.d.n, len(t.h), int((t.w > 0).sum()), self.d.edge.sum()),
            (134, 1603, 1574, 62180),
        )
        for k, label in LABELS.items():
            j = self.jac[k]
            with np.load(SOURCE / f"{label}.npz") as f:
                close(j["z"], f["z"])
                close(j["fine"], f["pred"])
            self.assertEqual(j["J"].shape, (1609, 134))
            self.assertEqual(j["Q"].shape, (1609, 44))
            ref = j["Q"].T @ (t.w[:, None] * j["J"])
            self.assertLess(np.linalg.norm(j["adj"] - ref) / np.linalg.norm(ref), 1e-7)
            test = array(f"test_{k}")
            fd = (test["plus"] - test["minus"]) / (2 * test["step"])
            relative = np.linalg.norm(t.w * (j["J"] @ test["v"] - fd)) / np.linalg.norm(
                t.w * fd
            )
            self.assertLess(relative, 2.0e-4)
            close(relative, test["relative"], atol=1e-10)

    def test_reproducible_pairs(self):
        a = self.a
        self.assertEqual(len(self.members), 2 * N)
        self.assertListEqual(a["scenarios"].tolist(), list(RUNS))
        np.testing.assert_array_equal(a["draw"], np.repeat(list(LABELS), N))
        np.testing.assert_array_equal(a["member"], np.tile(np.arange(N), 2))
        for i in range(N):
            for v, k in zip(
                innovations(self.d, i), ["prior", "noise", "shifts"], strict=True
            ):
                close(v, a[k][i])
                close(v, a[k][N + i])
        self.assertTrue((a["noise"][:, self.t.w == 0] == 0).all())

    def test_predictive_derivatives(self):
        comparison = table("linear_spread")
        self.assertEqual(len(comparison), 2 * (2 + len(SITES)))
        for k in LABELS:
            f = array(f"linear_{k}")
            v = array(f"test_{k}")["v"]
            for name in ["heads", "drop", "net"]:
                num = f[name + "_fd"]
                rel = np.linalg.norm(num - f[name] @ v) / np.linalg.norm(num)
                close(rel, f[name + "_relative"], atol=1e-10)
                self.assertLess(rel, 0.01)
            frame = comparison[comparison.draw == k].set_index("metric")
            use = self.a["draw"] == k
            q = self.a["flux"][use, :2, :, 5:11]
            sd = ((q[:, 1] - q[:, 0]).sum(2).mean(1) / 86.4).std(ddof=1)
            close(sd, frame.loc["mean_depletion_lps", "nonlinear_sample_sd"])
            self.assertTrue((frame.prior_sd >= frame.linear_unbounded_sd).all())
            self.assertTrue((frame.projected_sample_sd > 0).all())

    def test_linear_comparators(self):
        d, a = self.d, self.a
        z = array("linear_steps")
        w = self.t.w / d.unit
        R = d.L / d.unit
        for k in LABELS:
            j = self.jac[k]
            G = w[:, None] * j["J"]
            use = a["draw"] == k
            for typ in ("unbounded", "bounded"):
                x = z[typ][use]
                r = w * (j["fine"] - self.t.y) - a["noise"][use] + (x - j["z"]) @ G.T
                g = r @ G + (x @ R.T - a["prior"][use]) @ R
                if typ == "bounded":
                    self.assertTrue(
                        (x >= d.lower - 1e-9).all() and (x <= d.upper + 1e-9).all()
                    )
                    # Gradient signs at binding upper and lower bounds.
                    g = np.where(x <= d.lower + 1e-9, np.minimum(g, 0.0), g)
                    g = np.where(x >= d.upper - 1e-9, np.maximum(g, 0.0), g)
                self.assertLess(abs(g).max(), 1e-5)
                sd = (x @ array(f"linear_{k}")["net"].mean(0)).std(ddof=1)
                v = table("linear_spread")
                col = (
                    "linear_same_seeds_sd"
                    if typ == "unbounded"
                    else "linear_bounded_sd"
                )
                close(
                    sd,
                    v.loc[(v.draw == k) & (v.metric == "mean_depletion_lps"), col].iloc[
                        0
                    ],
                )

    def test_parameter_bounds_and_physical_units(self):
        d = self.d
        z = self.b["z"]
        self.assertTrue(np.all((z <= d.upper + 1e-10) & (z >= d.lower - 1e-10)))
        close(self.a["z"], z[self.members["index"]])
        p = table("parameters")
        close(
            p[d.names].to_numpy(), np.stack([physical(d, row) for row in self.a["z"]])
        )
        close(self.members.recharge_factor, p.recharge)
        self.assertTrue((p.recharge.between(0.50 - 1e-10, 1.20 + 1e-10)).all())

    def test_nonlinear_acceptance(self):
        d, t = self.d, self.t
        for i, row in self.members.iterrows():
            ix = (self.trials.draw == row.draw) & (self.trials.member == row.member)
            group = self.trials[ix]
            j = self.jac[int(row.draw)]
            self.assertEqual(len(group), row.attempts)

            def loss(z, y, i=i):
                return np.sum(
                    ((y - t.y) * t.w / d.unit - self.a["noise"][i]) ** 2, axis=-1
                ) + np.sum((z @ d.L.T / d.unit - self.a["prior"][i]) ** 2, axis=-1)

            predictions = self.b["pred"][ix]
            loss_v = loss(self.b["z"][ix], predictions)
            close(loss_v, group.randomised_loss)
            close(loss(j["z"], j["fine"]), row.centre_loss)
            close(loss_v[0], row.initial_loss)
            close(loss_v.min(), row.final_loss)
            self.assertLess(row.final_loss, row.centre_loss)
            self.assertEqual(group.chosen.sum(), 1)
            self.assertEqual(group.index[np.argmin(loss_v)], row["index"])
            close(np.sum(((predictions - t.y) * t.w) ** 2, axis=1), group.phi)
            for raw, y in zip(self.b["raw"][ix], predictions, strict=True):
                close(anchored(t, raw, j["weekly"], j["fine"]), y)

    def test_wet_dry_and_repeated_values(self):
        n = len(self.t.h)
        y = self.b["pred"][:, :n]
        dry = y == self.t.dry
        close(dry.sum(1), self.trials.dry)
        prior = np.stack(
            [self.jac[k]["fine"][:n] == self.t.dry for k in self.members.draw]
        )
        selected = dry[self.members["index"]]
        close((selected & ~prior).sum(1), self.members.wet_to_dry)
        close((~selected & prior).sum(1), self.members.dry_to_wet)
        audit = table("survey_audit")
        for draw in LABELS:
            frame = audit[
                (audit.model == f"members_{draw}")
                & audit.site.isin(["h_g40_0008", "h_g40_0013"])
            ]
            self.assertEqual(len(frame), 3)
            self.assertEqual(frame.rows.sum(), 16)
            self.assertEqual(frame.loc[frame.site == "h_g40_0013", "j"].nunique(), 2)
            row = table("survey_effect").set_index("model").loc[f"members_{draw}"]
            close(row.two_bores_phi, frame.mean_phi.sum())
            close(
                row.mean_phi, self.members.loc[self.members.draw == draw, "phi"].mean()
            )

    def test_budget_and_convergence(self):
        plan = table("forecast_checks")
        self.assertEqual(len(plan), 8 * N)
        for frame, n in [(self.trials, 259), (plan, 52)]:
            self.assertTrue((frame.steps == n).all())
            self.assertLessEqual(frame.max_normalised_residual_m.max(), TOL * 1.0001)
            self.assertLess(frame.max_closure_m3_day.max(), 0.1)
        for key in ["raw_flux", "flux"]:
            q = self.a[key]
            self.assertTrue(np.isfinite(q).all())
            self.assertEqual(q.shape, (2 * N, 4, WEEKS, 12))
            close(
                q[..., 0]
                + q[..., 1]
                - q[..., 2]
                + q[..., 3]
                - q[..., 4]
                + q[..., 5:11].sum(-1),
                q[..., -1],
                atol=1e-6,
            )
            close(q[:, ::2, :, :2], q[:, 1::2, :, :2], atol=1e-6)
            self.assertTrue(((q[:, 1::2, :, 2] - q[:, ::2, :, 2]).mean(2) > 0).all())
            self.assertTrue((abs(q[..., -1]) < 0.2).all())

    def test_forecast_alignment(self):
        a = self.a
        self.assertEqual(a["levels"].shape, (2 * N, 4, WEEKS, len(SITES)))
        for k in LABELS:
            ix = a["draw"] == k
            dh, dq = offset(k)
            close(a["levels"][ix], a["raw_levels"][ix] + dh)
            close(a["flux"][ix], a["raw_flux"][ix] + dq)
            for field in [dh, dq]:
                close(field[:2], field[2:])

    def test_fine_replay(self):
        tab = table("fidelity")
        self.assertEqual(len(tab), 8)
        for k in LABELS:
            ref = array(f"fine_{k}")
            i = np.flatnonzero(self.a["draw"] == k)[0]
            close(ref["z"], self.a["z"][i])
            self.assertEqual(len(ref["trace"]), 1807)
            self.assertEqual(ref["future_trace"].shape[:2], (4, 364))
            self.assertLess(np.abs(ref["closure"]).max(), 0.1)
            for key in ["trace", "future_trace"]:
                self.assertLessEqual(ref[key][..., 3].max(), TOL * 1.0001)
            for j, src in [(0, "parameters"), (2, "inputs")]:
                row = tab[
                    (tab.draw == k)
                    & (tab.source == src)
                    & (tab.resolution == "anchored")
                ].iloc[0]
                h = (ref["levels"] - self.a["levels"][i]) * 1000
                q = (self.a["flux"][i] - ref["flux"]) / 86.4
                close(row.baseline_rms_mm, np.sqrt((h[j] ** 2).mean()))
                close(row.max_abs_drawdown_error_mm, abs(h[j + 1] - h[j]).max())
                close(
                    row.mean_depletion_error_lps,
                    (q[j + 1, :, 5:11] - q[j, :, 5:11]).sum(1).mean(),
                )

    def test_later_scores(self):
        tab = table("scores")
        pts = table("weekly_heads")
        self.assertEqual(len(pts), 3 * 4 * 5 * 52)
        self.assertEqual(len(tab), 3 * 4 * 6)
        for (origin, source), s in pts.groupby(["group", "source"]):
            h = s.sort_values(["week_ending", "site"])
            truth = h.measured.to_numpy().reshape(-1, 5)
            close(truth, self.truth.to_numpy(), equal_nan=True)
            group = tab[(tab.group == origin) & (tab.source == source)].set_index(
                "site"
            )
            for key in ("all", *SITES):
                part = (h if key == "all" else h[h.site == key]).dropna()
                r = group.loc[key]
                self.assertEqual(len(part), r.n)
                if key == "all":
                    self.assertEqual(r.n, 187)
                e = part["mean"] - part.measured
                close(r.rmse_m, np.sqrt((e**2).mean()))
                close(r.bias_m, e.mean(), atol=1e-8)
                close(r.width_m, (part.high80 - part.low80).mean())
                close(
                    r.coverage80, part.measured.between(part.low80, part.high80).mean()
                )
                self.assertGreater(r.crps_m, 0)

    def test_residual_mixture(self):
        hist = table("historical_errors")
        pts = table("weekly_heads")
        r = pts[(pts.group == "both") & (pts.source == "residuals")]
        self.assertEqual(len(hist), 2 * 138)
        for col, site in enumerate(SITES):
            x = self.a["levels"][:, 2, :, col]
            y = r[r.site == site].sort_values("week_ending")
            close(y["mean"], x.mean(0))
            # Validate all pointwise quantiles and CRPS using spacings of the sorted mixture.
            slices = []
            for k in LABELS:
                residual = hist.loc[hist.draw == k, site].to_numpy()
                group = x[self.a["draw"] == k]
                slices.append(
                    (group.T[:, :, None] + residual - residual.mean()).reshape(
                        WEEKS, -1
                    )
                )
            values = np.sort(np.hstack(slices), axis=1)
            close(
                y[["low80", "high80"]].to_numpy(),
                np.quantile(values, [0.1, 0.9], axis=1).T,
            )
            n = values.shape[1]
            i = np.arange(1, n)
            spread = np.diff(values, axis=1) @ (i * (n - i)) / n**2
            crps = np.abs(values - y.measured.to_numpy()[:, None]).mean(axis=1) - spread
            s = table("scores")
            row = s[
                (s.group == "both") & (s.site == site) & (s.source == "residuals")
            ].iloc[0]
            close(np.nanmean(crps), row.crps_m)

    def test_variance_partition(self):
        v = table("variance")
        close(v.within_m2 + v.between_m2, v.rms_spread_m**2)
        close(v.between_m2, v.rms_centre_gap_m**2 / 4)
        close(v.between_fraction, v.between_m2 / v.rms_spread_m**2)
        m = table("time_resampling")
        self.assertEqual(set(m.block_weeks), {4, 13, 26})
        self.assertTrue(m.fraction_lower.between(0, 1).all())

    def test_impacts(self):
        t = table("member_impacts")
        s = table("impacts")
        for source, j in [("parameters", 0), ("inputs", 2)]:
            frame = t[t.source == source]
            drop = 1000 * (self.a["levels"][:, j] - self.a["levels"][:, j + 1])
            f = (self.a["flux"][:, j + 1] - self.a["flux"][:, j]) / 86.4
            close(frame.mean_depletion_lps, f[:, :, 5:11].sum(2).mean(1))
            close(frame.mean_extra_pump_lps, f[:, :, 2].mean(1))
            close(
                frame.mean_extra_pump_lps,
                frame.mean_depletion_lps
                + frame.mean_lake_lps
                + frame.mean_storage_release_lps,
                atol=0.002,
            )
            for col, site in enumerate(SITES):
                close(frame["peak_" + site + "_mm"], drop[:, :, col].max(1))
            for key, ix in split(self.a["draw"]):
                g = s[(s.group == key) & (s.source == source)]
                for row in g.itertuples():
                    close(
                        [row.q10, row.median, row.q90],
                        np.quantile(frame[row.metric].to_numpy()[ix], [0.1, 0.5, 0.9]),
                    )

    def test_eof_reconstruction(self):
        spectrum = table("spectrum")
        h = self.a["levels"]
        q = self.a["flux"]
        for k, x in [
            ("heads", h[:, 2]),
            ("drawdown", 1000 * (h[:, 2] - h[:, 3])),
            ("depletion", (q[:, 3, :, 5:11] - q[:, 2, :, 5:11]).sum(-1) / 86.4),
        ]:
            a = array(k + "_modes")
            y = a["mean"] + a["scores"] @ a["load"].T
            close(x.reshape(len(x), -1), y, atol=1e-7)
            close(np.linalg.norm(a["load"], axis=1), a["sd"], atol=1e-7)
            s = spectrum[spectrum.output == k]
            close(s.fraction.sum(), 1)
            self.assertLessEqual(len(s), len(x) - 1)


if __name__ == "__main__":
    unittest.main()
