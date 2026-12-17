"""Targeted checks for the 100 m inverse benchmark."""

from types import SimpleNamespace

import numpy as np

from benchmark_results.canterbury_hybrid.explore import novel
from benchmark_results.canterbury_hybrid.fields import Cells, Pilots, split
from benchmark_results.canterbury_hybrid.hydraulics import case_data, study
from benchmark_results.canterbury_hybrid.optimise import adaptive_weight, aggregate


def test_spatial_projection_and_interpolation(subtests):
    with subtests.test("spatial_holdout"):
        _check_spatial_holdout()
    with subtests.test("graph_and_projection"):
        _check_graph_and_projection()
    for kind in ["original", "fine", "cells"]:
        with subtests.test("interpolation_transpose", kind=kind):
            _check_interpolation_transpose(kind)


def _check_spatial_holdout():
    c = case_data()
    _, xy, _, _, test = split(c)
    assert (test.sum(), len(test)) == (365, 1826)
    assert not set(map(tuple, xy[test] // 50)).intersection(map(tuple, xy[~test] // 50))
    c.obs_df.loc[:, "gwl"] += 180.0
    np.testing.assert_array_equal(split(c)[-1], test)


def _check_graph_and_projection():
    m = Pilots(case_data(), "fine")
    assert m.n == 1012
    x = m.start("tilt")
    grid = np.zeros(m.mask.shape)
    grid[m.mask] = x
    value = study._regularisation(
        log_t=grid, pilot_active=m.mask, sigma=0.2, weight=1.0
    )
    reg, g = m.penalty(x)
    np.testing.assert_allclose(reg, value)
    group, bounds = aggregate(m.positions, 120, x, m.bounds)
    for i in range(2):
        z = x + bounds[group, i]
        assert z.min() >= 2.0 - 1.0e-12 and z.max() <= 4.0 + 1.0e-12
    assert not novel(x, [x + 0.001], 0.01) and novel(x + 0.04, [x], 0.01)
    assert adaptive_weight(1.0, 1.0e4) < adaptive_weight(30.0, 1.0e4) < 1.0
    np.testing.assert_allclose(g @ x, 2 * value)


def _check_interpolation_transpose(kind):
    c = SimpleNamespace(active=np.ones((64, 96), int))
    c.active[:20, :20] = 0
    m = Cells(c) if kind == "cells" else Pilots(c, kind)
    rng = np.random.default_rng(2)
    x = m.start("flat") + 0.04 * rng.normal(size=m.n)
    v = rng.normal(size=m.n)
    w = rng.normal(size=int(c.active.sum()))
    m.field(x)
    right = v @ m.vjp(w)
    np.testing.assert_allclose(m.jvp(v) @ w, right, rtol=1.0e-10)
    fd = (m.field(x + 1.0e-6 * v) - m.field(x - 1.0e-6 * v)) @ w / 2.0e-6
    np.testing.assert_allclose(fd, right, rtol=1.0e-6)


def test_prediction_and_draw_budget(subtests):
    with subtests.test("prediction_distribution"):
        _check_prediction_distribution()
    with subtests.test("probe_uses_original_cost_and_charges_budget"):
        _check_probe_uses_original_cost_and_charges_budget()
    with subtests.test("saved_budgets_and_paired_draws"):
        _check_saved_budgets_and_paired_draws()


def _check_prediction_distribution():
    from benchmark_results.canterbury_hybrid.score import forecast

    x = np.ones((16, 5))
    s = forecast(x, x[0], np.ones(5))
    np.testing.assert_allclose(s["crps"], (np.sqrt(2) - 1) / np.sqrt(np.pi))
    np.testing.assert_allclose(s["width"], 2.563103131, atol=1.0e-7)
    assert s["latent_crps"] == 0 and s["coverage"] == 1


def _check_probe_uses_original_cost_and_charges_budget():
    from benchmark_results.canterbury_hybrid.explore import probe
    from benchmark_results.canterbury_hybrid.optimise import Limits, Run

    class Quadratic:
        def __init__(self):
            self.flow = SimpleNamespace(
                counts={"forward": 0, "adjoint": 0, "tangent": 0}, seconds=0.0
            )
            self.map = SimpleNamespace(n=2, bounds=(2.0, 4.0))

        def evaluate(self, x, weight=1.0, gradient=True):
            self.pred = x.copy()
            self.flow.counts["forward"] += 1
            self.flow.counts["adjoint"] += int(gradient)
            cost = np.sum((x - 3.0) ** 2)
            self.stats = {"phi": cost}
            return weight * cost, 2 * weight * (x - 3.0)

    run = Run(Quadratic(), Limits(pairs=4))
    probe(run, np.array([2.3, 3.2]), "positive")
    probe(run, np.array([2.0, 4.0]), "negative")
    run.stage(run.best[1], 4, "full")
    assert run.used() == 4 and run.best[0] < run.rows[0]["phi"]
    assert run.clock()["forward"] == 5 and run.clock()["adjoint"] == 3
    converged = Run(Quadratic())
    z = converged.optimise(np.array([2.3, 3.2]), "baseline")
    np.testing.assert_allclose(z, [3.0, 3.0], atol=1.0e-10, rtol=0.0)


def _check_saved_budgets_and_paired_draws():
    import pandas as pd

    from benchmark_results.canterbury_hybrid.hydraulics import ROOT

    folder = ROOT / "results"
    cal = pd.read_csv(folder / "calibration.csv")
    matched = cal[cal.budget == "120 solves"]
    count = matched[["forward", "tangent", "adjoint"]].sum(axis=1)
    assert len(matched) == 22 and (count == 120).all()
    assert cal.max_imbalance.max() < 1.0e-7 and cal.max_rms.max() < 1.0e-5
    with (
        np.load(folder / "original_rml_local.npz") as a,
        np.load(folder / "original_rml_hybrid.npz") as b,
        np.load(folder / "original_ies.npz") as ies,
    ):
        np.testing.assert_array_equal(a["prior"], b["prior"])
        np.testing.assert_array_equal(a["targets"], b["targets"])
        np.testing.assert_allclose(a["prior"], ies["x"][ies["indices"][0]], atol=1.0e-8)
        assert a["targets"].shape == (16, 1461)
    uq = pd.read_csv(folder / "uncertainty.csv")
    assert (uq.max_imbalance < 1.0e-7).all() and (uq.max_rms < 1.0e-5).all()
    rml = uq[uq.method.str.contains("rml")].groupby("method").tail(1)
    assert (rml[["forward", "tangent", "adjoint"]].sum(axis=1) == 531).all()
