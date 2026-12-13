"""Bayesian consistency checks, independent of PEST++ and repeated regional solves."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from benchmark_results.canterbury_bayes.errors import Errors, marginal
from benchmark_results.canterbury_bayes.fit import innovations
from benchmark_results.canterbury_bayes.model import (
    OUT,
    Field,
    case_data,
    partition,
    split,
)
from benchmark_results.canterbury_bayes.prior import draws
from benchmark_results.canterbury_bayes.score import scores, tile_weights
from benchmark_results.freyberg.sketch import contract


def test_prior_mean_covariance_and_bounded_transform():
    xy = np.array([[0, 0], [1, 2], [3, 4], [4, 0.0]])
    mat = np.array([[0.0, 0.4, 0.6, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.1, 0.4, 0.5]])
    f = Field(mat, xy, 0.25, 0.30, 2.0, 1.0)
    projection = np.eye(4) - 0.25
    np.testing.assert_allclose(
        f.root @ f.root.T, 0.09 * projection @ np.exp(-cdist(xy, xy) / 2.0) @ projection
    )
    z = np.array([0.4, -1.0, 0.1, 0.8, 0.2])
    assert f.linear(z).mean() == pytest.approx(0.1)
    # One regional SD gives unit squared prior norm and a uniform .25 dex pre-transform.
    np.testing.assert_allclose(f.linear(np.eye(5)[0]), 0.25)
    v = np.arange(1.0, 6.0)
    g = np.array([1.0, -1.0, 0.7])
    t = f.apply(z, 1000.0)
    assert np.all((t > 100.0) & (t < 10000.0))
    dx = f.jvp(v)
    assert dx @ g == pytest.approx(v @ f.vjp(g), rel=1.0e-12)
    eps = 1.0e-6
    fd = (f.apply(z + v * eps, 1000.0) - f.apply(z - v * eps, 1000.0)) / (2 * eps)
    np.testing.assert_allclose(fd, dx, rtol=1.0e-8)


def test_linear_rml_covariance_matches_laplace_with_regional_mode():
    jac = np.array([[1.0, -1.0, 0.0], [0.5, 1.0, 0.25]])
    y = np.array([0.3, 2.0])
    covariance = np.linalg.inv(np.eye(3) + jac.T @ jac)
    _, s, b = np.linalg.svd(jac, full_matrices=False)
    root = contract(np.eye(3), s, b)
    np.testing.assert_allclose(root @ root.T, covariance, atol=1.0e-14)
    rng = np.random.default_rng(43)
    z = rng.normal(size=(50000, 3))
    noise = rng.normal(size=(50000, 2))
    optimum = (z + (noise + y) @ jac) @ covariance
    np.testing.assert_allclose(optimum.mean(axis=0), covariance @ jac.T @ y, atol=0.012)
    np.testing.assert_allclose(np.cov(optimum.T), covariance, atol=0.012)


@pytest.mark.parametrize("iid", [False, True])
def test_discrepancy_likelihood_derivative(iid):
    xy = np.array([[0, 0], [0, 0], [1, 3], [2, 4.0]])
    args = (
        cdist(xy, xy),
        np.diag([0.3, 0.2, 0.2, 0.6]),
        np.array([1.0, -3.0, 2.0, 1.0]),
        iid,
    )
    theta = np.array([0.3, 0.2, 0.1])[: 1 if iid else 3]
    g = marginal(theta, *args)[1]
    for i, v in enumerate(np.eye(len(theta))):
        fd = (
            marginal(theta + v * 1.0e-5, *args)[0]
            - marginal(theta - v * 1.0e-5, *args)[0]
        ) / 2.0e-5
        assert fd == pytest.approx(g[i], abs=1.0e-8)


def test_buffer_and_train_only_likelihood(monkeypatch):
    from benchmark_results.canterbury_bayes import errors

    c = case_data()
    _, xy, y, _, _ = split(c)
    used = np.zeros(len(y), bool)
    for fold in range(3):
        train, test, tile = partition(xy, fold)
        assert not used[test].any()
        used |= test
        assert not set(tile[train]).intersection(tile[test])
        assert cKDTree(xy[train]).query(xy[test])[0].min() > 5
        assert np.bincount(tile[test]).max() < 80
        assert 360 < test.sum() < 370
    e = Errors(2)
    assert np.max(np.abs(e.white @ e.cov @ e.white.T - np.eye(train.sum()))) < 1.0e-9

    def modified():
        case = case_data()
        obs = case.obs_df
        hold = {tuple(x) for x in xy[~train]}
        change = [(i, j) in hold for i, j in zip(obs.i, obs.j, strict=True)]
        obs.loc[change, "gwl"] += 1000.0
        obs.loc[change, "std_gwl"] += 99.0
        return case

    monkeypatch.setattr(errors, "case_data", modified)
    alt = Errors(2)
    np.testing.assert_array_equal(e.y, alt.y)
    np.testing.assert_array_equal(e.cov, alt.cov)
    np.testing.assert_allclose(e.residual(y), alt.residual(y), atol=1.0e-10)
    gain, sd = e.conditional(xy[test][:3])
    cross = e.kernel(xy[test][:3], xy[train])
    np.testing.assert_allclose(gain @ e.cov, cross, rtol=1.0e-9)
    np.testing.assert_allclose(
        sd**2, e.spatial**2 + e.nugget**2 - (gain * cross).sum(axis=1)
    )


def test_normal_mixture_and_equal_tile_scoring():
    w = tile_weights(np.array([1, 1, 2]))
    np.testing.assert_allclose(w, [0.25, 0.25, 0.5])
    m = scores(np.zeros((3, 3)), np.array([0.0, 0.0, 2.0]), np.ones(3), w)
    assert m["width"] == pytest.approx(2.56310313)
    assert m["tile_coverage"] == 0.5
    assert m["tile_rmse"] == pytest.approx(np.sqrt(2.0))
    exact = scores(np.zeros((1, 3)), np.zeros(3), np.ones(3), w)
    assert exact["crps"] == pytest.approx((np.sqrt(2.0) - 1.0) / np.sqrt(np.pi))


def test_paired_posterior_and_full_scale_acceptance():
    with np.load(OUT / "prior.npz") as saved:
        priors = saved["z"][1:]
    np.testing.assert_array_equal(priors, draws(64, 1247))
    e = Errors(0)
    sketch = np.load(OUT / "lap0.npz")
    rml = np.load(OUT / "rml0_0.npz")
    df = pd.read_csv(OUT / "rml0.csv")
    first = df.groupby("member").head(1).index[:16]
    initial = sketch["centre"] + contract(priors[:16], sketch["s"], sketch["basis"])
    np.testing.assert_allclose(rml["z"][first], initial, atol=2.0e-13)
    noise = innovations(0, 16, len(e.y))
    for i, k in enumerate(first):
        resid = e.residual(rml["pred"][k]) - noise[i]
        value = 0.5 * (resid @ resid + np.sum((rml["z"][k] - priors[i]) ** 2))
        assert value == pytest.approx(df.loss[k], rel=1.0e-10)
    ies = np.load(OUT / "ies0_16.npz")
    np.testing.assert_allclose(ies["z"][ies["indices"][0]], priors[:16], atol=1.0e-10)
    for path in OUT.glob("*.csv"):
        frame = pd.read_csv(path)
        if "imbalance" in frame:
            assert (frame.imbalance < 1.0e-7).all()
            assert (frame.residual_rms < 1.0e-5).all()
            np.testing.assert_allclose(
                frame.gaining - frame.losing, frame.river, atol=5.0e-5
            )
    for stage in ("linked", "joint"):
        check = json.loads((OUT / f"check_{stage}.json").read_text())
        assert check["transpose"] < 1.0e-6
        for key in ("joint", "robust", "t", "r", "c"):
            if key in check:
                assert check[key]["error"] < 1.0e-5


def test_ensemble_prefixes_and_charged_costs():
    from benchmark_results.canterbury_bayes.score import archive, pooled

    predictions = pd.read_csv(OUT / "predictions.csv")
    prior = np.load(OUT / "prior.npz")["pred"][1:]
    for n in (16, 32, 64):
        stem = f"ies0_{n}"
        frame, _, pred = archive(stem)
        indices = np.load(OUT / f"{stem}.npz")["indices"]
        table = pd.read_csv(OUT / f"{stem}_accepted.csv")
        np.testing.assert_array_equal(pred[indices[0]], prior[:n])
        assert (indices < table.runs.to_numpy()[:, None]).all()
        np.testing.assert_array_equal(frame.forward, np.arange(1, len(frame) + 1))
        scores = predictions[(predictions.fold == 0) & (predictions.n == n)]
        rml = scores[scores.method == "RML"]
        np.testing.assert_array_equal(rml.forward, 16 + 24 + 1 + n * rml.step)
        np.testing.assert_array_equal(rml.adjoint, 24 + 24 + n * rml.step)
        np.testing.assert_array_equal(rml.tangent, 21)
        np.testing.assert_array_equal(
            scores[scores.method == "IES"].forward, table.runs
        )
    budget = pd.read_csv(OUT / "budgets.csv")
    assert (budget.wall <= budget.ceiling).all()
    assert (predictions.numerical <= predictions.wall).all()
    result = pooled(predictions)
    summary = pd.read_csv(OUT / "pooled.csv")
    pd.testing.assert_frame_equal(
        result, summary, check_dtype=False, rtol=1.0e-8, atol=1.0e-8
    )
