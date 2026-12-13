"""Unit tests independent of the native executable and measured timings."""

from types import SimpleNamespace

import numpy as np
import pytest

from freyberg.adjoint import ForwardFailure, Inverse, misfit
from freyberg.robust import linear_fit, optimize, preconditioner


@pytest.mark.parametrize("cutoff", [None, 2.0])
def test_heteroscedastic_gradient(cutoff):
    rng = np.random.default_rng(31)
    residual = rng.normal(scale=0.02, size=(3, 10))
    residual[0, 0] = 1
    sigma = rng.uniform(0.005, 0.04, residual.shape)
    v = rng.normal(size=residual.shape)
    e = 1.0e-7
    _, g = misfit(residual, sigma, cutoff)
    fd = (
        misfit(residual + e * v, sigma, cutoff)[0]
        - misfit(residual - e * v, sigma, cutoff)[0]
    ) / (2 * e)
    np.testing.assert_allclose(fd, np.sum(g * v), rtol=2.0e-7)
    if cutoff:
        assert np.max(abs(g) * sigma) <= cutoff
    for bad in [0.0, -1.0, np.nan, np.inf, np.ones(10)]:
        with pytest.raises(ValueError):
            misfit(residual, bad, cutoff)


def test_duplicate_and_unobservable_directions():
    j = np.array([[1.0, 0.0, 0.2], [1.0, 0.0, 0.2], [0.0, 0.0, 0.0]])
    b = np.array([1.0, 2.0, 3.0])
    draw = np.array([4.0, 5.0, -1.0])
    a = np.eye(3) + j.T @ j
    np.testing.assert_allclose(
        linear_fit(j, b, draw, None), np.linalg.solve(a, draw + j.T @ b)
    )
    transform = preconditioner(j)
    np.testing.assert_allclose(transform(transform(draw)), np.linalg.solve(a, draw))
    assert linear_fit(j, b, draw)[1] == draw[1]


def test_outlier_influence():
    j = np.ones((10, 1))
    b = np.zeros(10)
    b[0] = 100
    x = linear_fit(j, b, np.zeros(1))
    assert 0 < x.item() < 0.25
    assert linear_fit(j, b, np.zeros(1), None).item() > 9


def test_invalid_mask_and_parameters():
    inv = Inverse.__new__(Inverse)
    inv.regional = True
    inv.options = {}
    inv.setup = SimpleNamespace(model=SimpleNamespace(active=None))
    inv.d = SimpleNamespace(n=3)
    for ix in [[1, 1], [1, -1], [2, 3], [0.5, 1], []]:
        with pytest.raises(ValueError):
            inv.solve(np.zeros(13), (ix, np.zeros((3, len(ix)))))
    for z in [np.zeros(12), np.full(13, np.nan)]:
        with pytest.raises(ValueError):
            inv.solve(z)


def test_forward_retry(monkeypatch):
    inv = Inverse.__new__(Inverse)
    inv.options = {"short": True}
    inv.fallbacks = 0

    def solve(z, targets, *, options, **kwargs):
        if options:
            raise ForwardFailure("bad trial")
        return z

    monkeypatch.setattr(inv, "_solve", solve)
    assert inv.solve(5) == 5 and inv.fallbacks == 1
    with pytest.raises(ForwardFailure):
        inv.solve(5, linear=object())


def test_failed_trial_is_never_selected():
    class Quadratic:
        fallbacks = 0

        def solve(self, z, targets, **kwargs):
            if np.linalg.norm(z) > 0.6:
                raise ForwardFailure("invalid model")
            return float((z[0] - 0.65) ** 2), 2 * (z - 0.65)

    z, info = optimize(
        Quadratic(), None, None, np.zeros(1), np.zeros(1), lambda x: x, 10
    )
    assert info["rejected"] >= 1
    assert info["cost"] < info["initial"]
    np.testing.assert_allclose(z, 2 * 0.65 / 3, atol=1.0e-5)
    with pytest.raises(ForwardFailure):
        optimize(Quadratic(), None, None, np.zeros(1), np.ones(1), lambda x: x, 10)


@pytest.mark.parametrize("failure", ["invalid", "gradient", "direction"])
def test_stalled_returns_feasible_model(failure):
    class Isolated:
        fallbacks = 0

        def solve(self, z, targets, **kwargs):
            if z[0] == 0:
                return 1.0, np.ones_like(z)
            if failure == "invalid":
                raise ForwardFailure("no feasible trial")
            return 0.0, np.full_like(z, np.nan)

    def transform(x):
        if failure == "direction" and x[0] < 0:
            return np.full_like(x, np.inf)
        return x

    z, info = optimize(Isolated(), None, None, np.zeros(1), np.zeros(1), transform, 10)
    np.testing.assert_array_equal(z, [0.0])
    assert info["cost"] == info["initial"] == 1.0
    assert info["rejected"] == 13 and info["nit"] == 0
    assert info["status"].startswith("stalled")


def test_yield_join():
    from freyberg.design import bounded_yield

    raw = np.array([0.0, 0.01, 0.15, 0.899, 0.9, 0.901, 1.0, 1.7, 150.0])
    value, slope = bounded_yield(raw)
    np.testing.assert_array_equal(value[:5], raw[:5])
    assert (np.diff(value) > 0).all() and value.max() < 1
    eps = 1.0e-7
    fd = (
        bounded_yield(raw * np.exp(eps))[0] - bounded_yield(raw * np.exp(-eps))[0]
    ) / (2 * eps)
    np.testing.assert_allclose(slope, fd, atol=1e-8, rtol=1e-6)
