# SPDX-License-Identifier: AGPL-3.0-only
"""Forward uncertainty and independent observation scoring. First axis is member."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax


@dataclass(frozen=True)
class Member:
    seed: int
    parameters: dict
    prediction: np.ndarray | None
    error: str | None


@dataclass(frozen=True)
class Ensemble:
    members: tuple[Member, ...]

    @property
    def predictions(self):
        errors = [(m.seed, m.error) for m in self.members if m.error is not None]
        if errors:
            raise ValueError(f"resolve failed members before inference: {errors}")
        return np.stack([m.prediction for m in self.members])


def run_ensemble(*, count, seed, draw, simulate):
    """Draw parameters jointly, then build and run an independent model per seed.

    draw(rng) returns model parameters. simulate(seed, parameters) returns a
    numerical vector on a common observation support, including held-out targets.
    Keep failed members and their input parameters for reproducible diagnosis.
    """
    if not isinstance(count, int) or count < 2:
        raise ValueError("at least two ensemble members required")
    rows = []
    for child in np.random.SeedSequence(seed).spawn(count):
        key = int(child.generate_state(1, dtype=np.uint64)[0])
        params = draw(np.random.default_rng(key))
        try:
            data = np.array(simulate(key, params), float, copy=True)
            if data.ndim != 1 or not data.size or not np.isfinite(data).all():
                raise ValueError("invalid observation vector")
            rows.append(Member(key, params, data, None))
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            rows.append(Member(key, params, None, f"{type(exc).__name__}: {exc}"))
    return Ensemble(tuple(rows))


def _inputs(predictions, observations):
    y = np.asarray(observations, float)
    x = np.asarray(predictions, float)
    if (
        y.ndim != 1
        or not len(y)
        or x.ndim != 2
        or x.shape[1:] != y.shape
        or not len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("expected finite member by observation matrix and matching vector")
    return x, y


def condition(predictions, observations, covariance):
    """Gaussian joint likelihood for calibration observations only. Return weights and ESS."""
    x, y = _inputs(predictions, observations)
    cov = np.asarray(covariance, float)
    if (
        cov.shape != (len(y), len(y))
        or not np.isfinite(cov).all()
        or not np.allclose(cov, cov.T, rtol=1e-12, atol=1e-14)
    ):
        raise ValueError("provide a finite symmetric observation error covariance")
    try:
        scaled = np.linalg.solve(np.linalg.cholesky(cov), (x - y).T)
    except np.linalg.LinAlgError as exc:
        raise ValueError("error covariance must be positive definite") from exc
    with np.errstate(over="raise", invalid="raise"):
        weights = softmax(-0.5 * (scaled**2).sum(axis=0))
    return weights, float(1.0 / (weights @ weights))


def score(predictions, observations, weights, *, threshold=None):
    """Per-observation forecast scores, with no pooling across incompatible units."""
    x, y = _inputs(predictions, observations)
    w = np.asarray(weights, float)
    if (
        w.shape != (len(x),)
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or abs(w.sum() - 1.0) > 1e-12
    ):
        raise ValueError("invalid probability weights")
    order = np.argsort(x, axis=0)
    sorted_x = np.take_along_axis(x, order, axis=0)
    sorted_w = w[order]
    cdf = np.cumsum(sorted_w, axis=0)
    # Half E|X-X'|, using cumulative weights to avoid a quadratic pairwise array.
    spread = np.sum(sorted_w * (sorted_x - sorted_x[0]) * (2 * cdf - sorted_w - 1), axis=0)
    mean = w @ x
    result = dict(
        mean=mean,
        error=mean - y,
        crps=w @ abs(x - y) - spread,
        rmse=float(np.sqrt(np.mean((mean - y) ** 2))),
    )
    for coverage in (80, 95):
        tail = (1.0 - coverage / 100) / 2
        low, high = (
            sorted_x[np.argmax(cdf >= q, axis=0), np.arange(len(y))] for q in (tail, 1 - tail)
        )
        result[f"covered_{coverage}"] = (low <= y) & (y <= high)
        result[f"width_{coverage}"] = high - low
    if threshold is not None:
        result["below"] = w @ (x < threshold)
    return result


def replay(aquifer, wells, steps, *, recharge_multiplier=1.0, pumping_multiplier=1.0):
    """Groundwater-only counterfactual with fixed land fluxes and well schedule."""
    head, state = aquifer.initial_head, None
    for step in steps:
        result = aquifer.solve(
            head=head,
            channel=state,
            seconds=step.seconds,
            recharge=step.recharge * recharge_multiplier,
            wells=wells,
            pumping=step.groundwater.pumping * pumping_multiplier,
            lateral=step.lateral,
        )
        head, state = result.head, result.channel
        yield result
