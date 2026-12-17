# SPDX-License-Identifier: AGPL-3.0-only
"""Paired, synthetic recharge uncertainty experiment. No field data or private packages."""

from dataclasses import replace
from datetime import timedelta

import numpy as np

from DARCY_WARP_PACKAGE.integrated.ensemble import (
    condition,
    replay,
    run_ensemble,
    score,
)
from examples.integrated_hydrology import experiment


def draw(rng):
    """Illustrative bounded priors. The same weather affects pumping and drainage."""
    dry = rng.uniform(-1.0, 1.0)
    return dict(
        rain=40 - 10 * dry,
        deficit=36 + 5 * dry,
        efficiency=rng.uniform(0.7, 0.9),
        conductivity=rng.uniform(100, 200),
        delay=rng.uniform(1.5, 2.5),
        k=rng.uniform(8, 12),
        ss=rng.uniform(0.004, 0.006),
        multiplier=rng.uniform(0.75, 1.25),
    )


def prediction(steps, ground, without_pumping, multiplier=1.0):
    """Use common physical times, even if one realisation has to subdivide a step."""
    cutoff = steps[0].start + timedelta(days=1)
    first = [g for s, g in zip(steps, ground, strict=True) if s.start < cutoff]
    last = steps[len(first) - 1]
    if last.start + timedelta(seconds=last.seconds) != cutoff:
        raise ValueError("missing end of first day")
    daily_flow = {}
    for s, g in zip(steps, ground, strict=True):
        if s.start >= cutoff:
            day = s.start.date()
            daily_flow[day] = daily_flow.get(day, 0.0) + g.outlet.sum()
    # The counterfactual keeps the very same land-generated recharge and runoff.
    # The difference isolates the hydraulic effect of the withdrawals.
    depletion = sum(
        c.outlet.sum() - g.outlet.sum() for g, c in zip(ground, without_pumping, strict=True)
    )
    return [
        sum(g.pumping.sum() for g in first),
        first[-1].head[0, 0, 0],
        ground[-1].head[0, 0, 1],
        sum(s.recharge.sum() for s in steps) * multiplier,
        sum(g.outlet.sum() for g in ground),
        min(daily_flow.values()),
        depletion,
        without_pumping[-1].head[0, 0, 0] - ground[-1].head[0, 0, 0],
    ]


def compare(*, count, seed):
    """Apply a common observation operator on identical stress boundaries."""
    reference = experiment()
    fixed = list(reference.run())
    # A separate synthetic truth fixes all hidden parameters before conditioning.
    truth_model = experiment(
        rain=43.0,
        deficit=34.0,
        delay=2.25,
        conductivity=165.0,
        k=9.3,
        ss=0.0052,
        maximum_dt=75.0,
        cfl=0.2,
    )
    truth = list(truth_model.run())

    def observe(aquifer, steps, ground, mult=1.0):
        control = list(
            replay(
                aquifer, reference.wells, steps, recharge_multiplier=mult, pumping_multiplier=0.0
            )
        )
        return prediction(steps, ground, control, mult)

    obs = np.asarray(observe(truth_model.aquifer, truth, [s.groundwater for s in truth]))
    obs[:2] += np.random.default_rng(seed).normal(scale=[40.0, 0.03])

    def simulate(key, params):
        model = replace(reference.aquifer, k=params["k"], kz=params["k"], ss=params["ss"])
        outputs = []
        for mult in [1.0, params["multiplier"]]:
            states = list(replay(model, reference.wells, fixed, recharge_multiplier=mult))
            outputs.extend(observe(model, fixed, states, mult))
        for local in [True, False]:
            args = {k: v for k, v in params.items() if k != "multiplier"}
            dynamic = list(experiment(seed=key, local_runoff=local, **args).run())
            outputs.extend(observe(model, dynamic, [s.groundwater for s in dynamic]))
        return outputs

    ensemble = run_ensemble(count=count, seed=seed, draw=draw, simulate=simulate)
    members = ensemble.predictions.reshape(count, 4, len(obs))
    for i, name in enumerate(["prescribed", "multiplier", "local", "coupled"]):
        x = members[:, i]
        weights, ess = condition(x[:, :2], obs[:2], np.diag([40.0**2, 0.03**2]))
        # Score head separately so RMSE is always in metres.
        metrics = score(x[:, 2:3], obs[2:3], weights, threshold=12.1)
        low = score(x[:, 5:6], obs[5:6], weights, threshold=112.0)
        yield dict(
            model=name,
            ess=ess,
            head_crps_m=metrics["crps"][0],
            head_width_95_m=metrics["width_95"][0],
            head_covered_95=metrics["covered_95"][0],
            probability_below_12_1=metrics["below"][0],
            probability_flow_below_112_m3_day=low["below"][0],
            flow_crps_m3_day=low["crps"][0],
            mean_stream_depletion_m3=weights @ x[:, 6],
            mean_drawdown_m=weights @ x[:, 7],
            recharge_pumping_covariance_m6=np.cov(x[:, 3], x[:, 0], aweights=weights, ddof=0)[0, 1],
            mean_recharge_m3=weights @ x[:, 3],
            mean_outlet_m3=weights @ x[:, 4],
        )


if __name__ == "__main__":
    for row in compare(count=12, seed=504):
        print({k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()})
