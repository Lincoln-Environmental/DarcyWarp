# SPDX-License-Identifier: AGPL-3.0-only
"""Small, analytic uncertainty checks with no private inputs."""

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.integrated.ensemble import (
    condition,
    replay,
    run_ensemble,
    score,
)
from examples.integrated_hydrology import experiment


def check_scores_and_joint_likelihood():
    x = np.array([[0.0, -1.0], [1.0, 0.0], [2.0, 1.0]])
    y = [1.0, 0.0]
    weights, ess = condition(x, y, [[1.0, 0.5], [0.5, 1.0]])
    ratio = np.exp(-2 / 3)
    np.testing.assert_allclose(weights, np.array([ratio, 1.0, ratio]) / (1 + 2 * ratio))
    assert 1 < ess < 3
    results = score(x, y, weights, threshold=y)
    np.testing.assert_allclose(results["below"], weights[0])
    np.testing.assert_allclose(results["crps"], 2 * weights[0] ** 2)
    assert results["covered_80"].all()
    with pytest.raises(ValueError):
        condition(x, y, [[1.0, 2.0], [2.0, 1.0]])


def check_seed_and_failure_retention():
    def draw(rng):
        return dict(r=rng.random())

    def run(seed, params):
        return [params["r"]]

    def bad(seed, params):
        raise RuntimeError("bad member")

    args = dict(count=3, seed=123, draw=draw)
    first = run_ensemble(**args, simulate=run)
    second = run_ensemble(**args, simulate=run)
    np.testing.assert_array_equal(first.predictions, second.predictions)
    assert len(set(first.predictions[:, 0])) == 3
    failure = run_ensemble(**args, simulate=bad)
    assert failure.members[0].parameters == first.members[0].parameters
    with pytest.raises(ValueError, match="bad member"):
        _ = failure.predictions


def check_replay_and_instantaneous_runoff():
    s = experiment(local_runoff=True)
    steps = list(s.run())
    assert all(not r.land.infiltration[:, 2:].any() for r in steps)
    assert sum(row.lateral.sum() for row in steps) > 0
    assert abs(s.budget.residual) < 1e-5
    fixed = list(replay(s.aquifer, s.wells, steps))
    for f, g in zip(fixed, steps, strict=True):
        np.testing.assert_array_equal(f.head, g.groundwater.head)
    counterfactual = list(replay(s.aquifer, s.wells, steps, pumping_multiplier=0.0))
    assert counterfactual[-1].head.min() > fixed[-1].head.min()


def test_inference(subtests):
    with subtests.test(case="scores_and_joint_likelihood"):
        check_scores_and_joint_likelihood()
    with subtests.test(case="seed_and_failure_retention"):
        check_seed_and_failure_retention()
    with subtests.test(case="replay_and_instantaneous_runoff"):
        check_replay_and_instantaneous_runoff()
