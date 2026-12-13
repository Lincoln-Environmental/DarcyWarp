"""Verify cellwise log-K gradients under active pumping reduction at period 128."""

from pathlib import Path

import numpy as np
import pandas as pd

from run_dw import saved_head
from windows import Trial


def check():
    prior = Trial("temporal")
    m = prior.model.model
    schedule = pd.DataFrame(
        {
            "name": [f"reduction_{i}" for i in range(3)],
            "nper": 128,
            "k": np.arange(3),
            "i": 107,
            "j": 41,
        }
    )
    y, wet, J, _stats = prior.simulate(prior.zero, schedule)
    bot = m.interfaces[1, 107, 41]
    dz = m.interfaces[0, 107, 41] - bot
    assert 0.0 < (y[0] - bot) / dz < 0.05 and wet.all()
    np.testing.assert_allclose(y, saved_head(128)[:, 107, 41], rtol=0, atol=1e-6)
    direction = np.random.default_rng(10842).normal(size=len(prior.zero))
    eps = 0.001
    a = prior.simulate(eps * direction, schedule, False)[0]
    b = prior.simulate(-eps * direction, schedule, False)[0]
    adj = J @ direction
    fd = (a - b) / (2 * eps)
    rel = np.linalg.norm(adj - fd) / np.linalg.norm(fd)
    print("Active withdrawal gradient error", rel)
    Path("results").mkdir(exist_ok=True)
    schedule.assign(
        head_m=y, adjoint=adj, finite_difference=fd, relative_l2=rel
    ).to_csv("results/reducing_well_gradient.csv", index=False, float_format="%.10g")
    assert rel < 0.01


if __name__ == "__main__":
    check()
