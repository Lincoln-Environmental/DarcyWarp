import numpy as np
import pandas as pd

from freyberg.design import SIGMA
from freyberg.rank_test import contract
from freyberg.sketch import RANKS, ROOT, sketch


def test_known_spectrum():
    rng = np.random.default_rng(42)
    j = rng.normal(size=(9, 5)) @ rng.normal(size=(5, 15)) * SIGMA
    result = sketch(lambda x: j @ x, lambda x: j.T @ x, 15, 9, width=7, checks=3)
    v = result["basis"]
    s = result["s"]
    np.testing.assert_allclose(s[:5], np.linalg.svd(j / SIGMA, compute_uv=False)[:5])
    b = contract(np.eye(15), s, v)
    np.testing.assert_allclose(
        b.T @ b, np.linalg.inv(np.eye(15) + j.T @ j / SIGMA**2), atol=1e-12
    )


def test_rank_archive():
    out = ROOT / "randomized"
    stats = pd.read_csv(out / "scores.csv")
    truth = np.load(ROOT.parent / "results" / "ensembles.npz")["reference_heads"][7:]
    with np.load(out / "posterior.npz") as a:
        for p in (10, 25, 50):
            sub = stats[stats.percent == p].sort_values("rank")
            assert tuple(sub["rank"]) == RANKS
            assert sub.projected_energy_pct.is_monotonic_increasing
            assert sub.fd_error.max() < 1e-4 and sub.dot_error.max() < 1e-6
            v = a[f"basis{p}"]
            np.testing.assert_allclose(v @ v.T, np.eye(len(v)), atol=1e-10)
            for row in sub.itertuples():
                name = f"{p}_{row.rank}"
                lo, hi = a[f"q{name}"][:, 7:]
                mean = a[f"mean{name}"][7:]
                np.testing.assert_allclose(
                    100 * np.mean((lo <= truth) & (truth <= hi)), row.coverage80_pct
                )
                np.testing.assert_allclose(
                    1000 * np.sqrt(np.mean((truth - mean) ** 2)), row.future_mm
                )
