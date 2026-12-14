"""Full-history K adjoint at the continuous fit, including seasonal contrasts."""

from pathlib import Path

import numpy as np

from history import Domain, Targets, reverse

CACHE = Path("cache/joint")
RESULT = Path("results/joint")


def seed(dom):
    with np.load("results/continuous/local.npz") as s:
        from linearize import basis

        return basis(dom.model) @ (s["directions"] @ s["update"])


def subspace(t, y):
    a = t.t
    q = t.projection(y)
    cols = [q]
    for name in sorted(a.loc[a.group.isin(["h_hf", "h_hf_riv"]), "site"].unique()):
        m = (a.site == name).to_numpy()
        x = a.nper.to_numpy() * 2 * np.pi / 52.18
        cols.extend([(m * f(x))[:, None] for f in (np.sin, np.cos)])
    U, s, _ = np.linalg.svd(np.column_stack(cols), full_matrices=False)
    return U[:, s > s[0] * 1e-10]


def compute(path):
    CACHE.mkdir(exist_ok=True, parents=True)
    dom = Domain()
    t = Targets(dom)
    dom.change(seed(dom))
    states = np.load(path, mmap_mode="r")
    y, terms = t.predict(dom, lambda p: states[7 * p - 2])
    import pandas as pd

    expected = pd.read_csv("results/continuous/observations.csv")
    np.testing.assert_allclose(
        y, expected.fitted.values[: len(y)], rtol=1e-9, atol=1e-7
    )
    q = subspace(t, y)
    print("adjoint", q.shape, flush=True)
    g, err, res = reverse(dom, states, terms, t.w[:, None] * q)
    np.savez(CACHE / "gradient.npz", g=g, err=err, res=res, q=q, y=y)


if __name__ == "__main__":
    import sys

    compute(sys.argv[1] if len(sys.argv) > 1 else "cache/continuous/second_states.npy")
