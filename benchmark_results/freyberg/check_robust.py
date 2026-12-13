"""Independent nonlinear, tangent, adjoint and replay checks before fitting."""

from pathlib import Path

import numpy as np
import pandas as pd

from freyberg.adjoint import Inverse, misfit
from freyberg.design import MONTHS, SIGMA
from freyberg.stress import Native


def validate():
    inv = Inverse(regional=True, fast=True)
    original = Inverse(regional=True)
    native = Native("verify_mf6")
    d = inv.d
    rng = np.random.default_rng(7456)
    rows = []
    for seed in (1, 6, 4):
        z = np.r_[d.prior[seed], rng.normal(size=4)]
        if seed == 4:
            # Force a mixture of linear and bounded Sy entries.
            z[2 * d.n : 3 * d.n] = 3.5
            z[-2] = 0.0
            raw = d.sy * np.exp(d.properties(z[:-4])[2] - d.truth[2])
            assert 0 < np.count_nonzero(raw > 1.0) < np.count_nonzero(d.sy)
        ix = d.select(2 if seed == 1 else 3)
        y = inv.ref[MONTHS][:, ix]
        sigma = SIGMA * rng.uniform(0.5, 2, y.shape)
        w = rng.normal(size=y.size)
        value, g = inv.solve(z, (ix, y), cutoff=2.0, sigma=sigma)
        full, expected = original.solve(z, (ix, y), cutoff=2.0, sigma=sigma)
        np.testing.assert_allclose(value, full, rtol=1e-7)
        error = np.linalg.norm(g - expected) / np.linalg.norm(g)
        if error > 1e-6:
            raise ArithmeticError("Preconditioners disagree")
        h = inv.solve(z)
        replay = 1000 * abs(native.solve(z)[0][:7] - h).max()
        if replay > 0.5:
            raise ArithmeticError("Native head discrepancy")
        directions = {}
        for i, label in enumerate(("K", "anisotropy", "storage")):
            v = np.zeros(z.size)
            v[i * d.n : (i + 1) * d.n] = rng.normal(size=d.n)
            directions[label] = v
        for i, label in enumerate(
            ("global_K", "global_ratio", "global_storage", "recharge")
        ):
            v = np.zeros(z.size)
            v[-4 + i] = 1.0
            directions[label] = v
        directions["combined"] = rng.normal(size=z.size)

        def actions(f, b, directions=directions, w=w):
            return {k: f(x) for k, x in directions.items()}, b(w)

        tangent, reverse = inv.solve(z, (ix, y), linear=actions)
        for k, v in directions.items():
            step = 1e-4
            plus, minus = [
                inv.solve(z + sign * step * v)[MONTHS][:, ix] for sign in (1, -1)
            ]
            fd = ((plus - minus) / (2 * step)).ravel()
            obj = (
                misfit(plus - y, sigma, 2.0)[0] - misfit(minus - y, sigma, 2.0)[0]
            ) / (2 * step)
            a = tangent[k]
            dot = abs(w @ a - reverse @ v) / max(1e-12, abs(w @ a), abs(reverse @ v))
            jvp = np.linalg.norm(fd - a) / np.linalg.norm(fd)
            gradient = abs(obj - g @ v) / max(1.0, abs(obj), abs(g @ v))
            row = {
                "seed": seed,
                "block": k,
                "dot": dot,
                "fd": jvp,
                "objective_fd": gradient,
                "preconditioner_gradient": error,
                "mf6_max_mm": replay,
            }
            print(row, flush=True)
            if dot > 1e-6 or jvp > 1e-4 or gradient > 1e-4:
                raise ArithmeticError("Derivative check failed")
            rows.append(row)
    pd.DataFrame(rows).to_csv(Path("checks.csv"), index=False)


if __name__ == "__main__":
    validate()
