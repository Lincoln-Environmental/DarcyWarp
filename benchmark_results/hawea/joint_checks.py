"""Physical finite differences for new forcing terms and local time propagation."""

import numpy as np
import pandas as pd

from joint_adjoint import CACHE
from joint_physics import NAMES, Solves
from joint_run import Stepper


def relative(x, y):
    return np.linalg.norm(x - y) / max(np.linalg.norm(x), np.linalg.norm(y), 1.0e-10)


def difference(tag):
    from joint_fit import Fit

    fit = Fit()
    m, _t = fit.dom, fit.t
    z = np.load(CACHE / f"{tag}_z.npy")
    k, x = fit.field(z)
    states = np.load(CACHE / f"{tag}_heads.npy", mmap_mode="r")
    eps = 2.0e-5
    checks = []
    for p in (0, 1, 115, 128, 134, 211, 258):
        step = p * 7 - 2 if p else 0
        h, old = states[step], states[max(step - 1, 0)]
        m.set_field(k, x)
        d = m.evaluate(h, old, step)
        A, B = m.regional(h, old, step, d)
        for j, name in enumerate(NAMES):
            e = np.zeros_like(x)
            e[j] = eps
            m.set_field(k, x + e)
            r = m.evaluate(h, old, step)
            m.set_field(k, x - e)
            l = m.evaluate(h, old, step)
            fd = (r.rhs - l.rhs) / (2 * eps)
            df = (r.q - l.q) / (2 * eps)
            err = relative(fd, A[:, j])
            qerr = relative(df, B[:, j])
            checks.append([p, name, err, qerr, np.linalg.norm(A[:, j])])
    table = pd.DataFrame(
        checks,
        columns=[
            "period",
            "parameter",
            "relative_equation_error",
            "relative_stream_error",
            "derivative_norm",
        ],
    )
    table.to_csv(CACHE / f"{tag}_fd.csv", index=False, float_format="%.12g")
    print(table.groupby("parameter").max().to_string())
    if (
        table.relative_equation_error.max() > 3.0e-5
        or table.relative_stream_error.max() > 1.0e-6
    ):
        raise ArithmeticError("forcing derivative")


def trajectory(tag):
    # Combined independent direction covers the steady solve, carry, day five and week end.
    from joint_fit import Fit

    fit = Fit()
    z = np.load(CACHE / f"{tag}_z.npy")
    m = fit.dom
    v = np.random.default_rng(690).standard_normal(len(z))
    k, x = fit.field(z)
    dk = fit.D @ v[: fit.n]
    dx = v[fit.n :]
    m.set_field(k, x)
    solver = Solves(m)
    states = np.load(CACHE / f"{tag}_heads.npy", mmap_mode="r")
    delta = np.zeros(m.n)
    derivatives = []
    for step in range(8):
        h, old = states[step], states[max(0, step - 1)]
        d = m.evaluate(h, old, step)
        A, B = m.regional(h, old, step, d)
        rhs = m.storage_old(old, step) * delta + m.k_matrix(d) @ dk + A @ dx
        delta = solver.solve(d, rhs)
        dq = B @ dx + d.dq * delta[d.nodes]
        for a, b, c in d.cross:
            dq[a] += c * delta[d.nodes[b]]
        derivatives.append((delta, dq))
    eps = 1.0e-5
    vals = []
    for sign in (1, -1):
        m.set_field(k + sign * eps * dk, x + sign * eps * dx)
        s = Stepper(m)
        old = states[0]
        res = []
        for step in range(8):
            h, d = s.advance(old, step, guess=states[step], tol=1.0e-12)
            res.append((h, d.q))
            old = h
        vals.append(res)
    rows = [
        [
            i,
            *[
                relative((vals[0][i][j] - vals[1][i][j]) / (2 * eps), derivatives[i][j])
                for j in [0, 1]
            ],
        ]
        for i in range(8)
    ]
    frame = pd.DataFrame(
        rows, columns=["step", "relative_head_error", "relative_stream_error"]
    )
    frame.to_csv(CACHE / f"{tag}_carry.csv", index=False, float_format="%.12g")
    print(frame)
    if np.max(frame.values[:, 1:]) > 1.0e-3:
        raise ArithmeticError("state derivative")


if __name__ == "__main__":
    import sys

    trajectory(sys.argv[1])
    difference(sys.argv[1])
