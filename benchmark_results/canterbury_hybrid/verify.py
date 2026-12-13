"""Archive-only replay and finite differences at uncalibrated parameters."""

import json
from time import perf_counter

import numpy as np

from .fields import split
from .hydraulics import ARCHIVE, OUT, Budget, Native, case_data, peak_mib, study
from .problem import Problem


def save(name, record):
    print(name, record, flush=True)
    (OUT / f"{name}.json").write_text(
        json.dumps(record, indent=2, default=float) + "\n"
    )


def archive():
    c = case_data()
    cells, _, y, w, _ = split(c)
    j = json.loads((ARCHIVE / "results_summary.json").read_text())
    stage = j["stage2"]
    x = np.array(stage["best_logT"], dtype=np.float32).reshape(10, 15)
    mask = np.array(stage["pilot_active_mask"], bool)
    reg = study._regularisation(log_t=x, pilot_active=mask, sigma=0.2, weight=1.0)
    np.testing.assert_allclose(reg + stage["best_wsse"], stage["fun"], rtol=1.0e-8)
    p = study.precompute_rbf_cache(c.nx, c.ny, 15, 10, 30.0)
    a = c.active.astype(bool)
    t = study.get_T_field_from_pilots_cached(10.0**x, 100.0, 10000.0, p)[a].astype(
        float
    )
    del p
    native = Native(c)
    budget = Budget(native)
    start = perf_counter()
    h = native.forward(t)
    elapsed = perf_counter() - start
    r = h[cells] - y
    export = np.load(ARCHIVE / "best_head.npz")["head"][a].astype(float)
    data = study._weighted_sse(r, w)
    np.testing.assert_allclose(data, stage["best_wsse"], rtol=1.0e-5)
    save(
        "archive",
        dict(
            **j["calibration_totals"],
            n=len(r),
            pilots=int(mask.sum()),
            active=len(h),
            free=int(native.free.sum()),
            recorded=stage["fun"],
            recorded_data=stage["best_wsse"],
            exported_data=study._weighted_sse(export[cells] - y, w),
            export_delta_rms=np.mean((h - export) ** 2) ** 0.5,
            export_rmse=np.mean((export[cells] - y) ** 2) ** 0.5,
            rmse=np.mean(r**2) ** 0.5,
            data=data,
            reg=reg,
            phi=reg + data,
            solve_s=native.seconds,
            public_s=elapsed,
            **budget.check(t, h),
        ),
    )
    native.close()


def derivatives(kind):
    p = Problem(kind)
    m = p.map
    rng = np.random.default_rng(670)
    x = m.start("tilt") + rng.normal(size=m.n) * 0.035
    v = rng.normal(size=m.n)
    v /= np.max(abs(v))
    _, g = p.evaluate(x)
    seed = 2 * p.w * (p.pred[p.train] - p.y)
    left = seed @ p.jvp(v)
    right = (g - m.penalty(x)[1]) @ v
    gh = p.flow.ghb_gradient @ m.jvp(v)
    reg = m.penalty(x)[1] @ v
    check = []
    for step in [1.0e-4, 2.0e-5]:
        plus = p.evaluate(x + step * v, gradient=False)[0]
        minus = p.evaluate(x - step * v, gradient=False)[0]
        fd = (plus - minus) / (2 * step)
        check.append(
            {"step": step, "fd": fd, "error": abs(fd - g @ v) / max(abs(fd), 1.0e-10)}
        )
    dot = abs(left - right) / max(abs(left), 1.0e-10)
    save(
        "check_" + kind,
        dict(
            n=m.n,
            train=len(p.y),
            holdout=len(p.cells) - len(p.y),
            reg=reg,
            ghb=gh,
            data=right,
            total=g @ v,
            dot=dot,
            fd=check,
            **p.flow.counts,
            numerical_s=p.flow.seconds,
            peak_mib=peak_mib(),
        ),
    )
    assert dot < 1.0e-6 and check[-1]["error"] < 1.0e-4
    p.flow.close()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    archive()
    for kind in ("original", "fine", "cells"):
        derivatives(kind)
