"""No retuning. Hydraulic counterfactuals and local sensitivity of unobserved flux."""

import json
from time import perf_counter

import numpy as np
import pandas as pd

from ..canterbury_hybrid.hydraulics import OUT as HISTORICAL
from .errors import FOLDS, Errors, estimate
from .model import OUT, Budget, Clock, Model, Native, Pilots, case_data, split


def history():
    """Hold T, recharge and fixed stages unchanged and substitute only C_ref."""
    case = case_data()
    cells, _, _, _, test = split(case)
    mapping = Pilots(case, "original")
    flow = Native(case)
    budget = Budget(flow)
    rows = []
    try:
        for method in ("original_ies", "original_rml_local"):
            old = pd.read_csv(HISTORICAL / f"{method}.csv")
            with np.load(HISTORICAL / f"{method}.npz") as data:
                idx = (
                    data["indices"][-1]
                    if method == "original_ies"
                    else old.groupby("member").phi.idxmin().to_numpy()
                )
                for member, i in enumerate(idx):
                    start = perf_counter()
                    t = mapping.field(data["x"][i])
                    prev = flow.seconds
                    h = flow.forward(t, conductance=1000.0 * flow.factor[None])
                    new = budget.check(t, h, conductance=1000.0 * budget.factor)
                    delta = h[cells[~test]] - data["pred"][i, ~test]
                    rows.append(
                        dict(
                            method=method,
                            member=member,
                            trial=i,
                            t_geo=10.0 ** np.mean(np.log10(t)),
                            t_max_frac=np.mean(t == 10000.0),
                            c_ratio=np.sum(t * budget.factor)
                            / (1000.0 * budget.factor.sum()),
                            old_net=old.river[i],
                            old_gaining=old.gaining[i],
                            old_losing=old.losing[i],
                            old_coast=old.coast[i],
                            train_change_rmse=np.sqrt(np.mean(delta**2)),
                            **new,
                            forward=1,
                            numerical=flow.seconds - prev,
                            wall=perf_counter() - start,
                        )
                    )
    finally:
        flow.close()
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "history.csv", index=False, float_format="%.12g")
    print(frame.groupby("method").median().T)


def sensitivity():
    """Contrast leading head direction with the remaining net flux gradient."""
    m = Model()
    try:
        e = Errors(0)
        clock = Clock(m)
        with np.load(OUT / "lap0.npz") as d:
            z, basis, s = d["centre"], d["basis"], d["s"]
        pred = m.predict(z)
        m.flow.bind()
        # Net exchange = C dot (head - stage), including the direct C term.
        gradient = m.pullback(m.map.c, m.head - m.budget.stage)
        weak = gradient - basis.T @ (basis @ gradient)
        weak /= np.linalg.norm(weak)
        eps = 1.0e-4
        m.predict(z + eps * weak)
        plus = m.stats["river"]
        m.predict(z - eps * weak)
        minus = m.stats["river"]
        rel = abs((plus - minus) / (2 * eps) / (gradient @ weak) - 1.0)
        if rel > 1.0e-4:
            raise ArithmeticError(rel)
        rows = []
        for mode, direction in [("leading", basis[0]), ("remaining_flux", weak)]:
            for shift in (-1.0, 1.0):
                h = m.predict(z + shift * direction)
                delta = h[e.train] - pred[e.train]
                rows.append(
                    dict(
                        mode=mode,
                        shift=shift,
                        rmse_change=np.sqrt(np.mean(delta**2)),
                        whitened_norm=np.linalg.norm(e.white @ delta),
                        **m.stats,
                    )
                )
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "sensitivity.csv", index=False)
        var = 1.0 - (s**2 / (1.0 + s**2)) @ (basis**2)
        stats = dict(flux_gradient_error=rel, **clock.read())
        for k, part in m.map.parts.items():
            stats[k] = {
                "mean_control_sd": np.sqrt(var[part.start]),
                "spatial_variance_removed": float(
                    np.sum(1.0 - var[part.start + 1 : part.stop])
                ),
            }
        (OUT / "information.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(df[["mode", "shift", "rmse_change", "river", "coast"]], stats)
    finally:
        m.close()


def prior_check():
    case = case_data()
    _, xy, y, w, _ = split(case)
    p = Pilots(case, "fine")
    root = p.root()
    x = np.random.default_rng(4200).standard_normal((1024, p.n)) @ root.T
    delta = np.full(p.n, 0.25)
    historical = p.penalty(delta)[0]
    exact = np.linalg.norm(np.linalg.solve(root, delta)) ** 2
    z = np.load(OUT / "prior.npz")["pred"][1:]
    audit = {
        "historical_uniform": historical,
        "full_uniform": exact,
        "prior_mean_sd": x.mean(axis=1).std(),
        "prior_clipped": np.mean(np.abs(x) >= 1.0),
        "marginal_sd": x.std(axis=0).mean(),
    }
    # Sensitivity of the marginal covariance estimate to prior sample size.
    # This estimate never feeds back into any fit.
    for fold in FOLDS:
        train = Errors(fold).train
        audit[f"estimate64_{fold}"] = estimate(
            xy[train], y[train], 1.0 / w[train], z[:, train]
        )
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit)


if __name__ == "__main__":
    prior_check()
    sensitivity()
    history()
