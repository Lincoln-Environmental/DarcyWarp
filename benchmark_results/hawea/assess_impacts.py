"""Paired response, screening levels, recovery and empirical orthogonal functions."""

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

from assess_analysis import SIZES, design, predict, replays, response
from assess_audit import noise_scales, observed
from assess_members import hybrid
from assess_run import YEARS
from assess_tangent import DATES, OUT, TAG, save
from joint_adjoint import CACHE
from joint_predictions import modes, scores, statistics
from joint_run import FLUX, SITES

SCALES = (100, 80, 110, 120, 150, 0)


def event(x):
    return {"exceed_count": x.sum(), "members": len(x), "fraction": x.mean()}


def dry_period():
    with np.load(CACHE / f"{TAG}_weekly.npz") as x:
        amounts = [7 * x["flux"][i : i + 52, 0].sum() for i in YEARS]
    rows = [
        {
            "period": i,
            "first": DATES[i - 1],
            "last": DATES[i + 50] + pd.Timedelta(days=6),
            "volume_m3": v,
        }
        for i, v in zip(YEARS, amounts)
    ]
    save(pd.DataFrame(rows), "recharge_years")
    return str(YEARS[np.argmin(amounts)])


def stream(q):
    return q[:, :, 5:11].sum(axis=2) / 86.4


def time_rows(out, info, fields, labels, unit):
    # Uncertainty over pairs at each week.
    for i, label in enumerate(labels):
        for t, x in enumerate(fields[:, :, i].T):
            out.append(
                dict(**info, quantity=label, unit=unit, week=t + 1, **statistics(x))
            )


def impacts():
    h = hybrid()
    levels = pd.read_csv(OUT / "thresholds.csv", index_col="site").loc[SITES]
    with np.load(OUT / "ensemble.npz") as x:
        z = x["hybrid"]
        pred = x["predicted_forcing"]
    rows = []
    freq = []
    weekly = []
    checks = []
    threshold = []
    spec = []
    dry = dry_period()
    direct = {s: replays("hybrid", len(z), s) for s in (100, 120)}
    pure = design(h, z)
    for kind in ["later", dry, dry + "_fixed"]:
        data = {s: response(kind, s) for s in SCALES}
        for s, d in data.items():
            checks.append(
                {
                    "kind": kind,
                    "scale": s,
                    "steps": len(d["trace"]),
                    "max_residual": d["trace"][:, 3].max(),
                    "max_linear_error": d["solve_error"],
                    "closure": abs(d["flux"][:, -1]).max(),
                    "dclosure": abs(d["dflux"][:, -1]).max(),
                    "seconds": d["seconds"],
                }
            )
        # Direct nonlinear parameter departures where available. For other
        # demands, place the paired tangent differences on the direct baseline.
        correction = {}
        if kind == "later":
            for s, v in direct.items():
                correction[s] = {k: x - predict(pure, data[s], k) for k, x in v.items()}
        for source in ["parameters", "combined"]:
            coef = design(h, z, force=source == "combined")
            initial = predict(coef, data[100])
            q = predict(coef, data[100], "flux")
            if correction:
                initial += correction[100]["means"]
                q += correction[100]["flux"]
            for s, d in data.items():
                info = {"kind": kind, "uncertainty": source, "scale": s}
                v = predict(coef, d)
                w = predict(coef, d, "flux")
                if correction:
                    delta = correction.get(s, correction[100])
                    v += delta["means"]
                    w += delta["flux"]
                dq = w - q
                change = initial - v
                active = slice(52, None) if s == 0 else slice(0, 52)
                sign = 1 if s >= 100 else -1
                flow = stream(dq)
                if s != 100:
                    for stat, sl in (
                        [("cessation", active)]
                        if s == 0
                        else [("stress", active), ("recovery", slice(52, None))]
                    ):
                        rates = np.column_stack(
                            (dq[:, sl, :11].mean(1) / 86.4, flow[:, sl].mean(1))
                        )
                        for j, k in enumerate([*FLUX[:11], "net_stream"]):
                            rows.append(
                                dict(
                                    **info,
                                    quantity=k,
                                    metric=stat + "_mean",
                                    unit="L/s",
                                    **statistics(rates[:, j]),
                                )
                            )
                        for j, k in enumerate(SITES):
                            drop = change[:, sl, j]
                            for name, x in (
                                ("mean", drop.mean(1)),
                                ("end", drop[:, -1]),
                                ("extreme", sign * np.max(drop * sign, axis=1)),
                            ):
                                rows.append(
                                    dict(
                                        **info,
                                        quantity=k,
                                        metric=f"{stat}_{name}",
                                        unit="m",
                                        **statistics(x),
                                    )
                                )
                    if s > 100:
                        for j, k in enumerate(SITES):
                            for level in [0.01, 0.025, 0.05, 0.10, 0.20]:
                                freq.append(
                                    dict(
                                        **info,
                                        quantity=k,
                                        unit="m",
                                        level=level,
                                        **event(change[:, :52, j].max(1) > level),
                                    )
                                )
                        for level in (5.0, 10.0, 15.0, 20.0, 30.0):
                            freq.append(
                                dict(
                                    **info,
                                    quantity="net_stream",
                                    unit="L/s",
                                    level=level,
                                    **event(flow[:, :52].mean(1) > level),
                                )
                            )
                # Absolute threshold comparisons use modelled weekly means.
                for j, k in enumerate(SITES):
                    for study, level in levels.loc[k].items():
                        mask = v[:, active, j] < level
                        prior = initial[:, active, j] < level
                        threshold.append(
                            dict(
                                **info,
                                quantity=k,
                                reference=study,
                                level_m=level,
                                **event(mask.any(1)),
                                added_events=(mask.any(1) & ~prior.any(1)).sum(),
                                week_fraction=mask.mean(),
                                minimum_p10=np.quantile(v[:, active, j].min(1), 0.1),
                                median_minimum=np.median(v[:, active, j].min(1)),
                            )
                        )
                if source == "combined":
                    if s == 100:
                        time_rows(weekly, info, v, SITES, "m")
                        time_rows(weekly, info, w[:, :, :11] / 86.4, FLUX[:11], "L/s")
                    else:
                        time_rows(weekly, info, change, SITES, "m")
                        time_rows(
                            weekly,
                            info,
                            np.stack(
                                [
                                    dq[:, :, 2] / 86.4,
                                    flow,
                                    dq[:, :, 3] / 86.4,
                                    dq[:, :, 4] / 86.4,
                                ],
                                axis=2,
                            ),
                            ["pumped", "net_stream", "lake", "storage"],
                            "L/s",
                        )
                    if kind == "later" and s == 120:
                        dates = observed().index
                        for key, values, labels in [
                            ("levels", pred, SITES),
                            ("drawdown", change, SITES),
                            ("stream_change", dq[:, :, 5:11] / 86.4, FLUX[5:11]),
                            ("streams", w[:, :, 5:11] / 86.4, FLUX[5:11]),
                        ]:
                            spec.append(modes(values, labels, dates, key, OUT))
                        np.savez_compressed(
                            OUT / "paired.npz",
                            drawdown=change,
                            net_stream=flow,
                            pumped=dq[:, :, 2] / 86.4,
                            storage=dq[:, :, 4] / 86.4,
                            lake=dq[:, :, 3] / 86.4,
                        )
    for name, records in [
        ("impacts", rows),
        ("exceedance", freq),
        ("penetration", threshold),
        ("weekly", weekly),
        ("response_checks", checks),
    ]:
        save(pd.DataFrame(records), name)
    save(pd.concat(spec), "spectrum")
    convergence()


def basis(x):
    y = x.reshape(len(x), -1)
    sd = y.std(axis=0, ddof=1)
    active = sd > max(1.0e-9, 1.0e-9 * sd.max())
    gram = np.zeros_like(y)
    gram[:, active] = (y[:, active] - y[:, active].mean(0)) / sd[active]
    _, s, v = np.linalg.svd(gram, full_matrices=False)
    f = s * s / (s @ s)
    return f, v


def convergence():
    with np.load(OUT / "paired.npz") as x:
        draw = x["drawdown"]
        change = x["net_stream"]
    with np.load(OUT / "ensemble.npz") as x:
        y = x["predicted_forcing"]
    first = observed().iloc[:52]
    members = pd.read_csv(OUT / "members.csv")
    rows = []
    for target, array in [("levels", y), ("drawdown", draw), ("net_stream", change)]:
        full = basis(array)[1]
        for size in SIZES:
            for k in range(0, 128, size):
                index = slice(k, k + size)
                f, v = basis(array[index])
                _, s = scores({"subset": y[index, :52]}, first, noise_scales())
                model = s[(s.site == "all") & (s.interval == "model")].iloc[0]
                # Compare the leading spaces, invariant to sign and rotation within them.
                cos = np.cos(subspace_angles(full[:3].T, v[:3].T))
                rows.append(
                    dict(
                        output=target,
                        members=size,
                        first=k,
                        accepted=members.accepted.iloc[index].sum(),
                        median_phi=members.phi_kept.iloc[index].median(),
                        rmse_m=model.rmse_m,
                        crps_m=model.crps_m,
                        coverage80=model.coverage80,
                        width_m=model.width_m,
                        leading_fraction=f[0],
                        modes90=1 + np.searchsorted(f.cumsum(), 0.9),
                        first_alignment=abs(full[0] @ v[0]),
                        subspace3_alignment=np.square(cos).mean(),
                        **{
                            "stream_" + a: b
                            for a, b in statistics(change[index, :52].mean(1)).items()
                        },
                        **{
                            "peak_0367_" + a: b
                            for a, b in statistics(draw[index, :52, 2].max(1)).items()
                        },
                    )
                )
    save(pd.DataFrame(rows), "convergence")


if __name__ == "__main__":
    impacts()
