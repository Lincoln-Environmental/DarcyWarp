"""Compare the joint fit, bounded Laplace, hybrid randomised fits and ES-MDA."""

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from assess_audit import WINDOWS, noise_scales, observed
from assess_fit import correlation, whiten
from assess_ies import linear
from assess_members import hybrid
from assess_tangent import OUT, WORK, N, save
from joint_bounds import sample
from joint_physics import BASE, NAMES, SCALE
from joint_predictions import scores, statistics

SIZES = (16, 32, 64, 128)


def forcings(n):
    return np.random.default_rng(41981).standard_normal((n, 5))


def design(h, z, tail=True, force=False):
    """Expansion about the fitted centre, with one tail direction per paired draw."""
    n = len(z)
    c = np.zeros((n, 175))
    c[:, :41] = z[:, :41] - h.z
    if z.shape[1] == 42:
        c[:, 41] = z[:, 41] - z[:, 37]
    if tail:
        c[:, 42:170] = np.eye(n, 128)
    if force:
        c[:, -5:] = forcings(n)
    return c


def response(kind="later", scale=100):
    with np.load(WORK / f"{kind}_{scale}_response.npz") as x:
        return dict(x)


def predict(c, d, key="means", anchor=None):
    a = d[key] if anchor is None else anchor
    b = d[{"means": "dmean", "ends": "dhead", "flux": "dflux"}[key]]
    return a + (c @ b.reshape(-1, 175).T).reshape((len(c), *a.shape))


def laplace(h, n):
    """Condition K on truncated regional draws in the 41-dimensional approximation."""
    a = h.fit
    G = a.w[:, None] * h.J
    C = np.linalg.inv(np.eye(len(h.z)) + G.T @ G)
    mu = C @ (G.T @ (a.w * (a.t.y - h.y) + G @ h.z))
    m = a.n
    r = sample(mu[m:], C[m:, m:], h.z[m:], chains=n, keep=1, seed=213738)[0]
    B = np.linalg.solve(C[m:, m:], C[m:, :m])
    L = np.linalg.cholesky(C[:m, :m] - C[:m, m:] @ B)
    k = mu[:m] + (r - mu[m:]) @ B + h.prior[:n, :m] @ L.T
    return np.column_stack([k, r])


def correlated(h, n):
    """Change the calibration likelihood only. Same bound, geometry and perturbations."""
    a = h.fit
    groups = correlation(a.t)
    G = whiten(groups, a.w[:, None] * h.J)
    M = np.vstack([G, np.eye(len(h.z))])
    b = whiten(groups, a.w[:, None] * (a.t.y[:, None] - h.y[:, None] - h.extra[:, :n]))
    sol = []
    for i in range(n):
        rhs = np.r_[b[:, i] + G @ h.z + h.noise[i], h.prior[i]]
        r = lsq_linear(M, rhs, bounds=a.bounds, method="bvls", tol=1.0e-11)
        if not r.success:
            raise ArithmeticError(r.message)
        sol.append(r.x)
    return np.array(sol)


def collect(h, n):
    rows = []
    initial = []
    kept = []
    ystart = []
    ybest = []
    for i in range(n):

        def load(key, i=i):
            with np.load(h.folder / f"{i:03d}_{key}.npz") as s:
                return dict(s)

        decision = load("choice")
        x = load("linear")
        y = load("corrected")
        np.testing.assert_allclose(x["z"], h.initial(i), rtol=0.0, atol=1.0e-8)
        np.testing.assert_allclose(
            y["z"], x["z"] + decision["alpha"] * decision["increment"]
        )
        accept = bool(decision["accept"])
        assert accept == bool(y["loss"] < x["loss"])
        w = y if accept else x
        for test in (x, y):
            np.testing.assert_allclose(test["loss"], h.loss(i, test["z"], test["pred"]))
            assert (
                test["trace"].shape[0] == 259 and np.max(test["trace"][:, 3]) < 1.0e-8
            )
            assert np.isfinite(test["end"]).all()
        initial.append(x["z"])
        kept.append(w["z"])
        ystart.append(x["pred"])
        ybest.append(w["pred"])
        rows.append(
            {
                "member": i,
                "accepted": accept,
                "alpha": float(decision["alpha"]),
                "retries": sum(len(t.get("retries", [])) for t in (x, y)),
                "worst_residual": max(b["trace"][:, 3].max() for b in (x, y)),
                "loss_start": float(x["loss"]),
                "loss_trial": float(y["loss"]),
                "loss_kept": float(w["loss"]),
                "phi_start": float(x["phi"]),
                "phi_trial": float(y["phi"]),
                "phi_kept": float(w["phi"]),
                "cpu_seconds": float(decision.get("cpu", np.nan)),
                "wall_seconds": float(x["elapsed"] + y["elapsed"]),
                "worst_closure": max(abs(b["flux"][:, -1]).max() for b in (x, y)),
            }
        )
    return pd.DataFrame(rows), *map(np.asarray, (initial, kept, ystart, ybest))


def summary(h, z, y):
    t = h.fit.t
    reg = t.t.group.isin(["h_hf", "h_hf_riv"]).to_numpy()
    e = y - t.y
    avg = e.mean(0)
    phi = np.sum((e * t.w) ** 2, axis=1)
    return {
        "members": len(y),
        "median_phi": np.median(phi),
        "mean_phi": phi.mean(),
        "phi_of_mean": np.sum((avg * t.w) ** 2),
        "river_phi_of_mean": np.sum((avg[-6:] * t.w[-6:]) ** 2),
        "mean_regular_rmse": np.sqrt((avg[reg] ** 2).mean()),
        "regular_spread": np.sqrt(y[:, reg].var(0).mean()),
        "mean_distance": np.mean(np.linalg.norm(z - h.z, axis=1)),
    }


def compare(h, states, n, include_ies):
    start, kept, ystart, ybest = states
    data = [dict(method="joint", **summary(h, h.z[None], h.y[None]))]
    for size in sorted(set([v for v in (16, 24, 32, 64, 128) if v <= n] + [n])):
        for key, z, y in [("start", start, ystart), ("hybrid", kept, ybest)]:
            data.append(dict(method=key, **summary(h, z[:size], y[:size])))
    if include_ies:
        for j in range(3):
            with np.load(WORK / f"ies16_{j}.npz") as x:
                data.append(dict(method=f"ies_stage{j}", **summary(h, x["z"], x["y"])))
        for j in (1, 2):
            with np.load(WORK / f"global16_{j}.npz") as x:
                data.append(
                    dict(method=f"global_stage{j}", **summary(h, x["z"], x["y"]))
                )
    return pd.DataFrame(data)


def later_scores(draws, folder=OUT):
    obs = observed()
    rows = []
    for name, (i, j) in WINDOWS.items():
        frame, stats = scores(
            {label: x[:, i:j] for label, x in draws.items()},
            obs.iloc[i:j],
            noise_scales(),
        )
        stats["period"] = name
        rows.append(stats)
        if name == "all" and folder is not None:
            frame.to_csv(folder / "predictions.csv", index=False, float_format="%.11g")
    return pd.concat(rows, ignore_index=True)


def linear_sensitivity(h, d, anchor):
    obs = observed().iloc[:52]
    rows = []
    for n in SIZES:
        for local in [False, True]:
            for it in (1, 2, 3):
                z, y = linear(h, n, local, it)[-1]
                forecasts = predict(design(h, z), d, anchor=anchor)[:, :52]
                _, s = scores({"linear": forecasts}, obs, noise_scales())
                r = s[(s.interval == "model") & (s.site == "all")].iloc[0]
                rows.append(
                    dict(
                        localised=local,
                        updates=it,
                        **summary(h, z, y),
                        later_rmse_m=r.rmse_m,
                        coverage80=r.coverage80,
                        width_m=r.width_m,
                        crps_m=r.crps_m,
                    )
                )
    return pd.DataFrame(rows)


def schedule(seconds, workers):
    """Greedy dispatch to identical workers. No queuing or I/O overhead."""
    loads = np.zeros(workers)
    for s in seconds:
        loads[np.argmin(loads)] += s
    return loads.max()


def costs(rows):
    times = {
        label: np.array(
            [
                np.load(WORK / f"{label if j else 'ies'}16_{j}.npz")["clock"]
                for j in range(3)
            ]
        )
        for label in ("ies", "global")
    }
    derivative = np.load(WORK / "tangent.npz")["seconds"].item()
    unit = rows.cpu_seconds.dropna().median()
    result = []
    for num in (1, 4, 16):
        for size in (16, 24, 32, 64, 128):
            b = rows.iloc[:size]
            cost = b.cpu_seconds.fillna(unit).values
            result.append(
                {
                    "method": "hybrid",
                    "workers": num,
                    "members": size,
                    "forward_calls": size * 2,
                    "cpu_imputed": b.cpu_seconds.isna().sum(),
                    "estimated_forward_cpu_s": cost.sum(),
                    "scheduled_s": schedule(cost, num),
                    "sensitivity_pass_wall_s": derivative,
                    "scheduled_plus_pass_s": schedule(cost, num) + derivative,
                }
            )
        for label, timing in times.items():
            total = sum(schedule(job[:, 0], num) for job in timing)
            result.append(
                {
                    "method": label,
                    "workers": num,
                    "members": 16,
                    "forward_calls": 48,
                    "cpu_imputed": 0,
                    "estimated_forward_cpu_s": timing[:, :, 0].sum(),
                    "scheduled_s": total,
                    "sensitivity_pass_wall_s": 0.0,
                    "scheduled_plus_pass_s": total,
                }
            )
    save(pd.DataFrame(result), "timing")
    save(
        pd.DataFrame(
            [
                {
                    "method": label,
                    "stage": j,
                    "member": i,
                    "cpu_s": t[0],
                    "wall_s": t[1],
                }
                for label, timing in times.items()
                for j, stage in enumerate(timing)
                for i, t in enumerate(stage)
            ]
        ),
        "ies_timing",
    )


def parameter_table(draws):
    rows = []
    for method, z in draws.items():
        data = BASE * np.exp(z[:, 31:41] * SCALE)
        for k, name in enumerate(NAMES):
            v = data[:, k]
            rows.append(
                dict(method=method, members=len(z), parameter=name, **statistics(v))
            )
    return pd.DataFrame(rows)


def replays(method, n, scale=100):
    values = []
    for i in range(n):
        with np.load(WORK / f"check_{method}_{i}_{scale}.npz") as x:
            assert np.max(x["trace"][:, 3]) < 1e-8 and len(x["trace"]) == 86
            assert abs(x["flux"][:, -1]).max() < 0.5
            values.append((x["means"], x["flux"]))
    return {
        k: np.stack([a[j] for a in values]) for j, k in enumerate(("means", "flux"))
    }


def analyse(n=N, preview=False):
    h = hybrid()
    rows, *states = collect(h, n)
    start, kept, ystart, ybest = states
    d = response()
    anchor = np.load(WORK / "later_100_fine.npz")["means"]
    comparisons = compare(h, states, n, not preview)
    print(comparisons.to_string(index=False), flush=True)
    z = {
        "start": start,
        "hybrid": kept,
        "laplace": laplace(h, n),
        "correlated_linear": correlated(h, n),
    }
    if not preview:
        with np.load(WORK / "ies16_2.npz") as e:
            z["ies16"] = e["z"]
            ies_y = e["y"]
        with np.load(WORK / "global16_2.npz") as e:
            z["global16"] = e["z"]
            global_y = e["y"]
    samples = {"joint": anchor[None]}
    for label, q in z.items():
        c = design(h, q, tail=label != "laplace")
        samples[label] = predict(c, d, anchor=anchor)
        c[:, -5:] = forcings(len(q))
        samples[label + "_forcing"] = predict(c, d, anchor=anchor)
    if not preview:
        weekly = np.load(WORK / "centre_weekly_100.npz")["means"]
        for label, method, num in [
            ("hybrid", "hybrid", n),
            ("ies16", "ies", 16),
            ("global16", "global", 16),
        ]:
            x = replays(method, num)["means"]
            samples[label + "_tangent"] = samples[label]
            samples[label + "_weekly"] = x
            weather = samples[label + "_forcing"] - samples[label]
            samples[label] = x + (anchor - weekly)
            samples[label + "_forcing"] = samples[label] + weather
    for count in (16, 24, 32, 64):
        if count < n:
            samples[f"hybrid{count}"] = samples["hybrid"][:count]
            samples[f"hybrid{count}_forcing"] = samples["hybrid_forcing"][:count]
    samples["forcing_only"] = predict(
        design(h, np.tile(h.z, (n, 1)), tail=False, force=True), d, anchor=anchor
    )
    table = later_scores(samples, None if preview else OUT)
    print(
        table[
            (table.period == "complete")
            & (table.site == "all")
            & (table.interval == "model")
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )
    if preview:
        return
    save(comparisons, "methods")
    save(parameter_table(z), "parameters")
    save(rows, "members")
    save(table, "scores")
    costs(rows)
    save(linear_sensitivity(h, d, anchor), "ies_linear")
    np.savez_compressed(
        OUT / "ensemble.npz",
        **z,
        centre=h.z,
        prior=h.prior,
        noise=h.noise,
        tail_response=h.extra.T,
        forcing=forcings(n),
        start_y=ystart,
        hybrid_y=ybest,
        ies_y=ies_y,
        global_y=global_y,
        predicted=samples["hybrid"],
        predicted_forcing=samples["hybrid_forcing"],
        ies_forcing=samples["ies16_forcing"],
        global_forcing=samples["global16_forcing"],
    )
    return h, kept


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        analyse(int(sys.argv[1]), True)
    else:
        analyse()
