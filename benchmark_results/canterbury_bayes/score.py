"""Post-fit verification only. Estimators never import this module."""

import json
from functools import lru_cache
from time import perf_counter

import numpy as np
import pandas as pd

from ..canterbury_hybrid.score import HORIZONS, gaussian_abs, interval
from .errors import FOLDS, Errors
from .model import CACHE, COUNTS, OUT, case_data, peak_mib, split

COST = [*COUNTS, "wall", "numerical"]
HYDRO = [
    "t_geo",
    "t05",
    "t50",
    "t95",
    "rough",
    "t_near",
    "r_near",
    "c_near",
    "recharge",
    "c_ratio",
    "gaining",
    "losing",
    "river",
    "coast",
]


def collect(fold, n):
    """Pack independent members in order. Split large archives by initial draw."""
    rows = []
    for lo in range(0, n, 16):
        zs, ps = [], []
        for i in range(lo, lo + 16):
            stem = CACHE / f"fit{fold}_{i}"
            df = pd.read_csv(stem.with_suffix(".csv"))
            assert (df.member == i).all()
            rows.append(df)
            with np.load(stem.with_suffix(".npz")) as data:
                zs.extend(data["z"])
                ps.extend(data["pred"])
        np.savez_compressed(OUT / f"rml{fold}_{lo}.npz", z=zs, pred=ps)
    pd.concat(rows).to_csv(OUT / f"rml{fold}.csv", index=False, float_format="%.13g")


def tile_weights(tile):
    _, index, freq = np.unique(tile, return_inverse=True, return_counts=True)
    return 1.0 / (len(freq) * freq[index])


def scores(pred, y, sd, weights):
    """Pointwise exact CRPS and central 80% interval of an equal-weight normal mixture."""
    diff = pred[:, None] - pred[None, :]
    crps = gaussian_abs(pred - y, sd).mean(axis=0) - 0.5 * gaussian_abs(
        diff, np.sqrt(2) * sd
    ).mean(axis=(0, 1))
    a, b = interval(pred, sd, 0.1), interval(pred, sd, 0.9)
    below = y < a
    above = y > b
    r = pred.mean(axis=0) - y
    metrics = {}
    for label, w in [("", np.full(len(y), 1 / len(y))), ("tile_", weights)]:
        metrics.update(
            {
                label + "rmse": np.sqrt(w @ (r * r)),
                label + "bias": w @ r,
                label + "coverage": w @ (~(below | above)),
                label + "width": w @ (b - a),
                label + "crps": w @ crps,
            }
        )
    return metrics


@lru_cache(maxsize=1)
def observations():
    return split(case_data())


@lru_cache(maxsize=4)
def conditioning(fold, mode):
    e = Errors(fold, mode)
    xy = observations()[1]
    gain, s = e.conditional(xy[e.test])
    return e, gain, s


def verify(pred, fold, mode="spatial", condition=True):
    e, gain, s = conditioning(fold, mode)
    y = observations()[2][e.test]
    raw = pred[:, e.test]
    sd = e.sd[e.test]
    delta = e.y - pred[:, e.train]
    weights = tile_weights(e.blocks[e.test])
    fields = scores(raw, y, sd, weights)
    train = delta.mean(axis=0) ** 2
    if condition:
        mu = raw + delta @ gain.T
    else:
        mu = raw
        s = np.full_like(sd, np.hypot(e.nugget, e.spatial))
    forecast = scores(mu, y, np.hypot(sd, s), weights)
    return dict(
        train_rmse=np.sqrt(train.mean()),
        tile_train_rmse=np.sqrt(tile_weights(e.blocks[e.train]) @ train),
        measurement_sd=sd.mean(),
        discrepancy_sd=s.mean(),
        head_sd=raw.std(axis=0).mean(),
        conditioned_head_sd=mu.std(axis=0).mean(),
        **{"raw_" + k: v for k, v in fields.items()},
        **forecast,
    )


def hydro(frame, z):
    stats = {"latent_sd": z.std(axis=0).mean(), "max_abs_z": np.abs(z).max()}
    stats["net_loss_fraction"] = np.mean(frame.river < 0)
    stats["latent_at_guard"] = np.mean(np.abs(z) >= 12.0 - 1.0e-9)
    for key in HYDRO:
        x = frame[key].to_numpy()
        q = np.quantile(x, [0.1, 0.5, 0.9])
        for i, k in enumerate(("10", "50", "90")):
            stats[key + "_" + k] = q[i]
        stats[key + "_sd"] = x.std()
    if len(frame) > 1:
        data = np.stack(
            [
                np.log(frame.t_geo),
                np.log(frame.recharge),
                np.log(frame.c_ratio),
                frame.river,
                frame.coast,
            ]
        )
        corr = np.corrcoef(data)
        for i, j in zip(*np.triu_indices(5, 1), strict=True):
            keys = ["T", "R", "C", "net", "sea"]
            stats[f"corr_{keys[i]}_{keys[j]}"] = corr[i, j]
    return stats


def archive(stem):
    df = pd.read_csv(OUT / f"{stem}.csv")
    with np.load(OUT / f"{stem}.npz") as d:
        z, p = d["z"], d["pred"]
    if len(z) < len(df):
        zs, ps = [z], [p]
        for i in range(len(z), len(df), len(z)):
            with np.load(OUT / f"{stem}_trial{i}.npz") as part:
                zs.append(part["z"])
                ps.append(part["pred"])
        z, p = np.vstack(zs), np.vstack(ps)
    assert len(z) == len(df) == len(p)
    return df, z, p


def rate(fold):
    """Serial equivalent cost of estimating discrepancy from the first 16 prior fields."""
    df = pd.read_csv(OUT / "prior.csv").iloc[1:17]
    meta = json.loads((OUT / f"error{fold}.json").read_text())
    cost = df[COST].sum()
    cost["wall"] += df.build.iloc[0] + meta["wall"]
    return cost


def record(
    fold,
    method,
    step,
    df,
    z,
    p,
    idx,
    cost,
    peak,
    mode="spatial",
    condition=True,
    child=0.0,
):
    selected = df.loc[idx]
    tag = {"fold": fold, "method": method, "n": len(idx), "step": step}
    point = dict(
        **tag,
        **cost.to_dict(),
        peak_mib=peak,
        child_mib=child,
        **verify(p[idx], fold, mode, condition),
    )
    if "loss" in selected:
        point["mean_loss"] = selected.loss.mean()
    return point, dict(**tag, **hydro(selected, z[idx]))


def deterministic(fold):
    df, z, p = archive("prior")
    for method, idx in [
        ("centre", [0]),
        ("centre+GP", [0]),
        ("prior", list(range(1, 65))),
    ]:
        cost = df.loc[idx, COST].sum()
        cost["wall"] += df.build.iloc[0]
        if method == "centre+GP":
            cost += rate(fold)
        yield record(
            fold,
            method,
            0,
            df,
            z,
            p,
            idx,
            cost,
            df.loc[idx, "peak_mib"].max(),
            mode="spatial" if method == "centre+GP" else "measurement",
        )
    for path in sorted(OUT.glob(f"map{fold}_*.csv")):
        stem = path.stem
        _, stage, mode, *other = stem.split("_")
        label = stage if mode == "spatial" else mode
        if other:
            label = "robust"
        df, z, p = archive(stem)
        checkpoints = {len(df)}
        if label == "joint":
            for horizon in HORIZONS:
                checkpoints.add(
                    int((df.wall + df.prep + rate(fold)["wall"] <= horizon).sum())
                )
        for step in sorted(checkpoints - {0}):
            trials = df.iloc[:step]
            cost = trials.iloc[-1][COST].copy()
            cost["wall"] += df.prep.iloc[0]
            if mode != "measurement":
                cost += rate(fold)
            yield record(
                fold,
                "MAP-" + label,
                step,
                df,
                z,
                p,
                [trials.loss.idxmin()],
                cost,
                trials.peak_mib.max(),
                mode,
            )


def rml_results(fold):
    frame = pd.read_csv(OUT / f"rml{fold}.csv")
    count = frame.member.nunique()
    zs, ps = [], []
    for lo in range(0, count, 16):
        with np.load(OUT / f"rml{fold}_{lo}.npz") as data:
            zs.extend(data["z"])
            ps.extend(data["pred"])
    z, p = np.array(zs), np.array(ps)
    assert len(frame) == len(z) == len(p)
    base = pd.read_csv(OUT / f"map{fold}_joint_spatial.csv").iloc[-1]
    lap = json.loads((OUT / f"lap{fold}.json").read_text())
    shared = rate(fold) + base[COST] + pd.Series(lap)[COST]
    shared["wall"] += base.prep + frame.prep.iloc[0]
    for n in (16, 32, 64):
        if n > count:
            continue
        members = frame[frame.member < n]
        for step in range(1, int(members.forward.max()) + 1):
            prefix = members[members.forward <= step]
            group = prefix.groupby("member")
            idx = group.loss.idxmin().to_numpy()
            cost = group.tail(1)[COST].sum() + shared
            peak = max(base.peak_mib, lap["peak_mib"], prefix.peak_mib.max())
            yield record(fold, "RML", step, frame, z, p, idx, cost, peak)


def ies_results(fold):
    for path in sorted(OUT.glob(f"ies{fold}_*_accepted.csv")):
        stem = path.name.removesuffix("_accepted.csv")
        df, z, p = archive(stem)
        indices = np.load(OUT / f"{stem}.npz")["indices"]
        meta = json.loads((OUT / f"error{fold}.json").read_text())
        for row, idx in zip(pd.read_csv(path).itertuples(), indices, strict=True):
            # IES reuses the 16 prior solves for discrepancy. The wall time
            # already includes every cached member once.
            cost = pd.Series(
                {
                    "wall": row.wall + row.prep + meta["wall"],
                    "numerical": row.numerical,
                    "forward": row.runs,
                    "adjoint": 0,
                    "tangent": 0,
                }
            )
            method = "IES-reg" if stem.endswith("_reg") else "IES"
            yield record(
                fold,
                method,
                row.step,
                df,
                z,
                p,
                idx,
                cost,
                df.peak_mib.iloc[row.runs - 1],
                child=df.child_mib.max(),
            )


def pooled(progress):
    """Combine disjoint test observations and tiles. Training sets overlap."""
    meta = [json.loads((OUT / f"error{fold}.json").read_text()) for fold in FOLDS]
    rows = []
    # Compare the same update number, except for MAP, where convergence can
    # terminate the deterministic optimisation before the evaluation cap.
    final = progress.groupby(["fold", "method", "n"]).tail(1)
    selected = pd.concat(
        [
            final[~final.method.isin(["IES", "RML", "IES-reg"])].assign(step=-1),
            progress[progress.method.isin(["RML", "IES", "IES-reg"])],
        ]
    )
    for (method, n, step), d in selected.groupby(["method", "n", "step"]):
        if len(d) != len(FOLDS):
            continue
        d = d.sort_values("fold")
        assert list(d.fold) == list(FOLDS)
        row = {
            "method": method,
            "n": n,
            "step": step,
            "median_s": d.wall.median(),
            "median_numerical_s": d.numerical.median(),
        }
        for key in d.columns:
            if key in ("train_rmse", "tile_train_rmse"):
                continue
            if key.endswith(("rmse", "bias", "width", "coverage", "crps")):
                weights = [
                    entry["tiles" if "tile" in key else "test"] for entry in meta
                ]
                row[key] = (
                    np.sqrt(np.average(d[key] ** 2, weights=weights))
                    if key.endswith("rmse")
                    else np.average(d[key], weights=weights)
                )
        rows.append(row)
    return pd.DataFrame(rows)


def summarise():
    start = perf_counter()
    rows, fields = [], []
    for fold in FOLDS:
        for result in (deterministic, ies_results, rml_results):
            for point, field in result(fold):
                rows.append(point)
                fields.append(field)
    progress = pd.DataFrame(rows)
    budgets = []
    for horizon in HORIZONS:
        eligible = progress[progress.wall <= horizon]
        mask = eligible.method.isin(["MAP-joint", "RML", "IES", "IES-reg", "centre+GP"])
        final = eligible[mask].groupby(["fold", "method", "n"]).tail(1)
        budgets.append(final.assign(ceiling=horizon))
    for name, table in [
        ("predictions", progress),
        ("pooled", pooled(progress)),
        ("hydro", pd.DataFrame(fields)),
        ("budgets", pd.concat(budgets)),
    ]:
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")
    meta = {"score_wall": perf_counter() - start, "peak_mib": peak_mib()}
    (OUT / "scoring.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    summarise()
