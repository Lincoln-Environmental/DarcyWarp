"""Screen 100 independent starting fields over the five calibration years."""

import sys
import time

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from blank_fit import Design
from blank_results import physical, save
from blank_run import OUT, WORK, Stepper, domain, trajectory

COUNT = 100
SEED = 21051983
POOL = WORK / "starts"


def draws(d):
    # Correlation comes from the same within-zone HK penalty as the calibration.
    # A Gaussian copula with truncated normal marginals avoids clipping at limits.
    factor = np.linalg.inv(d.L) * d.unit
    sd = np.linalg.norm(factor, axis=1)
    rng = np.random.default_rng(SEED)
    u = ndtr(rng.standard_normal((COUNT, d.n)) @ factor.T / sd)
    low, high = ndtr(d.lower / sd), ndtr(d.upper / sd)
    z = sd * ndtri(low + (high - low) * u)
    assert np.isfinite(z).all() and (z >= d.lower).all() and (z <= d.upper).all()
    return z


def order(offset, stride):
    """A steady solve orders the work queue. Every draw gets its own transient evaluation."""
    d = Design(domain(False))
    m, t = d.m, d.t
    pool = draws(d)
    POOL.mkdir(parents=True, exist_ok=True)
    engine = Stepper(m)
    for index in range(offset, COUNT, stride):
        path = POOL / f"steady{index:03d}.npz"
        if path.exists():
            continue
        z = pool[index]
        d.apply(z)
        f = m.period(0)
        old = np.full(m.n, f.lake[f.ghb > 0].mean())
        try:
            h, _a = engine.advance(old, 0, tol=1e-7)
            head = np.where(t.convertible & (h[t.cell] <= t.bot), t.dry, h[t.cell])
            rough = np.sum(((head - t.y[:-6]) * t.w[:-6]) ** 2)
        except ArithmeticError as exc:
            print("steady failure", index, exc, flush=True)
            rough = np.inf
        np.savez(path, z=z, rough=rough)
        print("steady", index, rough, flush=True)


def priority(pool):
    values = []
    for i in range(COUNT):
        with np.load(POOL / f"steady{i:03d}.npz") as f:
            np.testing.assert_allclose(f["z"], pool[i], rtol=1e-10, atol=1e-12)
            values.append(float(f["rough"]))
    return np.asarray(values)


def threshold():
    # Completed files are installed atomically. Taking a slightly out-of-date
    # threshold can only make a worker solve more weeks.
    scores = []
    for path in POOL.glob("[0-9][0-9][0-9].npz"):
        with np.load(path) as f:
            if "loss" in f.files:
                scores.append(float(f["loss"]))
    return 1.001 * sorted(scores)[2] if len(scores) >= 3 else np.inf


def screen(offset, stride):
    d = Design(domain(False))
    pool = draws(d)
    indices = np.argsort(priority(pool), kind="stable")
    for index in indices[offset::stride]:
        path = POOL / f"{index:03d}.npz"
        if path.exists():
            with np.load(path) as old:
                np.testing.assert_allclose(
                    old["z"], pool[index], rtol=1e-10, atol=1e-12
                )
            continue
        start = time.perf_counter()
        z = pool[index]
        d.apply(z)
        penalty = np.linalg.norm(d.L @ z) ** 2
        limit = threshold()
        print("start", index, limit, flush=True)
        try:
            a = trajectory(d.m, d.t, unpack=False, tol=1e-7, phi_limit=limit - penalty)
        except ArithmeticError as exc:
            print("failed", index, exc, flush=True)
            (POOL / f"{index:03d}.log").write_text(str(exc))
            continue
        v = a["pred"]
        keep = np.isfinite(v)
        bound = np.sum((d.t.w[keep] * (v[keep] - d.t.y[keep])) ** 2) + penalty
        score = d.score(z, v) if keep.all() else {}
        if not score and not bound > limit:
            raise ArithmeticError("incomplete evaluation")
        temp = path.with_suffix(".part.npz")
        np.savez_compressed(
            temp,
            z=z,
            pred=v,
            trace=a["trace"],
            seconds=time.perf_counter() - start,
            closure=a["flux"][:, -1],
            retries=len(a["retries"]),
            limit=limit,
            **score,
        )
        temp.replace(path)
        print(
            "complete",
            index,
            len(a["trace"]) - 1,
            bound,
            time.perf_counter() - start,
            flush=True,
        )


def rank():
    d = Design(domain(False))
    x = draws(d)
    rough = priority(x)
    labels = []
    pred = []
    for i, z in enumerate(x):
        with np.load(POOL / f"{i:03d}.npz") as f:
            np.testing.assert_allclose(f["z"], z, rtol=1e-10, atol=1e-12)
            weeks = len(f["trace"]) - 1
            v = f["pred"]
            keep = np.isfinite(v)
            np.testing.assert_array_equal(keep, d.t.t.nper.to_numpy() <= weeks)
            penalty = np.linalg.norm(d.L @ z) ** 2
            minimum = np.sum((d.t.w[keep] * (v[keep] - d.t.y[keep])) ** 2) + penalty
            score = d.score(z, v) if keep.all() else {}
            labels.append(
                {
                    "draw": i,
                    "weeks": weeks,
                    "minimum_loss": minimum,
                    "penalty": penalty,
                    **score,
                    "queue_estimate": rough[i],
                    "max_error": f["trace"][:, 3].max(),
                    "max_closure": abs(f["closure"]).max(),
                    "retries": int(f["retries"]),
                    "seconds": float(f["seconds"]),
                }
            )
            pred.append(v)
    table = (
        pd.DataFrame(labels)
        .sort_values(["loss", "draw"], kind="stable")
        .reset_index(drop=True)
    )
    selected = table.iloc[:3]
    assert selected.loss.notna().all()
    assert table.loc[table.weeks < 258, "minimum_loss"].gt(selected.loss.max()).all()
    table.insert(0, "selected_rank", np.where(table.index < 3, table.index + 1, np.nan))
    out = pd.DataFrame(np.stack([physical(d, z) for z in x]), columns=d.names)
    out.insert(0, "draw", np.arange(COUNT))
    OUT.mkdir(exist_ok=True, parents=True)
    save(table, "screen")
    save(out, "starts")
    np.savez_compressed(OUT / "screen.npz", z=x, pred=pred)
    print(table.head())
    return selected.draw.to_numpy()


if __name__ == "__main__":
    if sys.argv[1:2] == ["order"]:
        order(*map(int, sys.argv[2:]))
    elif len(sys.argv) == 1:
        rank()
    else:
        screen(*map(int, sys.argv[1:]))
