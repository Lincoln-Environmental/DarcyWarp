"""Extend the Freyberg comparison to 2% and 3% grid sampling."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from freyberg import rml, single, sketch
from freyberg.adjoint import Inverse
from freyberg.budget import run
from freyberg.design import HDS, heads
from freyberg.dw_ies import Driver
from freyberg.dw_score import checkpoint
from freyberg.rank_test import contract, cpu
from freyberg.rml_confirm import FRESH
from freyberg.score import predict
from freyberg.workflow import design
from freyberg.workflow_best import audit
from freyberg.workflow_match import match
from freyberg.workflow_report import OUT, chart
from freyberg.workflow_report import run as report
from freyberg.workflow_score import evaluate, save_scores

DENSITIES = (2, 3)
CAP = 870


def center(p):
    with np.load(f"single{p}.npz") as a:
        j = checkpoint(a["cpu"], 200)
        return a["z"][j], float(a["cpu"][j])


def calibrate(p):
    if not Path(f"single{p}.npz").exists():
        single.run(p, limit=200)
    z, seconds = center(p)
    if not Path(f"verified{p}.npz").exists():
        sketch.run(p, z)
    with np.load(f"verified{p}.npz") as a:
        s, v = a["s"][:160], a["basis"][:160]
        data = dict(
            map_cpu=seconds,
            rank=len(s),
            **{k: float(a[k]) for k in ("cpu", "fd", "dot")},
        )
    np.testing.assert_allclose(v @ v.T, np.eye(len(s)), atol=1e-10)
    assert len(s) == min(160, 3 * len(design(32).select(p)))
    inv = Inverse()
    for i in FRESH:
        rml.fit(inv, p, i, limit=8, posterior=(z, s, v))
    paths, times = [], []
    for i in FRESH:
        with np.load(f"fit_{p}_{i}.npz") as a:
            paths.append(a["z"])
            times.append(a["cpu"])
    paths = np.stack(paths)
    assert paths.shape == (32, 9, z.size)
    np.testing.assert_allclose(
        paths[:, 0], z + contract(design(32).prior, s, v), atol=1e-12
    )
    totals = np.sum(times, axis=0)
    totals[0] = 0
    data["sketch_cpu"] = data.pop("cpu")
    data["rml_cpu"] = totals.tolist()
    Path(f"cost{p}.json").write_text(json.dumps(data))
    print(data, flush=True)


def ies(p, n):
    run(
        p,
        localized=True,
        members=n,
        cap=CAP,
        driver=Driver(n, cached=n == 100),
        design=design(n),
    )


def curve(p):
    info = json.loads(Path(f"cost{p}.json").read_text())
    return info["map_cpu"] + info["sketch_cpu"] + pd.Series(info["rml_cpu"])


def costs(p):
    info = json.loads(Path(f"cost{p}.json").read_text())
    return {
        "map_cpu": info["map_cpu"],
        "sketch_cpu": info["sketch_cpu"],
        "rml_cpu": info["rml_cpu"][-1],
    }


def score(p, n):
    if n:
        evaluate(n, p, ies_cap=CAP)
        audit(n, p)
        return
    root = Path(f"rml_{p}")
    root.mkdir(exist_ok=True)
    d = design(32)
    ref = heads(Path("model") / HDS)[:, d.active]
    d.folder = root / "eval"
    shutil.copytree("model", d.folder, dirs_exist_ok=True)
    z = []
    for i in FRESH:
        with np.load(f"fit_{p}_{i}.npz") as a:
            z.append(a["z"][8])
    z = np.stack(z)
    start = cpu()
    fields, sim = predict(d, z)
    save_scores(root, d, p, ref, fields, sim, z, cpu() - start, "RML", {})


def common(n):
    roots = [Path(f"dw{n}_{p}") for p in DENSITIES]
    step = min(
        json.loads((root / "budget.json").read_text())["iteration"] for root in roots
    )
    for p in DENSITIES:
        audit(n, p, step=step)


def publish():
    report(DENSITIES, costs, CAP)
    pd.concat(
        [pd.read_csv(f"dw{n}_{p}/common.csv") for n in (32, 100) for p in DENSITIES]
    ).to_csv(OUT / "common.csv", index=False)
    diagnostics = []
    archive = {}
    for p in DENSITIES:
        data = json.loads(Path(f"cost{p}.json").read_text())
        for step, value in enumerate(data.pop("rml_cpu")):
            diagnostics.append(dict(percent=p, step=step, rml_cpu=value, **data))
        archive[f"center{p}"] = center(p)[0]
        archive[f"ix{p}"] = design(32).select(p)
        with np.load(f"verified{p}.npz") as a:
            for key in ["s", "basis"]:
                archive[f"{key}{p}"] = a[key][:160]
    np.savez_compressed(OUT / "posterior.npz", **archive)
    pd.DataFrame(diagnostics).to_csv(OUT / "steps.csv", index=False)
    earlier = pd.read_csv(sketch.ROOT / "workflow" / "scores.csv")
    chart(pd.concat([pd.read_csv(OUT / "scores.csv"), earlier[earlier.percent == 10]]))


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "publish":
        publish()
    elif task == "common":
        common(int(sys.argv[2]))
    else:
        density = int(sys.argv[2])
        if density not in DENSITIES:
            raise ValueError(density)
        if task == "fit":
            calibrate(density)
        elif task == "ies":
            ies(density, int(sys.argv[3]))
        elif task == "score":
            score(density, int(sys.argv[3]))
        elif task == "match":
            match(density, int(sys.argv[3]), Path("."), curve(density))
        else:
            raise ValueError(task)
