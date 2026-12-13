"""Full-horizon independent native MF6 evaluations for matched experiments."""

import json
import shutil
from pathlib import Path

import numpy as np

from freyberg.budget import N
from freyberg.design import HDS, MONTHS, Design, heads
from freyberg.score import adjoint, metrics, pest, predict


def evaluate(p, method):
    d = Design("model", N)
    ref = heads(Path("model") / HDS)[:, d.active]
    if method == "ies":
        root = Path(f"big{p}")
        info = json.loads((root / "budget.json").read_text())
        z, runs, _ = pest(d, p, root, info["iteration"])
        assert info["used"] == runs
    elif method == "adjoint":
        z, _, _ = adjoint(p)
    elif method == "prior":
        z = d.prior
    else:
        raise ValueError(method)
    d.folder = Path(f"test_{method}{p}")
    shutil.copytree("model", d.folder, dirs_exist_ok=True)
    fields, sim = predict(d, z)
    np.savez_compressed(f"{method}{p}.npz", z=z, fields=fields, sim=sim)
    print(method, p, metrics(d, ref, fields, sim, p or 100)["future_mm"], flush=True)


def scores(d, ref, fields, sim, p):
    row = metrics(d, ref, fields, sim, p)
    x = sim[:, max(MONTHS) + 1 :]
    truth = ref[max(MONTHS) + 1 :]
    lo, hi = np.quantile(x, [0.1, 0.9], axis=0)
    row["coverage80_pct"] = 100 * np.mean((lo <= truth) & (truth <= hi))
    row["width80_mm"] = 1000 * np.mean(hi - lo)
    n = len(x)
    row["fair_crps_mm"] = (
        n * row["future_crps_mm"] - 1000 * np.mean(abs(x - truth))
    ) / (n - 1)
    return row


if __name__ == "__main__":
    import sys

    evaluate(int(sys.argv[1]), sys.argv[2])
