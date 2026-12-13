"""Replay localized IES at an earlier update for an equal-count comparison."""

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from freyberg.budget import N
from freyberg.design import HDS, Design, heads
from freyberg.score import pest, predict
from freyberg.validation import scores


def run(p, step):
    info = json.loads(Path(f"big{p}/budget.json").read_text())
    root = Path(f"big{p}")
    if not 0 < step <= info["iteration"]:
        raise ValueError("Requested checkpoint was not completed")
    d = Design("model", N)
    ref = heads(Path("model") / HDS)[:, d.active]
    z, runs, _ = pest(d, p, root, step)
    assert runs == (step + 1) * N
    d.folder = Path(f"control{p}")
    shutil.copytree("model", d.folder, dirs_exist_ok=True)
    fields, sim = predict(d, z)
    row = {
        "method": "localized_equal_updates",
        "members": N,
        "cpu": info["times"][runs // N - 1],
        "evaluations": runs,
        **scores(d, ref, fields, sim, p),
    }
    pd.DataFrame([row]).to_csv(f"control{p}.csv", index=False, float_format="%.9g")
    print(p, step, row["future_mm"], flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
