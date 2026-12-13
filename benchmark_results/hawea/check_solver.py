"""Compare one fully nonlinear transient step with the stock CPU Krylov path."""

import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import run_dw
from direct import cpu_direct


def check():
    model = run_dw.setup()
    m = model.model
    heads = []
    records = []
    for name, backend in (("direct", cpu_direct), ("standard", nullcontext)):
        with patch.object(run_dw, "cpu_direct", backend):
            start = time.time()
            with run_dw.simulation(model, run_dw.steady_seed(), m.kx) as (
                _solver,
                advance,
            ):
                h, d = advance(1, 0)
                print(name, d, flush=True)
                heads.append(h[m.active].copy())
                records.append(dict(backend=name, seconds=time.time() - start, **d))
    err = heads[0] - heads[1]
    print("RMSE", np.sqrt(np.mean(err**2)), abs(err).max())
    table = pd.DataFrame(records)
    table["comparison_rmse_m"] = np.sqrt(np.mean(err**2))
    table["comparison_max_m"] = abs(err).max()
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/solver_check.csv", index=False, float_format="%.10g")
    if np.sqrt(np.mean(err**2)) > 0.001:
        raise ValueError("Solvers differ by over 1 mm RMS")


if __name__ == "__main__":
    check()
