"""Run the pinned example in MODFLOW 6 and compare independent DarcyWarp heads."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup
from flopy.utils import CellBudgetFile

from freyberg.design import HDS, Design, heads
from freyberg.fetch import fetch


def compare():
    d = Design("model")
    a = heads(Path("model") / HDS)
    b = heads(Path("dw/darcywarp.hds"))
    for x in (a, b):
        np.testing.assert_array_equal(
            np.abs(x) < 1e10, np.broadcast_to(d.active, x.shape)
        )
    err = (b - a)[:, d.active]
    table = pd.DataFrame(
        {
            "period": np.arange(1, 26),
            "rmse_m": np.sqrt(np.mean(err**2, axis=1)),
            "max_abs_m": np.max(abs(err), axis=1),
        }
    )
    with CellBudgetFile("model/freyberg6_freyberg.cbc") as budget:
        q = np.array([x["q"].sum() for x in budget.get_data(text="SFR")])
    journal = Path("dw/darcywarp_steps.jsonl").read_text().splitlines()
    routed = np.array([json.loads(line)["sfr"]["net"] for line in journal])
    table["mf6_sfr_net_m3_day"] = q
    table["dw_sfr_net_m3_day"] = routed
    np.testing.assert_allclose(q, routed, rtol=0.001, atol=0.001)
    table.to_csv("parity.csv", index=False)
    print("head RMSE (m)", np.sqrt(np.mean(err**2)), "max (m)", np.max(abs(err)))
    if not np.max(abs(err)) < 0.001:
        raise RuntimeError("Head discrepancy exceeds 1 mm")
    return table


def run():
    folder = Path("model")
    fetch(folder)
    native = subprocess.run(
        ["mf6"], cwd=folder, text=True, capture_output=True, check=True
    )
    Path("mf.log").write_text(native.stdout)
    if (
        "Normal termination" not in native.stdout
        or "failed to converge" in native.stdout.lower()
    ):
        raise RuntimeError("Check mf.log")
    setup = Path("frey.dw")
    prepare_mf6_setup(model_directory=folder, setup_file=setup)
    report = run_mf6_model(
        model_directory=setup,
        output_directory=Path("dw"),
        device="cpu",
        reference_head_file=folder / HDS,
        verbose=False,
    )
    if report["accepted_steps"] != 25:
        raise RuntimeError(report["accepted_steps"])
    compare()


if __name__ == "__main__":
    run()
