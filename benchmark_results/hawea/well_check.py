"""Audit realised abstraction, including the NWT upper-layer well that goes dry."""

import argparse
from pathlib import Path

import flopy
import numpy as np
import pandas as pd


def table(other=None):
    d = np.load("data/nwt.npz")
    wells = d["wel"]
    ix = tuple(wells[0, :, :3].astype(int).T - 1)
    nodes = np.ravel_multi_index(ix, d["ib"].shape) + 1
    source = flopy.utils.CellBudgetFile("nwt/final_opt_model.cbc")
    converted = flopy.utils.CellBudgetFile("model/hawea.cbc", precision="double")
    heads = flopy.utils.HeadFile("model/hawea.hds", precision="double")
    raw = flopy.utils.HeadFile(other, precision="double") if other else None
    original = d["head"]
    records = []
    for p in range(259):
        at = (4 if p else 0, p)
        n = source.get_data(text="WELLS", kstpkper=at)[0]
        m = converted.get_data(text="WEL", kstpkper=at)[0]
        assert np.array_equal(n.node, nodes) and np.array_equal(m.node, nodes)
        request = wells[p, :, 3]
        # Archived NWT flows are single precision. Skip round-off differences.
        changed = (abs(n.q - request) > 0.05) | (abs(m.q - request) > 0.05)
        for cell in np.flatnonzero(changed):
            k, i, j = (int(v[cell]) for v in ix)
            row = {
                "period": p,
                "k": k,
                "i": i,
                "j": j,
                "requested_m3_day": -request[cell],
                "nwt_m3_day": -float(n.q[cell]),
                "mf6_m3_day": -m.q[cell],
                "nwt_layer2_m": original[p, 1, i, j],
                "mf6_layer2_m": heads.get_data(kstpkper=at)[1, i, j],
            }
            if raw is not None:
                row["listed_only_layer2_m"] = raw.get_data(kstpkper=at)[1, i, j]
            records.append(row)
    source.close()
    converted.close()
    heads.close()
    if raw is not None:
        raw.close()
    results = pd.DataFrame(records)
    assert len(results) > 0
    assert (abs(results.requested_m3_day - results.nwt_m3_day) > 0.05).sum() == 6
    Path("results").mkdir(exist_ok=True)
    results.to_csv("results/abstraction.csv", index=False, float_format="%.10g")
    print(results.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--listed-heads",
        type=Path,
        help="Optional original MF6 experiment run with build.py --listed-rates",
    )
    table(parser.parse_args().listed_heads)
