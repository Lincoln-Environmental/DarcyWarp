"""Independent MF6.6.2 comparison using the exported joint inputs."""

import sys
from pathlib import Path

import flopy
import numpy as np
import pandas as pd

from joint_adjoint import CACHE, RESULT
from joint_fit import Fit
from joint_results import save


def compare(path, tag="joint1"):
    path = Path(path)
    f = Fit()
    dom, t = f.dom, f.t
    dom.set_field(*f.field(np.load(CACHE / f"{tag}_z.npy")))
    states = np.load(CACHE / f"{tag}_heads.npy", mmap_mode="r")
    hds = flopy.utils.HeadFile(str(path / "hawea.hds"), precision="double")
    cbc = flopy.utils.CellBudgetFile(str(path / "hawea.cbc"), precision="double")
    times = [(0, 0)] + [(4, p) for p in range(1, 259)]
    if hds.get_kstpkper() != times:
        raise ValueError("not all 259 heads available")
    balance = pd.read_csv(path / "hawea.bud.csv")
    assert len(balance) == len(dom.seq) and np.isfinite(balance.to_numpy()).all()
    pred = np.full(t.number, np.nan)
    rows = []
    for s, p in times:
        step = 7 * p - 2 if p else 0
        h = hds.get_data(kstpkper=(s, p))[dom.active]
        if not np.isfinite(h).all() or np.max(abs(h)) > 1.0e5:
            raise ArithmeticError(p)
        water = cbc.get_data(text="SFR", kstpkper=(s, p))[0]
        np.testing.assert_array_equal(water.node2, np.arange(1, 420))
        np.testing.assert_array_equal(
            water.node - 1, np.flatnonzero(dom.active)[t.routes]
        )
        flux = water.q
        qs, dq, cross = dom.leakage(dom.period(p), states[step])
        if p:
            ix, y, *_ = t.operator(p, h, (flux, dq, cross))
            pred[ix] = y
        diff = h - states[step]
        unsat = dom.cells != 0
        mismatches = unsat & ((h <= dom.bot) != (states[step] <= dom.bot))
        row = {
            "period": p,
            "head_rmse": np.sqrt(np.mean(diff**2)),
            "max_head_delta": np.max(abs(diff)),
            "dry_mismatch": mismatches.sum(),
            "max_reach_delta": np.max(abs(qs - flux)),
            "mf6_net_stream": flux.sum(),
            "dw_net_stream": qs.sum(),
            "max_imbalance_pct": abs(
                balance.PERCENT_DIFFERENCE.iloc[max(0, 7 * p - 6) : 7 * p + 1]
            ).max(),
        }
        rows.append(row)
    hds.close()
    cbc.close()
    obs = pd.read_csv(RESULT / "observations.csv")
    obs["mf6"] = t.complete(pred)
    obs["delta"] = obs.mf6 - obs.joint
    obs["phi"] = (obs.weight * (obs.mf6 - obs.measured)) ** 2
    save(
        obs[["name", "group", "measured", "weight", "joint", "mf6", "delta", "phi"]],
        "mf6_targets",
    )
    frame = pd.DataFrame(rows)
    save(frame, "mf6_checks")
    print("MF6", obs.phi.sum(), "DW", (obs.weighted_residual**2).sum(), flush=True)
    print(
        "pooled RMSE",
        np.sqrt(np.mean(frame.head_rmse**2)),
        "maxima",
        frame.max(),
        flush=True,
    )


if __name__ == "__main__":
    compare(*sys.argv[1:])
