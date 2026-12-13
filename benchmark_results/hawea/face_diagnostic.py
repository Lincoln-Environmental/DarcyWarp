"""Compare two horizontal conductance formulations at the same NWT heads."""

from pathlib import Path

import flopy
import numpy as np
import pandas as pd


def check():
    d = np.load("data/nwt.npz")
    h = d["head"][0, 0].astype(float)
    b = d["bot"][0]
    dz = d["top"] - b
    k = d["hk"][0]
    wet = (h > 0) & (h < 1e6) & (d["ib"][0] > 0)
    sat = np.clip((h - b) / dz, 0.0, 1.0)
    c = flopy.utils.CellBudgetFile("nwt/final_opt_model.cbc")
    rows = []
    for axis, label in enumerate(["FLOW FRONT FACE", "FLOW RIGHT FACE"]):
        q = c.get_data(text=label, kstpkper=(0, 0))[0][0].astype(float)

        def next_cell(x, axis=axis):
            return np.roll(x, -1, axis=axis)

        ok = wet & next_cell(wet)
        ok.swapaxes(0, axis)[-1] = False
        dh = h - next_cell(h)
        # Limit relative flux diagnostics to well-resolved wet faces. NWT
        # heads were archived in float32 and have only ~3e-5 m resolution.
        ok &= (abs(dh) > 0.003) & (abs(q) > 1.0)
        a = dh > 0
        upstream = np.where(a, sat, next_cell(sat))
        width = np.where(a, dz, next_cell(dz))

        def harmonic(field, ok=ok):
            x = field[ok]
            y = next_cell(field)[ok]
            return 2 * x * y / (x + y)

        for key, C in [
            ("upstream thickness", harmonic(k) * width[ok]),
            ("harmonic transmissivity", harmonic(k * dz)),
        ]:
            qcalc = C * upstream[ok] * dh[ok]
            err = qcalc - q[ok]
            rows.append(
                {
                    "face": label,
                    "law": key,
                    "n": ok.sum(),
                    "relative_L1": abs(err).sum() / abs(q[ok]).sum(),
                    "rmse_m3_day": np.sqrt(np.mean(err**2)),
                }
            )
    c.close()
    rows = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    print(rows)
    rows.to_csv("results/upw_faces.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    check()
