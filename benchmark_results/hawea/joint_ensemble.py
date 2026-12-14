"""Assemble paired hybrid results. Keep the original ordering, including rejected steps."""

import sys

import numpy as np
import pandas as pd

from joint_adjoint import CACHE, RESULT
from joint_hybrid import Hybrid
from joint_physics import BASE, NAMES, SCALE
from joint_predictions import predictions, statistics
from joint_results import save


def read(path):
    with np.load(path, allow_pickle=False) as arc:
        return dict(arc)


def collect(tag, n):
    h = Hybrid(tag)
    a = h.fit
    directory = h.folder
    items = []
    rows = []
    for i in range(n):

        def load(stage, i=i):
            return read(directory / f"{i:03d}_{stage}.npz")

        m = load("choice")
        first = load("linear")
        trial = load("corrected")
        ok = bool(m["accept"])
        assert ok == bool(trial["loss"] < first["loss"])
        final = trial if ok else first
        np.testing.assert_allclose(first["z"], h.initial(i), atol=1.0e-8)
        np.testing.assert_allclose(
            trial["z"], first["z"] + m["alpha"] * m["increment"], atol=1.0e-8
        )
        k, x = a.field(final["z"], h.delta[:, i])
        s0 = h.y + h.J @ (first["z"] - h.z) + h.extra[:, i]
        det = {
            "parameter_draw": h.prior[i],
            "noise": h.noise[i],
            "tail": h.delta[:, i],
            "initial": first["z"],
            "proposed": trial["z"],
            "selected": final["z"],
            "ln_k_change": k,
            "linear_prediction": s0,
            "trial_prediction": trial["pred"],
            "start_prediction": first["pred"],
            "selected_prediction": final["pred"],
            "start_weekly": first["raw"],
            "selected_weekly": final["raw"],
            "selected_monitors": final["heads"],
        }
        regular = a.t.t.group.isin(["h_hf", "h_hf_riv"]).values

        def monitoring(y, regular=regular):
            return np.sqrt(np.mean((a.t.y[regular] - y[regular]) ** 2))

        row = {
            "member": i,
            "accepted": ok,
            "alpha": float(m["alpha"]),
            "loss_start": float(first["loss"]),
            "loss_proposal": float(trial["loss"]),
            "loss_selected": float(final["loss"]),
            "phi_start": float(first["phi"]),
            "phi_selected": float(final["phi"]),
            "projected_rmse_m": monitoring(s0),
            "start_rmse_m": monitoring(first["pred"]),
            "hybrid_rmse_m": monitoring(final["pred"]),
            "dry_heads": np.count_nonzero(final["raw"][: len(a.t.h)] == a.t.dry),
            "analogue_start_period": 51 + 52 * (i % 4),
        }
        row.update(dict(zip(NAMES, BASE * np.exp(SCALE * x))))
        sims = [first, trial]
        for kind in ["start", "hybrid", "pump", "analogue"]:
            ff = load(kind)
            for key in ("heads", "flux"):
                det[kind + "_" + key] = ff[key]
            sims.append(ff)
        row["max_absolute_closure_m3_day"] = max(
            np.max(abs(d["flux"][:, -1])) for d in sims
        )
        row["max_head_residual_m"] = max(d["trace"][:, 3].max() for d in sims)
        if not all(np.isfinite(v).all() for v in det.values()):
            raise ArithmeticError(i)
        rows.append(row)
        items.append(det)
    data = {key: np.stack([item[key] for item in items]) for key in items[0]}
    table = pd.DataFrame(rows)
    param = pd.read_csv(RESULT / "parameters.csv").set_index("parameter")
    summary = []
    for name in NAMES:
        col = table[name].to_numpy()
        r = param.loc[name]
        summary.append(
            dict(
                parameter=name,
                centre=r.fitted,
                **statistics(col),
                at_lower=np.isclose(col, r.low).sum(),
                at_upper=np.isclose(col, r.high).sum(),
            )
        )
    save(pd.DataFrame(summary), "parameter_draws")
    save(table, "members")
    np.savez_compressed(RESULT / "paired.npz", **data)
    print(
        table[
            [
                "accepted",
                "phi_start",
                "phi_selected",
                "start_rmse_m",
                "hybrid_rmse_m",
                "max_absolute_closure_m3_day",
            ]
        ].to_string(index=False)
    )
    print("accepted", int(table.accepted.sum()), "medians", table.median().to_string())
    return data


def fidelity(tag, indices=(0, 1)):
    a = Hybrid(tag)
    regular = a.fit.t.t.group.isin(["h_hf", "h_hf_riv"]).values
    r = a.fit.t.t.group.eq("riv").values
    rows = []
    for i in [-1, *indices]:
        if i == -1:
            fine = read(CACHE / f"{tag}.npz")
            week = read(CACHE / f"{tag}_weekly.npz")
            corr = week["pred"]
            full = {
                name: read(CACHE / f"{tag}_fine_{name}.npz")
                for name in ["repeat", "pump"]
            }
            approx = {
                name: read(CACHE / f"{tag}_{name}.npz") for name in ["repeat", "pump"]
            }
        else:
            folder = a.folder

            def load(label, folder=folder, i=i):
                return read(folder / f"{i:03d}_{label}.npz")

            fine = load("fine")
            week = load("corrected" if bool(load("choice")["accept"]) else "linear")
            corr = week["pred"]
            full = {name: load("fine_" + name) for name in ["repeat", "pump"]}
            approx = {"repeat": load("hybrid"), "pump": load("pump")}

        def compare(label, x, y, unit, i=i):
            diff = x - y
            rows.append(
                {
                    "member": i,
                    "output": label,
                    "unit": unit,
                    "n": diff.size,
                    "rmse": np.sqrt(np.mean(diff**2)),
                    "mean_error": np.mean(diff),
                    "max_abs_error": np.max(abs(diff)),
                    "fine_rms": np.sqrt(np.mean(y**2)),
                }
            )

        for part, mask, unit in [("regular", regular, "m"), ("river", r, "m3/day")]:
            raw = week["pred"] if i == -1 else week["raw"]
            compare(part + "_raw", raw[mask], fine["pred"][mask], unit)
            if i >= 0:
                compare(part + "_adjusted", corr[mask], fine["pred"][mask], unit)
        compare("forecast", approx["repeat"]["heads"], full["repeat"]["heads"], "m")
        compare(
            "stream",
            approx["repeat"]["flux"][:, 5:11],
            full["repeat"]["flux"][:, 5:11],
            "m3/day",
        )

        def change(q):
            return (q["pump"]["flux"][:, 5:11] - q["repeat"]["flux"][:, 5:11]).sum(
                axis=1
            )

        compare("net_stream_change", change(approx), change(full), "m3/day")
        compare(
            "mean_net_stream_change",
            change(approx).mean(),
            change(full).mean(),
            "m3/day",
        )
        compare(
            "drawdown",
            approx["repeat"]["heads"] - approx["pump"]["heads"],
            full["repeat"]["heads"] - full["pump"]["heads"],
            "m",
        )
        compare(
            "mean_drawdown",
            (approx["repeat"]["heads"] - approx["pump"]["heads"]).mean(axis=0),
            (full["repeat"]["heads"] - full["pump"]["heads"]).mean(axis=0),
            "m",
        )
    report = pd.DataFrame(rows)
    save(report, "fidelity")
    print(report.to_string(index=False))


if __name__ == "__main__":
    tag, n = sys.argv[1:3]
    predictions(collect(tag, int(n)))
    fidelity(tag)
