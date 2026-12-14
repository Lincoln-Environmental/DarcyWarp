"""Optional independent MODFLOW 6 verification using its double precision shared library."""

import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from blank_fit import Design
from blank_run import OUT, WORK, domain, indices, metrics


def simulate(tag, library, z):
    from modflowapi import ModflowApi

    fit = Design(domain())
    t = fit.t
    m = fit.m
    fit.apply(z)
    WORK.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=WORK) as folder:
        with ZipFile(OUT / f"{tag}-mf6.zip") as f:
            f.extractall(folder)
        root = (Path(folder) / "model").resolve()
        # Only replace output requests. Values are collected in memory.
        (root / "hawea.oc").write_text(
            "BEGIN OPTIONS\n BUDGETCSV FILEOUT hawea.bud.csv\nEND OPTIONS\nBEGIN PERIOD 1\n PRINT BUDGET LAST\nEND PERIOD\n"
        )
        lib = ModflowApi(str(Path(library).resolve()), working_directory=str(root))
        lib.initialize()
        start = time.perf_counter()
        pred = np.full(t.number, np.nan)
        wells = indices(t)
        monitors = []
        peak = 0.0
        sign = None
        for i, (p, s, _) in enumerate(m.seq):
            lib.update()
            h = lib.get_value("HAWEA/X")
            assert h.shape == (m.n,) and np.isfinite(h).all()
            monitors.append(h[wells])
            if s == 4 or i == 0:
                flux = lib.get_value("HAWEA/SFR/SIMVALS")
                q, dq, cross = m.leakage(m.period(p), h)
                if sign is None:
                    sign = (
                        1 if np.linalg.norm(q - flux) < np.linalg.norm(q + flux) else -1
                    )
                peak = max(peak, np.max(np.abs(q - sign * flux)))
                if s == 4:
                    ix, y, *_ = t.operator(p, h, (sign * flux, dq, cross))
                    pred[ix] = y
            if i % 250 == 0:
                print(
                    "MF6",
                    tag,
                    i,
                    round(time.perf_counter() - start, 2),
                    peak,
                    sign,
                    flush=True,
                )
        assert abs(lib.get_current_time() - lib.get_end_time()) < 1.0e-6
        last = h.copy()
        lib.finalize()
        log = (root / "mfsim.lst").read_text()
        if (
            "Normal termination of simulation" not in log
            or "FAILED TO CONVERGE" in log.upper()
        ):
            raise ArithmeticError(log[-1000:])
        balance = pd.read_csv(root / "hawea.bud.csv").PERCENT_DIFFERENCE.values
        assert len(balance) == 1807 and np.isfinite(balance).all()
    if not np.isfinite(pred).all():
        raise ArithmeticError("incomplete run")
    return {
        "pred": pred,
        "monitors": np.asarray(monitors),
        "end": last,
        "z": z,
        "reach_check": peak,
        "water_balance_pct": balance,
    }


def compare(tag, results):
    with np.load(OUT / f"{tag}.npz") as file:
        np.testing.assert_array_equal(file["z"], results["z"])
        delta = results["monitors"] - file["monitors"]
        dw = file["pred"]
        last = results["end"] - file["end"]
    balance = results["water_balance_pct"]
    pred = results["pred"]
    peak = results["reach_check"]
    t = Design(domain()).t
    print(
        "mf6 vs dw",
        metrics(t, pred),
        metrics(t, dw),
        np.max(abs(balance)),
        peak,
        np.sqrt(np.mean(np.square(delta))),
        np.sqrt(np.mean(last**2)),
        flush=True,
    )
    np.savez_compressed(
        OUT / f"{tag}_mf6.npz",
        pred=pred,
        monitor_delta=np.asarray(delta),
        final_rms=np.sqrt(np.mean(last**2)),
        reach_check=peak,
        water_balance_pct=balance,
    )


if __name__ == "__main__":
    tag, library = sys.argv[1:]
    with np.load(OUT / f"{tag}.npz") as file:
        z = file["z"]
    compare(tag, simulate(tag, library, z))
