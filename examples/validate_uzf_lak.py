# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild the UZF1 and LAK3 comparisons using independent MODFLOW executables."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import flopy
import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE import run_sfr2
from DARCY_WARP_PACKAGE.sfr2_input import load_legacy
from examples.uzf_lak_cases import CASES, implicit_stage, wetting_time


def run_native(exe, name):
    run = subprocess.run(
        [exe, name.name], check=False, cwd=name.parent, capture_output=True, text=True, timeout=120
    )
    if run.returncode or "Normal termination" not in run.stdout:
        raise RuntimeError(f"{exe} failed for {name}\n{run.stdout[-1200:]}\n{run.stderr[-500:]}")


def budget(path, key):
    with flopy.utils.CellBudgetFile(path) as f:
        return np.array([b.sum(dtype=float) for b in f.get_data(text=key)])


def native(root, case):
    with flopy.utils.HeadFile(root / "heads.bin") as f:
        arrays = {"head": f.get_alldata().astype(float)}
    if (root / "lake.gage").exists():
        arrays["stage"] = np.loadtxt(root / "lake.gage", skiprows=3, ndmin=2)[:, 1]
        if case == "paired":
            arrays["other_stage"] = np.loadtxt(root / "other.gage", skiprows=3)[:, 1]
        arrays["seepage"] = budget(root / "lak.bin", "LAKE  SEEPAGE")
    if (root / "uzf.bin").exists():
        arrays["recharge"] = budget(root / "uzf.bin", "UZF RECHARGE")
        arrays["storage_rate"] = budget(root / "uzf.bin", "STORAGE CHANGE")
        if case == "shallow":
            arrays["groundwater_et"] = -budget(root / "uzf.bin", "GW ET")
            arrays["exfiltration"] = -budget(root / "uzf.bin", "SURFACE LEAKAGE")
    if case in ("stream", "runoff"):
        col = 5 if case == "stream" else 8
        # STREAM LISTING reports overland runoff and release to the outlet segment.
        rows = (line.split() for line in (root / "reach.out").read_text().splitlines())
        arrays["flow"] = np.array(
            [
                float(row[col])
                for row in rows
                if len(row) == 16 and row[3] == ("2" if case == "stream" else "1")
            ]
        )
    return arrays


def simulation(name, case, nwt, device="cpu"):
    history = list(run_sfr2(name, atol=1.0e-12, device=device, uzf_runoff="continuous" if nwt else "mf2005"))
    result = {"head": np.array([s.head for s in history])}
    if history[0].lake:
        result["stage"] = np.array([s.lake.stage[0] for s in history])
        if case == "paired":
            result["other_stage"] = np.array([s.lake.stage[1] for s in history])
        result["seepage"] = np.array([(s.lake.leakage - s.lake.to_soil).sum() for s in history])
    if history[0].uzf:
        result["recharge"] = np.array([s.uzf.recharge.sum() for s in history])
        result["storage_rate"] = np.array([s.uzf.storage_rate.sum() for s in history])
        if case == "shallow":
            result["groundwater_et"] = np.array([s.uzf.groundwater_et.sum() for s in history])
            result["exfiltration"] = np.array([s.uzf.seepage.sum() for s in history])
    if case in ("stream", "runoff"):
        key = "mean_inflow" if case == "stream" else "runoff"
        result["flow"] = np.array([s.budget[key][-1] for s in history])
    return result


def scalar_models(sim, lake):
    """Passive mixing. Suppress bed conduction and latent heat to isolate advection."""
    m = flopy.mf6
    flow_package = "lake" if lake else "soil"
    dis = {
        "nlay": 1,
        "nrow": 1,
        "ncol": 2,
        "delr": 25.0,
        "delc": 20.0,
        "top": 15.0 if lake else 20.0,
        "botm": 0.0,
        "length_units": "METERS",
    }
    sol = m.ModflowGwt(sim, modelname="solute")
    m.ModflowGwtdis(sol, **dis)
    m.ModflowGwtic(sol, strt=0.0)
    m.ModflowGwtadv(sol, scheme="UPSTREAM")
    m.ModflowGwtmst(sol, porosity=0.3)
    m.ModflowGwtssm(sol, sources=[()])
    m.ModflowGwtoc(sol, concentration_filerecord="gw.ucn", saverecord=[("CONCENTRATION", "ALL")])
    m.ModflowGwfgwt(sim, exgmnamea="surface", exgmnameb="solute")
    mass = {
        "flow_package_name": flow_package,
        "packagedata": [(0, 0.0)],
        "concentration_filerecord": "surface.ucn",
    }
    models = [sol]
    if lake:
        heat = m.ModflowGwe(sim, modelname="heat")
        m.ModflowGwedis(heat, **dis)
        m.ModflowGweic(heat, strt=10.0)
        m.ModflowGweadv(heat, scheme="UPSTREAM")
        m.ModflowGweest(
            heat, porosity=0.3, heat_capacity_solid=800.0, density_solid=2600.0, latent_heat_vaporization=0.0
        )
        m.ModflowGwessm(heat, sources=[()])
        m.ModflowGweoc(heat, temperature_filerecord="gw.ucw", saverecord=[("TEMPERATURE", "ALL")])
        models.append(heat)
        m.ModflowGwfgwe(sim, exgmnamea="surface", exgmnameb="heat")
        m.ModflowGwtlkt(sol, lakeperioddata=[(0, "RAINFALL", 1.0), (0, "RUNOFF", 1.0)], **mass)
        m.ModflowGwelke(
            heat,
            flow_package_name=flow_package,
            packagedata=[(0, 10.0, 0.0, 1.0)],
            lakeperioddata=[(0, "RAINFALL", 20.0), (0, "RUNOFF", 20.0)],
            temperature_filerecord="surface.ucw",
        )
    else:
        m.ModflowGwtuzt(
            sol, uztperioddata={0: [(0, "INFILTRATION", 1.0)], 1: [(0, "INFILTRATION", 0.0)]}, **mass
        )
    for model in models:
        ims = m.ModflowIms(
            sim,
            complexity="COMPLEX",
            outer_dvclose=1.0e-10,
            inner_dvclose=1.0e-11,
            filename=model.name + ".ims",
        )
        sim.register_ims_package(ims, [model.name])


def mf6_reference(root, exe, lake, scalar=False):
    m = flopy.mf6
    n = 6 if lake else 8
    sim = m.MFSimulation(sim_name="surface", exe_name=str(exe), sim_ws=str(root))
    periods = [(86400 * n, n, 1.0)] if lake or not scalar else [(86400 * 4, 4, 1.0)] * 2
    m.ModflowTdis(sim, time_units="SECONDS", nper=len(periods), perioddata=periods)
    m.ModflowIms(
        sim,
        complexity="COMPLEX",
        outer_dvclose=1.0e-10,
        inner_dvclose=1.0e-12,
        rcloserecord=[1.0e-12, "strict"],
    )
    gw = m.ModflowGwf(sim, modelname="surface", save_flows=True, newtonoptions="NEWTON")
    m.ModflowGwfdis(
        gw,
        nlay=1,
        nrow=1,
        ncol=2,
        delr=25.0,
        delc=20.0,
        top=15.0 if lake else 20.0,
        botm=0.0,
        length_units="METERS",
    )
    m.ModflowGwfic(gw, strt=10.0)
    m.ModflowGwfnpf(gw, icelltype=1, k=0.0008, k33=0.00002)
    m.ModflowGwfsto(gw, iconvert=1, sy=0.2, ss=1.0e-5 if lake else 0.0, transient={0: True})
    m.ModflowGwfghb(gw, stress_period_data=[((0, 0, j), 10.0, 0.01) for j in range(2 if lake else 1)])
    if lake:
        pkg = m.ModflowGwflak(
            gw,
            pname="lake",
            nlakes=1,
            noutlets=0,
            packagedata=[(0, 17.0, 2)],
            connectiondata=[(0, j, (0, 0, j), "VERTICAL", 1e-6, 0.0, 0.0, 0.0, 0.0) for j in range(2)],
            perioddata=[
                (0, "rainfall", 1e-6),
                (0, "evaporation", 0.0 if scalar else 2.0e-7),
                (0, "runoff", 0.001),
                (0, "withdrawal", 0.0003),
            ],
            stage_filerecord="lake.stage",
            budget_filerecord="lake.bud",
        )
    else:
        pkg = m.ModflowGwfuzf(
            gw,
            pname="soil",
            nuzfcells=1,
            ntrailwaves=10,
            nwavesets=20,
            packagedata=[(0, (0, 0, 0), 1, -1, 0.2, 0.00002, 0.1, 0.3, 0.1, 3.5)],
            perioddata=[(0, 1.5e-6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)],
            budget_filerecord="uzf.bud",
        )
    m.ModflowGwfoc(
        gw,
        head_filerecord="gw.hds",
        budget_filerecord="gw.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )
    if scalar:
        scalar_models(sim, lake)
    sim.write_simulation(silent=True)
    ok, log = sim.run_simulation(silent=True, report=True)
    if not ok:
        raise RuntimeError("\n".join(log[-24:]))
    if scalar:
        with flopy.utils.HeadFile(root / "surface.ucn", text="CONCENTRATION", precision="double") as f:
            data = {"solute": f.get_alldata().ravel()}
        if lake:
            with flopy.utils.HeadFile(root / "surface.ucw", text="TEMPERATURE", precision="double") as f:
                data["heat"] = f.get_alldata().ravel()
        return data
    head = gw.output.head().get_alldata()[:, 0, 0]
    if lake:
        return head, pkg.output.stage().get_alldata().ravel()
    with pkg.output.budget() as f:
        return head, np.array([-v["q"].sum() for v in f.get_data(text="GWF")])


def scalar_series(name, lake, device="cpu"):
    """Mobile storage mixes at the end of each step. Apply a four-day tracer pulse on land."""
    from DARCY_WARP_PACKAGE import DarcyTransport, RefinedHeat, StreamTransport
    from DARCY_WARP_PACKAGE.heat import HeatProperties

    if lake:
        lak = name.with_suffix(".lak")
        lak.write_text(lak.read_text().replace("0.2e-6", "0.0"))
    solute = []
    temperature = []
    exact = []
    options = {"device": device, "time_unit_seconds": 1.0, "storage": "equilibrated"}
    for i, s in enumerate(run_sfr2(name, device=device, atol=1.0e-12, record_water=True)):
        w = s.water_receipt
        if i == 0:
            mass = StreamTransport(w, DarcyTransport(w, 0.3, 0.0, **options), 0.0)
            heat = StreamTransport(
                w, RefinedHeat(w, HeatProperties(0.3, saturated_conductivity=2.0), 10.0, **options), 10.0
            )
            initial = 2000.0 if lake else 0.0
            energy = 10.0 * initial
        tracer = float(lake or i < 4)
        mass.advance(w, inflow=tracer, packages={"ghb": 0.0})
        heat.advance(w, inflow=10.0 + 10.0 * tracer, packages={"ghb": 10.0})
        solute.append(mass.state[0])
        temperature.append(heat.state[0])
        if lake:
            q = 0.002
            volume = s.lake.volume.item()
            discharge = s.lake.withdrawal.item() + s.lake.leakage.sum()
        else:
            q = s.uzf.infiltration.item()
            volume = s.uzf.storage.item()
            discharge = s.uzf.recharge.item()
        mixed = (energy + (10.0 + 10.0 * tracer) * s.dt * q) / (volume + s.dt * discharge)
        exact.append(mixed)
        energy = volume * mixed
    return {"solute": np.array(solute), "heat": np.array(temperature)}, np.array(exact)


def published(source, exe, root):
    """Enable binary output on every step of USGS UZFtest2. Retain original stresses and solver."""
    root.mkdir()
    for p in source.glob("UZFtest2.*"):
        shutil.copyfile(p, root / p.name)
    name = root / "UZFtest2.nam"
    name.write_text(
        name.read_text()
        .replace("DATA                 58", "DATA(BINARY)         58")
        .replace(
            "DATA(BINARY)         61", "DATA(BINARY)         80 uzf.cbc REPLACE\nDATA(BINARY)         61"
        )
    )
    uzf = root / "UZFtest2.uzf"
    uzf.write_text(uzf.read_text().replace("0  61 25", "80 61 25"))
    (root / "UZFtest2.oc").write_text(
        "HEAD SAVE UNIT 58\n"
        + "".join(
            f"PERIOD {p} STEP {i + 1}\n SAVE HEAD\n SAVE BUDGET\n"
            for p in range(1, 13)
            for i in range(1 if p == 1 else 15)
        )
    )
    run_native(exe, name)
    with flopy.utils.HeadFile(root / "UZFtest2hd.out") as f:
        h = f.get_alldata().astype(float)
    ref = budget(root / "uzf.cbc", "UZF RECHARGE")
    # Read the original IBOUND array instead of filtering by the size of a head.
    model, *_ = load_legacy(source / name.name)
    active = model.bas6.ibound.array != 0
    history = list(run_sfr2(source / name.name, atol=1.0e-7, maxiter=150, device="cpu"))
    dw = np.array([s.head for s in history])
    dt = np.array([s.dt for s in history])
    q = np.array([s.uzf.recharge.sum() for s in history])
    d = dw[:, active] - h[:, active]
    values = {
        "cells": int(active.sum()),
        "steps": len(history),
        "max_head_ft": float(abs(d).max()),
        "rmse_ft": float(np.sqrt(np.mean(d**2))),
        "recharge_ft3": float(q @ dt),
        "reference_recharge_ft3": float(ref @ dt),
        "recharge_relative_error": float(q @ dt / (ref @ dt) - 1.0),
    }
    traces = {
        "usgs_all_heads_dw": dw[:, active],
        "usgs_all_heads_ref": h[:, active],
        "usgs_dt": dt,
        "usgs_time": dt.cumsum() / 86400.0,
        "usgs_max": abs(d).max(axis=1),
        "usgs_head_dw": dw[:, 0, 2, 5],
        "usgs_head_ref": h[:, 0, 2, 5],
        "usgs_recharge_dw": q,
        "usgs_recharge_ref": ref,
    }
    return values, traces


def tolerance(name, field):
    """Absolute limits for the binary, printed and analytical records."""
    if name.startswith(("mf6_", "analytical")):
        return {"head": 2.0e-7, "stage": 1.0e-8, "heat": 1.0e-8, "solute": 1.0e-9, "recharge": 2.0e-12}[field]
    if name == "mf2005_thin_bank":
        # LPF vertical conductance becomes singular as the upper bank dries.
        return {"head": 1.5e-3, "stage": 3.0e-5, "seepage": 4.0e-8}[field]
    if name in ("mf2005_rain", "mf2005_bank") and field == "head":
        return 4.0e-5
    return {"head": 5.0e-6, "stage": 2.0e-6, "other_stage": 2.0e-6, "flow": 5.1e-8}.get(field, 3.0e-8)


def compare(traces, metrics, name, observed, expected):
    for field, ref in expected.items():
        dw = observed[field]
        if dw.shape != ref.shape or not ref.size or not np.isfinite([ref, dw]).all():
            raise ValueError(f"Bad output {name} {field} {dw.shape} {ref.shape}")
        tag = f"{name}_{field}"
        np.testing.assert_allclose(dw, ref, rtol=0.0, atol=tolerance(name, field), err_msg=tag)
        metrics[tag] = float(np.max(abs(dw - ref)))
        traces[tag + "_ref"] = ref
        traces[tag + "_dw"] = dw


def validate(args, root):
    traces = {}
    metrics = {
        "versions": {"warp": wp.__version__, "flopy": flopy.__version__, "numpy": np.__version__},
        "sha256": {
            exe: hashlib.sha256(getattr(args, exe).read_bytes()).hexdigest()
            for exe in ("mf2005", "mfnwt", "mf6")
        },
    }
    for nwt, engine in enumerate(("mf2005", "mfnwt")):
        for case, make in CASES.items():
            tag = engine + "_" + case
            path = root / tag
            name = make(path, bool(nwt))
            run_native(getattr(args, engine), name)
            dw = simulation(name, case, nwt)
            compare(traces, metrics, tag, dw, native(path, case))
            print(tag, {k: v for k, v in metrics.items() if k.startswith(tag)}, flush=True)
            if nwt and case in ("vertical", "front"):
                lake = case == "vertical"
                head, rate = mf6_reference(root / ("mf6_" + case), args.mf6, lake)
                field = "stage" if lake else "recharge"
                compare(
                    traces,
                    metrics,
                    "mf6_" + case,
                    {"head": dw["head"][:, -1, 0], field: dw[field]},
                    {"head": head, field: rate},
                )
                if lake:
                    compare(traces, metrics, "analytical", dw, {"stage": implicit_stage(np.arange(1, 7))})
                else:
                    metrics["arrival_days"] = wetting_time()
                    metrics["first_recharge_day"] = int(np.flatnonzero(dw[field] > 1.0e-12)[0] + 1)
    if metrics["first_recharge_day"] != np.ceil(metrics["arrival_days"]):
        raise AssertionError("Wetting front arrived in the wrong time step")
    for case in ("vertical", "front"):
        lake = case == "vertical"
        name = CASES[case](root / ("mix_" + case), True)
        actual, exact = scalar_series(name, lake)
        ref = mf6_reference(root / ("scalar_" + case), args.mf6, lake, scalar=True)
        compare(traces, metrics, "mf6_" + case, actual, ref)
        compare(traces, metrics, "analytical_" + case, actual, {"heat": exact})
        print(
            case,
            "scalar checks",
            {k: v for k, v in metrics.items() if k.endswith(("solute", "heat"))},
            flush=True,
        )
    if args.test_run:
        values, details = published(args.test_run, args.mf2005, root / "published")
        if (
            (values["cells"], values["steps"]) != (116, 166)
            or values["rmse_ft"] > 0.005
            or values["max_head_ft"] > 0.05
            or abs(values["recharge_relative_error"]) > 0.005
        ):
            raise AssertionError(f"UZFtest2 exceeded regression limits {values}")
        traces.update(details)
        metrics["UZFtest2"] = values
    return metrics, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for exe in ("mf2005", "mfnwt", "mf6"):
        parser.add_argument("--" + exe, type=Path, required=True)
    parser.add_argument(
        "--test-run", type=Path, help="MODFLOW-2005 test-run directory containing UZFtest2.nam"
    )
    parser.add_argument("--output", type=Path, default=Path("benchmark_results/uzf_lak"))
    args = parser.parse_args()
    for name in ("mf2005", "mfnwt", "mf6"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    with TemporaryDirectory() as folder:
        metrics, traces = validate(args, Path(folder))
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "traces.npz", **traces)
    (args.output / "results.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print("Saved results to", args.output)


if __name__ == "__main__":
    main()
