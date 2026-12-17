# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproduce the legacy SFR2 comparisons documented in docs/SFR2.md."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import flopy
import numpy as np
import warp as wp
from flopy.utils import CellBudgetFile, HeadFile

from DARCY_WARP_PACKAGE import run_sfr2
from examples.sfr2_cases import analytical_depth, front_flux, make_case


def _run_native(exe, name):
    result = subprocess.run(
        [str(exe.resolve()), name.name],
        cwd=name.parent,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if result.returncode or "Normal termination of simulation" not in result.stdout:
        raise RuntimeError(result.stdout[-700:] + result.stderr[-700:])
    with HeadFile(name.parent / "heads.bin", precision="single") as heads:
        head = heads.get_alldata()
        steps = heads.get_kstpkper()
    with CellBudgetFile(name.parent / "flows.bin", precision="single") as flows:
        if flows.get_kstpkper() != steps or len(flows) != len(steps):
            raise RuntimeError("Native stream budget times do not match heads")
        recharge = np.array([flows.get_data(idx=i, text="STREAM LEAKAGE")[0] for i in range(len(steps))])
    return head, recharge, steps


def _dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def small_cases(exe, output, device, nwt):
    cases = {}
    errors = []
    with TemporaryDirectory() as folder:
        for m in range(5):
            for o in range(6 if m in (1, 2) else 2):
                key = f"{m}-{o}"
                pump = nwt and (m, o) == (1, 5)
                name = make_case(
                    Path(folder) / key, method=m, option=o, nwt=nwt, pumping=pump, head=1.0 if pump else 10.0
                )
                head, recharge, times = _run_native(exe, name)
                result = list(run_sfr2(name, device=device))
                assert len(result) == len(times) == 8
                h = np.array([s.head for s in result])
                q = np.array([s.budget["recharge"][0] for s in result])
                err = [np.max(abs(h - head)), np.max(abs(q - recharge[:, 0, 0, 0]))]
                assert err[0] < (6.0e-6 if pump else 3.0e-6) and err[1] < 5.0e-8, (key, err)
                errors.append(err)
                cases[key] = {"head": head[:, 0, 0].tolist(), "recharge": recharge[:, 0, 0, 0].tolist()}
    _dump(output / ("small_nwt.json" if nwt else "small_cases.json"), cases)
    return {
        "cases": len(errors),
        "max_head_m": max(e[0] for e in errors),
        "max_recharge_m3_s": max(e[1] for e in errors),
    }


def analytical(output, device):
    data = []
    with TemporaryDirectory() as tmp:
        for q in np.geomspace(0.4, 8.0, 16):
            for m in range(5):
                name = make_case(tmp, method=m, inflow=q, bed_k=0.0, kstp=1, option=1)
                s = next(run_sfr2(name, device=device))
                data.append([m, q, analytical_depth(m, q), s.budget["depth"][0]])
        wet = list(run_sfr2(make_case(tmp, option=3), device=device))
    ratings = np.array(data)
    np.savetxt(
        output / "ratings.csv",
        ratings,
        fmt=["%d", "%.12g", "%.12g", "%.12g"],
        delimiter=",",
        header="icalc,discharge_m3_s,analytical_m,warp_m",
        comments="",
    )
    flux = front_flux()
    delta_theta = 0.2 * (flux / 2.0e-5) ** (1.0 / 3.5)
    arrival = 3.0 * delta_theta / flux
    storage = np.array(
        [
            [
                s.time,
                100.0 * min(flux * s.time, (13.0 - s.head[0, 0, 0]) * delta_theta),
                s.budget["storage"][0],
                s.budget["recharge"][0],
            ]
            for s in wet
        ]
    )
    np.savetxt(
        output / "front.csv",
        storage,
        delimiter=",",
        fmt="%.12g",
        header="time_s,analytical_storage_m3,warp_storage_m3,recharge_m3_s",
        comments="",
    )
    depth_error = np.max(abs(ratings[:, 2] - ratings[:, 3]))
    volume_error = np.max(abs(storage[:, 1] - storage[:, 2]))
    assert depth_error < 3.0e-7 and volume_error < 5.0e-6
    assert np.array_equal(storage[:, 3] > 0.0, storage[:, 0] > arrival)
    return {
        "ratings": len(ratings),
        "max_depth_m": depth_error,
        "front_arrival_s": arrival,
        "max_storage_m3": volume_error,
    }


def _prepare(source, folder, rectangular):
    # Only the name file, budget unit, and output controls change. Always work
    # in a scratch copy, so even native LIST and GAGE output stays local.
    lines = []
    for line in source.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        kind, unit, filename = fields[:3]
        filename = Path(filename.replace("\\", "/")).name
        kind = kind.lower()
        if rectangular and kind == "sfr":
            filename = filename.replace("ICALC2", "ICALC1")
        source_file = source.parent / filename
        target = folder / filename
        if kind == "oc":
            target.write_text(
                "HEAD SAVE UNIT 98\n"
                + "".join(
                    f"PERIOD {p} STEP {k}\n SAVE HEAD\n SAVE BUDGET\n"
                    for p in range(1, 51)
                    for k in range(1, 31)
                )
            )
        elif kind == "sfr":
            text, count = re.subn(r"(?<=0\.00001)\s+-1\s+0 ", " 97 0 ", source_file.read_text())
            if count != 1:
                raise ValueError("Expected the original USGS SFR2 output units")
            target.write_text(text)
        elif kind not in ("list", "data") or filename.endswith((".txt", ".tab")):
            shutil.copyfile(source_file, target)
        lines.append(f"{kind} {unit} {filename}")
    name = folder / source.name
    name.write_text(
        "\n".join(lines) + "\nDATA(BINARY) 97 flows.bin REPLACE\n" + "DATA(BINARY) 98 heads.bin REPLACE\n"
    )
    return name


def metric(a, b):
    error = np.asarray(a, dtype=float) - b
    return {"n": error.size, "max_abs": float(abs(error).max()), "rmse": float(np.sqrt(np.mean(error**2)))}


def compare(tag, exe, source, folder, device, traces):
    name = _prepare(source, folder, tag == "rectangular")
    head, recharge, times = _run_native(exe, name)
    gage = np.stack([np.loadtxt(folder / f"{name.stem}.gg{j}", skiprows=2) for j in (1, 3, 5, 7)], axis=1)
    assert len(head) == len(gage) == 1500
    results = list(run_sfr2(name, device=device))
    assert [(s.step - 1, s.period - 1) for s in results] == times
    dt = np.array([s.dt for s in results])
    seconds = np.array([s.time for s in results])
    np.testing.assert_allclose(gage[:, 0, 0], seconds, rtol=6.0e-8)
    h = np.array([s.head for s in results])
    b = {key: np.array([s.budget[key] for s in results]) for key in results[0].budget}
    q = b["recharge"]
    ref_q = recharge[:, 0, 3]
    idx = np.array([19, 39, 59, 79])
    # Flux authority is the binary groundwater budget. UZMASSBAL can return
    # zero GAGE subtotals on its one-wave/no-change shortcut even with Q > 0.
    empty = (gage[:, :, 6:9] == 0.0).all(axis=2) & (abs(ref_q[:, idx]) > 1.0e-8)
    mid = 0.5 * (b["inflow"] + b["outflow"])
    stage = np.array([s.stage for s in results])
    metrics = {
        "head_m": metric(h, head),
        "reach_recharge_m3_s": metric(q, ref_q),
        "gage_stage_m": metric(stage[:, idx], gage[:, :, 1]),
        "gage_depth_m": metric(b["depth"][:, idx], gage[:, :, 2]),
        "gage_midpoint_m3_s": metric(mid[:, idx], gage[:, :, 4]),
        "gage_infiltration_m3_s": metric(b["infiltration"][:, idx], gage[:, :, 5]),
        "gage_storage_m3": metric(b["storage"][:, idx][~empty], gage[:, :, 8][~empty]),
        "gage_storage_raw_m3": metric(b["storage"][:, idx], gage[:, :, 8]),
        "gage_storage_rate_m3_s": metric(b["storage_rate"][:, idx], gage[:, :, 7]),
    }
    cumulative = float(dt @ ref_q.astype(float).sum(axis=1))
    dw_cumulative = float(dt @ q.sum(axis=1))
    stats = {
        "metrics": metrics,
        "identified_empty_gage_subtotals": int(empty.sum()),
        "max_cell_residual_l2_m3_s": max(s.groundwater_residual for s in results),
        "max_stream_residual_m3_s": max(abs(s.stream_residual).max() for s in results),
        "max_unsaturated_residual_m3_s": max(abs(s.unsaturated_residual).max() for s in results),
        "max_routing_difference_m3_s": max(abs(s.routing_difference).max() for s in results),
        "native_recharge_m3": cumulative,
        "warp_recharge_m3": dw_cumulative,
        "relative_volume_error": abs(dw_cumulative / cumulative - 1.0),
        "max_iterations": max(s.iterations for s in results),
        "steps": len(times),
    }
    assert metrics["head_m"]["max_abs"] < 0.002
    assert metrics["reach_recharge_m3_s"]["rmse"] < 3.0e-6
    assert metrics["gage_depth_m"]["max_abs"] < 1.0e-5
    assert metrics["gage_infiltration_m3_s"]["max_abs"] < 2.0e-8
    assert metrics["gage_midpoint_m3_s"]["max_abs"] < 1.0e-4
    assert stats["relative_volume_error"] < 1.0e-5
    assert stats["max_stream_residual_m3_s"] < 1.0e-12
    assert stats["max_cell_residual_l2_m3_s"] <= 1.0e-8
    traces[tag] = np.column_stack(
        (
            seconds,
            head[:, 0, 3, 59],
            h[:, 0, 3, 59],
            ref_q.sum(axis=1),
            q.sum(axis=1),
            b["infiltration"].sum(axis=1),
            gage[:, 2, 8],
            b["storage"][:, 59],
            gage[:, 2, 4],
            mid[:, 59],
            abs(h - head).max(axis=(1, 2, 3)),
            abs(q - ref_q).max(axis=1),
        )
    )
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mf2005", type=Path, required=True)
    p.add_argument("--mfnwt", type=Path, required=True)
    p.add_argument("--test-run", type=Path, required=True)
    p.add_argument("--sfr2weltab", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("benchmark_results/sfr2"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    report = {
        "warp": wp.__version__,
        "flopy": flopy.__version__,
        "device": args.device,
        "executable_sha256": {
            x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in (args.mf2005, args.mfnwt)
        },
    }
    report["small_mf2005"] = small_cases(args.mf2005, out, args.device, False)
    report["small_nwt"] = small_cases(args.mfnwt, out, args.device, True)
    report["analytical"] = analytical(out, args.device)
    print(report, flush=True)
    cases = report["cases"] = {}
    traces = {}
    for tag, src in [
        ("Sfr2weltab", args.sfr2weltab / "Sfr2weltab.nam"),
        ("testsfr2", args.test_run / "testsfr2.nam"),
        ("rectangular", args.test_run / "testsfr2_tab.nam"),
        ("eight_point", args.test_run / "testsfr2_tab.nam"),
    ]:
        exe = args.mfnwt if tag == "Sfr2weltab" else args.mf2005
        with TemporaryDirectory() as folder:
            stats = compare(tag, exe, src, Path(folder), args.device, traces)
            cases[tag] = stats
            print(tag, stats, flush=True)
    _dump(out / "results.json", report)
    np.savez_compressed(out / "traces.npz", **traces)


if __name__ == "__main__":
    main()
