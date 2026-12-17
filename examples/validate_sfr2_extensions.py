# SPDX-License-Identifier: AGPL-3.0-or-later
"""Live SFR2 comparisons for layered grids, routing, boundary conditions and scalar replay."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from DARCY_WARP_PACKAGE import (
    DarcyTransport,
    RefinedHeat,
    SFR2Lake,
    StreamTransport,
    run_sfr2,
)
from DARCY_WARP_PACKAGE.physics.sfr import SFRNetwork, SFRPackage
from examples import refined_transport as ex
from examples import sfr2_cases as cases
from examples.refined_mf6 import reference
from examples.validate_sfr2 import _dump, _run_native


def coupled(method, folder, binary, device="cpu", steps=8):
    name, options = cases.refined_case(folder, method)
    g = options["grid"]
    result = next(run_sfr2(name, device=device, atol=1.0e-10, **options))
    w = result.water_receipt
    opts = {"device": device, "time_unit_seconds": ex.DAY}
    c = DarcyTransport(w, ex.PHI, 0.1, dispersion_m2_s=ex.DIFFUSION, **opts)
    t = RefinedHeat(w, ex.THERMAL, 10.0, **opts)
    solute = StreamTransport(w, c, 0.1)
    heat = StreamTransport(w, t, 10.0)
    history = []
    for _ in range(steps):
        solute.advance(w, duration_s=0.001 * ex.DAY, inflow=1.0, packages={"ghb": ex.CONCENTRATION["ghb"]})
        heat.advance(w, duration_s=0.001 * ex.DAY, inflow=20.0, packages={"ghb": ex.TEMPERATURE["ghb"]})
        history.append((w.head_end, c.concentration, t.temperature, solute.state, heat.state))
    simulated = [np.stack(v).reshape(steps, -1) for v in zip(*history, strict=True)]
    if binary is None:
        return simulated
    # Rebuild the independent SFR6 network from the line and DIS/DISV dimensions.
    shape = (1, *g.cell_areas.shape)
    h = np.full(shape, 13.5)
    x = g.x_centres[None, :] if method == "rectilinear" else g.centres[:, 0]
    conductance = 30.0 * g.cell_areas * (x > 25.0) / 500.0
    point = g.world_to_cell(42.0, 12.0)
    well = (0, *point) if method == "rectilinear" else (0, point)
    case = ex.Case(
        g,
        np.stack((h[0] * 0 + 15.0, h[0] * 0)),
        np.zeros_like(h, dtype=bool),
        h,
        [(well, -5.0)],
        conductance[None],
        stage=13.5,
        k=3.0,
    )
    net = g.stream_network(
        [(0.0, 9.0), (25.0, 9.0)],
        layer=0,
        upstream_bed=14.0,
        slope=0.001,
        width=4.0,
        bed_k=0.06,
        bed_thickness=1.0,
        manning_n=0.03,
    )
    reaches = [replace(r, bed_top=14.0) for r in net.reaches]
    n = len(reaches)
    package = SFRPackage(
        network=SFRNetwork(reaches, [(i, i + 1, 1.0) for i in range(n - 1)]),
        inflow=np.r_[50.0, np.zeros(n - 1)],
        lateral=np.zeros(n),
        unit_conversion=ex.DAY,
        depth_tolerance=1e-12,
        max_iterations=300,
    )
    native = reference(case, folder / "mf6", binary, steps, channel=package)
    return [(v, a.reshape(steps, -1)) for v, a in zip(simulated, native, strict=True)]


def lake_check(folder, device):
    name = cases.lake_case(folder)
    spec = SFR2Lake((0, 0, 0), 13.0, 14.0, 1000.0, 0.0001)
    v = 1000.0
    history = []
    for s in run_sfr2(name, lakes={1: spec}, device=device, atol=1.0e-11):
        # The bed stays disconnected. Backward Euler for a linear reservoir
        # with prescribed inflow and release has a closed-form update.
        v = (v + s.dt * 0.001) / (1 + s.dt * spec.conductance / spec.area)
        history.append((s.budget["channel_storage"][1], v))
    return np.array(history).T


def scalar_check(folder, device, heat=False):
    name = cases.make_case(folder, option=3, kstp=8)
    records = []
    u = reach = 0.0
    for i, s in enumerate(run_sfr2(name, record_water=True, device=device, atol=1.0e-12)):
        w = s.water_receipt
        if i == 0:
            opts = {"device": device, "time_unit_seconds": 1.0, "storage": "equilibrated"}
            a = RefinedHeat(w, ex.THERMAL, 0.0, **opts) if heat else DarcyTransport(w, 0.3, 0.0, **opts)
            scalar = StreamTransport(w, a, 0.0)
            v = 100.0 * cases.analytical_depth(1, 1.25 - 50.0 * cases.front_flux())
            previous = 0.0
        incoming = 1.0 if i < 3 else 0.0
        budget = scalar.advance(w, inflow=incoming, packages={"ghb": 0.0})
        b = s.budget
        reach = (v * reach + s.dt * 1.25 * incoming) / (v + s.dt * 1.25)
        volume = b["storage"][0]
        u = (previous * u + s.dt * b["infiltration"][0] * reach) / (volume + s.dt * b["recharge"][0])
        previous = volume
        records.append((scalar.state[1], u, budget.to_aquifer / scalar.factor, b["recharge"][0] * u))
    return np.array(records).T


def _listing(folder):
    rows = []
    for line in (folder / "reach.out").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 14 and parts[0].isdigit():
            rows.append([float(q) for q in parts])
    return np.asarray(rows)


def validate(args):
    import hashlib

    metrics = {}
    traces = {}

    def check(key, computed, reference, tolerance):
        computed = np.asarray(computed, dtype=float)
        reference = np.asarray(reference, dtype=float)
        np.testing.assert_allclose(computed, reference, atol=tolerance, rtol=0, err_msg=key)
        traces[key] = np.stack((computed, reference))
        metrics[key] = {
            "n": computed.size,
            "max_abs": float(np.max(np.abs(computed - reference))),
            "limit": tolerance,
        }

    device = args.device
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        for label, binary in (("mf2005", args.mf2005), ("nwt", args.mfnwt)):
            nwt = label == "nwt"
            models = {
                f"layers_{int(c)}_{int(b)}": lambda c=c, b=b, nwt=nwt: cases.layered_case(
                    folder, nwt=nwt, confined=c, bed=b
                )
                for c in (False, True)
                for b in (False, True)
            }
            models["steady_start"] = lambda nwt=nwt: cases.steady_start(folder, nwt=nwt)
            models["boundaries"] = lambda nwt=nwt: cases.boundary_case(folder, nwt=nwt)
            if not nwt:
                models["rewet"] = lambda: cases.rewet_case(folder)
            for tag, make in models.items():
                name = make()
                h, q, _ = _run_native(binary, name)
                result = list(run_sfr2(name, device=device, atol=1.0e-11, record_water=True))
                check(f"{label}_{tag}_head", [s.head for s in result], h, 4.0e-6)
                check(
                    f"{label}_{tag}_recharge",
                    [s.budget["recharge"][0] for s in result],
                    q[:, 0, 0, 0],
                    2.0e-8,
                )
                if max(np.linalg.norm(s.water_receipt.cell_residual_rate) for s in result) > 2.0e-11:
                    raise AssertionError("Unbalanced native water receipt")
            for m in range(1, 5):
                name = cases.channel_case(folder, nwt=nwt, method=m)
                _run_native(binary, name)
                result = list(run_sfr2(name, device=device))
                check(
                    f"{label}_channel_{m}",
                    [s.budget["outflow"][0] for s in result],
                    _listing(folder)[:, 7],
                    5.1e-5,
                )
            for numtim in (2, 4):
                name = cases.channel_case(folder, nwt=nwt, numtim=numtim, weight=0.75, bed_k=1.0e-6)
                head, recharge, _ = _run_native(binary, name)
                result = list(run_sfr2(name, device=device, routing_start="usgs", atol=1.0e-11))
                tag = f"{label}_substeps_{numtim}"
                # MF2005 writes a row per substep and accumulates their
                # leakage rates in the cell record. NWT writes the mean.
                outlet = _listing(folder)[:, 7].reshape(len(result), -1)[:, -1]
                check(tag + "_outlet", [s.budget["outflow"][0] for s in result], outlet, 5.1e-5)
                check(tag + "_head", [s.head for s in result], head, 4.0e-6)
                factor = 1 if nwt else numtim
                field = "mean" if nwt else "sum"
                check(
                    tag + "_leakage_" + field,
                    [s.budget["recharge"][0] * factor for s in result],
                    recharge[:, 0, 0, 0],
                    1.0e-9,
                )
            for priority, request in ((0, 2.0), (-1, 2.0), (-2, 0.2), (-3, 0.2)):
                name = cases.diversion_case(folder, nwt=nwt, priority=priority, request=request)
                _run_native(binary, name)
                result = next(run_sfr2(name, device=device))
                check(
                    f"{label}_diversion_{-priority}", result.budget["inflow"], _listing(folder)[:, 5], 1.0e-7
                )
        check("lake_volume", *lake_check(folder, device), 1.0e-4)
        for heat in (False, True):
            value, expected, outflux, exact = scalar_check(folder, device, heat)
            tag = "heat" if heat else "solute"
            check(f"{tag}_unsaturated", value, expected, 5.0e-8)
            check(f"{tag}_delivered", outflux, exact, 1.0e-11)
        for method in ex.METHODS:
            pairs = coupled(method, folder / method, args.mf6, device)
            for key, (dw, mf6), tol in zip(
                ("head", "solute", "temperature", "sft", "sfe"),
                pairs,
                (1.0e-7, 1.0e-9, 1.0e-8, 2.0e-7, 2.0e-6),
                strict=True,
            ):
                check(f"mf6_{method}_{key}", dw, mf6, tol)
    folder = args.output
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(folder / "extensions.npz", **traces)
    results = {
        "device": device,
        "executable_sha256": {
            exe.name: hashlib.sha256(exe.read_bytes()).hexdigest()
            for exe in (args.mf2005, args.mfnwt, args.mf6)
        },
        "checks": metrics,
    }
    _dump(folder / "extensions.json", results)
    print(f"{len(metrics)} comparisons passed across {sum(m['n'] for m in metrics.values())} values")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("mf2005", "mfnwt", "mf6"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("benchmark_results/sfr2"))
    args = parser.parse_args()
    args.mf6 = args.mf6.resolve()
    validate(args)
