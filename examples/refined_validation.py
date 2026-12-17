# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect numerical fields for the refinement report. Run from a source checkout."""

import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.validation import refined_cases as checks
from DARCY_WARP_PACKAGE.validation.npf662_mf6 import pinned_native_executable
from examples import refined_mf6 as mf
from examples import refined_stream_depletion as pumping


def measure(method, device, binary, folder):
    metrics = {}
    fields = {}

    def record(name, array):
        fields[name] = np.asarray(array)

    def compare(key, values, ref, tolerances):
        errors = [float(np.max(abs(a - b))) for a, b in zip(values, ref, strict=True)]
        if not np.all(np.array(errors) < tolerances):
            raise RuntimeError(f"{method} {key} failed {errors}")
        metrics[key] = errors

    case = mf.ex.layout(method)
    dw = mf.changing(case, device)
    ref = mf.reference(case, folder / "changing", binary, 6, schedule=mf.schedule(case), ss=0.0001)
    compare("changing", dw, ref, [1.0e-8, 1.0e-8, 1.0e-7])
    if not case.structured:
        result = mf.changing_resident(case, device, observations=list(np.ndindex(case.start.shape)))
        series = result.observations.transpose(2, 0, 1).reshape(dw.shape)
        compare("resident_series", series, ref, np.full(3, 1.0e-8))
        metrics["resident_balance"] = [
            float(abs(v).max())
            for v in (result.water_residual, result.mass_error, result.energy_error_w)
        ]
    probe = case.wells[0][0]
    for key, fields3 in (("transient", dw), ("native", ref)):
        record(key, [v[(slice(None), *probe)] for v in fields3])
    record(
        "hydraulic_forcing",
        [
            [layout.stage, -layout.wells[0][1], c["ghb"], t["ghb"]]
            for layout, c, t in mf.schedule(case)
        ],
    )
    case, package, dw = mf.routed(method, device)
    ref = mf.reference(case, folder / "channel", binary, 6, channel=package)
    compare("channel", dw, ref, np.full(5, 1.0e-8))
    lengths = np.array([r.length for r in package.network.reaches])
    record("distance", lengths.cumsum() - 0.5 * lengths)
    record("channel", dw[-2:])
    record("channel_native", ref[-2:])

    case, package, mixed = mf.routed(method, device, mixed=True)
    ref = mf.reference(case, folder / "mixed", binary, 6, channel=package)
    compare("mixed_reaches", mixed, ref, np.full(5, 1.0e-8))
    record("mixed_reaches", mixed[-2:])
    record("mixed_reaches_native", ref[-2:])
    case, init, (raw, bounded) = checks.pulse_case(method, device)
    _, c, t = mf.reference(case, folder / "pulse", binary, 1, pulse=init)
    compare("pulse", raw[:2], (c[0], t[0]), [1.0e-9, 1.0e-9])
    metrics["minima"] = [[float(a.min()) for a in pair[:2]] for pair in (raw, bounded)]
    metrics["pulse_balance"] = [float(abs(v)) for v in bounded[2:]]
    if bounded[0].min() < -1.0e-13 or bounded[1].min() < 10.0 - 1.0e-12:
        raise RuntimeError("Pulse lost its physical bounds")
    values = []
    for d in (1.0, 10.0):
        run = checks.recharge_case(method, d, device, steps=8)
        wall = np.stack([np.max(abs(a[:, None] - b), axis=1) for a, b, _, _ in run])
        values.append(wall.max(axis=0).tolist())
        if d == 10.0:
            record("recharge", [[a, b.mean(axis=1)] for a, b, _, _ in run])
    expected = mf.recharge_reference(method, 10.0, 8, folder / "recharge", binary)
    arrays = np.stack([b for _, b, _, _ in run])
    compare(
        "recharge_mf6", arrays.transpose(1, 0, 2), expected.transpose(1, 0, 2), np.full(3, 1.0e-8)
    )
    record("recharge_native", expected.mean(axis=2))
    metrics["recharge"] = values
    if not np.all(np.array(values) < [3.0e-7, 1.0e-8, 1.0e-7]):
        raise RuntimeError("Recharge missed the analytical solution")

    x, y, exact, states, errors = checks.plume(method, device)
    record("plume", [a.ravel() for a in (x, y, exact, *states)])
    metrics["plume"] = [float(e) for e in errors]
    if errors[1] >= 0.65 * errors[0]:
        raise RuntimeError("Insufficient reconstruction accuracy")
    x, y, exact, states, errors, slab, t = checks.anisotropic(method, device)
    record("tensor", [a.ravel() for a in (x, y, exact, *states, slab, t)])
    metrics["tensor"] = [float(e) for e in errors] + [float(abs(slab - t).max())]
    if max(errors) > 0.0015 or abs(slab - t).max() > 0.01:
        raise RuntimeError("Anisotropy or thermal resistance check failed")

    run = pumping.run(method, device, steps=80, well_size=12.5)
    actual, exact, depletion = run.analytical()
    record("pumping", np.column_stack([actual, exact, run.depletion, depletion]))
    metrics["pumping"] = [
        float(abs(actual[-1] / exact[-1] - 1.0).max()),
        float(abs(run.depletion[-1] / depletion[-1] - 1.0)),
    ]
    if max(metrics["pumping"]) > 0.02:
        raise RuntimeError("Image well or depletion check failed")
    metrics["regional"] = checks.regional(
        method,
        device,
        reference=partial(mf.regional_reference, path=folder / "regional", binary=binary),
    )
    if metrics["regional"]["mf6_head"] >= 1.0e-7:
        raise RuntimeError("Regional head comparison failed")
    return metrics, fields


def collect(output, device="cpu", binary="mf6"):
    import flopy

    binary, version, digest, _build = pinned_native_executable(executable=binary)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    results = {
        "warp": wp.__version__,
        "device": device,
        "flopy": flopy.__version__,
        "mf6": version,
        "sha256": digest,
    }
    for method in checks.METHODS:
        with TemporaryDirectory() as tmp:
            results[method], arrays = measure(method, device, binary, Path(tmp))
            print(method, results[method], flush=True)
            np.savez_compressed(folder / (method + ".npz"), **arrays)
    (folder / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mf6", default="mf6")
    args = parser.parse_args()
    collect(args.directory, args.device, args.mf6)
