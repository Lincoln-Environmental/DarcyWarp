# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synchronised SFR2 performance and correctness check on an explicit Warp device."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE import run_sfr2
from examples.sfr2_cases import make_case


def timed(name, device, count):
    run = run_sfr2(name, device=device, atol=1.0e-9)
    # Parse, compile, allocate and advance the first step outside the timer.
    next(run)
    wp.synchronize_device(device)
    times = []
    snapshots = []
    for _ in range(count):
        start = perf_counter()
        s = next(run)
        wp.synchronize_device(device)
        times.append(perf_counter() - start)
        if np.max(abs(s.stream_residual)) > 1.0e-9 or s.groundwater_residual > 1.0e-9:
            raise AssertionError("Failed water check")
        snapshots.append(np.concatenate([s.head.ravel(), s.stage, *s.budget.values()]))
    return np.asarray(times), np.stack(snapshots)


def benchmark(device, segments=512, steps=24):
    if device != "cpu" and not device.startswith("cuda"):
        raise ValueError("Choose cpu or an explicit CUDA device")
    wp.init()
    if device != "cpu" and not wp.is_cuda_available():
        raise RuntimeError("A CUDA driver and visible GPU are required for this benchmark")
    target = wp.get_device(device)
    if target.is_cpu and device != "cpu":
        raise RuntimeError("Refusing to substitute CPU for CUDA")
    if segments < 2 or steps < 2:
        raise ValueError("Use at least two segments and steps")
    report = {
        "warp": wp.__version__,
        "device": str(target),
        "hardware": target.name,
        "segments": segments,
        "timed_steps": steps,
        "scenarios": {},
    }
    with TemporaryDirectory() as root:
        for key in ("steady_routing", "kinematic", "unsaturated"):
            name = make_case(
                root,
                option=3 if key == "unsaturated" else 1,
                downstream=(0,) * segments,
                inflow=np.linspace(0.5, 2.0, segments),
                kstp=steps + 1,
                nwt=True,
                numtim=2 if key == "kinematic" else 0,
            )
            seconds, values = timed(name, target, steps)
            metrics = {
                "median_ms": 1000.0 * np.median(seconds),
                "p95_ms": 1000.0 * np.quantile(seconds, 0.95),
                "reaches_per_second": steps * segments / seconds.sum(),
            }
            if target.is_cuda:
                cpu, reference = timed(name, "cpu", steps)
                np.testing.assert_allclose(values, reference, rtol=1.0e-7, atol=1.0e-8)
                metrics.update(
                    max_abs_cpu_diff=np.max(abs(values - reference)), speedup=cpu.sum() / seconds.sum()
                )
            report["scenarios"][key] = metrics
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--segments", type=int, default=512)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = benchmark(args.device, args.segments, args.steps)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.write_text(text + "\n")
