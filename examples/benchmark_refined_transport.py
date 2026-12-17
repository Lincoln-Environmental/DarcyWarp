# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synchronised resident versus individual transport advances. Setup and warmup excluded."""

import argparse
import json
from statistics import median
from time import perf_counter

import warp as wp

from DARCY_WARP_PACKAGE import DarcyTransport
from DARCY_WARP_PACKAGE.heat import RefinedHeat
from DARCY_WARP_PACKAGE.validation.refined_cases import DAY, METHODS, THERMAL, corridor


def benchmark(method, *, size=0.25, device="cpu", steps=16, repeats=3):
    _grid, x, _y, w = corridor(method, device, size)
    options = {"time_unit_seconds": DAY, "device": device}
    sol = DarcyTransport(w, 0.3, 0.2, dispersion_m2_s=3.0e-7, **options)
    temp = RefinedHeat(w, THERMAL, 12.0, **options)
    first = sol.checkpoint(), temp.checkpoint()

    def run(batch):
        sol.restore(first[0])
        temp.restore(first[1])
        wp.synchronize_device(device)
        tic = perf_counter()
        for solver, kw in (
            (sol, {"injection_concentration": 1.0}),
            (temp, {"injection_temperature": 23.0}),
        ):
            if batch:
                solver.advance_many(w, duration_s=600.0, steps=steps, **kw)
            else:
                for _ in range(steps):
                    solver.advance(w, duration_s=600.0, **kw)
        wp.synchronize_device(device)
        return (perf_counter() - tic) / steps

    run(False)
    values = (sol.concentration, temp.temperature)
    run(True)
    error = max(
        abs(a - b).max() for a, b in zip(values, (sol.concentration, temp.temperature), strict=True)
    )
    if error > 1.0e-8:
        raise RuntimeError("Endpoint discrepancy in resident benchmark")
    times = [[], []]
    for j in range(repeats):
        for mode in (j % 2, 1 - j % 2):
            times[mode].append(1000.0 * run(mode))
    return {
        "method": method,
        "device": device,
        "size": size,
        "cells": x.size,
        "layout": sol.matrix_layout,
        "steps": steps,
        "repeats": repeats,
        "max_error": error,
        "individual_ms": median(times[0]),
        "resident_ms": median(times[1]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--size", type=float, default=0.25)
    p.add_argument("--output")
    args = p.parse_args()
    data = []
    for m in METHODS:
        data.append(
            benchmark(m, size=args.size, steps=args.steps, repeats=args.repeats, device=args.device)
        )
        print(data[-1], flush=True)
    if args.output:
        from pathlib import Path

        Path(args.output).write_text(json.dumps(data, indent=2) + "\n")
