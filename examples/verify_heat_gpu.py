"""Compare FP64 heat solve paths on a warmed Warp device.

Run python -m examples.verify_heat_gpu. A separate instrumented step counts
Python calls, including each explicit Warp array read. These counts are not
CUDA event timings or counts of kernels inside a captured graph.
"""

import json
from time import perf_counter
from unittest.mock import patch

import numpy as np
import warp as wp
from DARCY_WARP_PACKAGE.heat import HeatProperties, HeatSolver

from examples.heat_analytical import N
from examples.verify_heat_tvd import transient_problem


def probe(model, options):
    counts = {"numpy_reads": 0, "kernel_submissions": 0, "graph_replays": 0}
    numpy_read = wp.array.numpy
    launch = wp.launch
    replay = wp.capture_launch

    def read_array(array, *args, **kwargs):
        counts["numpy_reads"] += 1
        return numpy_read(array, *args, **kwargs)

    def launch_kernel(*args, **kwargs):
        counts["kernel_submissions"] += 1
        return launch(*args, **kwargs)

    def launch_graph(*args, **kwargs):
        counts["graph_replays"] += 1
        return replay(*args, **kwargs)

    with (
        patch.object(wp.array, "numpy", read_array),
        patch.object(wp, "launch", launch_kernel),
        patch.object(wp, "capture_launch", launch_graph),
    ):
        report = model.advance(10000.0, **options)
    counts["iterations"] = report.iterations
    return counts


def compare(device=None, steps=12):
    if device is None:
        device = "cuda" if wp.is_cuda_available() else "cpu"
    target = wp.get_device(device)
    grid, initial, options = transient_problem()
    result = {
        "device": str(target),
        "warp": wp.__version__,
        "cells": grid.size,
        "steps": steps,
    }
    paths = (("reference", False), ("resident", False), ("resident", True))
    for scheme in ("upwind", "tvd", "mf6_tvd"):
        runs = {}
        for method, graph in paths:
            model = HeatSolver(
                grid,
                HeatProperties(N),
                initial,
                device=target,
                advection=scheme,
                linear_solver=method,
                use_graph=graph,
            )
            saved = model.checkpoint()
            model.advance(10000.0, **options)
            model.restore(saved)
            calls = probe(model, options)
            model.restore(saved)
            wp.synchronize_device(target)
            start = perf_counter()
            reports = [model.advance(10000.0, **options) for _ in range(steps)]
            wp.synchronize_device(target)
            seconds = perf_counter() - start
            temperature = model.temperature
            if method == "reference":
                reference = temperature
            np.testing.assert_allclose(temperature, reference, atol=1.0e-8, rtol=0)
            runs["graph_requested" if graph else method] = {
                "graph_status": model.graph_status,
                "first_step": calls,
                "seconds": seconds,
                "iterations": sum(r.iterations for r in reports),
                "newton_updates": sum(r.nonlinear_iterations for r in reports),
                "max_budget_W": max(abs(r.error_w) for r in reports),
                "max_difference_K": float(np.max(np.abs(temperature - reference))),
            }
            del saved, model
        result[scheme] = runs
    return result


def qualify(executable="mf6"):
    """Run the existing analytical and live GWE gates through resident GMRES on CPU.

    This standalone verification temporarily changes the solver selection for
    all examples, including those constructing their own native flow bridge.
    """
    from examples import (
        heat_analytical,
        heat_mf6_matrix,
        verify_heat_stallman,
        verify_heat_tvd,
    )

    initialise = HeatSolver.__init__

    def resident(model, *args, **kwargs):
        kwargs["linear_solver"] = "resident"
        kwargs["use_graph"] = True
        initialise(model, *args, **kwargs)

    with patch.object(HeatSolver, "__init__", resident):
        results = {"analytical": heat_analytical.main(), "tvd": verify_heat_tvd.main()}
        seasonal = [verify_heat_stallman.seasonal_column(n, 4 * n) for n in (30, 60)]
        if (
            seasonal[1]["rms_K"] >= 0.7 * seasonal[0]["rms_K"]
            or seasonal[1]["max_abs_K"] > 0.1
        ):
            raise AssertionError(seasonal)
        results["seasonal"] = seasonal
        results["gwe"] = {
            method: heat_mf6_matrix.compare(executable, method)
            for method in ("upwind", "tvd", "mf6_tvd")
        }
    return results


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
