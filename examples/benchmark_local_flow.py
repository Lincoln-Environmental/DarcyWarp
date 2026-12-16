# SPDX-License-Identifier: AGPL-3.0-or-later
"""Time repeat solves on a refined well and stream mesh, including endpoint budgets."""

import argparse
import json
from time import perf_counter

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE import GridBuilder, LocalFlowSolver
from DARCY_WARP_PACKAGE.physics.sfr import SFRPackage


def benchmark(*, method="quadtree", device="cpu", layout="auto", scale=1, repeats=7):
    """Return synchronized warm timings for the same transient step at each repeat."""
    if repeats < 1 or scale < 1:
        raise ValueError("repeats and scale must be positive")
    target = wp.get_device(device)
    well = (62.1, 41.5)
    stream = [(22.0, 28.0), (51.0, 54.0), (99.0, 68.0)]
    builder = GridBuilder(extent=(0.0, 0.0, 120.0, 100.0), base_size=10.0 / scale)
    builder.refine_points([well], radius=6.0, cell_size=2.5 / scale)
    builder.refine_lines([stream], buffer=3.0, cell_size=5.0 / scale)
    grid = builder.build(method=method)
    x = grid.centres[:, 0]
    network = grid.stream_network(
        stream,
        layer=0,
        upstream_bed=9.25,
        slope=0.001,
        width=2.0,
        bed_k=0.06,
        bed_thickness=0.5,
        manning_n=0.035,
    )
    n = len(network.reaches)
    package = SFRPackage(
        network=network,
        inflow=np.r_[250.0, np.zeros(n - 1)],
        lateral=np.zeros(n),
        unit_conversion=86400.0,
        depth_tolerance=1.0e-10,
    )
    model = LocalFlowSolver(
        grid,
        z_interfaces=[12.0, 5.0, 0.0],
        kx=[[4.0], [6.0]],
        kz=0.6,
        cell_type=[[1], [0]],
        fixed=(x < 10.0) | (x > 110.0),
        device=target,
        matrix_layout=layout,
    )
    wells = grid.well_entries([(*well, 1, -95.0)])

    def step():
        return model.solve(
            head_prev=9.0,
            prescribed=9.0,
            dt=0.4,
            ss=0.0001,
            sy=0.15,
            recharge=0.001,
            wel_entries=wells,
            sfr_packages=(package,),
        )

    result = step()  # Includes compilation, graph capture and routing setup.
    elapsed = []
    for _ in range(repeats):
        wp.synchronize_device(target)
        start = perf_counter()
        result = step()
        wp.synchronize_device(target)
        elapsed.append(perf_counter() - start)

    linear = model.linear
    matrix = linear.matrix
    tail = matrix.offsets.numpy()
    return {
        "device": str(target),
        "method": method,
        "scale": scale,
        "cells": result.head.size,
        "reaches": n,
        "free_rows": linear.rhs.size,
        "matrix_layout": model.matrix_layout,
        "nonzeros": linear.nnz,
        "ell_width": matrix.width,
        "ell_fraction": 1.0 - int(tail[-1] - tail[0]) / linear.nnz,
        "padding_fraction": matrix.values.size / linear.nnz - 1.0,
        "conditional_graph": linear.krylov.conditional,
        "outer_iterations": result.outer_iterations,
        "linear_iterations": result.iterations,
        "min_head_m": float(result.head.min()),
        "stream_loss_m3_day": float(result.budget["SFR"].sum()),
        "residual_l2_m3_day": float(np.linalg.norm(result.residual)),
        "repeats": repeats,
        "median_ms": 1000.0 * float(np.median(elapsed)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("blocks", "quadtree"), default="quadtree")
    parser.add_argument("--device", default="cpu", help="Warp device such as cpu or cuda:0")
    parser.add_argument("--layout", choices=("auto", "csr", "hybrid"), default="auto")
    parser.add_argument(
        "--scale", type=int, default=1, help="Divide all target cell widths by this factor"
    )
    parser.add_argument("--repeats", type=int, default=7)
    print(json.dumps(benchmark(**vars(parser.parse_args())), indent=2))
