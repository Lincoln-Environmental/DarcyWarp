# SPDX-License-Identifier: AGPL-3.0-or-later
"""One first Newton equation. Hold physics, scaling, RHS and tolerance fixed."""
from time import perf_counter
import json

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.solvers.npf662_3d import case_from_model
from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662Workspace
from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls, NPF662KCycleWorkspace
from DARCY_WARP_PACKAGE.solvers.npf662_packed import PackedHierarchy
from DARCY_WARP_PACKAGE.solvers.npf662_fgmres import RestartedFGMRES3D
from working_tests.benchmark_npf_packed import build


class CompactBasis:
    """Exercise the existing dense K-cycle on a reduced CPU FGMRES basis."""

    packed = True
    use_cg = False
    device_seconds = 0.

    def __init__(self, dense, mask):
        self.dense = dense
        rows = np.flatnonzero(mask).astype(np.int32)
        slots = np.full(mask.size, -1, dtype=np.int32)
        slots[rows] = np.arange(rows.size)
        self.rows = wp.array(rows, device="cpu")
        self.slots = wp.array(slots, device="cpu")

    def apply(self, **kwargs):
        self.dense.enqueue_apply(**kwargs)

    def collect_timing(self):
        pass


def compare(model, levels=6, gains=(1., 1.4, 1.7, 2.)):
    case = case_from_model(model=model, top=0.)
    controls = NPF662KCycleControls(levels=levels)
    w = NPF662Workspace(model=model, case=case, restart=10, krylov_budget=300)
    w.device_arnoldi = True
    w.device_tiled = False
    w.fgmres_graphs = False
    active = case.active != 0
    free = active & (case.fixed == 0)
    dense = NPF662KCycleWorkspace(faces=model._session.faces, active=case.active, fixed=case.fixed,
        device="cpu", controls=controls, storage_diag=w.previous_operator_tangent.numpy().reshape(w.shape))
    compact = PackedHierarchy(w, controls)
    target = 1.e-7*np.linalg.norm(w.rhs.numpy())
    print("active/free/grid", int(active.sum()), int(free.sum()), active.size, "K/V bytes",
          dense.allocated_bytes(), compact.allocated_bytes(), "construction",
          dense.construction_seconds, compact.construction_seconds)
    variants = [("grid K", dense), ("active K", CompactBasis(dense, active)),
                ("free K", CompactBasis(dense, free)), ("free V", compact), ("free V 1.7", compact)]
    for gain in gains:
        variants.append((f"PCG V {gain}", compact))
    for label, mg in variants:
        compact.use_cg = label.startswith("PCG")
        compact.coarse_gain = float(label.split()[-1]) if compact.use_cg or label == "free V 1.7" else 1.
        solver = RestartedFGMRES3D(workspace=w, restart=10)
        start = perf_counter()
        count, error, limit = solver.solve(preconditioner=mg, max_iterations=300, absolute_tolerance=target)
        elapsed = perf_counter()-start
        assert error <= limit
        print(json.dumps(dict(variant=label, seconds=elapsed, iterations=count, true_residual=error,
                              target=limit, pc_s=solver.preconditioner_seconds)))
        solver.close()
    compact.close()
    dense.close()
    w.close()


if __name__ == "__main__":
    wp.init()
    model = build((1, 256, 384), .35, "cpu")[0]
    compare(model)
    model.close()
