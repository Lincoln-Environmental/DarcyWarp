"""Continuous Hāwea baseline on DarcyWarp feature/rust-cpu.

Run from a directory containing model.dw and steady_seed.npz. This runner
uses the branch's rust-dev backend to retain all prescribed-stage SFR reaches.
All steps including retries use FGMRES with a vertical-line V-cycle.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from DARCY_WARP_PACKAGE import create_solver, rust_cpu
from DARCY_WARP_PACKAGE.mf6_import import _update_forcing
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls

from run_rust import DirectRejected, iterative_only

mg = NPF662KCycleControls(
    cycle_kind="v",
    coefficient_state="current",
    cached_line_factors=True,
    levels=5,
    use_cuda_graph=True,
)


def new_model(m):
    nz, ny, nx = m.shape
    model = create_solver(
        dim=3,
        backend="rust-dev",
        threads=4,
        nx=nx,
        ny=ny,
        nz=nz,
        dx=m.dx,
        dy=m.dy,
        dz=1.0,
        device="cpu",
        formulation="mf6_6_6_2_npf",
        implementation="fast",
        solver="kcycle",
    )
    assert model.kernel_backend == "rust" and model.threads == 4
    model._mf6_newton_under_relaxation = m.newton_under_relaxation
    return model


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    setup = PreparedSetup(path=Path("model.dw").resolve())
    m = setup.model
    assert m.shape == (3, 235, 170) and m.active.sum() == 32436
    assert len(m.periods) == 259 and sum(len(x[1]) for x in m.periods) == 1807
    with np.load("steady_seed.npz") as seed:
        head = np.where(m.active, seed["head"], m.initial)
    np.save(out / "active.npy", m.active)
    prev = solver = None
    start = time.perf_counter()
    with (
        iterative_only(),
        rust_cpu(threads=4) as dispatch,
        setup.for_run(routing_backend="device") as reader,
        (out / "steps.csv").open("w") as log,
    ):
        try:
            for p, (transient, lengths) in enumerate(m.periods):
                assert transient == (p > 0)
                for s, dt in enumerate(lengths):
                    t = time.perf_counter()
                    f, _ = reader.read(kper=p, kstp=s)
                    (pkg,) = f["sfr_packages"]
                    assert len(pkg.network.reaches) == 419 and np.all(
                        pkg.reach_status == -1
                    )
                    assert pkg.storage_weight is None
                    kw = (
                        {"dt": float(dt), "head_prev": head, "ss": m.ss, "sy": m.sy}
                        if transient
                        else {}
                    )
                    retries = []
                    for eta in (
                        [1e-8, 1e-10, 1e-12] if transient else [1e-5, 1e-8, 1e-10]
                    ):
                        if solver is None:
                            solver = new_model(m)
                            solver.build_from_layers(
                                z_interfaces=m.interfaces,
                                kx_field=m.kx,
                                ky_field=m.ky,
                                kz_field=m.kz,
                                active=m.active,
                                initial_head=head,
                                pass_through=m.pass_through,
                                **f,
                            )
                        else:
                            _update_forcing(
                                solver=solver,
                                forcing=f,
                                previous=prev,
                                previous_ghb=True,
                            )
                            solver.update_initial_head(initial_head=head)
                        try:
                            result, info = solver.solve(
                                unconfined=True,
                                npf_cell_type=m.cell_type,
                                transient=transient,
                                npf_newton_controls=NPF662NewtonControls(
                                    inner_forcing=eta
                                ),
                                npf_preconditioner="kcycle",
                                npf_kcycle_controls=mg,
                                npf_krylov_method="fgmres",
                                max_outer=50,
                                npf_final_relative_tolerance=2e-6,
                                acceptance_mode="independent",
                                return_info=True,
                                **kw,
                            )
                            if info["converged"]:
                                break
                            reason = info["stop_reason"]
                        except DirectRejected:
                            reason = "blocked_direct_request"
                        print("RETRY", p, s, eta, reason, flush=True)
                        retries.append(str(eta) + " " + reason)
                        solver.close()
                        solver = None
                    else:
                        raise RuntimeError((p, s, retries))
                    assert (
                        info["krylov_method"].lower() == "fgmres"
                        and info["npf_preconditioner"] == "kcycle"
                    )
                    assert (
                        info["sparse_recovery_solves"] == 0
                        and not info["sparse_recovery_backends"]
                    )
                    audit = info["independent_acceptance"]
                    assert (
                        audit["independent_accepted"]
                        and info["independent_audit_performed"]
                    )
                    assert all(
                        v["accepted"] for v in audit["sfr_independent_verification"]
                    )
                    grid = info["multigrid"]
                    assert (
                        grid["controls"]["cycle_kind"] == "v"
                        and grid["coefficient_state"] == "current"
                    )
                    assert grid["applications"] > 0 and info["krylov_iterations"] > 0
                    h = result[m.active]
                    assert np.isfinite(h).all() and np.max(abs(h)) < 1e5
                    d = info["device_final_metrics"]
                    if p == s == 0:
                        print(
                            "Steady solver",
                            type(solver),
                            solver.kernel_backend,
                            grid,
                            flush=True,
                        )
                        print("Independent check", str(audit)[:600], flush=True)
                    row = {
                        "period": p,
                        "step": s,
                        "dt_days": float(dt),
                        "inner_forcing": eta,
                        "newton": info["outer_iterations"],
                        "fgmres": info["krylov_iterations"],
                        "mg_applications": grid["applications"],
                        "backtracks": info["nonlinear_backtracks"],
                        "sparse_solves": info["sparse_recovery_solves"],
                        "retries": " | ".join(retries),
                        "independent_accepted": audit["independent_accepted"],
                        "relative_imbalance": d["relative_cell_imbalance"],
                        "audit_imbalance": audit["relative_cell_imbalance"],
                        "head_residual_m": d["acceptance_head_residual_rms"],
                        "seconds": time.perf_counter() - t,
                    }
                    if p == s == 0:
                        writer = csv.DictWriter(log, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    log.flush()
                    if s == (4 if p else 0):
                        np.save(out / f"p{p:03}.npy", h)
                    if s == len(lengths) - 1:
                        np.save(out / f"end{p:03}.npy", h)
                    head, prev = result, f
                print(
                    "Completed period",
                    p,
                    "elapsed",
                    round(time.perf_counter() - start, 2),
                    "last step",
                    row,
                    flush=True,
                )
        finally:
            if solver is not None:
                solver.close()
    elapsed = time.perf_counter() - start
    report = {
        "elapsed_s": elapsed,
        "threads": dispatch.threads,
        "kernels": dict(dispatch),
        "parallel": dispatch.parallel,
        "backend": "rust-dev",
        "method": "FGMRES",
    }
    (out / "rust.json").write_text(json.dumps(report, indent=2))
    print("Complete", elapsed, dispatch.most_common(10), dispatch.parallel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("dw_output/rust_dev"))
    run(parser.parse_args().out)
