"""Run the ORC Hāwea baseline in the native Rust 3-D solver.

Use a DarcyWarp checkout and matching extension with prescribed-stage support.
This driver imports neither the benchmark's direct solver nor its override.
"""

import argparse
import csv
import json
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE.mf6_import import _update_forcing
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup


class DirectRejected(BaseException):
    """Unwind a whole trial even when a solver catches RuntimeError."""


def _reject_direct(*args, **kwargs):
    raise DirectRejected("Sparse direct solver is disabled")


@contextmanager
def iterative_only():
    """Guard the standalone benchmark process and restore functions on exit."""
    import scipy.sparse.linalg as sla
    from DARCY_WARP_PACKAGE.solvers import npf662_newton
    from scipy.sparse.linalg._dsolve import _superlu

    with ExitStack() as stack:
        for module, names in (
            (sla, ("splu", "spsolve", "spilu", "factorized")),
            (_superlu, ("gstrf", "gssv", "gstrs", "gssvx")),
            (npf662_newton, ("assign_sparse_correction",)),
        ):
            for name in names:
                if hasattr(module, name):
                    stack.enter_context(patch.object(module, name, _reject_direct))
        yield


def check_step(info, pkg, head, active, fixed):
    """Check native diagnostics and independently route the original reaches."""
    audit = info["independent_acceptance"]
    if not (
        info["backend"] == "rust"
        and info["converged"]
        and info["krylov_method"] == "FGMRES"
        and audit["independent_accepted"]
    ):
        raise RuntimeError("A step failed native or independent acceptance")
    if not np.isfinite(head[active]).all() or abs(head[active]).max() >= 1e5:
        raise ValueError("Invalid active head")
    route = pkg.evaluate(head=head, active=active, fixed=fixed)
    expected = np.column_stack(
        (route.depth, route.outflow, route.exchange, route.upstream)
    )
    actual = info["streams"][:, :4]
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-7, equal_nan=False)
    return float(np.max(abs(actual[:, 2] - route.exchange)))


def verify_replay(out):
    """Compare only after the final step. No archive value enters the solve."""
    records = Path(__file__).resolve().parent / "results" / "rust_cpu"
    with (
        (records / "native_4_steps.csv").open() as ref,
        (out / "steps.csv").open() as test,
    ):
        expected, actual = list(csv.DictReader(ref)), list(csv.DictReader(test))
    if len(expected) != 1807 or len(actual) != 1807:
        raise ValueError("Incomplete Hāwea replay")
    for a, b in zip(expected, actual, strict=True):
        if a["independent_accepted"] != "True" or b["native_accepted"] != "True":
            raise ValueError("Unaccepted step in reference or replay")
        for field in (
            "period",
            "step",
            "dt_days",
            "newton",
            "fgmres",
            "trials",
            "linear_relative",
            "relative_imbalance",
        ):
            if float(a[field]) != float(b[field]):
                raise ValueError(
                    f"Replay differs at period {a['period']} step {a['step']} in {field}"
                )
    mask = np.load(out / "active.npy")
    for start in range(0, 259, 40):
        end = min(start + 40, 259)
        with np.load(records / "heads" / f"heads_{start:03}_{end - 1:03}.npz") as saved:
            np.testing.assert_array_equal(mask, saved["active"])
            for p in range(start, end):
                for stem in ("p", "end"):
                    name = f"{stem}{p:03}"
                    np.testing.assert_array_equal(
                        saved[name], np.load(out / (name + ".npy"))
                    )
    return {"matching_steps": len(actual), "matching_head_vectors": 2 * 259}


def run(inputs, out, threads, replay=False):
    setup = PreparedSetup(path=(inputs / "model.dw").resolve())
    m = setup.model
    assert m.shape == (3, 235, 170) and m.active.sum() == 32436
    assert len(m.periods) == 259 and sum(len(x[1]) for x in m.periods) == 1807
    with np.load(inputs / "steady_seed.npz") as seed:
        head = np.where(m.active, seed["head"], m.initial)
    out.mkdir(exist_ok=False, parents=True)
    np.save(out / "active.npy", m.active)
    nz, ny, nx = m.shape
    previous = None
    start = time.perf_counter()
    cpu = time.process_time()
    with (
        iterative_only(),
        setup.for_run(routing_backend="device") as reader,
        create_solver(
            dim=3,
            backend="rust",
            threads=threads,
            device="cpu",
            nz=nz,
            ny=ny,
            nx=nx,
            dx=m.dx,
            dy=m.dy,
            solver="kcycle",
            formulation="mf6_6_6_2_npf",
            implementation="fast",
        ) as solver,
        (out / "steps.csv").open("w", newline="") as log,
    ):
        for p, (transient, lengths) in enumerate(m.periods):
            for s, dt in enumerate(lengths):
                t = time.perf_counter()
                forcing, _ = reader.read(kper=p, kstp=s)
                (pkg,) = forcing["sfr_packages"]
                assert len(pkg.network.reaches) == 419 and np.all(
                    pkg.reach_status == -1
                )
                if previous is None:
                    solver.build_from_layers(
                        z_interfaces=m.interfaces,
                        kx_field=m.kx,
                        ky_field=m.ky,
                        kz_field=m.kz,
                        active=m.active,
                        initial_head=head,
                        pass_through=m.pass_through,
                        **forcing,
                    )
                else:
                    _update_forcing(
                        solver=solver,
                        forcing=forcing,
                        previous=previous,
                        previous_ghb=True,
                    )
                    solver.update_initial_head(initial_head=head)
                previous = forcing
                storage = (
                    {"dt": float(dt), "head_prev": head, "ss": m.ss, "sy": m.sy}
                    if transient
                    else {}
                )
                head, info = solver.solve(
                    unconfined=True,
                    npf_cell_type=m.cell_type,
                    transient=transient,
                    npf_krylov_method="fgmres",
                    linear_tolerance=1e-5,
                    krylov_restart=40,
                    max_cycles=1500,
                    npf_final_relative_tolerance=2e-6,
                    npf_final_head_tolerance_m=1e-6,
                    acceptance_mode="native" if replay else "independent",
                    **storage,
                )
                row = {
                    "period": p,
                    "step": s,
                    "dt_days": float(dt),
                    "newton": info["outer_iterations"],
                    "fgmres": info["krylov_iterations"],
                    "trials": info["trials"],
                    "linear_relative": info["true_linear_relative"],
                    "relative_imbalance": info["relative_cell_imbalance"],
                }
                if replay:
                    if not (
                        info["backend"] == "rust"
                        and info["converged"]
                        and info["krylov_method"] == "FGMRES"
                        and info["independent_acceptance"] is None
                        and np.isfinite(head[m.active]).all()
                        and abs(head[m.active]).max() < 1e5
                    ):
                        raise RuntimeError("Invalid native replay step")
                    row["native_accepted"] = True
                else:
                    error = check_step(info, pkg, head, m.active, forcing["bc_mask"])
                    audit = info["independent_acceptance"]
                    row.update(
                        audit_imbalance=audit["relative_cell_imbalance"],
                        head_residual_m=audit["acceptance_head_residual_rms"],
                        independent_accepted=audit["independent_accepted"],
                        max_exchange_error_m3_day=error,
                    )
                row.update(native_s=info["seconds"], seconds=time.perf_counter() - t)
                if p == s == 0:
                    writer = csv.DictWriter(log, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                log.flush()
                if s == (4 if p else 0):
                    np.save(out / f"p{p:03}.npy", head[m.active])
            np.save(out / f"end{p:03}.npy", head[m.active])
            print(p, round(time.perf_counter() - start, 3), row, flush=True)
    summary = {
        "elapsed_s": time.perf_counter() - start,
        "process_cpu_s": time.process_time() - cpu,
        "backend": "rust",
        "threads": threads,
        "method": "FGMRES",
        "linear_tolerance": 1e-5,
    }
    if replay:
        summary["acceptance_mode"] = "native"
        started = time.perf_counter()
        summary.update(verify_replay(out))
        summary["post_run_check_s"] = time.perf_counter() - started
    (out / "rust.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("dw_output/rust"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Time native acceptance, then require exact agreement with the checked-in reference",
    )
    args = parser.parse_args()
    run(args.inputs, args.out, args.threads, replay=args.replay)
