"""Full-grid DarcyWarp run and the forward kernel shared with the inverse run."""

import argparse
import csv
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from DARCY_WARP_PACKAGE.mf6_import import _update_forcing
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

from direct import cpu_direct


def steady_seed():
    """MF6 pilot steady head used only as the initial guess for steady Newton."""
    with np.load("steady_seed.npz") as seed:
        return seed["head"]


def saved_head(p):
    """Continuous prior DW trajectory. Fall back to the selected portable states."""
    file = Path(f"dw_output/p{p:03}.npy")
    if file.exists():
        a = setup().model.active
        values = np.load(file)
    else:
        with np.load("restarts.npz") as cached:
            a = cached["active"]
            values = cached[f"p{p}"]
    h = np.full(a.shape, 1.0e30)
    h[a] = values
    return h


def setup(path="model.dw"):
    model = PreparedSetup(path=Path(path).resolve())
    m = model.model
    assert m.shape == (3, 235, 170) and m.active.sum() == 32436
    assert len(m.periods) == 259 and sum(len(x[1]) for x in m.periods) == 1807
    return model


@contextmanager
def simulation(model, initial, hk):
    m = model.model
    nz, ny, nx = m.shape
    head = np.where(m.active, initial, m.initial)
    assert np.isfinite(head[m.active]).all() and np.max(abs(head[m.active])) < 1.0e5
    assert np.array_equal(m.kx, m.ky) and np.array_equal(m.kx, m.kz)
    previous = None
    with (
        cpu_direct(),
        model.for_run(routing_backend="device") as reader,
        WarpDarcySolver3D(
            nx=nx,
            ny=ny,
            nz=nz,
            dx=m.dx,
            dy=m.dy,
            device="cpu",
            formulation="mf6_6_6_2_npf",
            implementation="fast",
            solver="kcycle",
        ) as solver,
    ):
        solver._mf6_newton_under_relaxation = m.newton_under_relaxation

        def advance(p, s, *, guess=None):
            nonlocal head, previous
            forcing, _ = reader.read(kper=p, kstp=s)
            # Supplying a Newton guess must never overwrite the old head in storage.
            initial_guess = (
                head if guess is None else np.where(m.active, guess, m.initial)
            )
            if previous is None:
                solver.build_from_layers(
                    z_interfaces=m.interfaces,
                    kx_field=hk,
                    ky_field=hk,
                    kz_field=hk,
                    active=m.active,
                    initial_head=initial_guess,
                    pass_through=m.pass_through,
                    **forcing,
                )
            else:
                _update_forcing(
                    solver=solver, forcing=forcing, previous=previous, previous_ghb=True
                )
                solver.update_initial_head(initial_head=initial_guess)
            previous = forcing
            transient, lengths = m.periods[p]
            kw = (
                {"dt": float(lengths[s]), "head_prev": head, "ss": m.ss, "sy": m.sy}
                if transient
                else {}
            )
            head, info = solver.solve(
                unconfined=True,
                npf_cell_type=m.cell_type,
                transient=transient,
                npf_layout="dense",
                # This benchmark uses the direct solver, so no graph is required.
                npf_kcycle_controls=NPF662KCycleControls(
                    levels=2, use_cuda_graph=False
                ),
                npf_final_relative_tolerance=2.0e-6,
                acceptance_mode="independent",
                return_info=True,
                **kw,
            )
            metrics = info["device_final_metrics"]
            if (
                not info["converged"]
                or not np.isfinite(head[m.active]).all()
                or abs(head[m.active]).max() > 1e5
            ):
                raise RuntimeError((p, s, info["stop_reason"], metrics))
            return head, {
                "period": p,
                "step": s,
                "newton": info["outer_iterations"],
                "relative_imbalance": metrics["relative_cell_imbalance"],
                "head_residual": metrics["acceptance_head_residual_rms"],
            }

        yield solver, advance


def full(fitted=False, *, joint=False):
    variant = "joint" if joint else "continuous" if fitted else None
    model = setup(f"results/{variant}/fitted.dw") if variant else setup()
    m = model.model
    base = Path("dw_output")
    if variant:
        base = base / variant

    base.mkdir(exist_ok=True, parents=True)
    start = time.time()
    with (
        simulation(model, steady_seed(), m.kx) as (_, advance),
        (base / "steps.csv").open("w") as f,
    ):
        for p, (_, lengths) in enumerate(m.periods):
            for s in range(len(lengths)):
                h, d = advance(p, s)
                if p == s == 0:
                    writer = csv.DictWriter(f, fieldnames=d)
                    writer.writeheader()
                writer.writerow(d)
                if s == (4 if p else 0):
                    np.save(base / f"p{p:03}.npy", h[m.active])
            f.flush()
            print(p, round(time.time() - start, 2), d, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument(
        "--joint",
        action="store_true",
        help="run the joint fit and save under dw_output/joint",
    )
    choices.add_argument(
        "--fitted",
        action="store_true",
        help="run the five-year fitted setup and save under dw_output/continuous",
    )
    config = parser.parse_args()
    full(config.fitted, joint=config.joint)
