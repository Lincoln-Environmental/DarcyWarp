"""Transient 2D native flow and conservative Eulerian solute transport on CPU."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from DARCY_WARP_PACKAGE import WarpDarcySolver
from DARCY_WARP_PACKAGE.transport import TransientTransportSolver

DAY = 86400.0


def run(output_directory: str | Path) -> dict:
    """Use actual accepted water steps and check a uniform solute solution.

    Here Sy equals mobile porosity and Ss is zero: the native hydraulic storage
    change equals mobile-water change. This is an explicit physical case, not
    a generic conversion of elastic groundwater storage into mobile solute.

    :param output_directory: Directory for numerical fields and mass summaries.
    """
    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    shape = (4, 8)
    porosity = 0.2
    concentration = 0.05
    initial = np.broadcast_to(np.linspace(4.5, 4.0, shape[1]), shape).copy()
    fixed = np.zeros(shape, dtype=np.int32)
    fixed[:, 0] = fixed[:, -1] = 1
    active = np.ones(shape, dtype=np.int32)
    bottom = np.zeros(shape)
    top = np.full(shape, 10.0)
    conductivity = np.ones(shape)
    controls = {
        "newton_residual_rms_tolerance": 1.0e-12,
        "newton_fgmres_relative_tolerance": 1.0e-10,
        "newton_fgmres_absolute_tolerance": 1.0e-13,
    }
    with WarpDarcySolver(
        nx=shape[1], ny=shape[0], dx=2.0, device="cpu", solver_type="kcycle"
    ) as model:
        model.build_from_fields(
            T_field=initial.copy(),
            R_field=0.0,
            active=active,
            bc_mask=fixed,
            bc_values=initial,
        )
        model.enable_water_receipts()
        head, info = model.solve(
            formulation="unconfined",
            solver="unconfined_semismooth_newton_kcycle",
            initial_head=initial,
            K_field=conductivity,
            zbot_field=bottom,
            ztop_field=top,
            **controls,
        )
        if not info["converged"]:
            raise RuntimeError("The initial groundwater state was not accepted.")
        grid = model.transport_grid(head=head, info=info)
        _, history = model.solve_transient_2d_unconfined(
            solver="unconfined_semismooth_newton_kcycle",
            initial_head=head,
            recharge_rates=[0.01, -0.005],
            k_field=conductivity,
            zbot_field=bottom,
            ztop_field=top,
            sy=porosity,
            ss=0.0,
            dt=0.2,
            active=active,
            bc_mask=fixed,
            bc_values=initial,
            solve_controls={"experimental_max_dt": 0.1, **controls},
        )
        packets = []
        clock = 0.0
        for step in history["water_receipt_steps"]:
            packet = model.solute_interval(
                grid,
                head=step["head"],
                info=step,
                effective_porosity=porosity,
                start_time=clock,
                time_unit_seconds=DAY,
                dispersion=1.0e-7,
                injection_concentration=concentration,
            )
            packets.append(packet)
            clock = packet.end_time
    if not packets or clock != 0.4 * DAY:
        raise RuntimeError(
            "The full chronological groundwater history was not accepted."
        )
    budgets = {}
    errors = {}
    final = {}
    for backend in ("numpy", "warp"):
        solver = TransientTransportSolver(grid, backend=backend, device="cpu")
        result = solver.run(
            concentration,
            packets,
            output_times=[0.05 * DAY, 0.25 * DAY],
        )
        final[backend] = result.states[-1]
        errors[backend] = float(np.max(np.abs(final[backend] - concentration)))
        budgets[backend] = asdict(result.budget)
        result.write_npz(destination / f"{backend}.npz")
        result.write_budget_json(destination / f"{backend}-budget.json")
    report = {
        "accepted_hydraulic_steps": len(packets),
        "final_time_seconds": clock,
        "maximum_mobile_water_change_m3": float(
            max(
                np.max(np.abs(packet.water_volume_end - packet.water_volume_start))
                for packet in packets
            )
        ),
        "uniform_concentration_error": errors,
        "numpy_warp_concentration_difference": float(
            np.max(np.abs(final["numpy"] - final["warp"]))
        ),
        "budgets": budgets,
        "storage_convention": "Sy equals mobile porosity; Ss=0",
    }
    (destination / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run("outputs/native-solute-transport"), indent=2))
