"""Qualify saved campaign endpoints independently of the timers and solver process."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from DARCY_WARP_PACKAGE.grid import cell_area

from DARCY_WARP_PACKAGE.mf6_checkpoint import HeadRecords
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from DARCY_WARP_PACKAGE.validation.npf662_reference import (
    quadratic_saturation_derivative,
)
from working_tests.benchmark_transient_mf6 import (
    head_step_metrics,
    metres_per_model_length,
)
from working_tests.benchmark_zell_recovery import qualify_endpoint
from working_tests.prepare_mf6_corpus import write_record


def gross_rates(*, values):
    """Separate positive and negative exchange without cancelling co-located stresses.

    :param values: Inflow-positive groundwater rates.
    :return: Positive inflow and outflow magnitudes.
    """
    return np.array(
        [
            np.maximum(values, 0.0).sum(dtype=np.float64),
            -np.minimum(values, 0.0).sum(dtype=np.float64),
        ]
    )


def native_rates(*, budget, key):
    """Sum each native package instance and preserve flow directions.

    :param budget: Native groundwater binary budget reader.
    :param key: Zero-based timestep and period.
    :return: Recorded package rates, in model volume per time.
    """
    aliases = {"RCHA": "RCH", "EVTA": "EVT"}
    rates = {}
    for raw_name in budget.get_unique_record_names():
        name = raw_name.decode().strip()
        if name in {"FLOW-JA-FACE", "DATA-SAT", "DATA-SPDIS"}:
            continue
        for data in budget.get_data(kstpkper=key, text=raw_name):
            values = data["q"] if data.dtype.names else data
            kind = aliases.get(name, name)
            rates[kind] = rates.get(kind, np.zeros(2)) + gross_rates(values=values)
    return rates


def solved_rates(*, step, model, previous, head, forcing):
    """Reconstruct storage from successive heads and retain accepted external exchanges.

    :param step: Production acceptance journal row.
    :param model: Prepared original physical model.
    :param previous: Initial or previous accepted heads.
    :param head: Current accepted heads.
    :param forcing: Original stresses for this step.
    :return: Gross package rates in native units.
    """
    physical = step["physical_acceptance"]
    rates = {}
    for kind in ("chd", "ghb", "drn", "riv", "evt", "sfr"):
        rates[kind.upper()] = np.array(
            [physical.get(kind + "_inflow", 0.0), physical.get(kind + "_outflow", 0.0)]
        )
    sources = step["sources"]
    for kind, name in (("WEL", "wel"), ("RCH", "volumetric")):
        rates[kind] = np.array(
            [sources[name]["inflow"], sources[name]["outflow"]], dtype=float
        )
    rates["WEL"][1] += physical.get("reducing_wel_outflow", 0.0)
    if step["transient"]:
        free = model.active & ~forcing["bc_mask"].astype(bool)
        bottom = model.interfaces[1:][free]
        thickness = model.interfaces[:-1][free] - bottom
        cell_type = model.cell_type[free]
        now = head[free]
        before = previous[free]
        sat, _ = quadratic_saturation_derivative(
            head=now, bottom=bottom, thickness=thickness, cell_type=cell_type
        )
        old, _ = quadratic_saturation_derivative(
            head=before, bottom=bottom, thickness=thickness, cell_type=cell_type
        )
        delta = sat - old
        area = cell_area(model.dx, model.dy, free.shape)
        if np.ndim(area):
            area = np.broadcast_to(area, free.shape)[free]
        factor = -area / step["dt"]
        elastic = (
            model.ss[free]
            * thickness
            * (
                sat * (now - before)
                + delta * (before - bottom - 0.5 * thickness * (sat + old))
            )
        )
        gravity = np.where(cell_type != 0, model.sy[free], 0.0) * thickness * delta
        rates["STO-SS"] = gross_rates(values=factor * elastic)
        rates["STO-SY"] = gross_rates(values=factor * gravity)
    return rates


def qualify_history(*, setup, run, heads, budgets, detail, tolerance, absolute):
    """Check every matched time, head field, budget direction and accumulated imbalance.

    :param setup: Validated persistent model.
    :param run: Completed DarcyWarp workspace.
    :param heads: Native binary heads.
    :param budgets: Native binary groundwater budget.
    :param detail: External per-step receipt.
    :param tolerance: Established fractional gross-budget tolerance.
    :param absolute: Absolute budget tolerance in cubic metres per model time unit.
    :return: SI head errors and independent qualification gates.
    """
    import flopy

    data = PreparedSetup(path=setup)
    model = data.model
    units = metres_per_model_length(units=model.length_units, unspecified_length_m=1.0)
    report = json.loads((run / "darcywarp_report.json").read_text())
    case = SimpleNamespace(
        active=model.active,
        cell_types=model.cell_type,
        bottoms=model.interfaces[1:],
        thicknesses=model.interfaces[:-1] - model.interfaces[1:],
    )
    previous = native_previous = model.initial
    spatial = np.zeros(model.shape)
    accumulated = np.zeros((2, 2))
    records = []
    expected = [
        (kstp, kper)
        for kper, (_, lengths) in enumerate(model.periods)
        for kstp in range(len(lengths))
    ]
    times = np.cumsum([dt for _, lengths in model.periods for dt in lengths])
    with (
        heads.open("rb") as native_stream,
        (run / "darcywarp.hds").open("rb") as dw_stream,
        data.for_run(routing_backend="device") as prepared,
        flopy.utils.CellBudgetFile(budgets, precision="double") as budget,
    ):
        native = HeadRecords(stream=native_stream, shape=model.shape)
        dw = HeadRecords(stream=dw_stream, shape=model.shape)
        check_keys = [(r["kstp"] - 1, r["kper"] - 1) for r in report["steps"]]
        if any(
            sequence != expected
            for sequence in (list(native.times), list(dw.times), check_keys)
        ):
            raise ValueError(
                "Head histories or accepted steps differ from the original time grid"
            )
        budget_keys = set(budget.get_kstpkper())
        for key, step, time in zip(expected, report["steps"], times, strict=True):
            if not all(
                np.isclose(actual, time, atol=1.0e-12, rtol=1.0e-12)
                for actual in (native.times[key], dw.times[key], step["totim"])
            ):
                raise ValueError(f"Incorrect simulation time at {key}")
            calculated = dw.read(step=key)
            truth = native.read(step=key)
            accuracy = head_step_metrics(
                initial=model.initial,
                previous=previous,
                native_previous=native_previous,
                head=calculated,
                native=truth,
                case=case,
                metres_per_unit=units,
                head_gate_m=0.005,
                head_rms_gate_m=0.0001,
                spatial_max=spatial,
            )
            forcing, _ = prepared.read(kstp=key[0], kper=key[1])
            solved = solved_rates(
                step=step,
                model=model,
                previous=previous,
                head=calculated,
                forcing=forcing,
            )
            native_budget = (
                native_rates(budget=budget, key=key) if key in budget_keys else {}
            )
            package = {}
            totals = np.zeros((2, 2))
            for name in sorted(set(solved) | set(native_budget)):
                actual = solved.get(name, np.zeros(2)) * units**3
                target = native_budget.get(name, np.zeros(2)) * units**3
                error = np.abs(actual - target)
                package[name] = dict(
                    error=error.tolist(),
                    native=target.tolist(),
                    darcywarp=actual.tolist(),
                    passed=bool(np.max(error) <= absolute + tolerance * target.sum()),
                )
                totals += np.array([actual, target])
            accumulated += totals * step["dt"]
            global_gate = bool(
                np.all(
                    np.abs(totals[:, 0] - totals[:, 1])
                    <= absolute + tolerance * totals.sum(axis=1)
                )
            )
            local = step["physical_acceptance"]
            stream = step.get("sfr_physical_acceptance") or []
            stream_gate = all(a["accepted"] for a in stream) and (
                "sfr" not in {p.package_type for p in model.packages} or bool(stream)
            )
            records.append(
                dict(
                    kstp=key[0] + 1,
                    kper=key[1] + 1,
                    head_max_m=accuracy["head_m"]["max_abs"],
                    head_rms_m=accuracy["head_m"]["rms"],
                    head_passed=accuracy["passed"],
                    wet_dry_disagreements=accuracy["drying_disagreements"],
                    raw_wet_dry_disagreements=accuracy["raw_drying_disagreements"],
                    package=package,
                    package_passed=bool(native_budget)
                    and all(p["passed"] for p in package.values()),
                    local_passed=bool(
                        local["accepted"] and local["local_balance_valid"]
                    ),
                    global_passed=global_gate,
                    stream_passed=stream_gate,
                    stream_checks=stream,
                )
            )
            previous, native_previous = calculated, truth
    cumulative = bool(
        np.all(
            np.abs(accumulated[:, 0] - accumulated[:, 1])
            <= absolute * times[-1] + tolerance * accumulated.sum(axis=1)
        )
    )
    gates = {
        name: all(row[name] for row in records)
        for name in (
            "head_passed",
            "local_passed",
            "global_passed",
            "package_passed",
            "stream_passed",
        )
    }
    gates["cumulative_passed"] = cumulative
    write_record(
        path=detail,
        data=dict(
            steps=records, cumulative_in_out_m3=accumulated.tolist(), gates=gates
        ),
    )
    return dict(
        gates=gates,
        passed=all(gates.values()),
        head_max_m=max(row["head_max_m"] for row in records),
        head_rms_m=max(row["head_rms_m"] for row in records),
        steps=len(records),
        budget_binary_steps=len(budget_keys),
        budget_scope="Gross package and storage rates, each saved timestep",
        cumulative_in_out_m3=accumulated.tolist(),
    )


def qualify(*, root, project, key):
    """Select the established native reference and retain failed gates as data.

    :param root: External corpus root.
    :param project: Project containing the historical steady-state qualification.
    :param key: Corpus identifier.
    :return: None.
    """
    path = root / "measurements/qualification" / f"{key}.json"
    if path.exists():
        return
    case = json.loads((root / "manifest" / f"{key}.json").read_text())
    run = root / "runs" / key
    outcome = dict(case=key)
    try:
        if key.startswith("zell/"):
            historical = (
                project / "benchmark_results/usgs_full_suite_dem_4036cb8_cached_01"
            )
            try:
                qualify_endpoint(
                    archive=Path(case["source"]), output=run, historical=historical
                )
            except RuntimeError:
                if not (run / "solution.json").exists():
                    raise
            audit = json.loads((run / "solution.json").read_text())
            outcome.update(
                passed=audit["gates_passed"],
                head_max_m=audit["datum_aligned_head_difference"]["max_abs"],
                head_rms_m=audit["datum_aligned_head_difference"]["rms"],
                raw_head=audit["head_difference"],
                gates={name: gate["passed"] for name, gate in audit["gates"].items()},
                steps=1,
            )
        else:
            native = root / "native" / key
            heads = native / "reference.hds"
            budgets = native / "reference.cbc"
            if key.startswith("humboldt/"):
                output = native / "output" / ("output." + Path(key).name)
                heads, budgets = (
                    output / "output__hrb_tr6.hds",
                    output / "output__hrb_tr6.cbb",
                )
            elif key == "long-island":
                heads, budgets = native / "tr_LIRM.hds", native / "tr_LIRM.cbb"
            outcome.update(
                qualify_history(
                    setup=Path(case["prepared"]),
                    run=run,
                    heads=heads,
                    budgets=budgets,
                    detail=root / "audits" / f"{key}.json",
                    tolerance=0.001,
                    absolute=1.0e-6,
                )
            )
        outcome["status"] = "qualified" if outcome["passed"] else "failed_gates"
        if not outcome["passed"]:
            outcome["reason"] = ", ".join(
                name for name, passed in outcome["gates"].items() if not passed
            )
    except Exception as error:
        outcome.update(status="audit_error", reason=str(error))
    write_record(path=path, data=outcome)
    print(key, outcome["status"], outcome.get("reason", ""), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--project", type=Path, default=Path.cwd())
    args = parser.parse_args()
    selected = args.cases
    if not selected:
        selected = []
        for receipt in sorted((args.root / "measurements/cuda").rglob("*.json")):
            completed = json.loads(receipt.read_text())
            if completed.get("closure") == "mf6":
                continue
            key = completed["case"]
            native = args.root / "measurements/native" / f"{key}.json"
            ready = (
                key.startswith("zell/")
                or native.exists()
                and json.loads(native.read_text())["status"] == "completed"
            )
            if ready and completed["status"] == "completed":
                selected.append(key)
    for key in selected:
        qualify(root=args.root.resolve(), project=args.project.resolve(), key=key)
