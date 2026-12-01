# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare accepted DarcyWarp flows against complete native listing budgets."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import re

import numpy as np

from DARCY_WARP_PACKAGE.file_identity import distinct_paths, verify_history
from DARCY_WARP_PACKAGE.mf6_checkpoint import HeadRecords
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from DARCY_WARP_PACKAGE.mf6_setup import resolved_path
from DARCY_WARP_PACKAGE.validation._provenance import atomic_text, identity, json_digest, receipt, write_record
from DARCY_WARP_PACKAGE.validation.npf662_reference import quadratic_saturation_derivative


def metres_per_model_length(*, units, unspecified_length_m):
    """Convert physical head thresholds to the model's input length unit.

    :param units: Original DIS length unit.
    :param unspecified_length_m: Explicit conversion for inputs without units.
    :return: Metres per model length unit.
    """
    factors = {"METERS": 1., "FEET": .3048, "CENTIMETERS": .01,
               "UNSPECIFIED": unspecified_length_m}
    factor = factors.get(units.upper())
    if factor is None or factor <= 0.:
        raise ValueError(f"An explicit length conversion is required for {units!r}")
    return factor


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
        factor = -model.dx * model.dy / step["dt"]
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


class _RecordedRates(dict):
    """Native CBC amounts with the number of saved instances of each package."""


def native_rates(*, budget, key):
    """Sum each native package instance and preserve flow directions.

    :param budget: Native groundwater binary budget reader.
    :param key: Zero-based timestep and period.
    :return: Recorded package rates, in model volume per time.
    """
    aliases = {"RCHA": "RCH", "EVTA": "EVT"}
    rates = _RecordedRates()
    rates.instances = {}
    for raw_name in budget.get_unique_record_names():
        name = raw_name.decode().strip()
        if name in {"FLOW-JA-FACE", "DATA-SAT", "DATA-SPDIS"}:
            continue
        for data in budget.get_data(kstpkper=key, text=raw_name):
            values = data["q"] if data.dtype.names else data
            kind = aliases.get(name, name)
            rates.instances[kind] = rates.instances.get(kind, 0) + 1
            rates[kind] = rates.get(kind, np.zeros(2)) + gross_rates(values=values)
    return rates


def binary_flows(*, path):
    """Read gross external and storage rates at each recorded native budget time.

    :param path: Double-precision MF6 GWF cell-budget file.
    :return: Gross flows grouped by one-based stress period and step.
    """
    from contextlib import closing
    from flopy.utils import CellBudgetFile

    with closing(CellBudgetFile(resolved_path(path=path), precision="double")) as budget:
        return {
            (period + 1, step + 1): native_rates(budget=budget, key=(step, period))
            for step, period in budget.get_kstpkper()
        }


def listing_flows(*, path):
    """Read complete GWF volume-budget tables, adding instances of the same package.

    :param path: Native GWF listing, which may still be growing.
    :return: Package inflow/outflow rates per one-based period and step.
    """
    start = re.compile(
        r"VOLUME BUDGET FOR ENTIRE MODEL AT END OF TIME STEP\s+(\d+), STRESS PERIOD\s+(\d+)"
    )
    term = re.compile(r"^\s*([A-Z0-9-]+)\s*=\s*\S+\s+\1\s*=\s*([-+.\dEDed]+)\s+")
    completed = {}
    key = None
    with resolved_path(path=path).open(errors="replace") as stream:
        for line in stream:
            match = start.search(line)
            if match:
                step, period = map(int, match.groups())
                key = period, step
                rates = {}
                direction = 0
            elif key is not None:
                if line.strip().startswith("OUT:"):
                    direction = 1
                elif line.strip().startswith("PERCENT DISCREPANCY"):
                    completed[key] = rates
                    key = None
                else:
                    entry = term.match(line)
                    if entry:
                        name, number = entry.groups()
                        # Array and list representations contribute to the same physical package.
                        name = {"RCHA": "RCH", "EVTA": "EVT"}.get(name, name)
                        rates.setdefault(name, [0.0, 0.0])[direction] += float(
                            number.upper().replace("D", "E")
                        )
    return completed


def cache_rates(*, setup, run, destination, candidate_head=None):
    """Reconstruct gross storage and gather the accepted package rates in native units.

    :param setup: Prepared model containing forcing and original physical fields.
    :param run: Completed DarcyWarp history and report directory.
    :param destination: Serialized rates for repeated listing comparisons.
    :param candidate_head: Optional restored head file for an archived run.
    :return: Ordered per-timestep rates.
    """
    setup = resolved_path(path=setup)
    run = resolved_path(path=run)
    destination = resolved_path(path=destination)
    report_path = run / "darcywarp_report.json"
    heads = resolved_path(path=candidate_head if candidate_head is not None else run / "darcywarp.hds")
    distinct_paths(setup=setup, candidate=heads, report=report_path, rates=destination)
    provenance = dict(version=4, run=str(run), setup=identity(path=setup),
                      heads=identity(path=heads), alternative=candidate_head is not None,
                      report=identity(path=report_path))
    report = json.loads(report_path.read_bytes())
    steps = report["steps"]
    sequence = [(row["kper"], row["kstp"], row["totim"]) for row in steps]
    if len(steps) != report["accepted_steps"] or any(not row["converged"] for row in steps):
        raise ValueError("Run report does not contain the declared accepted sequence")
    provenance.update(setup_id=report.get("setup_id"), report_digest=json_digest(value=report),
                      accepted_sequence=json_digest(value=sequence))
    saved = receipt(path=destination)
    if (saved.get("provenance") == provenance and isinstance(saved.get("steps"), list)
            and saved.get("rates_digest") == json_digest(value=saved["steps"])):
        return saved["steps"]
    scope = verify_history(path=heads, report=report)
    prepared = PreparedSetup(path=setup)
    if report.get("physical_model_id") is not None:
        if report["physical_model_id"] != prepared.physical_id:
            raise ValueError("Prepared physical model differs from the run report")
    elif report.get("setup_id") is None:
        raise ValueError("Historical raw run has no verifiable physical model identity")
    if (report.get("setup_id") is not None and report["setup_id"] != prepared.id
            and report.get("physical_model_id") is None):
        raise ValueError("Prepared setup differs from the setup identified by the run report")
    model = prepared.model
    if tuple(report["shape"]) != model.shape or report["length_units"] != model.length_units:
        raise ValueError("Run grid or units differ from the prepared model")
    from collections import Counter
    aliases = {"rcha": "RCH", "evta": "EVT"}
    named = {"chd", "ghb", "wel", "rch", "rcha", "riv", "drn", "evt", "evta", "sfr"}
    expected = Counter(aliases.get(pkg.package_type, pkg.package_type.upper())
                       for pkg in model.packages if pkg.package_type in named)
    previous = model.initial
    rows = []
    with (
        heads.open("rb") as stream,
        prepared.for_run(routing_backend="device") as reader,
    ):
        history = HeadRecords(stream=stream, shape=model.shape)
        if list(history.offsets) != [(index - 1, period - 1) for period, index, _ in sequence]:
            raise ValueError('Head history differs from the accepted timestep sequence')
        for step in steps:
            period, index = step["kper"], step["kstp"]
            if not np.isclose(history.times[index - 1, period - 1], history.dtype.type(step["totim"]),
                              rtol=1e-12, atol=1e-10):
                raise ValueError("Head history differs from the accepted timestep time")
            head = history.read(step=(index - 1, period - 1))
            forcing, _ = reader.read(kper=period - 1, kstp=index - 1)
            rates = solved_rates(
                step=step, model=model, previous=previous, head=head, forcing=forcing
            )
            rows.append(
                dict(
                    period=period,
                    step=index,
                    dt=step["dt"],
                    expected_native_instances=dict(expected, **({"STO-SS": 1, "STO-SY": 1}
                        if step["transient"] and model.cell_type.any() else
                        {"STO-SS": 1} if step["transient"] else {})),
                    rates={k: v.tolist() for k, v in rates.items()},
                )
            )
            previous = head
    if any(identity(path=path) != provenance[key] for key, path in
           (("heads", heads), ("report", report_path), ("setup", setup))):
        raise ValueError("Verification inputs changed while reconstructing rates")
    write_record(path=destination, data=dict(setup_id=prepared.id, provenance=provenance,
                                             rates_digest=json_digest(value=rows), origin_verification=scope,
                                             physical_model_id=prepared.physical_id,
                                             model_verification=("physical digest" if report.get("physical_model_id")
                                                                 else "historical prepared setup UUID only"),
                                             steps=rows))
    return rows


def compare(*, listing, steps, time_units_per_day, volume_factor, output):
    """Write signed and relative package errors and native/DarcyWarp global discrepancies.

    :param listing: Completed native listing budgets.
    :param steps: DarcyWarp timestep budgets.
    :param time_units_per_day: Native time units per day, for SI volume per day.
    :param volume_factor: Cubic metres per native volume.
    :param output: Destination CSV.
    :return: Completed comparison count.
    """
    columns = [
        "kper",
        "kstp",
        "package",
        "native_in_m3_day",
        "native_out_m3_day",
        "dw_in_m3_day",
        "dw_out_m3_day",
        "native_discrepancy_percent",
        "dw_discrepancy_percent",
        "native_coverage",
    ]
    compared = 0
    factor = time_units_per_day * volume_factor
    with atomic_text(path=output) as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for step in steps:
            key = step["period"], step["step"]
            if key not in listing:
                continue
            compared += 1
            native = listing[key]
            dw = step["rates"]
            binary = isinstance(native, _RecordedRates)
            required = step.get("expected_native_instances", dict.fromkeys(dw, 1))
            complete = not binary or all(native.instances.get(name, 0) == count for name, count in required.items())
            totals = np.array(
                [np.sum(list(rates.values()), axis=0) if rates else np.zeros(2) for rates in (native, dw)]
            )
            discrepancy = np.divide(
                200 * (totals[:, 0] - totals[:, 1]),
                totals.sum(axis=1),
                out=np.zeros(2),
                where=totals.sum(axis=1) != 0,
            )
            if not complete:
                discrepancy = ("", "")
            for name in sorted(set(native) | set(dw) | set(required)):
                n = np.asarray(native.get(name, [0.0, 0.0])) * factor
                d = np.asarray(dw.get(name, [0.0, 0.0])) * factor
                coverage = "saved" if binary else "complete_listing"
                if binary and name not in native:
                    coverage = "omitted"
                    n = ("", "")
                elif binary and native.instances[name] < required.get(name, 0):
                    coverage = "partial_instances"
                if name in native or np.any(d) or name in required:
                    writer.writerow([*key, name, *n, *d, *discrepancy, coverage])
    if not compared:
        raise ValueError("No matched native budget records for the accepted DarcyWarp timeline")
    return compared


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("setup", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("listing", type=Path, help="Native GWF listing or binary budget")
    parser.add_argument("--binary", action="store_true", help="Read an MF6 cell budget using FloPy")
    parser.add_argument("rates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--length-unit", required=True)
    parser.add_argument("--time-units-per-day", required=True, type=float)
    parser.add_argument("--candidate-head", type=Path, help="Restored head history for the specified run")
    args = parser.parse_args()
    distinct_paths(setup=args.setup, native=args.listing, candidate=args.candidate_head or args.run / "darcywarp.hds",
                   report=args.run / "darcywarp_report.json", rates=args.rates, csv=args.output)
    step_rates = cache_rates(setup=args.setup, run=args.run, destination=args.rates,
                            candidate_head=args.candidate_head)
    model_metres = metres_per_model_length(
        units=args.length_unit, unspecified_length_m=1.0
    )
    print(
        compare(
            listing=binary_flows(path=args.listing) if args.binary else listing_flows(path=args.listing),
            steps=step_rates,
            volume_factor=model_metres**3,
            time_units_per_day=args.time_units_per_day,
            output=args.output,
        )
    )
