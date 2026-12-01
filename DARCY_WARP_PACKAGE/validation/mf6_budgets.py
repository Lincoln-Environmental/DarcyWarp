# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare accepted DarcyWarp flows against complete native listing budgets."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import re

import numpy as np

from DARCY_WARP_PACKAGE.mf6_checkpoint import HeadRecords
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from tempfile import NamedTemporaryFile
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


def write_record(*, path, data):
    """Publish a complete receipt using a same-directory rename.

    :param path: Destination.
    :param data: JSON-compatible record.
    :return: None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=path.name, suffix=".pending", delete=False
    ) as stream:
        staging = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            staging.unlink(missing_ok=True)
            raise
    staging.replace(path)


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


def binary_flows(*, path):
    """Read gross external and storage rates at each recorded native budget time.

    :param path: Double-precision MF6 GWF cell-budget file.
    :return: Gross flows grouped by one-based stress period and step.
    """
    from contextlib import closing
    from flopy.utils import CellBudgetFile

    with closing(CellBudgetFile(path, precision="double")) as budget:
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
    with path.open(errors="replace") as stream:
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
    if destination.exists():
        return json.loads(destination.read_text())["steps"]
    prepared = PreparedSetup(path=setup)
    model = prepared.model
    steps = json.loads((run / "darcywarp_report.json").read_text())["steps"]
    previous = model.initial
    rows = []
    with (
        (candidate_head or run / "darcywarp.hds").open("rb") as stream,
        prepared.for_run(routing_backend="device") as reader,
    ):
        history = HeadRecords(stream=stream, shape=model.shape)
        for step in steps:
            period, index = step["kper"], step["kstp"]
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
                    rates={k: v.tolist() for k, v in rates.items()},
                )
            )
            previous = head
    write_record(path=destination, data=dict(setup_id=prepared.id, steps=rows))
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
    ]
    compared = 0
    factor = time_units_per_day * volume_factor
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for step in steps:
            key = step["period"], step["step"]
            if key not in listing:
                continue
            compared += 1
            native = listing[key]
            dw = step["rates"]
            totals = np.array(
                [np.sum(list(rates.values()), axis=0) for rates in (native, dw)]
            )
            discrepancy = np.divide(
                200 * (totals[:, 0] - totals[:, 1]),
                totals.sum(axis=1),
                out=np.zeros(2),
                where=totals.sum(axis=1) != 0,
            )
            for name in sorted(set(native) | set(dw)):
                n = np.asarray(native.get(name, [0.0, 0.0])) * factor
                d = np.asarray(dw.get(name, [0.0, 0.0])) * factor
                if name in native or np.any(d):
                    writer.writerow([*key, name, *n, *d, *discrepancy])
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
    args = parser.parse_args()
    step_rates = cache_rates(setup=args.setup, run=args.run, destination=args.rates)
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
