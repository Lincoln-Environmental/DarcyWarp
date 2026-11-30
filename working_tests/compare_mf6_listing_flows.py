"""Compare accepted DarcyWarp flows against complete native listing budgets."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import re

import numpy as np

from DARCY_WARP_PACKAGE.mf6_checkpoint import HeadRecords
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from working_tests.benchmark_transient_mf6 import metres_per_model_length
from working_tests.prepare_mf6_corpus import write_record
from working_tests.qualify_mf6_corpus import solved_rates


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
    parser.add_argument("listing", type=Path)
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
            listing=listing_flows(path=args.listing),
            steps=step_rates,
            volume_factor=model_metres**3,
            time_units_per_day=args.time_units_per_day,
            output=args.output,
        )
    )
