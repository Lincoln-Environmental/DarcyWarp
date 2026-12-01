"""Report observed head and budget parity at matched times for an imported MF6 run."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np

from working_tests.benchmark_transient_mf6 import metres_per_model_length
from DARCY_WARP_PACKAGE.file_identity import distinct_paths
from DARCY_WARP_PACKAGE.validation.mf6_heads import append_completed
from DARCY_WARP_PACKAGE.validation.mf6_budgets import cache_rates, compare, listing_flows
from working_tests.prepare_mf6_corpus import write_record


def summarize(*, heads, budgets, count, steps):
    """Summarize matched times, gross flows and cumulative water balance.

    :param heads: Head comparison CSV for this run and native reference.
    :param budgets: Budget comparison CSV for this run and native reference.
    :param count: Original time grid length.
    :param steps: Accepted DarcyWarp timestep rates, including timestep duration.
    :return: Scope, measured errors and independently reported gates.
    """
    with heads.open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    with budgets.open(newline="") as stream:
        flows = list(csv.DictReader(stream))
    budget_keys = set()
    incomplete = set()
    binary = False
    water = {}
    gross = {}
    package_passed = True
    for row in flows:
        key = int(row["kper"]), int(row["kstp"])
        budget_keys.add(key)
        binary |= row.get("native_coverage") in {"partial_instances", "omitted", "saved"}
        if not row["native_discrepancy_percent"] or row.get("native_coverage") in {"omitted", "partial_instances"}:
            incomplete.add(key)
            continue
        rates = np.array(
            [
                [
                    float(row[f"{engine}_{direction}_m3_day"])
                    for direction in ("in", "out")
                ]
                for engine in ("native", "dw")
            ]
        )
        gross.setdefault(key, np.zeros((2, 2)))[:] += rates
        water[key] = [
            float(row["native_discrepancy_percent"]),
            float(row["dw_discrepancy_percent"]),
        ]
        package_passed &= bool(
            np.max(np.abs(rates[1] - rates[0])) <= 1.0e-6 + 0.001 * rates[0].sum()
        )
    rms = max((float(row["head_rms_m"]) for row in pairs), default=None)
    peak = max((float(row["head_max_m"]) for row in pairs), default=None)
    unmatched = sum(int(row["unmatched_sentinels"]) for row in pairs)
    active_unmatched = sum(int(row.get("unmatched_active_sentinels", row["unmatched_sentinels"])) for row in pairs)
    complete = len(pairs) == count and len(budget_keys) == count
    max_balance = (
        np.max(abs(np.array(list(water.values()))), axis=0) if water else [None, None]
    )
    integrated = np.zeros((2, 2))
    for step in steps:
        key = step["period"], step["step"]
        if key in gross:
            integrated += step["dt"] * gross[key]
    cumulative = np.divide(
        200 * (integrated[:, 0] - integrated[:, 1]),
        integrated.sum(axis=1),
        out=np.zeros(2),
        where=integrated.sum(axis=1) != 0,
    )
    return dict(
        status="interoperability comparison complete"
        if complete
        else "awaiting native history",
        head_steps=len(pairs),
        budget_steps=len(budget_keys),
        incomplete_native_budget_steps=len(incomplete),
        accepted_steps=count,
        head_max_m=peak,
        head_rms_m=rms,
        wet_head_max_m=max(
            (float(row["wet_head_max_m"]) for row in pairs if row.get("wet_head_max_m")),
            default=None,
        ),
        wet_head_rms_m=max(
            (float(row["wet_head_rms_m"]) for row in pairs if row.get("wet_head_rms_m")),
            default=None,
        ),
        wet_dry_disagreements=sum(int(row.get("wet_dry_disagreements", 0)) for row in pairs),
        max_disagreeing_saturated_thickness_m=max(
            (float(row["max_disagreeing_saturated_thickness_m"]) for row in pairs if row.get("max_disagreeing_saturated_thickness_m")),
            default=None,
        ),
        unmatched_head_sentinels=unmatched,
        max_abs_budget_discrepancy_percent=list(max_balance),
        cumulative_budget_discrepancy_percent=cumulative.tolist() if water and not incomplete else [None, None],
        gates=dict(
            all_original_times_compared=complete,
            gross_package_tolerance=package_passed if water and not incomplete else None,
            raw_heads_within_high_accuracy_limits=len(pairs) == count and active_unmatched == 0 and rms <= 0.0001 and peak <= 0.005
            if pairs
            else None,
        ),
        budget_scope="Only saved native binary package records were compared." if binary else "Native listing gross package flows compared with DarcyWarp exchange and independently reconstructed storage. Percentage columns use the MF6 signed global balance convention.",
        head_scope="Raw numerical heads including values below the local cell bottom.",
    )


def report(
    *, root, case, run_key, native_head, native_listing, time_units_per_day,
    candidate_head=None,
):
    """Update comparison receipts using complete native periods only.

    :param root: Persistent campaign archive.
    :param case: Compiled physical model key.
    :param run_key: Solver configuration identifier.
    :param native_head: Original-settings native double-precision heads.
    :param native_listing: Native model listing with volume budgets.
    :param candidate_head: Optional restored DarcyWarp binary history for an archived run.
    :param time_units_per_day: Number of native time units per day.
    :return: Comparison result.
    """
    model = json.loads((root / "manifest" / f"{case}.json").read_text())
    receipt = json.loads((root / "measurements/cuda" / f"{run_key}.json").read_text())
    if receipt["status"] != "completed" or receipt["accepted"] != model["timesteps"]:
        raise ValueError("DarcyWarp did not complete the supplied time grid")
    run = root / "runs" / run_key
    audit = root / "audits"
    heads = audit / f"{run_key}-hydraulic-heads.csv"
    budgets = audit / f"{run_key}-budgets.csv"
    factor = metres_per_model_length(
        units=model["length_units"], unspecified_length_m=None
    )
    distinct_paths(native=native_head, candidate=candidate_head or run / "darcywarp.hds",
                   listing=native_listing, setup=model["prepared"], report=run / "darcywarp_report.json",
                   rates=audit / f"{run_key}-rates.json", heads=heads, budgets=budgets,
                   receipt=heads.with_name(heads.name + ".provenance.json"),
                   summary=root / "measurements/qualification" / f"{run_key}.json")
    matched_heads = append_completed(
        native_path=native_head,
        candidate_path=candidate_head or run / "darcywarp.hds",
        csv_path=heads,
        run_report=run / "darcywarp_report.json",
        shape=model["shape"],
        metres_per_unit=factor,
        setup=Path(model["prepared"]),
    )
    if not matched_heads:
        raise ValueError("No matched complete native and candidate head records")
    steps = cache_rates(
        setup=Path(model["prepared"]),
        run=run,
        destination=audit / f"{run_key}-rates.json",
        candidate_head=candidate_head,
    )
    compare(
        listing=listing_flows(path=native_listing),
        steps=steps,
        time_units_per_day=time_units_per_day,
        volume_factor=factor**3,
        output=budgets,
    )
    result = summarize(
        heads=heads, budgets=budgets, count=model["timesteps"], steps=steps
    )
    result.update(
        case=case,
        run=run_key,
        reference_heads=str(native_head),
        reference_listing=str(native_listing),
        revision=receipt["revision"],
    )
    write_record(
        path=root / "measurements/qualification" / f"{run_key}.json", data=result
    )
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("case")
    parser.add_argument("run")
    parser.add_argument("native_head", type=Path)
    parser.add_argument("native_listing", type=Path)
    parser.add_argument("--time-units-per-day", type=float, required=True)
    parser.add_argument("--candidate-head", type=Path)
    args = parser.parse_args()
    result = report(
        root=args.root,
        case=args.case,
        run_key=args.run,
        native_head=args.native_head,
        native_listing=args.native_listing,
        time_units_per_day=args.time_units_per_day,
        candidate_head=args.candidate_head,
    )
    print(json.dumps(result, indent=2))
