"""Summarise frozen Zell corrections and complete-model numerical measurements."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt


def json_record(*, path):
    """Read one optional benchmark receipt."""
    return json.loads(path.read_text()) if path.is_file() else {}


def write_csv(*, path, rows):
    """Write scalar results in the order supplied by the caller."""
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def linear_report(*, root, output, states, variants):
    """Plot true physical residuals from matched frozen systems."""
    rows = []
    row_count = (len(states) + 1) // 2
    figure, axes = plt.subplots(nrows=row_count, ncols=2, figsize=(12.6, 4.1 * row_count), squeeze=False)
    for axis, state in zip(axes.flat, states):
        cpu = root / "replay" / state
        rhs = json_record(path=cpu / "system.json").get("shifted", {}).get("rhs_l2")
        parent = [("cpu", cpu), *(("cuda", path) for path in sorted((root / "gpu_screen").glob(f"{state}*")))]
        if state.endswith("_stagnation"):
            parent.append(("cpu", root / "replay" / (state.split("_")[0] + "_amg")))
            parent.append(("cpu", root / "replay" / (state.split("_")[0] + "_ilu0")))
        if state == "1301_stagnation":
            parent.append(("cuda", root / "gpu_screen" / "1301_strengthening"))
        for device, directory in parent:
            for path in sorted(directory.glob("*.json")):
                if path.stem == "system":
                    continue
                record = json_record(path=path)
                trials = record.get("nonlinear_trials", [])
                row = dict(state=state, backend=device, strategy=path.stem, iterations=record.get("iterations"),
                    applications=record.get("applications"), setup_seconds=record.get("setup_seconds"),
                    solve_seconds=record.get("solve_seconds", record.get("seconds")),
                    true_relative_residual=record.get("true_relative_residual"),
                    relative_correction_error=record.get("relative_correction_error"),
                    max_correction_m=record.get("max_correction_m"),
                    gpu_sampled_peak_mib=record.get("memory", {}).get("device_sampled_peak_mib"),
                    cpu_process_peak_rss_kib=record.get("process_peak_rss_kib"),
                    full_correction_physical_rms=trials[0]["physical_rms"] if trials else None,
                    one_eighth_correction_physical_rms=trials[1]["physical_rms"] if len(trials) > 1 else None,
                    coarse_relative_residual=record.get("coarse_relative_residual"),
                    coarse_analysis_seconds=record.get("coarse_analysis_seconds"),
                    coarse_factor_seconds=record.get("coarse_factor_seconds"),
                    coarse_reused_analysis_factor_seconds=record.get("coarse_reused_analysis_factor_seconds"),
                    failure=record.get("failure"), receipt=str(path))
                rows.append(row)
                if path.stem not in variants or not rhs:
                    continue
                history = record.get("history", [])
                if not history:
                    relative = record.get("true_relative_residual")
                    if relative is not None:
                        axis.axhline(relative, linestyle=":", label=path.stem.replace("_", " "))
                    continue
                key = "true_residual_l2" if "true_residual_l2" in history[0] else "true_residual"
                if key == "true_residual" and (record.get("scaling") == "row" or
                        not np.isclose(record.get("initial_residual", 0.), rhs, rtol=1.e-11, atol=0.)):
                    continue
                x = [item["iterations"] for item in history]
                y = [item[key] / rhs for item in history]
                if x[0] != 0:
                    x.insert(0, 0)
                    y.insert(0, 1.)
                axis.semilogy(x, y, marker=".", label=path.stem.replace("_", " "))
        axis.set_title(state.replace("_", " "))
        axis.set_xlabel("FGMRES iterations")
        axis.set_ylabel("True relative correction-system residual")
        axis.grid(alpha=.24)
        if axis.lines:
            axis.legend(fontsize=8)
    for axis in list(axes.flat)[len(states):]:
        axis.set_visible(False)
    figure.tight_layout()
    figure.savefig(output / "frozen_linear_convergence.png", dpi=170)
    plt.close(figure)
    write_csv(path=output / "frozen_linear_results.csv", rows=rows)


def nonlinear_report(*, root, output, models):
    """Plot committed physical residual and the highest evaluated trial per update."""
    figure, axes = plt.subplots(nrows=(len(models) + 1) // 2, ncols=2,
                                figsize=(12, 3.5 * ((len(models) + 1) // 2)), squeeze=False)
    for axis, model in zip(axes.flat, models):
        for folder, style in (("captured", "-"), ("ptc_instrumented", "--"), ("dbd_complete", "-.")):
            path = root / folder / model / "history.jsonl"
            if not path.is_file():
                continue
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            x = [r["outer"] for r in rows]
            rms = [r["metrics"]["physical_rms"] for r in rows]
            line, = axis.semilogy(x, rms, style, label=folder.replace("_", " "))
            if folder == "captured":
                trials = [max((trial["metrics"]["physical_rms"] for attempt in row["attempts"]
                    for trial in attempt.get("search", {}).get("trials", [])
                    if trial["metrics"]["physical_rms"] is not None), default=None) for row in rows]
                axis.semilogy(x, trials, ".", alpha=.20, color=line.get_color(), label="Largest trial")
                recovery = [(idx, value) for idx, value, row in zip(x, rms, rows, strict=True)
                            if any("linear_backend" in attempt for attempt in row["attempts"])]
                if recovery:
                    axis.semilogy(*zip(*recovery, strict=True), "x", color="#af340c", label="Sparse recovery evaluated")
        axis.set_title(model)
        axis.set_xlabel("Newton update")
        axis.set_ylabel("Physical flow RMS (m³/day)")
        axis.grid(alpha=.24)
        if axis.lines:
            axis.legend(fontsize=8)
    for axis in list(axes.flat)[len(models):]:
        axis.set_visible(False)
    figure.tight_layout()
    figure.savefig(output / "nonlinear_residual_evolution.png", dpi=170)
    plt.close(figure)


def distribution(*, values, percentiles):
    """Compute numerical seconds over an explicitly identified population."""
    if not values:
        return {"count": 0}
    return dict(count=len(values), total=float(sum(values)), maximum=max(values),
                **{f"p{p}": float(np.percentile(values, p)) for p in percentiles})


def complete_report(*, root, previous, output, percentiles):
    """Record actual complete-model results and comparable numerical timing scopes."""
    with previous.open(newline="") as stream:
        historic = list(csv.DictReader(stream))
    labels = {row["model"].split("_")[0]: row["model"] for row in historic}
    hist_times = [float(row["darcywarp_numerical_solution_seconds"]) for row in historic
                  if row["status"] == "passed" and row["darcywarp_numerical_solution_seconds"]]
    summary = dict(historical_4036cb8=distribution(values=hist_times, percentiles=percentiles))
    summary["historical_4036cb8"]["models_with_sparse_solves"] = sum(
        int(row["sparse_recovery_solves"] or 0) > 0 for row in historic)
    write_csv(path=output / "historical_difficult_models.csv", rows=[dict(
        model=row["model"], outer_iterations=row["newton_iterations"],
        krylov_iterations=row["krylov_iterations"], sparse_attempts=row["sparse_recovery_attempts"],
        sparse_solves=row["sparse_recovery_solves"], numerical_seconds=row["darcywarp_numerical_solution_seconds"])
        for row in historic if int(row["newton_iterations"] or 0) >= 40 or int(row["sparse_recovery_solves"] or 0) > 0])
    measured = []
    variants = ("captured", "baseline_complete", "cudss_threaded_complete", "ptc_complete",
                "ptc_instrumented", "dbd_complete", "combined_complete")
    for variant in variants:
        cases = []
        for path in sorted((root / variant).glob("*/darcywarp_report.json")):
            info = json_record(path=path)
            code = path.parent.name
            audit = json_record(path=path.parent / "solution.json")
            captured = json_record(path=path.parent / "capture.json")
            native = json_record(path=root / "native_targeted" / labels[code] / "native_run.json")
            if not info.get("accepted_steps"):
                measured.append(dict(variant=variant, model=labels[code], accepted=False,
                    reason=info.get("failed_step", {}).get("stop_reason")))
                continue
            step = info["steps"][0]
            measured.append(dict(variant=variant, model=labels[code], accepted=step.get("converged"),
                parity=audit.get("gates_passed"), numerical_seconds=step.get("numerical_solution_seconds"),
                native_process_seconds=native.get("seconds"),
                native_numerical_seconds=native.get("profile", {}).get("numerical_solution_wall_seconds"),
                outer_iterations=step.get("outer_iterations"), krylov_iterations=step.get("krylov_iterations"),
                rejected_directions=step.get("rejected_direction_attempts"),
                sparse_solves=step.get("sparse_recovery_solves"),
                sparse_seconds=step.get("sparse_recovery_seconds"),
                sparse_backends=json.dumps(step.get("sparse_recovery_backends")) if "sparse_recovery_backends" in step else None,
                ptc_attempts=step.get("ptc_recovery_attempts"), ptc_updates=step.get("ptc_recovery_updates"),
                ptc_seconds=step.get("ptc_recovery_seconds"), dbd_attempts=step.get("dbd_recovery_attempts"),
                dbd_updates=step.get("dbd_recovery_updates"),
                physical_flow_rms=step["physical_acceptance"]["physical_rms"],
                local_balance_valid=step["physical_acceptance"].get("local_balance_valid"),
                head_parity_rms_m=audit.get("datum_aligned_head_difference", {}).get("rms"),
                head_parity_max_m=audit.get("datum_aligned_head_difference", {}).get("max_abs"),
                max_gpu_sampled_mib=(captured.get("memory") or {}).get("device_sampled_peak_mib"),
                process_peak_rss_kib=captured.get("process_cumulative_peak_rss_kib"),
                observer_seconds=captured.get("observer_seconds")))
            cases.append(measured[-1])
        if cases:
            summary[variant] = distribution(values=[r["numerical_seconds"] for r in cases], percentiles=percentiles)
            summary[variant].update(models_with_sparse_solves=sum((r["sparse_solves"] or 0) > 0 for r in cases),
                                    checked_parity_passes=sum(r["parity"] is True for r in cases))
        for path in sorted((root / variant).glob("*/stopped.json")):
            stop = json_record(path=path)
            measured.append(dict(variant=variant, model=labels[path.parent.name], accepted=False,
                reason=stop["reason"], sparse_solves=stop["cuda_sparse_solver_initializations"]))
    baseline = {row["model"]: row for row in measured if row["variant"] == "baseline_complete" and row["accepted"]}
    for variant in ("cudss_threaded_complete", "ptc_complete", "combined_complete"):
        paired = [row for row in measured if row["variant"] == variant and row["accepted"] and row["model"] in baseline]
        if paired:
            before = [baseline[row["model"]] for row in paired]
            summary[f"paired_{variant}"] = dict(models=[row["model"] for row in paired],
                before=distribution(values=[row["numerical_seconds"] for row in before], percentiles=percentiles),
                after=distribution(values=[row["numerical_seconds"] for row in paired], percentiles=percentiles),
                before_sparse_solves=sum(row["sparse_solves"] for row in before),
                after_sparse_solves=sum(row["sparse_solves"] for row in paired))
    write_csv(path=output / "complete_models.csv", rows=measured)
    native_times = [json_record(path=path).get("profile", {}).get("numerical_solution_wall_seconds")
                    for path in (root / "native_targeted").glob("*/native_run.json")]
    if native_times:
        summary["mf6_targeted_archived_ims"] = distribution(
            values=[value for value in native_times if value is not None], percentiles=percentiles)
    native_full = {path.parent.name: json_record(path=path).get("profile", {}).get("numerical_solution_wall_seconds")
                   for path in (root / "full_threaded" / "native_parallel").glob("*/native_run.json")}
    if native_full:
        summary["mf6_full_archived_ims"] = distribution(
            values=[seconds for seconds in native_full.values() if seconds is not None], percentiles=percentiles)
    stopped = json_record(path=root / "full_threaded" / "stopped.json")
    if stopped:
        summary["partial_ensemble"] = stopped
    full = root / "full_threaded" / "darcywarp_qualification" / "usgs_regional_results.csv"
    if full.is_file():
        old = {row["model"]: row for row in historic}
        with full.open(newline="") as stream:
            current = list(csv.DictReader(stream))
        accepted = [row for row in current if row["status"] == "passed"]
        summary["full_threaded"] = distribution(values=[float(row["darcywarp_numerical_solution_seconds"])
            for row in accepted if row["darcywarp_numerical_solution_seconds"]], percentiles=percentiles)
        summary["full_threaded"].update(qualified=len(accepted), all_models=len(current),
            models_with_sparse_solves=sum(int(row["sparse_recovery_solves"] or 0) > 0 for row in current),
            fine_sparse_solves=sum(int(row["sparse_recovery_solves"] or 0) for row in current))
        write_csv(path=output / "full_model_comparison.csv", rows=[dict(model=row["model"],
            historical_status=old[row["model"]]["status"], threaded_status=row["status"],
            historical_numerical_seconds=old[row["model"]]["darcywarp_numerical_solution_seconds"],
            threaded_numerical_seconds=row["darcywarp_numerical_solution_seconds"],
            mf6_numerical_seconds=native_full.get(row["model"]),
            historical_sparse_solves=old[row["model"]]["sparse_recovery_solves"],
            threaded_sparse_solves=row["sparse_recovery_solves"], peak_gpu_mib=row["peak_gpu_mib"],
            independent_physical_residual_rms=row["physical_residual_rms"],
            result=row["failure"]) for row in current])
    (output / "numerical_distributions.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    plt.switch_backend(newbackend="Agg")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--previous", type=Path, default=Path(
        "benchmark_results/usgs_full_suite_dem_4036cb8_cached_01/dem_qualification.csv"))
    args = parser.parse_args()
    output = args.root / "summary"
    output.mkdir(parents=True, exist_ok=True)
    linear_report(root=args.root, output=output, states=("1301_stagnation", "1503_stagnation", "1606_stagnation", "1809_stagnation"),
        variants=("sparse_direct", "production", "ilut_fill", "classical_amg", "hypre_exact",
                  "restart_32", "ptc_10000", "ptc_initial_eighth"))
    nonlinear_report(root=args.root, output=output, models=("1301", "1503", "1606", "1809", "1304"))
    complete_report(root=args.root, previous=args.previous, output=output, percentiles=(50, 90, 95))
