"""Consolidate native timing, prepared execution and independent qualification receipts."""

from argparse import ArgumentParser
import csv
from math import prod
import json
from pathlib import Path

import numpy as np


def read_record(*, path):
    """Read a receipt when its producer has completed.

    :param path: Expected input file.
    :return: Record or an empty dictionary.
    """
    return json.loads(path.read_text()) if path.is_file() else {}


def historical(*, project):
    """Retain earlier run times with their measured input and timing scopes.

    :param project: Project root.
    :return: Mapping from corpus keys to prior complete-run times.
    """
    result = {}
    base = project / "benchmark_results"
    for name in ("qualification", "shared_start"):
        with (base / "mf6_transient_20261129" / f"{name}.csv").open(
            newline=""
        ) as stream:
            for row in csv.DictReader(stream):
                key = row["case"]
                if name == "shared_start":
                    names = {
                        "crinkle/.": "test017_Crinkle",
                        "confined_large/.": "test1000_751x751_confined",
                    }
                    key = "shared/" + names[key]
                result[key] = (
                    row["darcywarp_wall_seconds"],
                    "Full original-input execution",
                )
    with (base / "usgs_full_suite_dem_4036cb8_cached_01/dem_qualification.csv").open(
        newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            result["zell/" + row["model"]] = (
                row["darcywarp_wall_seconds"],
                "Full original-input DEM execution",
            )
    return result


def historical_metadata(*, project):
    """Load previously inspected grid descriptors and archived full native timings.

    :param project: Repository root.
    :return: Model descriptors and full reference run times keyed by case.
    """
    base = project / "benchmark_results"
    with (base / "mf6_transient_20261129/inventory.csv").open(newline="") as stream:
        descriptors = {r["case"]: r for r in csv.DictReader(stream)}
    with (base / "usgs_full_suite_dem_4036cb8_cached_01/dem_qualification.csv").open(
        newline=""
    ) as stream:
        native_times = {
            "zell/" + r["model"]: r["native_reference_seconds"]
            for r in csv.DictReader(stream)
        }
    return descriptors, native_times


def legacy_inputs(*, case, compute):
    """Identify file reads still embedded in recorded MF6 timings.

    :param case: Compiled model manifest.
    :param compute: Native stage clocks.
    :return: Package or time-series inputs that preclude a matched timing.
    """
    excluded = set(compute.get("legacy_input_packages", []))
    if compute and not case["case"].startswith("zell/"):
        source = Path(case["source"])
        # LIST boundary time-series files can be read as the simulation advances.
        for package in case.get("packages", []):
            for path in source.glob("*." + package.lower()):
                with path.open(errors="replace") as stream:
                    for line in stream:
                        text = line.strip().upper().split()
                        if text[:2] == ["TS6", "FILEIN"]:
                            excluded.add("TS6")
                        if text[:2] == ["END", "OPTIONS"] or text[:2] == [
                            "BEGIN",
                            "DIMENSIONS",
                        ]:
                            break
    return sorted(excluded)


def campaign_runs(*, root):
    """Join each immutable model to its recorded solver configurations.

    :param root: Campaign directory.
    :return: Manifest, run key and matching native reference key.
    """
    authored = {}
    cuda = root / "measurements/cuda"
    for path in sorted(cuda.rglob("*.json")):
        receipt = read_record(path=path)
        if receipt.get("closure") == "mf6":
            authored.setdefault(receipt["case"], []).append(
                path.relative_to(cuda).with_suffix("").as_posix()
            )
    for path in sorted((root / "manifest").rglob("*.json")):
        case = read_record(path=path)
        key = case["case"]
        yield case, key, key
        for alternative in authored.get(key, []):
            yield case, alternative, key + "-authored"


def collect(*, root, project):
    """Join receipts without treating missing comparisons as measured speedups.

    :param root: Persistent external campaign.
    :param project: Project root for qualified historical data.
    :return: Flat model records.
    """
    previous = historical(project=project)
    descriptors, native_wall = historical_metadata(project=project)
    rows = []
    for case, run_key, reference_key in campaign_runs(root=root):
        key = case["case"]
        native = read_record(
            path=root / "measurements/native" / f"{reference_key}.json"
        )
        compute = read_record(
            path=root / "measurements/compute" / f"{reference_key}.json"
        )
        cuda = read_record(path=root / "measurements/cuda" / f"{run_key}.json")
        audit = read_record(
            path=root / "measurements/qualification" / f"{run_key}.json"
        )
        metadata = descriptors.get(key, {})
        if not case.get("shape") and metadata.get("shape"):
            shape = json.loads(metadata["shape"])
            case.update(
                shape=shape,
                layers=metadata.get("layers"),
                active_cells=metadata.get("active_cells"),
                timesteps=metadata.get("timesteps"),
                structured_cells=prod(shape) if len(shape) == 3 else None,
            )
        previous_seconds, previous_scope = previous.get(key, (None, None))
        status = audit.get("status", cuda.get("status", case["status"]))
        reason = audit.get("reason") or cuda.get("reason") or case.get("reason")
        measured = cuda.get("post_construction_seconds")
        excluded = legacy_inputs(case=case, compute=compute)
        matched = (
            compute.get("post_construction_seconds")
            if compute.get("matched_scope") and not excluded
            else None
        )
        row = dict(
            model=run_key,
            input_case=key,
            native_configuration=reference_key,
            closure=cuda.get("closure", "qualified") if cuda else None,
            outer_tolerance_m=cuda.get("outer_tolerance_m"),
            paired_head_steps=audit.get("head_steps", audit.get("steps")),
            paired_budget_steps=audit.get(
                "budget_steps", audit.get("budget_binary_steps")
            ),
            source=case["source"],
            source_identity=case["source_identity"],
            input_tree_sha256=case.get("input_tree_sha256"),
            production_solver_revision=cuda.get(
                "executed_revision", cuda.get("revision")
            ),
            recorded_run_profile_revision=cuda.get("revision"),
            source_verified_clean=(not cuda["solver_source_dirty"])
            if "solver_source_dirty" in cuda
            else None,
            cycle=cuda.get("cycle"),
            krylov_restart_override=cuda.get("krylov_restart_override"),
            prepared=case["prepared"],
            setup_id=cuda.get("setup_id", case.get("setup_id")),
            compilation_status=case["status"],
            compilation_seconds=case.get("compilation_seconds"),
            shape=case.get("shape"),
            layers=case.get("layers"),
            structured_cells=case.get("structured_cells"),
            active_cells=case.get("active_cells"),
            timesteps=case.get("timesteps"),
            classification=("transient" if case["transient"] else "steady")
            if "transient" in case
            else None,
            packages=" ".join(case.get("declared_packages", [])),
            mf6_full_seconds=native.get("full_seconds") or native_wall.get(key),
            mf6_iteration_seconds=compute.get("iteration_seconds"),
            mf6_computational_seconds=matched,
            mf6_timing_status=compute.get("status"),
            mf6_scope_exclusions=excluded,
            mf6_unmatched_post_construction_seconds=compute.get(
                "post_construction_seconds"
            )
            if excluded
            else None,
            mf6_failure=compute.get("reason") or native.get("reason"),
            dw_full_seconds=cuda.get("full_seconds"),
            dw_iteration_seconds=cuda.get("iteration_seconds"),
            dw_computational_seconds=measured,
            matched_speedup=matched / measured
            if matched and measured and audit.get("passed")
            else None,
            previous_dw_seconds=previous_seconds,
            previous_dw_scope=previous_scope,
            newton=cuda.get("outer_iterations"),
            krylov=cuda.get("krylov_iterations"),
            sparse_recoveries=cuda.get("sparse_recovery_attempts"),
            accepted_steps=cuda.get("accepted"),
            gpu_device_peak_mib=cuda.get("sampled_peak_mib"),
            head_max_m=audit.get("head_max_m"),
            worst_step_head_rms_m=audit.get("head_rms_m"),
            physical_gates=audit.get("gates"),
            qualification=status,
            failure=reason,
        )
        if run_key == "humboldt/tr_mf6_sim":
            receipt = read_record(
                path=project
                / "benchmark_results/sfr_mf662_audit/middle_humboldt_parallel_inlets_qualification.json"
            )
            if receipt:
                data = receipt["after"]["prepared"]
                row.update(
                    dw_full_seconds=data["wall"],
                    dw_iteration_seconds=data["totals"]["solve_seconds"],
                    compilation_seconds=receipt["compilation"]["after"][
                        "compilation_seconds"
                    ],
                    newton=data["totals"]["outer_iterations"],
                    krylov=data["totals"]["krylov_iterations"],
                    sparse_recoveries=data["totals"]["sparse_recovery_attempts"],
                    accepted_steps=data["steps"],
                    gpu_device_peak_mib=data["gpu_samples"]["peak_memory_mib"],
                    production_solver_revision=receipt["benchmark_revision"],
                    cycle=receipt["hardware_and_configuration"]["multigrid_cycle"],
                    head_max_m=data["qualification"]["maximum_head_m"],
                    worst_step_head_rms_m=data["qualification"]["worst_step_rms_m"],
                    previous_dw_seconds=receipt["before"]["prepared_full_run"]["wall"],
                    previous_dw_scope="Full prepared execution",
                    qualification="qualified numerical history",
                    physical_gates="See fixed 4997033 Humboldt qualification and native binary coverage",
                )
        rows.append(row)
    return rows


def plot(*, rows, output):
    """Plot eligible matched cases separately by workload and show units on every axis.

    :param rows: Consolidated benchmark rows.
    :param output: Destination for a publication-resolution PDF.
    :return: None.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    specs = (
        (
            "mf6_computational_seconds",
            "dw_computational_seconds",
            "MF6 computation (s)",
            "DarcyWarp computation (s)",
        ),
        ("active_cells", "matched_speedup", "Active cells", "MF6 / DarcyWarp"),
        ("matched_speedup", None, "MF6 / DarcyWarp", "Fraction of cases at or below"),
        (
            "active_cells",
            "per_cell_step",
            "Active cells",
            "DarcyWarp seconds per active cell-timestep",
        ),
        (
            "previous_dw_seconds",
            "dw_full_seconds",
            "Previous complete execution (s)",
            "Current prepared execution (s)",
        ),
        (
            "worst_step_head_rms_m",
            "head_max_m",
            "Worst timestep RMS (mm)",
            "Maximum head difference (mm)",
        ),
        (
            "active_cells",
            "gpu_device_peak_mib",
            "Active cells",
            "Peak sampled GPU memory (MiB)",
        ),
    )
    titles = (
        "Post-construction runtime",
        "Speedup by active grid size",
        "Empirical speedup distribution",
        "Transient computational cost",
        "Complete execution across revisions",
        "Head parity",
        "Device memory",
    )
    with PdfPages(output) as pdf:
        for index, (x, y, xlabel, ylabel) in enumerate(specs):
            categories = (
                ("transient",) if y == "per_cell_step" else ("steady", "transient")
            )
            fig, axes = plt.subplots(
                1,
                len(categories),
                figsize=(4.1 * len(categories), 3.65),
                squeeze=False,
                layout="constrained",
            )
            for axis, category in zip(axes[0], categories, strict=True):
                points = []
                for row in rows:
                    if row["classification"] != category or not str(
                        row["qualification"]
                    ).startswith("qualified"):
                        continue
                    xv = row.get(x)
                    if y == "per_cell_step":
                        cost = row["dw_computational_seconds"]
                        yv = (
                            cost / (row["timesteps"] * row["active_cells"])
                            if cost
                            else None
                        )
                    else:
                        yv = row.get(y) if y else 1
                    if xv and yv and float(xv) > 0 and float(yv) > 0:
                        points.append([float(xv), float(yv)])
                if points:
                    xx, yy = np.asarray(points).T
                    colour = "#006e75" if category == "transient" else "#ac531d"
                    if y is None:
                        xx.sort()
                        axis.step(
                            xx,
                            np.arange(1, len(xx) + 1) / len(xx),
                            where="post",
                            color=colour,
                            marker=".",
                        )
                        axis.axvline(1, color="0.55", ls="--", lw=0.8)
                    else:
                        if y == "head_max_m":
                            xx, yy = 1000 * xx, 1000 * yy
                        axis.scatter(
                            xx,
                            yy,
                            s=28,
                            marker="o" if category == "transient" else "^",
                            color=colour,
                            alpha=0.82,
                        )
                        axis.set_yscale("log")
                        if index in (0, 4):
                            span = [min(xx.min(), yy.min()), max(xx.max(), yy.max())]
                            axis.plot(span, span, "--", lw=0.85, color="0.4")
                        if y == "matched_speedup":
                            axis.axhline(1, color="0.55", ls="--", lw=0.8)
                    axis.set_xscale("log")
                else:
                    axis.text(
                        0.5,
                        0.5,
                        "No eligible pairs",
                        transform=axis.transAxes,
                        ha="center",
                    )
                axis.set(
                    xlabel=xlabel,
                    ylabel=ylabel,
                    title=f"{category.title()} · {len(points)} cases",
                )
                axis.grid(True, which="major", alpha=0.2)
            fig.suptitle(titles[index])
            pdf.savefig(fig, dpi=300)
            plt.close(fig)


def publish(*, root, project, output):
    """Write the inventory, results and figures from durable model receipts.

    :param root: External archive.
    :param project: Project root.
    :param output: Summary directory.
    :return: None.
    """
    output.mkdir(parents=True, exist_ok=True)
    rows = collect(root=root, project=project)
    with (output / "benchmark.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, sort_keys=True)
                    if isinstance(v, (list, dict))
                    else v
                    for k, v in row.items()
                }
            )
    plot(rows=rows, output=output / "benchmark.pdf")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    args = parser.parse_args()
    publish(
        root=args.root.resolve(),
        project=args.project.resolve(),
        output=args.output.resolve(),
    )
