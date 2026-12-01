"""Run a single prepared interoperability case with scoped, synchronized computational timings."""

from argparse import ArgumentParser
from contextlib import ExitStack
import json
import fcntl
from pathlib import Path
import re
import subprocess
from time import perf_counter
from unittest.mock import patch

from working_tests.benchmark_transient_mf6 import metres_per_model_length, reference_run
from working_tests.prepare_mf6_corpus import write_record


def native_times(*, listing):
    """Separate dynamic data reads and output from post-construction MF6 work.

    :param listing: Simulation listing produced by the timed MF6 executable.
    :return: Monotonic wall times in seconds.
    """
    text = listing.read_text(errors="replace")
    if "Profiler clock: monotonic wall seconds" not in text:
        raise ValueError("Native listing lacks monotonic wall clocks")
    stack = text.partition("Profiler: Call Stack")[2].partition("Profiler: Totals")[0]
    matches = re.findall(
        r"^\s*\.*\[\s*[\d.]+%\]\s+(.+?):\s+([\d.]+)s\s+\(\d+x\)", stack, re.MULTILINE
    )
    scopes = {}
    for name, seconds in matches:
        name = re.sub(r" \(\d+\)$", "", name.strip())
        scopes[name] = scopes.get(name, 0.0) + float(seconds)
    compute = (
        scopes["Allocate linear solver"]
        + scopes["Allocate nonlinear solver work"]
        + scopes["Prepare time step"]
        - scopes["Read dynamic input"]
        + scopes["Do time step"]
        + scopes["Finalize time step"]
        - scopes["Write output"]
    )
    return dict(
        post_construction_seconds=compute,
        iteration_seconds=scopes["Solve"],
        scopes=scopes,
    )


def run_native(*, root, case, folder, original_numerics=False):
    """Run the original equations through native MF6 and retain all heads and budgets.

    :param root: Campaign data root.
    :param case: Compiled input manifest.
    :param folder: Native reference directory.
    :param original_numerics: Use the archived IMS controls.
    :return: Native timing and configuration receipt.
    """
    unit = metres_per_model_length(units=case["length_units"], unspecified_length_m=1.0)
    reference = reference_run(
        archive=Path(case["source"]),
        output=folder,
        executable=root / "sources/modflow6/bin/mf6",
        units_per_metre=1.0 / unit,
        outer_m=1.0e-8,
        inner_m=1.0e-9,
        residual_m3_per_unit_time=1.0e-7,
        original_numerics=original_numerics or case["case"].startswith("zell/"),
    )
    return dict(
        original_numerics=original_numerics or case["case"].startswith("zell/"),
        full_seconds=reference["seconds"],
        **native_times(listing=folder / "mfsim.lst"),
    )


def run_cuda(
    *,
    case,
    folder,
    device,
    revision,
    cycle,
    restart=None,
    closure="qualified",
    outer_tolerance_m=None,
):
    """Time completed solver, dynamic forcing and previous-head transfers on production CUDA.

    :param case: Compiled input manifest.
    :param folder: New output directory.
    :param device: Warp GPU identifier.
    :param revision: Fixed tested revision.
    :param cycle: Existing production multigrid cycle.
    :param outer_tolerance_m: Optional outer head-change limit in metres.
    :param closure: Groundwater stopping policy for this run.
    :param restart: Optional FGMRES basis length for a documented recovery.
    :return: Wall times and aggregate solver counters.
    """
    import warp as wp
    from DARCY_WARP_PACKAGE import mf6_import as mf
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    checkout = Path(mf.__file__).resolve().parents[1]
    executed_revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty_source = bool(
        subprocess.check_output(
            [
                "git",
                "-C",
                str(checkout),
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                "DARCY_WARP_PACKAGE",
            ],
            text=True,
        )
    )
    backend = WarpDarcySolver3D
    solve, update, build = backend.solve, mf._update_forcing, backend.build_from_layers
    capture = mf._CudaHeadHistory.capture
    assign = backend.update_initial_head
    accumulated = dict(solver=0.0, forcing=0.0, dynamic_geometry=0.0, previous_head=0.0)
    last_progress = perf_counter()
    builds = 0
    count = 0

    def progress(event, **fields):
        """Report progress inside a slow correction.

        :param event: Solver event.
        :param fields: Solver counters.
        :return: None.
        """
        nonlocal last_progress
        now = perf_counter()
        if (
            now - last_progress >= 30
            or event in {"Starting checked sparse recovery", "Newton outer"}
            and count == 0
        ):
            last_progress = now
            print(event, fields, flush=True)

    def measured(*, name, function, args, kwargs):
        """Synchronize each boundary of the named computational phase.

        :param name: Timing bucket.
        :param function: Operation being measured.
        :param args: Positional arguments.
        :param kwargs: Keyword arguments.
        :return: Underlying operation result.
        """
        wp.synchronize_device(device=device)
        start = perf_counter()
        result = function(*args, **kwargs)
        wp.synchronize_device(device=device)
        accumulated[name] += perf_counter() - start
        return result

    def timed_solve(owner, *args, **kwargs):
        """Measure numerical setup, iteration and production acceptance.

        :param owner: Public solver.
        :param args: Positional arguments.
        :param kwargs: Solve options.
        :return: Underlying operation result.
        """
        nonlocal count
        kwargs["progress_callback"] = progress
        result = measured(
            name="solver", function=solve, args=(owner, *args), kwargs=kwargs
        )
        count += 1
        info = result[1]
        # A mandatory grounding or roundoff audit participates in final convergence.
        if not info.get("acceptance_safeguard"):
            accumulated["solver"] -= info.get("independent_acceptance_seconds", 0.0)
        print(
            "Step",
            count,
            "of",
            case["timesteps"],
            "accepted",
            info["converged"],
            "Newton",
            info["outer_iterations"],
            "Krylov",
            info["krylov_iterations"],
            flush=True,
        )
        return result

    def timed_assignment(owner, *args, **kwargs):
        """Time assignment of a nonresident state before solving.

        :param owner: Public solver.
        :param args: Positional arguments.
        :param kwargs: Head field.
        :return: Underlying assignment result.
        """
        return measured(
            name="previous_head", function=assign, args=(owner, *args), kwargs=kwargs
        )

    def timed_forcing(**kwargs):
        """Time application of already decoded timestep forcing.

        :param kwargs: Prepared forcing and solver state.
        :return: Underlying operation result.
        """
        return measured(name="forcing", function=update, args=(), kwargs=kwargs)

    def timed_build(owner, *args, **kwargs):
        """Exclude initial geometry and include subsequent topology rebuilds.

        :param owner: Public solver.
        :param args: Positional arguments.
        :param kwargs: Static or dynamically updated layers.
        :return: Underlying operation result.
        """
        nonlocal builds
        builds += 1
        if builds == 1:
            return build(owner, *args, **kwargs)
        return measured(
            name="dynamic_geometry", function=build, args=(owner, *args), kwargs=kwargs
        )

    def retained_head(history, *, head, **kwargs):
        """Time the device copy shared with the next timestep, excluding disk output.

        :param history: Output buffer manager.
        :param head: Accepted device heads.
        :param kwargs: Timestep metadata.
        :return: Underlying operation result.
        """
        original_copy = wp.copy

        def timed_copy(*args, **fields):
            """Measure only the accepted-head copy into resident device storage.

            :param args: Positional copy arguments.
            :param fields: Memory copy options.
            :return: Underlying operation result.
            """
            if (
                fields.get("src") is head
                and fields["dest"].device.is_cuda
                and count < case["timesteps"]
            ):
                return measured(
                    name="previous_head",
                    function=original_copy,
                    args=args,
                    kwargs=fields,
                )
            return original_copy(*args, **fields)

        with patch.object(wp, "copy", timed_copy):
            return capture(history, head=head, **kwargs)

    if folder.exists():
        raise FileExistsError(f"Existing output requires review: {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    samples = folder.parent / (folder.name + ".gpu.csv")
    with samples.open("w") as stream, ExitStack() as stack:
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-lms",
                "200",
            ],
            stdout=stream,
        )
        stack.enter_context(patch.object(backend, "solve", timed_solve))
        stack.enter_context(
            patch.object(backend, "update_initial_head", timed_assignment)
        )
        stack.enter_context(patch.object(backend, "build_from_layers", timed_build))
        stack.enter_context(patch.object(mf, "_update_forcing", timed_forcing))
        stack.enter_context(patch.object(mf._CudaHeadHistory, "capture", retained_head))
        try:
            start = perf_counter()
            options = {}
            if cycle is not None:
                options["npf_cycle_kind"] = cycle
            if restart is not None:
                options["krylov_restart"] = restart
            outer_limit = None
            if outer_tolerance_m is not None:
                factor = metres_per_model_length(
                    units=case["length_units"], unspecified_length_m=None
                )
                outer_limit = outer_tolerance_m / factor
            stopping = {}
            if closure == "mf6":
                stopping = dict(closure=closure)
                if outer_limit is not None:
                    stopping["outer_head_change_limit"] = outer_limit
            report = mf.run_mf6_model(
                model_directory=Path(case["prepared"]),
                output_directory=folder,
                device=device,
                precision="mixed_fast",
                solver_options=options,
                **stopping,
                resident_history=True,
                verbose=False,
                detailed_diagnostics=False,
            )
            wp.synchronize_device(device=device)
            elapsed = perf_counter() - start
        finally:
            monitor.terminate()
            monitor.wait()
    steps = report["steps"]
    if len(steps) != case["timesteps"] or not all(
        row["converged"] and row["physical_acceptance"]["accepted"] for row in steps
    ):
        raise ValueError("Original time grid or physical acceptance incomplete")
    totals = {
        key: sum(row.get(key, 0) or 0 for row in steps)
        for key in (
            "outer_iterations",
            "krylov_iterations",
            "sparse_recovery_attempts",
            "solve_seconds",
        )
    }
    return dict(
        revision=revision,
        executed_revision=executed_revision,
        solver_source_dirty=dirty_source,
        cycle=report["resolved_solver_controls"]["npf_kcycle_controls"]["cycle_kind"],
        cycle_override=cycle,
        closure=closure,
        krylov_restart_override=restart,
        full_seconds=elapsed,
        iteration_seconds=totals["solve_seconds"],
        post_construction_seconds=sum(accumulated.values()),
        phases=accumulated,
        accepted=len(steps),
        sampled_peak_mib=max(
            (int(x) for x in samples.read_text().splitlines() if x.strip().isdigit()),
            default=None,
        ),
        **totals,
    )


def execute(
    *,
    root,
    key,
    engine,
    device,
    revision,
    cycle,
    original_numerics=False,
    restart=None,
    closure="qualified",
    outer_tolerance_m=None,
    run_label=None,
):
    """Publish one completed run or a concrete failure without replacing prior results.

    :param root: External campaign root.
    :param key: Case identifier.
    :param engine: Native or CUDA execution.
    :param device: Warp device.
    :param revision: Solver revision.
    :param cycle: Production multigrid cycle.
    :param outer_tolerance_m: Optional outer head-change limit in metres.
    :param closure: Groundwater stopping policy for this run.
    :param run_label: Optional suffix for a separately retained configuration.
    :param restart: Optional FGMRES basis length.
    :param original_numerics: Use the archived IMS controls for a native reference.
    :return: None.
    """
    case = json.loads((root / "manifest" / f"{key}.json").read_text())
    output_key = key if closure == "qualified" else key + "-authored"
    if outer_tolerance_m is not None:
        if closure != "mf6" or engine != "cuda":
            raise ValueError(
                "An outer head-change override requires a DarcyWarp MF6-closure run"
            )
        output_key = f"{key}-outer-{outer_tolerance_m:g}m"
    if run_label is not None:
        if engine != "cuda" or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", run_label):
            raise ValueError("A CUDA run label must contain lowercase letters, digits or hyphens")
        output_key = f"{output_key}-{run_label}"
    receipt = root / "measurements" / engine / f"{output_key}.json"
    if receipt.exists():
        return
    outcome = dict(case=key, revision=revision, setup_id=case["setup_id"])
    if engine == "cuda":
        outcome.update(
            cycle=cycle,
            krylov_restart_override=restart,
            closure=closure,
            outer_tolerance_m=outer_tolerance_m,
        )
    try:
        if engine == "native":
            metrics = run_native(
                root=root,
                case=case,
                folder=root / "native" / key,
                original_numerics=original_numerics,
            )
        else:
            lock = (
                root / "measurements" / ("device-" + device.replace(":", "-") + ".lock")
            )
            lock.parent.mkdir(parents=True, exist_ok=True)
            with lock.open("a") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                if receipt.exists():
                    return
                metrics = run_cuda(
                    case=case,
                    folder=root / "runs" / output_key,
                    device=device,
                    revision=revision,
                    cycle=cycle,
                    restart=restart,
                    closure=closure,
                    outer_tolerance_m=outer_tolerance_m,
                )
        outcome.update(
            status="completed", **{k: v for k, v in metrics.items() if k != "revision"}
        )
    except Exception as error:
        outcome.update(
            status="failed", reason=str(error), failure_type=type(error).__name__
        )
        write_record(path=receipt, data=outcome)
        raise
    write_record(path=receipt, data=outcome)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("case")
    parser.add_argument("engine", choices=("native", "cuda"))
    parser.add_argument("--cycle", choices=("v", "k"), help="Override the imported production profile")
    parser.add_argument("--outer-tolerance-m", type=float)
    parser.add_argument("--closure", choices=("qualified", "mf6"), default="qualified")
    parser.add_argument("--run-label", help="Suffix for a separate CUDA comparison")
    parser.add_argument("--restart", type=int)
    parser.add_argument("--native-original", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--revision", default="4997033")
    args = parser.parse_args()
    execute(
        root=args.root.resolve(),
        key=args.case,
        engine=args.engine,
        device=args.device,
        revision=args.revision,
        cycle=args.cycle,
        original_numerics=args.native_original,
        restart=args.restart,
        closure=args.closure,
        outer_tolerance_m=args.outer_tolerance_m,
        run_label=args.run_label,
    )
