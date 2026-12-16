"""Capture and replay selected Zell Newton iterations using the production solver."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
import csv
from dataclasses import asdict, replace
from functools import partial
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter
from unittest.mock import patch

import numpy as np
from DARCY_WARP_PACKAGE.grid import cell_area
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import LinearOperator, spilu
import warp as wp

from DARCY_WARP_PACKAGE import mf6_import
from DARCY_WARP_PACKAGE.solvers import npf662_newton as newton
from DARCY_WARP_PACKAGE.solvers.npf662_fgmres import RestartedFGMRES3D
from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls, NPF662KCycleWorkspace
from DARCY_WARP_PACKAGE.validation.head_checks import finite_diagnostics
from DARCY_WARP_PACKAGE.validation.npf662_reference import (
    NPF662Reference, ReferenceLinearControls, load_npf662_case, save_npf662_case,
    solve_reference_correction,
)


def write_json(*, path, record):
    """Write a diagnostic receipt with nonfinite values represented as null."""
    path.write_text(json.dumps(finite_diagnostics(value=record), indent=2, allow_nan=False) + "\n")


class SparseSolveLimit(RuntimeError):
    """A benchmark variant exceeded its comparison budget for sparse solves."""


@wp.kernel
def count_dry_transitions(free: wp.array(dtype=wp.int32), types: wp.array(dtype=wp.int32),
    bottom: wp.array(dtype=wp.float64), older: wp.array(dtype=wp.float64),
    head: wp.array(dtype=wp.float64), trial: wp.array(dtype=wp.float64), result: wp.array(dtype=wp.int32)):
    cell = wp.tid()
    if free[cell] != 0 and types[cell] != 0:
        dry = head[cell] <= bottom[cell]
        if dry != (trial[cell] <= bottom[cell]):
            wp.atomic_add(result, 0, 1)
            if dry != (older[cell] <= bottom[cell]):
                wp.atomic_add(result, 1, 1)


class Capture:
    """Record a bounded number of frozen states and each accepted outer update."""

    def __init__(self, *, output, captures_per_event, growth_ratio):
        self.output = output
        self.limit = captures_per_event
        self.growth_ratio = growth_ratio
        self.events = Counter()
        self.outer = 0
        self.linear = None
        self.previous = None
        self.older = None
        self.oldest = None
        self.elapsed = 0.
        self.last_progress = perf_counter()

    def progress(self, event, **details):
        if event == "Newton outer":
            self.outer = details["outer"]
            self.shift = details["linear_shift"]
            self.linear = None
        elif event == "Linear solve":
            self.preconditioner = details["preconditioner"]
        if event in {"Solving step", "Step accepted", "Step FAILED"} or (
                event == "Newton update" and perf_counter() - self.last_progress > 25.):
            print(self.output.name, event, details, flush=True)
            self.last_progress = perf_counter()

    def restore(self, *, workspace, conductance_scale):
        return None

    def begin(self, *, workspace, reference, controls, metrics):
        started = perf_counter()
        self.controls = asdict(controls)
        self.previous = wp.clone(src=workspace.head)
        self.older = wp.empty_like(src=workspace.head)
        self.oldest = wp.empty_like(src=workspace.head)
        self.transitions = wp.zeros(shape=2, dtype=wp.int32, device=workspace.device)
        save_npf662_case(case=reference.case, path=self.output / "case.npz")
        self.elapsed += perf_counter() - started

    def trial(self, *, outer, workspace, current, search, direction, remaining):
        pass

    def accepted(self, *, workspace, conductance_scale, history, linear_history, **state):
        started = perf_counter()
        row = history[-1]
        with (self.output / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(finite_diagnostics(value=row), allow_nan=False) + "\n")
        self.previous, self.older, self.oldest = self.oldest, self.previous, self.older
        wp.copy(dest=self.previous, src=workspace.head)
        self.elapsed += perf_counter() - started

    def save(self, *, event, workspace, search=None, current=None, transition_counts=None, raw_delta=None):
        self.events[event] += 1
        if self.events[event] > self.limit:
            return
        started = perf_counter()
        path = self.output / f"{self.outer:03d}_{event}_{self.events[event]:02d}"
        mg = workspace.multigrid
        names = ("head", "residual", "rhs", "scale", "delta", "operator_tangent",
                 "linear_operator_tangent", "previous_operator_tangent", "c", "dl", "dr")
        arrays = {name: getattr(workspace, name).numpy() for name in names}
        if raw_delta is not None:
            arrays["delta"] = raw_delta.numpy()
        if search is not None:
            arrays["trial"] = workspace.trial.numpy()
        if self.outer > 1:
            older_head = self.older.numpy()
            arrays["previous_correction"] = arrays["head"] - older_head
            if self.outer > 2:
                arrays["older_correction"] = older_head - self.oldest.numpy()
        np.savez(path.with_suffix(".npz"), **arrays)
        write_json(path=path.with_suffix(".json"), record=dict(
            event=event, outer=self.outer, shift=self.shift, linear=self.linear,
            mode=int(workspace.mode.numpy()[0]), restart=workspace.restart, controls=self.controls,
            hierarchy=asdict(mg.controls), level_shapes=[level["dim"] for level in mg.levels],
            damp_drying=workspace.damp_drying, backtracking=workspace.backtracking,
            anchored_head_tolerance=workspace.anchored_head_tolerance_m,
            physical_tolerance=workspace.physical_tolerance,
            relative_tolerance=workspace.relative_tolerance, current=current, search=search,
            transition_counts=transition_counts))
        self.elapsed += perf_counter() - started
        print(self.output.name, "captured", path.name, flush=True)


def observed_linear(solver, *, capture, original, **options):
    """Capture the perturbation and restart history before nonlinear search."""
    result = original(solver, **options)
    workspace = solver.owner
    if int(workspace.mode.numpy()[0]) == 1:
        capture.linear = dict(max_iterations=options["max_iterations"],
                              absolute_tolerance=options["absolute_tolerance"],
                              preconditioner=capture.preconditioner,
                              **solver.last_info)
        if capture.outer == 1 and not capture.events["initial_newton"]:
            capture.save(event="initial_newton", workspace=workspace)
        if result[1] > result[2] and result[1] >= (
                1. - capture.controls["linear_minimum_reduction"]) * solver.last_info["initial_residual"]:
            capture.save(event="linear_stagnation", workspace=workspace)
    else:
        capture.linear = None
    return result


def observed_search(*, capture, original, **options):
    """Locate nonlinear rejection and residual growth before the trial is committed."""
    workspace = options["workspace"]
    undecided = ("newton_rejection", "large_trial_growth", "repeated_dry_transition", "acceptance_refinement")
    raw_delta = None
    if capture.linear is not None and any(capture.events[event] < capture.limit for event in undecided):
        raw_delta = wp.clone(src=workspace.delta)
    search = original(**options)
    if capture.linear is None:
        return search
    current = options["current"]
    if not search["accepted"]:
        capture.save(event="newton_rejection", workspace=workspace, search=search, current=current, raw_delta=raw_delta)
    high_rms = max((row["metrics"]["physical_rms"] for row in search["trials"]), default=0.)
    if high_rms > capture.growth_ratio * current["physical_rms"]:
        capture.save(event="large_trial_growth", workspace=workspace, search=search, current=current, raw_delta=raw_delta)
    if (search["accepted"] and capture.outer > 1
            and capture.events["repeated_dry_transition"] < capture.limit):
        capture.transitions.zero_()
        wp.launch(kernel=count_dry_transitions, dim=workspace.n, device=workspace.device,
            inputs=[workspace.free, workspace.types, workspace.bottom, capture.older, workspace.head,
                    workspace.trial, capture.transitions])
        transitions, repeated = capture.transitions.numpy()
        if repeated:
            capture.save(event="repeated_dry_transition", workspace=workspace, search=search, current=current,
                         transition_counts=dict(total=int(transitions), repeated=int(repeated)), raw_delta=raw_delta)
    if options.get("polishing"):
        capture.save(event="acceptance_refinement", workspace=workspace, search=search, current=current, raw_delta=raw_delta)
    return search


def observed_sparse(*, capture, original, **options):
    """Save the accepted physical state immediately before sparse recovery."""
    capture.linear = None
    capture.save(event="sparse_recovery", workspace=options["workspace"], current=options["current"])
    return original(**options)


def capture_case(*, archive, output, device, captures_per_event, growth_ratio, dbd, ptc_fraction,
                 instrument, sample_ms, sparse_limit):
    """Run the unmodified importer configuration with diagnostic callbacks enabled."""
    from working_tests.benchmark_npf662_baseline import MemorySampler

    output.mkdir(parents=True, exist_ok=False)
    capture = Capture(output=output, captures_per_event=captures_per_event, growth_ratio=growth_ratio)

    class Progress:
        def __init__(self, *, enabled):
            self.steady_run_observer = capture

        def __call__(self, event, **details):
            capture.progress(event, **details)

    linear = partial(observed_linear, capture=capture, original=RestartedFGMRES3D.solve)
    search = partial(observed_search, capture=capture, original=newton.search_direction)
    sparse = partial(observed_sparse, capture=capture, original=newton.reference_recovery_step)
    resolve = mf6_import._import_solver_options
    solve_sparse = newton.assign_sparse_correction
    sparse_calls = 0

    def solver_options(**options):
        profile, controls = resolve(**options)
        controls["npf_newton_controls"] = replace(controls["npf_newton_controls"],
            dbd_recovery=dbd, ptc_recovery_fraction=ptc_fraction)
        return profile, controls

    def limited_sparse(**options):
        nonlocal sparse_calls
        if sparse_calls >= sparse_limit:
            raise SparseSolveLimit(f"Candidate reached the diagnostic budget of {sparse_limit} sparse solves")
        sparse_calls += 1
        return solve_sparse(**options)

    started = perf_counter()
    memory = None
    if wp.get_device(ident=device).is_cuda:
        memory = MemorySampler(device_index=wp.get_device(ident=device).ordinal, interval_ms=sample_ms)
        memory.start()
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(mf6_import, "_import_solver_options", solver_options))
            if sparse_limit is not None:
                stack.enter_context(patch.object(newton, "assign_sparse_correction", limited_sparse))
            if instrument:
                stack.enter_context(patch.object(mf6_import, "_ImportProgress", Progress))
                stack.enter_context(patch.object(RestartedFGMRES3D, "solve", autospec=True, side_effect=linear))
                stack.enter_context(patch.object(newton, "search_direction", search))
                stack.enter_context(patch.object(newton, "reference_recovery_step", sparse))
            mf6_import.run_mf6_model(model_directory=archive, output_directory=output,
                                    device=device, precision="mixed_fast", verbose=instrument)
    except SparseSolveLimit as error:
        write_json(path=output / "stopped.json", record=dict(accepted=False, reason=str(error),
            cuda_sparse_solver_initializations=sparse_calls, elapsed_seconds=perf_counter() - started))
        print(output.name, str(error), flush=True)
    finally:
        wall_seconds = perf_counter() - started
        peak = None if memory is None else memory.stop()
        write_json(path=output / "capture.json", record=dict(
            observer_seconds=capture.elapsed, wall_seconds=wall_seconds, instrumented=instrument,
            memory=peak, process_cumulative_peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
            events=capture.events))


def qualify_endpoint(*, archive, output, historical):
    """Re-run the existing independent gates against the reference selected for this model."""
    from working_tests.benchmark_regional_mf6 import audit

    if (output / "solution.json").is_file():
        return json.loads((output / "solution.json").read_text())["gates_passed"]
    with (historical / "dem_qualification.csv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["model"] == archive.name]
    if len(rows) != 1:
        raise ValueError(f"Expected one historical reference for {archive.name}")
    reference = Path(rows[0]["native_reference"])
    tight = historical / "darcywarp_qualification" / "tight_references" / archive.name / "tight_reference.json"
    if tight.is_file():
        previous = json.loads(tight.read_text())
        if previous.get("reused_reference"):
            reference = Path(previous["reused_reference"])
    audit(archive=archive, directory=reference, output=output, device="cpu",
          use_darcywarp_heads=True, write_maps=False)
    return json.loads((output / "solution.json").read_text())["gates_passed"]


def edge_matrix(*, case, left_derivative, right_derivative, tangent):
    """Assemble the exact free-cell stencil used by the captured Warp action.

    :param case: Static cell topology and prescribed states.
    :param left_derivative: Outgoing face derivative with respect to its first cell.
    :param right_derivative: Outgoing face derivative with respect to its second cell.
    :param tangent: Physical or shifted diagonal, in physical flow units.
    :return: CSR matrix and corresponding full grid indices.
    """
    active = case.active.astype(bool)
    free = active & ~case.fixed.astype(bool)
    cells = np.flatnonzero(free)
    ids = np.arange(active.size).reshape(active.shape)
    index = np.full(active.size, -1, dtype=np.int32)
    index[cells] = np.arange(cells.size, dtype=np.int32)
    diagonal = tangent.copy()
    rows = []
    columns = []
    values = []
    for direction, axis in enumerate((2, 1, 0)):
        low = [slice(None)] * 3
        high = [slice(None)] * 3
        low[axis] = slice(None, -1)
        high[axis] = slice(1, None)
        low, high = tuple(low), tuple(high)
        face = active[low] & active[high]
        left, right = ids[low][face], ids[high][face]
        a, b = left_derivative[left, direction], right_derivative[left, direction]
        diagonal[left] += a
        diagonal[right] -= b
        i, j = index[left], index[right]
        connected = (i >= 0) & (j >= 0)
        rows.extend((i[connected], j[connected]))
        columns.extend((j[connected], i[connected]))
        values.extend((b[connected], -a[connected]))
    indices = index[cells]
    matrix = sparse.csr_matrix((np.concatenate([*values, diagonal[cells]]),
        (np.concatenate([*rows, indices]), np.concatenate([*columns, indices]))),
        shape=(cells.size, cells.size))
    matrix.eliminate_zeros()
    return matrix, cells


def system_metrics(*, matrix, rhs):
    """Measure row scaling and hydraulic anchoring in the actual stencil."""
    diagonal = matrix.diagonal()
    off_diagonal = matrix.copy()
    off_diagonal.setdiag(0.)
    off_diagonal.eliminate_zeros()
    count, labels = csgraph.connected_components(csgraph=off_diagonal, directed=False)
    column_sum = np.asarray(matrix.sum(axis=0)).ravel()
    column_norm = np.asarray(abs(matrix).sum(axis=0)).ravel()
    anchors = column_sum > 16. * np.finfo(float).eps * column_norm
    anchored = np.bincount(labels, weights=anchors, minlength=count) > 0.
    component_sizes = np.bincount(labels, minlength=count)
    largest_unanchored = int(component_sizes[~anchored].max(initial=0))
    nonzero = np.abs(diagonal[diagonal != 0.])
    return dict(rows=matrix.shape[0], nonzeros=matrix.nnz, components=count,
                numerically_unanchored_components=int((~anchored).sum()),
                largest_numerically_unanchored_component=largest_unanchored,
                zero_rows=int(np.count_nonzero(np.diff(matrix.indptr) == 0)),
                minimum_nonzero_diagonal=float(nonzero.min()) if nonzero.size else None,
                maximum_diagonal=float(np.abs(diagonal).max(initial=0.)),
                relative_column_asymmetry=float(sparse.linalg.norm(matrix - matrix.T)
                                                / sparse.linalg.norm(matrix)),
                rhs_l2=float(np.linalg.norm(rhs)))


def hydraulic_transitions(*, reference, head, candidate):
    """Count dry-state and per-entry boundary branch changes in a trial."""
    case = reference.case
    convertible = reference.free & (case.cell_types != 0)
    old_dry = head[convertible] <= case.bottoms[convertible]
    trial_dry = candidate[convertible] <= case.bottoms[convertible]
    result = dict(wet_to_dry=int(np.count_nonzero(~old_dry & trial_dry)),
                  dry_to_wet=int(np.count_nonzero(old_dry & ~trial_dry)))
    for name, entries, level in (("drn", reference.drn_csr, "first_level"),
                                 ("riv", reference.riv_csr, "third_level")):
        if entries is not None:
            threshold = getattr(entries, level)
            enabled = entries.conductance > 0.
            old_active = enabled & (head.ravel()[entries.flat_cells] > threshold)
            trial_active = enabled & (candidate.ravel()[entries.flat_cells] > threshold)
            result[f"{name}_activated"] = int(np.count_nonzero(~old_active & trial_active))
            result[f"{name}_deactivated"] = int(np.count_nonzero(old_active & ~trial_active))
    return result


def correction_metrics(*, matrix, rhs, correction, direct, reference, head, cells, fractions,
                       physical_tolerance, relative_tolerance):
    """Check a raw correction in original flow units and on the physical equations."""
    residual = rhs - matrix @ correction
    denominator = abs(matrix) @ np.abs(correction) + np.abs(rhs)
    backward = np.divide(np.abs(residual), denominator, out=np.zeros_like(rhs), where=denominator > 0.)
    reference_error = None if direct is None else float(np.linalg.norm(correction - direct)
                                / max(np.linalg.norm(direct), np.finfo(float).tiny))
    trials = []
    finite = bool(np.isfinite(correction).all())
    if finite:
        delta = np.zeros(head.size)
        delta[cells] = correction
        for alpha in fractions:
            candidate = head + alpha * delta.reshape(head.shape)
            metrics, _ = reference.evaluate(head=candidate, physical_tolerance=physical_tolerance,
                                            relative_tolerance=relative_tolerance)
            trials.append(dict(alpha=alpha, physical_rms=metrics["physical_rms"],
                relative_cell_imbalance=metrics["relative_cell_imbalance"],
                local_balance_valid=metrics["local_balance_valid"],
                independent_accepted=metrics["independent_accepted"],
                **hydraulic_transitions(reference=reference, head=head, candidate=candidate)))
    return dict(true_residual_l2=float(np.linalg.norm(residual)),
                true_relative_residual=float(np.linalg.norm(residual) / max(np.linalg.norm(rhs), np.finfo(float).tiny)),
                backward_error=float(np.max(backward, initial=0.)),
                relative_correction_error=reference_error, max_correction_m=float(np.max(np.abs(correction))),
                nonlinear_trials=trials)


def scale_system(*, matrix, scaling, production_scale):
    """Return left/right divisors and the scaled CSR without changing the physical operator."""
    if scaling == "production":
        left = production_scale
    elif scaling in {"row", "row_column"}:
        left = abs(matrix).max(axis=1).toarray().ravel()
    else:
        left = np.ones(matrix.shape[0])
    row_scaled = sparse.diags(1. / left, format="csr") @ matrix
    right = abs(row_scaled).max(axis=0).toarray().ravel() if scaling == "row_column" else np.ones_like(left)
    return (row_scaled @ sparse.diags(1. / right, format="csr")).tocsr(), left, right


def cpu_krylov(*, matrix, approximate, rhs, production_scale, strategy, restart, budget, tolerance):
    """Run a diagnostic FGMRES comparison using established SciPy and PyAMG solvers."""
    from pyamg import ruge_stuben_solver, smoothed_aggregation_solver
    from pyamg.krylov import fgmres

    started = perf_counter()
    scaled, left, right = scale_system(matrix=matrix, scaling=strategy["scaling"],
                                        production_scale=production_scale)
    backend = strategy["backend"]
    applications = 0
    details = {}
    hypre = None
    if backend == "spilu":
        lu = spilu(A=scaled.tocsc(), drop_tol=strategy["drop_tol"], fill_factor=strategy["fill_factor"],
                   permc_spec=strategy["ordering"], options=strategy.get("options"))
        apply = lu.solve
        details["factor_nonzeros"] = lu.nnz
    elif backend.startswith("hypre_"):
        from working_tests.zell_boomeramg import HyprePreconditioner

        operator = approximate if backend == "hypre_picard" else scaled
        hypre = HyprePreconditioner(library=strategy["library"], matrix=operator,
            method="ILU" if backend == "hypre_ilu0" else "BoomerAMG", strength_threshold=strategy["strength"])

        def apply(vector):
            if backend == "hypre_picard":
                return right * hypre.apply(vector=left * vector)
            return hypre.apply(vector=vector)
    else:
        if backend == "classical_amg":
            hierarchy = ruge_stuben_solver(A=scaled, max_coarse=50)
            apply = hierarchy.aspreconditioner(cycle="V").matvec
        else:
            hierarchy = smoothed_aggregation_solver(A=approximate, symmetry="symmetric", max_coarse=50)
            inverse = hierarchy.aspreconditioner(cycle="V")

            def apply(vector):
                return right * inverse.matvec(left * vector)

        details.update(level_sizes=[level.A.shape[0] for level in hierarchy.levels],
                       operator_complexity=hierarchy.operator_complexity())

    def precondition(vector):
        nonlocal applications
        applications += 1
        return apply(vector)

    history = []

    def monitor(iterate):
        if applications % restart == 0:
            error = rhs - matrix @ (iterate / right)
            history.append(dict(iterations=applications, true_residual_l2=float(np.linalg.norm(error))))

    pc = LinearOperator(shape=matrix.shape, matvec=precondition, dtype=np.float64)
    setup_seconds = perf_counter() - started
    started = perf_counter()
    # Each block has at most restart iterations. Limit the final block to the
    # exact remaining budget and use the original physical norm to stop.
    iterate = np.zeros_like(rhs)
    scaled_rhs = rhs / left
    target = tolerance * float(np.linalg.norm(rhs))
    stopping = "budget"
    try:
        while applications < budget:
            physical = rhs - matrix @ (iterate / right)
            if np.linalg.norm(physical) <= target:
                stopping = "physical_target"
                break
            current = applications
            increment, info = fgmres(A=scaled, b=scaled_rhs - scaled @ iterate, M=pc,
                                     restart=None, maxiter=min(restart, budget - applications),
                                     tol=tolerance * np.finfo(float).eps)
            iterate += increment
            if not np.isfinite(iterate).all() or applications == current or info < 0:
                stopping = "breakdown"
                break
            monitor(iterate=iterate)
    finally:
        if hypre is not None:
            hypre.close()
    if np.linalg.norm(rhs - matrix @ (iterate / right)) <= target:
        stopping = "physical_target"
    return iterate / right, dict(setup_seconds=setup_seconds, solve_seconds=perf_counter() - started,
        iterations=applications, applications=applications, stopping=stopping, history=history, **details)


def amgx_krylov(*, matrix, rhs, production_scale, strategy, restart, budget, tolerance):
    """Apply the optional resident FGMRES/AMG comparison to the same shifted system."""
    from working_tests.benchmark_npf662_baseline import MemorySampler
    from working_tests.zell_amgx import run_amgx

    started = perf_counter()
    scaled, left, right = scale_system(matrix=matrix, scaling=strategy["scaling"],
                                        production_scale=production_scale)
    scaling_seconds = perf_counter() - started
    memory = MemorySampler(device_index=wp.get_device(ident=strategy["device"]).ordinal, interval_ms=100)
    memory.start()
    try:
        result, info = run_amgx(matrix=scaled, rhs=rhs / left, library=strategy["library"],
            config=strategy["config"], device=strategy["device"], restart=restart, budget=budget,
            tolerance=tolerance)
    finally:
        measured_memory = memory.stop()
    info["setup_seconds"] += scaling_seconds
    info["memory"] = measured_memory
    return result / right, info


def replay_cpu(*, snapshot, output, strategies, fractions, restart, budget, tolerance, direct_device):
    """Replay a captured linear system through sparse direct, ILUT and AMG controls."""
    output.mkdir(parents=True, exist_ok=False)
    metadata = json.loads(snapshot.with_suffix(".json").read_text())
    case = load_npf662_case(path=snapshot.parent / "case.npz")
    case._anchored_cell_head_tolerance_m = metadata.get("anchored_head_tolerance")
    reference = NPF662Reference(case=case)
    with np.load(snapshot, allow_pickle=False) as arrays:
        head = arrays["head"].reshape(case.active.shape)
        tangent = arrays["linear_operator_tangent"]
        left, right = arrays["dl"], arrays["dr"]
        matrix, cells = edge_matrix(case=case, left_derivative=left, right_derivative=right, tangent=tangent)
        physical, _ = edge_matrix(case=case, left_derivative=left, right_derivative=right,
                                   tangent=arrays["operator_tangent"])
        rhs = arrays["residual"][cells]
        conductance = arrays["c"]
        approximate, _ = edge_matrix(case=case, left_derivative=conductance, right_derivative=-conductance,
                                     tangent=tangent)
        assembled_metrics = dict(shifted=system_metrics(matrix=matrix, rhs=rhs),
                                 physical=system_metrics(matrix=physical, rhs=rhs))
        enabled = np.diff(matrix.indptr) > 0
        if np.any(rhs[~enabled] != 0.):
            raise ValueError("Captured linear system has zero rows with nonzero residual")
        matrix, approximate = matrix[enabled][:, enabled], approximate[enabled][:, enabled]
        cells, rhs = cells[enabled], rhs[enabled]
        production_delta = arrays["delta"][cells]
        production_scale = arrays["scale"][cells]
    checks, _ = reference.evaluate(head=head, physical_tolerance=metadata["physical_tolerance"],
                                    relative_tolerance=metadata["relative_tolerance"])
    write_json(path=output / "system.json", record=dict(snapshot=str(snapshot),
        current_physical_rms=checks["physical_rms"], relative_cell_imbalance=checks["relative_cell_imbalance"],
        **assembled_metrics))
    evaluation = dict(matrix=matrix, rhs=rhs, reference=reference, head=head, cells=cells, fractions=fractions,
        physical_tolerance=metadata["physical_tolerance"], relative_tolerance=metadata["relative_tolerance"])
    started = perf_counter()
    direct = None
    factorize = None
    if direct_device is not None:
        from DARCY_WARP_PACKAGE.solvers.npf662_sparse_cuda import factor_cuda_correction

        factorize = partial(factor_cuda_correction, device=wp.get_device(ident=direct_device))
    try:
        direct, info = solve_reference_correction(matrix=matrix, rhs=rhs, controls=ReferenceLinearControls(),
                                                   grid_ordering=True, factorize=factorize)
        seconds = perf_counter() - started
        write_json(path=output / "sparse_direct.json", record=dict(seconds=seconds,
            backend="scipy_superlu" if direct_device is None else "cudss", **info,
            **correction_metrics(correction=direct, direct=direct, **evaluation)))
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
        write_json(path=output / "sparse_direct.json", record=dict(seconds=perf_counter() - started,
                                                                  failure=str(error)))
    if metadata["linear"] is not None:
        write_json(path=output / "saved_fgmres.json", record=dict(**metadata["linear"],
            **correction_metrics(correction=production_delta, direct=direct, **evaluation)))
    for name, strategy in strategies.items():
        print(snapshot.parent.name, snapshot.stem, name, flush=True)
        started = perf_counter()
        try:
            options = dict(matrix=matrix, rhs=rhs, production_scale=production_scale, strategy=strategy,
                           restart=restart, budget=budget, tolerance=tolerance)
            if strategy["backend"] == "amgx":
                result, info = amgx_krylov(**options)
            else:
                result, info = cpu_krylov(approximate=approximate, **options)
            record = dict(**info, **correction_metrics(correction=result, direct=direct, **evaluation))
        except (ImportError, OSError, RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            record = dict(seconds_to_failure=perf_counter() - started, failure=str(error))
        record["process_peak_rss_kib"] = getrusage(RUSAGE_SELF).ru_maxrss
        write_json(path=output / f"{name}.json", record=record)


def replay_gpu(*, snapshot, output, device, variants, fractions, budget, sample_ms, dense_limit):
    """Run single-iteration CUDA changes using the production Warp hierarchy and FGMRES."""
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
    from working_tests.benchmark_npf662_baseline import MemorySampler
    from working_tests.zell_direct_bottom import DirectBottomWorkspace

    output.mkdir(parents=True, exist_ok=False)
    case = load_npf662_case(path=snapshot.parent / "case.npz")
    metadata = json.loads(snapshot.with_suffix(".json").read_text())
    case._anchored_cell_head_tolerance_m = metadata.get("anchored_head_tolerance")
    default_controls = NPF662KCycleControls(**metadata["hierarchy"])
    default_restart = metadata["restart"]
    if budget is None and metadata["linear"] is None:
        raise ValueError("Supply an explicit linear budget for a capture taken before sparse recovery")
    default_budget = metadata["linear"]["max_iterations"] if budget is None else budget
    reference = NPF662Reference(case=case)
    with np.load(snapshot, allow_pickle=False) as loaded:
        data = {name: loaded[name] for name in loaded.files}
    head = data["head"].reshape(case.active.shape)
    matrix, cells = edge_matrix(case=case, left_derivative=data["dl"], right_derivative=data["dr"],
                               tangent=data["linear_operator_tangent"])
    rhs = data["residual"][cells]
    base_rhs_norm = float(np.linalg.norm(data["rhs"][cells]))
    forcing = (metadata["linear"]["absolute_tolerance"] / base_rhs_norm if metadata["linear"] is not None
               else metadata["controls"]["inner_forcing"])
    physical_target = forcing * float(np.linalg.norm(rhs))
    enabled = np.diff(matrix.indptr) > 0
    reference_delta = None
    if np.all(rhs[~enabled] == 0.):
        try:
            active_delta, _ = solve_reference_correction(matrix=matrix[enabled][:, enabled],
                rhs=rhs[enabled], controls=ReferenceLinearControls(), grid_ordering=True)
            reference_delta = np.zeros_like(rhs)
            reference_delta[enabled] = active_delta
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            pass
    nz, ny, nx = case.active.shape
    with WarpDarcySolver3D(nx=nx, ny=ny, nz=nz, dx=case.dx, dy=case.dy, device=device,
                           solver="kcycle", implementation="fast", formulation="mf6_6_6_2_npf") as model:
        model.build_from_layers(z_interfaces=case.z_interfaces, kx_field=case.kx, ky_field=case.ky,
            kz_field=case.kz, active=case.active, bc_mask=case.fixed, bc_values=case.values,
            rhs=case.source, initial_head=case.initial, ghb_conductance=case.ghb_conductance,
            ghb_head=case.ghb_head, drn_entries=case.drn_entries, riv_entries=case.riv_entries)
        workspace = newton.NPF662Workspace(model=model, case=case, restart=default_restart,
                                           krylov_budget=default_budget, reference=reference)
        try:
            workspace.device_native = True
            workspace.device_arnoldi = True
            workspace.device_tiled = metadata["controls"]["tiled_reductions"]
            workspace.mode.fill_(1)
            for name in ("head", "c", "dl", "dr", "residual"):
                getattr(workspace, name).assign(data[name])
            workspace.linear_diagonal = wp.array(data=data["linear_operator_tangent"], dtype=wp.float64,
                                                device=device)
            for name, variant in variants.items():
                print(snapshot.parent.name, snapshot.stem, name, flush=True)
                overrides = dict(variant)
                restart = overrides.pop("restart", default_restart)
                scaling = overrides.pop("scaling", "production")
                bottom_backend = overrides.pop("bottom", None)
                shift_ratio = overrides.pop("shift_ratio", None)
                local_shift = overrides.pop("local_shift", None)
                initial_shift_fraction = overrides.pop("initial_shift_fraction", None)
                mf6_continuation = overrides.pop("mf6_continuation", False)
                symmetric_newton = overrides.pop("symmetric_newton", False)
                controls = replace(default_controls, **overrides)
                scale = data["scale"].copy()
                if scaling == "row":
                    row_scale = abs(matrix).max(axis=1).toarray().ravel()
                    scale[cells] = np.where(row_scale > 0., row_scale, 1.)
                workspace.scale.assign(scale)
                workspace.rhs.assign(data["residual"] / scale)
                tangent = data["linear_operator_tangent"]
                if shift_ratio is not None:
                    tangent = (data["operator_tangent"] + shift_ratio *
                               (data["linear_operator_tangent"] - data["operator_tangent"]))
                if local_shift is not None:
                    tangent = tangent.copy()
                    tangent[cells] += local_shift * np.maximum(matrix.diagonal(), 0.)
                if initial_shift_fraction is not None:
                    principal = workspace.principal.numpy()
                    previous = principal + data["previous_operator_tangent"]
                    restraint = np.maximum(previous / np.median(principal[cells][principal[cells] > 0.]), 1.)
                    shift = initial_shift_fraction * metadata["controls"]["steady_initial_shift"]
                    tangent = data["operator_tangent"] + shift * restraint
                if mf6_continuation:
                    initial = np.where(case.fixed, case.values, case.initial)
                    initial_metrics, initial_fields = reference.evaluate(head=initial)
                    area = cell_area(case.dx, case.dy, case.active.shape)
                    if np.ndim(area):
                        area = area.ravel()[cells % area.size]
                    volumes = area * case.thicknesses.ravel()[cells]
                    reciprocal = float(np.max(np.abs(initial_fields["residual"].ravel()[cells]) / volumes))
                    initial_rms = max(initial_metrics["physical_rms"], np.finfo(float).tiny)
                    ratio = np.linalg.norm(rhs) / (np.sqrt(cells.size) * initial_rms)
                    tangent = data["operator_tangent"] + reciprocal * ratio
                workspace.linear_diagonal.assign(tangent)
                numerical_matrix = matrix if tangent is data["linear_operator_tangent"] else matrix + sparse.diags(
                    tangent[cells] - data["linear_operator_tangent"][cells], format="csr")
                storage = data["previous_operator_tangent"].reshape(case.active.shape)
                if controls.coefficient_state == "saturated" and name != "saturated_previous":
                    storage = tangent.reshape(case.active.shape)
                wp.synchronize_device(device=device)
                memory = MemorySampler(device_index=wp.get_device(ident=device).ordinal, interval_ms=sample_ms)
                memory.start()
                started = perf_counter()
                hierarchy = solver = None
                try:
                    solver = RestartedFGMRES3D(workspace=workspace, restart=restart)
                    hierarchy_type = NPF662KCycleWorkspace if bottom_backend is None else DirectBottomWorkspace
                    hierarchy = hierarchy_type(faces=model._session.faces, active=case.active,
                        fixed=case.fixed, device=device, controls=controls, storage_diag=storage)
                    if controls.coefficient_state == "current":
                        if symmetric_newton:
                            physical_conductance = workspace.c
                            conductance = np.where(data["c"] > 0.,
                                np.maximum(data["dl"] - data["dr"], 0.) * .5, 0.)
                            workspace.c = wp.array(data=conductance, dtype=wp.float64, device=device)
                            try:
                                hierarchy.refresh_current_operator(workspace=workspace, mode=1)
                            finally:
                                workspace.c = physical_conductance
                        else:
                            hierarchy.refresh_current_operator(workspace=workspace, mode=1)
                    elif name == "saturated_current":
                        hierarchy.refresh_current_operator(workspace=workspace, mode=2)
                    coarse_details = ({} if bottom_backend is None else
                        hierarchy.prepare_bottom(backend=bottom_backend, dense_limit=dense_limit))
                    wp.synchronize_device(device=device)
                    setup_seconds = perf_counter() - started
                    started = perf_counter()
                    tolerance = forcing * base_rhs_norm
                    if scaling != "production":
                        tolerance = min(forcing * np.linalg.norm(rhs / scale[cells]),
                                        physical_target / scale[cells].max())
                    solver.solve(preconditioner=hierarchy, max_iterations=default_budget,
                        absolute_tolerance=tolerance,
                        stagnation_restarts=metadata["controls"]["linear_stagnation_restarts"],
                        stagnation_min_reduction=metadata["controls"]["linear_stagnation_min_reduction"])
                    wp.synchronize_device(device=device)
                    solve_seconds = perf_counter() - started
                    delta = workspace.delta.numpy()[cells]
                    history = solver.last_info
                    record = dict(setup_seconds=setup_seconds, solve_seconds=solve_seconds,
                        applications=hierarchy.applications, controls=asdict(controls), scaling=scaling,
                        restart=restart, physical_target_l2=physical_target, **history, **coarse_details)
                    compare_direct = reference_delta if numerical_matrix is matrix else None
                    record.update(correction_metrics(matrix=numerical_matrix, rhs=rhs, correction=delta,
                        direct=compare_direct, reference=reference, head=head, cells=cells,
                        fractions=fractions, physical_tolerance=metadata["physical_tolerance"],
                        relative_tolerance=metadata["relative_tolerance"]))
                    record["original_correction_system_relative_residual"] = float(
                        np.linalg.norm(rhs - matrix @ delta) / np.linalg.norm(rhs))
                    if bottom_backend == "cudss" and hierarchy.refactor_probe is not None:
                        try:
                            record["coarse_reused_analysis_factor_seconds"] = hierarchy.refactor_probe()
                        except (RuntimeError, ValueError) as error:
                            record["coarse_refactor_error"] = str(error)
                except (ImportError, OSError, RuntimeError, ValueError, np.linalg.LinAlgError) as error:
                    record = dict(seconds_to_failure=perf_counter() - started, failure=str(error))
                finally:
                    record["memory"] = memory.stop()
                    if solver is not None:
                        solver.close()
                    if hierarchy is not None:
                        hierarchy.close()
                write_json(path=output / f"{name}.json", record=record)
        finally:
            workspace.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay-cpu", type=Path)
    parser.add_argument("--replay-gpu", type=Path)
    parser.add_argument("--linear-budget", type=int)
    parser.add_argument("--restart", type=int, default=16)
    parser.add_argument("--inputs", type=Path, default=Path(
        "benchmark_results/usgs_full_suite_dem_cc3374b_01/inputs"))
    parser.add_argument("--historical", type=Path, default=Path(
        "benchmark_results/usgs_full_suite_dem_4036cb8_cached_01"))
    parser.add_argument("--qualify", action="store_true", help="Audit each existing model endpoint")
    parser.add_argument("--models", nargs="+", default=("1301", "1503", "1606", "1809"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--captures-per-event", type=int, default=1)
    parser.add_argument("--growth-ratio", type=float, default=5.)
    parser.add_argument("--gpu-variants", nargs="+")
    parser.add_argument("--cpu-variants", nargs="+")
    parser.add_argument("--hypre-library", type=Path)
    parser.add_argument("--amgx-library", type=Path)
    parser.add_argument("--amgx-config", type=Path)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--direct-device", help="Use cuDSS for the frozen sparse reference")
    parser.add_argument("--dbd", action="store_true")
    parser.add_argument("--ptc-fraction", type=float, default=0.)
    parser.add_argument("--timed", action="store_true", help="Run without snapshot instrumentation")
    parser.add_argument("--memory-sample-ms", type=int, default=100)
    parser.add_argument("--sparse-solve-limit", type=int)
    parser.add_argument("--dense-limit", type=int, default=2000)
    args = parser.parse_args()

    if args.replay_cpu:
        strategies = dict(
            ilut_default=dict(backend="spilu", scaling="row_column", fill_factor=3.,
                              drop_tol=1e-3, ordering="COLAMD"),
            ilut_fill=dict(backend="spilu", scaling="row_column", fill_factor=6.,
                           drop_tol=1e-4, ordering="MMD_AT_PLUS_A"),
            milut=dict(backend="spilu", scaling="row_column", fill_factor=6., drop_tol=1e-4,
                       ordering="MMD_AT_PLUS_A", options={"ILU_MILU": "SMILU_2"}),
            classical_amg=dict(backend="classical_amg", scaling="row"),
            smoothed_aggregation=dict(backend="smoothed_aggregation", scaling="row"),
        )
        if args.hypre_library:
            strategies.update(hypre_exact=dict(backend="hypre_exact", scaling="row",
                library=args.hypre_library, strength=.25), hypre_picard=dict(backend="hypre_picard",
                scaling="row", library=args.hypre_library, strength=.25),
                hypre_ilu0=dict(backend="hypre_ilu0", scaling="row_column",
                                library=args.hypre_library, strength=None))
        if args.amgx_library:
            if args.amgx_config is None:
                parser.error("Select an upstream AmgX FGMRES configuration with --amgx-config")
            strategies["amgx"] = dict(backend="amgx", scaling="production", library=args.amgx_library,
                                      config=args.amgx_config, device=args.device)
        if args.cpu_variants:
            strategies = {name: strategies[name] for name in args.cpu_variants}
        if args.reference_only:
            strategies = {}
        replay_cpu(snapshot=args.replay_cpu, output=args.output, strategies=strategies,
                   fractions=(1., .125), restart=args.restart, budget=args.linear_budget or 64, tolerance=.01,
                   direct_device=args.direct_device)
    elif args.replay_gpu:
        variants = dict(production={}, fp64={"preconditioner_precision": "float64"},
            restart_32={"restart": 32}, smooth_4={"pre_sweeps": 4, "post_sweeps": 4},
            coarse_32={"coarse_sweeps": 32}, levels_4={"levels": 4}, levels_7={"levels": 7},
            exact_row_scaling={"scaling": "row"}, picard_preconditioner={"newton_diagonal": False},
            saturated_current={"coefficient_state": "saturated"},
            saturated_previous={"coefficient_state": "saturated"},
            coarse_superlu={"bottom": "superlu"}, coarse_cudss={"bottom": "cudss"},
            coarse_dense_cuda={"bottom": "dense_cuda", "levels": 7},
            ptc_100={"shift_ratio": 100.}, ptc_10000={"shift_ratio": 10_000.},
            ptc_diagonal_local={"local_shift": .01},
            ptc_initial_eighth={"initial_shift_fraction": .125},
            ptc_initial_128th={"initial_shift_fraction": .0078125},
            mf6_uniform_ptc={"mf6_continuation": True},
            symmetric_newton={"symmetric_newton": True, "newton_diagonal": False},
            symmetric_newton_restart={"symmetric_newton": True, "newton_diagonal": False, "restart": 32},
            scaled_restart_32={"scaling": "row", "restart": 32}, restart_48={"restart": 48})
        if args.gpu_variants:
            variants = {name: variants[name] for name in args.gpu_variants}
        replay_gpu(snapshot=args.replay_gpu, output=args.output, device=args.device,
                   variants=variants, fractions=(1., .125), budget=args.linear_budget, sample_ms=args.memory_sample_ms,
                   dense_limit=args.dense_limit)
    else:
        for prefix in args.models:
            archives = sorted(args.inputs.glob(f"{prefix}*_MF6_SS_Unconfined_250"))
            if len(archives) != 1 or not (archives[0] / "dem_start.json").is_file():
                parser.error(f"Expected one DEM-start archive for {prefix}")
            if args.qualify:
                qualified = qualify_endpoint(archive=archives[0], output=args.output / prefix,
                                             historical=args.historical)
                print(prefix, "passed" if qualified else "failed", flush=True)
                if not qualified:
                    raise SystemExit(1)
                continue
            capture_case(archive=archives[0], output=args.output / prefix, device=args.device,
                         captures_per_event=args.captures_per_event, growth_ratio=args.growth_ratio,
                         dbd=args.dbd, ptc_fraction=args.ptc_fraction, instrument=not args.timed,
                         sample_ms=args.memory_sample_ms, sparse_limit=args.sparse_solve_limit)
