"""Inventory and qualify original structured transient MF6 groundwater models."""

from argparse import ArgumentParser
import csv
from hashlib import file_digest
import json
import os
from pathlib import Path
import resource
import re
import shlex
import shutil
import subprocess
from time import perf_counter

import numpy as np

from DARCY_WARP_PACKAGE.mf6_import import (
    UnsupportedMF6Model, _data, _present, _schedules, _stress_period,
    import_simulation, load_mf6_workspace, run_mf6_model, _update_forcing,
)
from DARCY_WARP_PACKAGE.validation.head_checks import invalid_head_values
from DARCY_WARP_PACKAGE.validation.npf662_metrics import stable_rms, stable_sum
from DARCY_WARP_PACKAGE.validation.npf662_reference import quadratic_saturation_derivative
from working_tests.benchmark_regional_mf6 import comparison_gate, describe, run_native_workspace


def namefile_records(*, path, block):
    """Read name-file records without loading packages or changing paths.

    :param path: MF6 simulation or groundwater model name file.
    :param block: MF6 block name in uppercase.
    """
    in_block = False
    records = []
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            if not in_block and not line.lstrip().upper().startswith("BEGIN"):
                continue
            words = shlex.split(s=line, comments=True, posix=True)
            fields = [word.upper() for word in words]
            if fields[:2] == ["BEGIN", block]:
                in_block = True
            elif fields[:2] == ["END", block]:
                break
            elif in_block and fields:
                records.append(words)
            elif block == "OPTIONS" and fields[:1] == ["BEGIN"]:
                break
    return records


def groundwater_namefiles(*, workspace):
    """Identify GWF model files from the original simulation manifest.

    :param workspace: Directory containing mfsim.nam.
    """
    models = namefile_records(path=workspace / "mfsim.nam", block="MODELS")
    groups = []
    for kind, filename, name, *unused in models:
        if kind.upper() == "GWF6":
            path = workspace / filename
            packages = namefile_records(path=path, block="PACKAGES")
            groups.append((name, path, packages))
    return groups, len(models)


def package_option_reasons(*, model_file, packages):
    """Report incompatible declared options even when another package fails.

    :param model_file: Original GWF name file used for input path resolution.
    :param packages: Package records from the GWF name file.
    """
    unsupported = {
        "NPF6": {"THICKSTRT", "VARIABLECV", "DEWATERED", "PERCHED", "REWET", "XT3D",
                 "ALTERNATIVE_CELL_AVERAGING", "HIGHEST_CELL_SATURATION", "TVK6"},
        "STO6": {"SS_CONFINED_ONLY",
                 "DEV_ORIGINAL_SPECIFIC_STORAGE", "TVS6"},
    }
    boundary = {"CHD6", "GHB6", "WEL6", "RCH6", "RCHA6", "DRN6", "RIV6", "EVT6", "EVTA6"}
    boundary_options = {"TAS6", "AUXDEPTHNAME", "MOVER",
                        "FLOW_REDUCTION_LENGTH", "DEV_CUBIC_SCALING"}
    reasons = []
    for kind, filename, *unused in packages:
        kind = kind.upper()
        options = boundary_options if kind in boundary else unsupported.get(kind)
        if options is None:
            continue
        path = model_file.parent / filename
        if not path.is_file():
            continue
        declared = {record[0].upper() for record in namefile_records(path=path, block="OPTIONS")}
        for option in sorted(declared & options):
            reason = f"{kind} uses unsupported {option}"
            if reason not in reasons:
                reasons.append(reason)
    return reasons


def field_bounds(*, array, active):
    """Return the finite range of a groundwater input on active cells.

    :param array: Scalar, per-layer or cellwise MF6 data.
    :param active: Boolean mask on the MF6 grid.
    """
    values = np.broadcast_to(array, active.shape)[active]
    if not values.size or not np.isfinite(values).all():
        return None
    return [float(values.min()), float(values.max())]


def model_metadata(*, groundwater, simulation):
    """Describe the model's authored grid, material and time settings.

    :param groundwater: FloPy GWF model with its static input packages.
    :param simulation: FloPy simulation owning TDIS and the model.
    """
    dis = next(package for package in groundwater.packagelist
               if package.package_type in {"dis", "disv", "disu"})
    npf = groundwater.get_package("npf")
    ic = groundwater.get_package("ic")
    sto = groundwater.get_package("sto")
    tdis = simulation.get_package("tdis")
    dimensions = {
        "dis": ("nlay", "nrow", "ncol"),
        "disv": ("nlay", "ncpl"),
        "disu": ("nodes",),
    }
    grid = dis.package_type.lower()
    shape = tuple(int(_data(dis, field)) for field in dimensions[grid])
    domain = np.broadcast_to(_data(dis, "idomain", default=1), shape)
    active = domain > 0
    periods = tdis.perioddata.get_data()
    transient_periods = []
    transient = sto is not None
    for period, record in enumerate(periods):
        if sto is not None:
            if bool(sto.steady_state.get_data(key=period)):
                transient = False
            if bool(sto.transient.get_data(key=period)):
                transient = True
        if transient:
            transient_periods.append(period + 1)
    result = dict(grid=grid, shape=list(shape), active_cells=int(active.sum()),
                  layers=int(shape[0]) if grid in {"dis", "disv"} else None,
                  pass_through_cells=int(np.count_nonzero(domain < 0)),
                  length_units=str(_data(dis, "length_units", "UNSPECIFIED")),
                  time_units=str(_data(tdis, "time_units", "UNSPECIFIED")),
                  stress_periods=len(periods), timesteps=sum(int(row[1]) for row in periods),
                  duration=sum(float(row[0]) for row in periods), transient_periods=transient_periods,
                  newton_options=str(_data(groundwater.name_file, "newtonoptions", "")),
                  initial_head_range=field_bounds(array=_data(ic, "strt"), active=active))
    if npf is not None:
        types = np.broadcast_to(_data(npf, "icelltype", 0), shape)
        kx = _data(npf, "k")
        ky = _data(npf, "k22", kx)
        kz = _data(npf, "k33", kx)
        if _present(_data(npf, "k22overk")):
            ky = ky * kx
        if _present(_data(npf, "k33overk")):
            kz = kz * kx
        bottom = _data(dis, "bot" if grid == "disu" else "botm")
        initial = _data(ic, "strt")
        dry = None
        if bottom is not None and initial is not None:
            dry = int(np.count_nonzero(active & (types != 0) & (initial <= bottom)))
        result.update(convertible_cells=int(np.count_nonzero(active & (types != 0))),
                      initially_dry_convertible_cells=dry,
                      conductivity_ranges=[field_bounds(array=value, active=active)
                                           for value in (kx, ky, kz)],
                      rotated_anisotropy=any(np.any(_data(npf, name, 0) != 0)
                                             for name in ("angle1", "angle2", "angle3")),
                      xt3d=_present(_data(npf, "xt3doptions")),
                      rewet=_present(_data(npf, "rewet_record")))
    if sto is not None:
        result.update(specific_storage_range=field_bounds(array=_data(sto, "ss"), active=active),
                      specific_yield_range=field_bounds(array=_data(sto, "sy", 0), active=active))
    return result


def inventory_case(*, workspace, source, source_root):
    """Validate authored GWF inputs against the production importer contract.

    :param workspace: Unmodified original MF6 inputs.
    :param source: Unique source label.
    :param source_root: Root of the corpus containing the workspace.
    """
    import flopy

    name = f"{source}/{workspace.relative_to(source_root).as_posix()}"
    models, model_count = groundwater_namefiles(workspace=workspace)
    if not any(kind.upper() == "STO6" for unused, path, packages in models
               for kind, *record in packages):
        return None
    metadata = dict(case=name, source=source, workspace=str(workspace), model_count=model_count,
                    models=[], compatible=False, incompatibilities=[])
    reasons = metadata["incompatibilities"]
    if model_count != 1 or len(models) != 1:
        reasons.append("DarcyWarp requires a single GWF model without model exchanges")
    allowed = {"DIS6", "IC6", "STO6", "NPF6", "CHD6", "GHB6", "WEL6", "DRN6",
               "RIV6", "RCH6", "RCHA6", "EVT6", "EVTA6", "OC6", "OBS6"}
    unsupported = sorted({entry[0].upper() for unused, path, packages in models
                          for entry in packages} - allowed)
    if unsupported:
        reasons.append("Unsupported packages " + ", ".join(unsupported))
    for unused, path, packages in models:
        reasons.extend(package_option_reasons(model_file=path, packages=packages))
    try:
        if reasons:
            simulation = flopy.mf6.MFSimulation.load(sim_ws=workspace, verbosity_level=0,
                load_only=["dis", "disv", "disu", "ic", "npf", "sto"], lazy_io=True)
        else:
            simulation = load_mf6_workspace(directory=workspace)
    except (ValueError, OSError, KeyError, flopy.mf6.mfbase.MFDataException) as error:
        reasons.append(f"MF6 input reader: {error}")
        return metadata
    for model_name, namefile, packages in models:
        row = dict(name=model_name, namefile=str(namefile.relative_to(workspace)),
                   packages=sorted({entry[0].upper() for entry in packages}))
        metadata["models"].append(row)
        try:
            row.update(model_metadata(groundwater=simulation.get_model(model_name),
                                      simulation=simulation))
        except (ValueError, TypeError, AttributeError, KeyError, StopIteration,
                flopy.mf6.mfbase.MFDataException) as error:
            row["metadata_error"] = str(error)
    if metadata["models"] and all(row.get("transient_periods") == [] for row in metadata["models"]):
        return None
    if not reasons:
        try:
            imported = import_simulation(simulation=simulation)
            if not any(transient for transient, lengths in imported.periods):
                return None
        except UnsupportedMF6Model as error:
            reasons.append(str(error))
        except (ValueError, OSError, KeyError, flopy.mf6.mfbase.MFDataException) as error:
            reasons.append(f"MF6 input reader: {error}")
    metadata["compatible"] = not reasons
    return metadata


def inventory_corpus(*, sources, selected):
    """Find structured and incompatible transient models in every source.

    :param sources: Mapping of source labels to external input directories.
    :param selected: Optional set of full case identifiers to inventory.
    """
    records = []
    for source, root in sources.items():
        if not root.is_dir():
            raise FileNotFoundError(root)
        for manifest in sorted(root.rglob("mfsim.nam")):
            case = f"{source}/{manifest.parent.relative_to(root).as_posix()}"
            if selected and case not in selected:
                continue
            try:
                record = inventory_case(workspace=manifest.parent, source=source, source_root=root)
            except (ValueError, OSError) as error:
                record = dict(case=case, source=source, workspace=str(manifest.parent), model_count=0,
                              models=[], compatible=False, incompatibilities=[str(error)])
            if record is not None:
                records.append(record)
    if selected - {record["case"] for record in records}:
        raise ValueError(f"Unknown transient cases: {sorted(selected - {row['case'] for row in records})}")
    return records


def write_inventory(*, output, records):
    """Save the detailed inventory and a compact one-row-per-model table.

    :param output: External benchmark output directory.
    :param records: Inventory records with model metadata and compatibility.
    """
    output.mkdir(parents=True, exist_ok=True)
    (output / "inventory.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    fields = ("case", "name", "grid", "shape", "layers", "active_cells", "convertible_cells",
              "initially_dry_convertible_cells",
              "conductivity_ranges", "rotated_anisotropy", "specific_storage_range",
              "specific_yield_range", "packages", "stress_periods", "timesteps",
              "transient_periods", "duration", "length_units", "time_units", "initial_head_range",
              "newton_options", "xt3d", "rewet", "compatible", "incompatibilities", "metadata_error")
    with (output / "inventory.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for record in records:
            for model in record["models"] or [{}]:
                writer.writerow(dict(case=record["case"], compatible=record["compatible"],
                    incompatibilities="; ".join(record["incompatibilities"]), **model))


def set_mf6_keywords(*, path, block, entries, remove=()):
    """Replace only named settings within a single MF6 input block.

    :param path: Staged input file.
    :param block: MF6 block to update in uppercase.
    :param entries: Keyword-to-value mapping; None represents a flag.
    :param remove: Deprecated synonyms to remove from the block.
    """
    text = path.read_text()
    flags = set(entries) | set(remove)
    lines = [f"  {name}" if value is None else f"  {name} {value}"
             for name, value in entries.items()]
    expression = rf"(?ims)^([ \t]*BEGIN[ \t]+{block}[ \t]*(?:#[^\n]*)?\n)(.*?)(^[ \t]*END[ \t]+{block}\b)"
    match = re.search(pattern=expression, string=text)
    content = []
    if match is not None:
        for line in match[2].splitlines():
            fields = line.partition("#")[0].upper().split()
            if not fields or fields[0] not in flags:
                content.append(line)
        updated = match[1] + "\n".join(content + lines) + "\n" + match[3]
        text = text[:match.start()] + updated + text[match.end():]
    else:
        text = f"BEGIN {block}\n" + "\n".join(lines) + f"\nEND {block}\n\n" + text
    path.write_text(text)


def metres_per_model_length(*, units, unspecified_length_m):
    """Convert physical head thresholds to the model's input length unit.

    :param units: Original DIS length unit.
    :param unspecified_length_m: Explicit conversion for inputs without units.
    """
    factors = {"METERS": 1., "FEET": .3048, "CENTIMETERS": .01,
               "UNSPECIFIED": unspecified_length_m}
    factor = factors.get(units.upper())
    if factor is None or factor <= 0.:
        raise ValueError(f"An explicit length conversion is required for {units!r}")
    return factor


def retained_head_tolerance(*, path, block, keywords, requested):
    """Keep a stricter positive closure already present in the archive.

    :param path: IMS input before changing the closure controls.
    :param block: IMS block containing a head-change tolerance.
    :param keywords: Current keyword and legacy spelling.
    :param requested: Requested tight reference tolerance in model units.
    """
    original = [float(words[1].lower().replace("d", "e"))
                for words in namefile_records(path=path, block=block)
                if words[0].upper() in keywords]
    return min([requested, *[value for value in original if value > 0.]])


def native_step_clocks(*, listing):
    """Read measured per-step solver preparation and iteration wall times.

    :param listing: Simulation listing from the optional native timing build.
    """
    measurements = []
    with listing.open() as stream:
        for line in stream:
            if not line.startswith("TIMESTEP_NUMERICAL_WALL_SECONDS "):
                continue
            unused, period, timestep, preparation, iteration = line.split()
            measurements.append(dict(kper=int(period), kstp=int(timestep),
                preparation_seconds=float(preparation), iteration_seconds=float(iteration)))
    return measurements


def reference_run(*, archive, output, executable, units_per_metre,
                  outer_m, inner_m, residual_m3_per_unit_time, original_numerics=False):
    """Run the supplied physical model with all-step output.

    :param archive: Original compatible MF6 workspace.
    :param output: Fresh writable reference workspace.
    :param executable: Instrumented or stock MF6 binary.
    :param units_per_metre: Model length units per metre.
    :param outer_m: Outer head-change tolerance in metres.
    :param inner_m: Inner head-change tolerance in metres.
    :param residual_m3_per_unit_time: Strict flow residual in m³ per model time unit.
    :param original_numerics: Preserve the archived solver options and tolerances.
    """
    receipt = output / "native_run.json"
    if receipt.is_file():
        return json.loads(receipt.read_text())
    shutil.copytree(src=archive, dst=output)
    models, model_count = groundwater_namefiles(workspace=output)
    if model_count != 1 or len(models) != 1:
        raise ValueError("Transient comparison requires a single GWF model")
    unused, namefile, packages = models[0]
    simulation_file = output / "mfsim.nam"
    set_mf6_keywords(path=simulation_file, block="OPTIONS", entries={"PROFILE_OPTION": "DETAIL"},
                     remove=() if original_numerics else ("CONTINUE",))
    set_mf6_keywords(path=namefile, block="OPTIONS", entries={"SAVE_FLOWS": None})
    for kind, filename, *unused in packages:
        path = namefile.parent / filename
        if kind.upper() == "NPF6":
            set_mf6_keywords(path=path, block="OPTIONS", entries={"SAVE_SATURATION": None})
        elif kind.upper() == "DIS6":
            set_mf6_keywords(path=path, block="OPTIONS", entries={}, remove=("NOGRB",))
        elif kind.upper() == "OC6":
            path.write_text("BEGIN OPTIONS\n  HEAD FILEOUT reference.hds\n"
                            "  BUDGET FILEOUT reference.cbc\nEND OPTIONS\n\n"
                            "BEGIN PERIOD 1\n  SAVE HEAD ALL\n  SAVE BUDGET ALL\nEND PERIOD\n")
    if not any(kind.upper() == "OC6" for kind, *unused in packages):
        raise ValueError("The original GWF model requires an output control package")
    ims_files = [line for line in simulation_file.read_text().splitlines()
                 if line.lstrip().upper().startswith("IMS6 ")]
    if len(ims_files) != 1:
        raise ValueError("Expected one original IMS solution")
    ims = output / shlex.split(s=ims_files[0], comments=True)[1]
    outer = inner = residual = None
    set_mf6_keywords(path=ims, block="OPTIONS", entries={
        "CSV_OUTER_OUTPUT": "FILEOUT reference_outer.csv",
        "CSV_INNER_OUTPUT": "FILEOUT reference_inner.csv",
    }, remove=("CSV_OUTPUT",))
    if not original_numerics:
        outer = retained_head_tolerance(path=ims, block="NONLINEAR",
            keywords={"OUTER_DVCLOSE", "OUTER_HCLOSE"}, requested=outer_m * units_per_metre)
        inner = retained_head_tolerance(path=ims, block="LINEAR",
            keywords={"INNER_DVCLOSE", "INNER_HCLOSE"}, requested=inner_m * units_per_metre)
        residual = residual_m3_per_unit_time * units_per_metre**3
        set_mf6_keywords(path=ims, block="NONLINEAR", entries={"OUTER_DVCLOSE": f"{outer:.17g}"},
                         remove=("OUTER_HCLOSE",))
        set_mf6_keywords(path=ims, block="LINEAR", entries={
            "INNER_DVCLOSE": f"{inner:.17g}", "INNER_RCLOSE": f"{residual:.17g} STRICT",
        }, remove=("INNER_HCLOSE", "RCLOSE"))
    cpu_core = min(os.sched_getaffinity(0))
    result = run_native_workspace(directory=output, executable=executable,
                                  ims_dvclose=outer, profile=True, cpu_core=cpu_core)
    with executable.open("rb") as stream:
        binary_hash = file_digest(stream, "sha256").hexdigest()
    result.update(original_numerics=original_numerics, outer_dvclose=outer, inner_dvclose=inner, inner_rclose=residual,
                  cpu_core=cpu_core,
                  executable=str(executable), executable_sha256=binary_hash,
                  timestep_wall_seconds=native_step_clocks(listing=output / "mfsim.lst"),
                  child_process_peak_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024)
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    return result


def darcywarp_run(*, archive, output, device, precision):
    """Solve the unchanged supplied IC and all prescribed TDIS steps.

    :param archive: Original compatible MF6 workspace.
    :param output: Fresh DarcyWarp benchmark workspace.
    :param device: DarcyWarp execution device.
    :param precision: DarcyWarp precision profile.
    """
    receipt = output / "elapsed.json"
    if receipt.is_file():
        return json.loads(receipt.read_text())
    start = perf_counter()
    report = run_mf6_model(model_directory=archive, output_directory=output,
                           device=device, precision=precision, verbose=False)
    wall = perf_counter() - start
    steps = report["steps"]
    runtimes = [step["numerical_solution_seconds"] for step in steps if step["transient"]]
    if not runtimes:
        raise ValueError("No transient steps were timed")
    limits = (5, 25, 50, 75, 95)
    result = dict(wall_seconds=wall, model_construction_seconds=report["model_construction_seconds"],
        output_seconds=report["head_output_seconds"], steps=len(steps),
        solver_revision=subprocess.check_output(args=["git", "rev-parse", "HEAD"], text=True).strip(),
        initial_solver_setup_seconds=steps[0]["numerical_setup_seconds"],
        transient_numerical_seconds=sum(runtimes), timestep_mean_seconds=float(np.mean(runtimes)),
        timestep_median_seconds=float(np.median(runtimes)),
        timestep_percentile_seconds=dict(zip(limits, np.percentile(runtimes, limits).tolist(), strict=True)),
        hierarchy_rebuilds=sum(step.get("hierarchy_reused") is False for step in steps),
        hierarchy_setup_seconds=sum(step.get("hierarchy_setup_seconds") or 0. for step in steps),
        hierarchy_coefficient_refreshes=sum(step.get("hierarchy_coefficients_refreshed") is True for step in steps),
        hierarchy_graph_captures=sum(step.get("hierarchy_graph_captures") or 0 for step in steps),
        hierarchy_graph_replays=sum(step.get("hierarchy_graph_replays") or 0 for step in steps),
        workspace_reuse_steps=sum(step.get("workspace_reused") is True for step in steps),
        python_process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        device=device)
    if device.startswith("cuda"):
        import warp as wp
        result["warp_pool_peak_mib"] = wp.get_mempool_used_mem_high(device=device) / (1024**2)
    for field in ("numerical_setup_seconds", "solve_seconds", "numerical_solution_seconds",
                  "independent_acceptance_seconds", "solution_retrieval_seconds",
                  "outer_iterations", "krylov_iterations"):
        result[field] = sum(step[field] for step in steps)
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    return result


def face_budget_index(*, grid, active, reference):
    """Match each independent face to both native FLOW-JA-FACE entries.

    :param grid: Native binary DIS grid.
    :param active: Active user-grid mask.
    :param reference: Independent NPF reference for the same physical geometry.
    """
    mapping = np.arange(active.size) if grid.ia.size == active.size + 1 else np.flatnonzero(active)
    if mapping.size + 1 != grid.ia.size:
        raise ValueError("Native face grid has an unexpected node count")
    rows = np.repeat(mapping, np.diff(grid.ia))
    columns = mapping[grid.ja]
    positions = np.flatnonzero(rows != columns)
    keys = rows[positions] * active.size + columns[positions]
    order = np.argsort(keys)
    sorted_keys = keys[order]
    forward = reference.left * active.size + reference.right
    reverse = reference.right * active.size + reference.left
    if sorted_keys.size != 2 * forward.size:
        raise ValueError("Native and independent face counts differ")
    first = np.searchsorted(sorted_keys, forward)
    second = np.searchsorted(sorted_keys, reverse)
    if (np.any(first >= sorted_keys.size) or np.any(second >= sorted_keys.size)
            or not np.array_equal(sorted_keys[first], forward)
            or not np.array_equal(sorted_keys[second], reverse)):
        raise ValueError("Native and independent face connectivity differs")
    return positions[order[first]], positions[order[second]]


def step_native_budget(*, budget, key, shape):
    """Decode all budget terms for a native step with inflow-positive signs.

    :param budget: FloPy double-precision native cell-budget reader.
    :param key: Zero-based (timestep, period) record index.
    :param shape: User-grid dimensions.
    """
    names = {value.decode().strip() for value in budget.get_unique_record_names()}
    rate = {kind: np.zeros(shape) for kind in ("CHD", "GHB", "DRN", "RIV", "RCH", "WEL", "EVT", "STORAGE")}
    individual_counts = {}
    for name in sorted(names & {"CHD", "GHB", "DRN", "RIV", "RCH", "RCHA", "WEL", "EVT", "EVTA", "STO-SS", "STO-SY"}):
        records = budget.get_data(kstpkper=key, text=name)
        destination = "RCH" if name == "RCHA" else name
        if name == "EVTA":
            destination = "EVT"
        if name.startswith("STO-"):
            destination = "STORAGE"
        for values in records:
            if values.dtype.names is not None:
                nodes = values["node"].astype(np.int64) - 1
                if np.any(nodes < 0) or np.any(nodes >= rate[destination].size):
                    raise ValueError(f"Invalid user nodes in native {name} exchange")
                np.add.at(rate[destination].ravel(), nodes, values["q"])
                individual_counts[name] = individual_counts.get(name, 0) + len(nodes)
            else:
                rate[destination] += np.asarray(values).reshape(shape)
    face, = budget.get_data(kstpkper=key, text="FLOW-JA-FACE")
    return rate, face.ravel(), individual_counts


def face_divergence(*, reference, flux):
    """Sum oriented independent face outflow on all cells.

    :param reference: Independent face endpoints in user-grid ordering.
    :param flux: Volumetric face rates, positive from left to right.
    """
    shape = reference.case.active.shape
    outgoing = np.bincount(reference.left, weights=flux, minlength=int(np.prod(shape)))
    incoming = np.bincount(reference.right, weights=flux, minlength=int(np.prod(shape)))
    return (outgoing - incoming).reshape(shape)


def representable_wet_cells(*, head, marker, convertible, case):
    """Identify saturated thickness distinguishable from zero at the bottom.

    :param head: Endpoint heads in the model's coordinate system.
    :param marker: Cells with a native no-head marker.
    :param convertible: Active convertible cell mask.
    :param case: Model geometry and the MF6 saturation law's cell types.
    """
    bottom = case.bottoms
    thickness = case.thicknesses
    saturation, unused = quadratic_saturation_derivative(
        head=np.where(marker, bottom, head), bottom=bottom, thickness=thickness,
        cell_type=case.cell_types)
    return convertible & ~marker & (bottom + saturation * thickness > bottom)


def head_step_metrics(*, initial, previous, native_previous, head, native, case, metres_per_unit, head_gate_m,
                      head_rms_gate_m, spatial_max):
    """Compare physical heads, dry state, and drawdown at one matched step.

    :param initial: Original IC field shared by both programs.
    :param previous: DarcyWarp heads at the beginning of this step.
    :param native_previous: MF6 heads at the beginning of this step.
    :param head: DarcyWarp current heads.
    :param native: Native MF6 current heads.
    :param case: Original active grid and convertible-cell geometry.
    :param metres_per_unit: Conversion from the input length unit to metres.
    :param head_gate_m: Maximum absolute parity threshold in metres.
    :param head_rms_gate_m: RMS parity threshold in metres.
    :param spatial_max: Running maximum absolute difference over all prior steps.
    """
    active = case.active != 0
    native_marker = active & invalid_head_values(head=native)
    darcywarp_marker = active & invalid_head_values(head=head)
    comparable = active & ~native_marker & ~darcywarp_marker
    convertible = active & (case.cell_types != 0)
    raw_dry = convertible & (darcywarp_marker | (head <= case.bottoms))
    raw_native_dry = convertible & (native_marker | (native <= case.bottoms))
    raw_mismatch = int(np.count_nonzero(raw_dry != raw_native_dry))
    # NPF's quadratic rounding zone maps a few ulps in head near the bottom
    # to a much smaller effective saturated depth. If that depth rounds
    # back to the bottom elevation, preserve the raw dry-sign discrepancy
    # but treat the wetting state as unresolved at that coordinate.
    wet = representable_wet_cells(head=head, marker=darcywarp_marker,
                                  convertible=convertible, case=case)
    native_wet = representable_wet_cells(head=native, marker=native_marker,
                                         convertible=convertible, case=case)
    unmatched = int(np.count_nonzero((raw_dry != raw_native_dry) & (wet | native_wet)))
    marker_errors = int(np.count_nonzero((native_marker | darcywarp_marker) & ~convertible))
    difference = (head[comparable] - native[comparable]) * metres_per_unit
    drawdown = ((initial[comparable] - head[comparable])
                - (initial[comparable] - native[comparable])) * metres_per_unit
    recovered = comparable & ~invalid_head_values(head=previous) & ~invalid_head_values(head=native_previous)
    recovered &= native > native_previous
    recovery = ((head[recovered] - previous[recovered])
                - (native[recovered] - native_previous[recovered])) * metres_per_unit
    over = np.zeros_like(comparable)
    over[comparable] = np.abs(difference) > head_gate_m
    spatial_max[comparable] = np.maximum(spatial_max[comparable], np.abs(difference))
    head_error = describe(values=difference)
    passed = (unmatched == 0 and marker_errors == 0 and bool(difference.size)
              and head_error["max_abs"] <= head_gate_m and head_error["rms"] <= head_rms_gate_m)
    return dict(head_m=head_error, drawdown_m=describe(values=drawdown),
                recovery_m=describe(values=recovery),
                comparable_cells=int(comparable.sum()), darcywarp_dry_cells=int(raw_dry.sum()),
                native_dry_cells=int(raw_native_dry.sum()), drying_disagreements=unmatched,
                raw_drying_disagreements=raw_mismatch,
                native_active_markers=int(native_marker.sum()),
                darcywarp_active_markers=int(darcywarp_marker.sum()),
                cells_over_head_gate=int(over.sum()),
                cells_over_head_gate_by_layer=over.sum(axis=(1, 2)).tolist(),
                passed=passed)


def source_exchange(*, forcing, shape):
    """Reconstruct separate WEL and recharge arrays from translated entries.

    :param forcing: Boundary/source arrays for the current original period.
    :param shape: Shape of the user grid.
    """
    well = np.zeros(shape)
    for cell, rate in forcing["wel_entries"] or ():
        well[cell] += rate
    return well, forcing["rhs"]


def step_flow_metrics(*, reference, fields, native_terms, native_flux, forcing,
                      metres_per_unit, budget_rtol, budget_atol_m3):
    """Compare face, package and storage flows and reassemble each water balance.

    :param reference: Independent NPF/STO reference for the current step.
    :param fields: Independently recomputed DarcyWarp physical fields.
    :param native_terms: Native signed rates per package and storage.
    :param native_flux: Native face rates in independent face order.
    :param forcing: Original period stresses after exact unit conversion to rates.
    :param metres_per_unit: Conversion from model length units to metres.
    :param budget_rtol: Relative tolerance for gross package exchange.
    :param budget_atol_m3: Absolute rate allowance in m³ per model time unit.
    """
    case = reference.case
    factor = metres_per_unit**3
    divergence = face_divergence(reference=reference, flux=fields["flux"])
    well, recharge = source_exchange(forcing=forcing, shape=case.active.shape)
    if fields.get('reducing_wel_outflow') is not None:
        well -= fields['reducing_wel_outflow']
    storage = fields.get("storage_rate", np.zeros_like(recharge))
    evapotranspiration = fields.get('evt_outflow')
    terms = {
        "CHD": np.where(case.fixed != 0, divergence - case.source, 0.),
        "GHB": -fields["ghb_outflow"],
        "DRN": -fields["drn_outflow"],
        "RIV": -fields["riv_outflow"],
        "WEL": well,
        "EVT": np.zeros_like(recharge) if evapotranspiration is None else -evapotranspiration,
        "RCH": recharge,
        "STORAGE": -storage,
    }
    budgets = {}
    for kind, rate in terms.items():
        native = native_terms[kind]
        incoming = stable_sum(values=np.maximum(rate, 0.)) * factor
        outgoing = stable_sum(values=np.maximum(-rate, 0.)) * factor
        reference_in = stable_sum(values=np.maximum(native, 0.)) * factor
        reference_out = stable_sum(values=np.maximum(-native, 0.)) * factor
        gate = comparison_gate(actual=np.array([incoming, outgoing]),
            expected=np.array([reference_in, reference_out]),
            atol=budget_atol_m3 + budget_rtol * (reference_in + reference_out))
        budgets[kind] = dict(darcywarp_in=incoming, darcywarp_out=outgoing,
            native_in=reference_in, native_out=reference_out, gate=gate,
            error=describe(values=(rate - native)[case.active != 0] * factor))
    native_balance = sum(native_terms.values()) - face_divergence(reference=reference, flux=native_flux)
    darcywarp_balance = sum(terms.values()) - divergence
    return dict(packages=budgets, face_error=describe(values=(fields["flux"]-native_flux)*factor),
        native_local_flow_rms=stable_rms(values=native_balance[reference.free])*factor,
        darcywarp_local_flow_rms=stable_rms(values=darcywarp_balance[reference.free])*factor,
        native_absolute_imbalance=stable_sum(values=np.abs(native_balance[reference.free]))*factor,
        darcywarp_absolute_imbalance=stable_sum(values=np.abs(darcywarp_balance[reference.free]))*factor,
        native_signed_imbalance=stable_sum(values=native_balance[case.active != 0])*factor,
        darcywarp_signed_imbalance=stable_sum(values=darcywarp_balance[case.active != 0])*factor,
        passed=all(row["gate"]["passed"] for row in budgets.values()))


def observation_cells(*, active):
    """Select reproducible representative interior hydrograph cells.

    :param active: Boolean mask of active cells in user-grid order.
    """
    cells = np.flatnonzero(active)
    if not cells.size:
        return np.empty(0, dtype=np.int64)
    return np.unique(cells[np.linspace(0, cells.size-1, num=5, dtype=int)])


def native_iterations(*, path):
    """Sum inner iterations and count outer iterations at each native step.

    :param path: MF6 IMS CSV_OUTER_OUTPUT file.
    """
    records = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["kstp"]), int(row["kper"]))
            record = records.setdefault(key, dict(outer=0, inner=0))
            record["outer"] = max(record["outer"], int(row["nouter"]))
            record["inner"] += int(row["inner_iterations"])
    return records


def qualify_transient(*, archive, target, metres_per_unit, head_gate_m,
                      head_rms_gate_m, budget_rtol, budget_atol_m3):
    """Audit each saved step from original stresses, storage and face laws.

    :param archive: Original compatible input workspace.
    :param target: Case output directory holding native and DarcyWarp runs.
    :param metres_per_unit: Physical length conversion for reporting.
    :param head_gate_m: Maximum absolute head difference in metres.
    :param head_rms_gate_m: RMS head difference in metres.
    :param budget_rtol: Relative gross budget comparison tolerance.
    :param budget_atol_m3: Absolute gross budget comparison tolerance.
    """
    import flopy
    from flopy.mf6.utils.binarygrid_util import MfGrdFile
    from DARCY_WARP_PACKAGE.solvers.npf662_3d import case_from_model
    from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Reference
    from DARCY_WARP_PACKAGE.validation.npf662_transient_reference import (
        NPF662TransientReference, storage_previous_heads,
    )
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    started = perf_counter()
    simulation = load_mf6_workspace(directory=archive)
    model = import_simulation(simulation=simulation)
    schedules = _schedules(model=model)
    native = target / "mf6"
    darcywarp = target / "darcywarp"
    report = json.loads((darcywarp / "darcywarp_report.json").read_text())
    steps = report["steps"]
    iteration_counts = native_iterations(path=native / "reference_outer.csv")
    native_receipt = json.loads((native / "native_run.json").read_text())
    native_timings = {(row["kstp"], row["kper"]): row
                      for row in native_receipt.get("timestep_wall_seconds", [])}
    relative_tolerance = report["resolved_solver_controls"]["npf_final_relative_tolerance"]
    expected_times = np.cumsum([dt for unused, lengths in model.periods for dt in lengths])
    if len(steps) != expected_times.size:
        raise ValueError("An accepted DarcyWarp state is missing from the original schedule")
    grid = MfGrdFile(next(native.rglob("*.grb")))
    shape = model.shape
    nz, ny, nx = shape
    spatial_max = np.zeros(shape)
    previous = model.initial
    native_previous = model.initial
    cells = observation_cells(active=model.active)
    observed = [list(map(int, np.unravel_index(index, shape))) for index in cells]
    observations = []
    records = []
    cumulative_native = 0.
    cumulative_darcywarp = 0.
    volume_native = 0.
    volume_darcywarp = 0.
    positions = None
    preceding_period = None
    preceding_time = 0.
    previous_forcing = None
    previous_ghb = False
    with (flopy.utils.HeadFile(native / "reference.hds", precision="double") as native_heads,
          flopy.utils.HeadFile(darcywarp / "darcywarp.hds", precision="double") as warp_heads,
          flopy.utils.CellBudgetFile(native / "reference.cbc", precision="double") as native_budget,
          WarpDarcySolver3D(nx=nx, ny=ny, nz=nz, dx=model.dx, dy=model.dy, device="cpu",
                            formulation="mf6_6_6_2_npf", implementation="fast", solver="kcycle") as solver):
        from DARCY_WARP_PACKAGE.validation.time_grid import same_step_times
        for label, history in (("MF6", native_heads), ("DarcyWarp", warp_heads), ("MF6 budget", native_budget)):
            if not same_step_times(saved=history.get_times(), expected=expected_times):
                raise ValueError(f"{label} output times differ from the prescribed TDIS sequence")
        for step in steps:
            index = (step["kstp"]-1, step["kper"]-1)
            time = step["totim"]
            head = warp_heads.get_data(kstpkper=index)
            native_head = native_heads.get_data(kstpkper=index)
            new_period = index[1] != preceding_period
            if new_period or model.time_series:
                forcing = _stress_period(model=model, schedules=schedules, kper=index[1],
                                         time_window=(preceding_time, time))
                if new_period:
                    solver.build_from_layers(z_interfaces=model.interfaces, kx_field=model.kx, ky_field=model.ky,
                        kz_field=model.kz, active=model.active, initial_head=model.initial, **forcing)
                    previous_ghb = forcing['ghb_conductance'] is not None
                else:
                    previous_ghb = _update_forcing(solver=solver, forcing=forcing,
                                                   previous=previous_forcing, previous_ghb=previous_ghb)
                previous_forcing = forcing
                case = case_from_model(model=solver, top=0., cell_type=model.cell_type)
                preceding_period = index[1]
            preceding_time = time
            if step["transient"]:
                reference = NPF662TransientReference(case=case, previous=previous, dt=step["dt"],
                                                     ss=model.ss, sy=model.sy)
            else:
                reference = NPF662Reference(case=case)
            checks, fields = reference.evaluate(head=head, relative_tolerance=relative_tolerance)
            if positions is None:
                positions = face_budget_index(grid=grid, active=model.active, reference=reference)
            native_terms, face, entry_counts = step_native_budget(budget=native_budget, key=index, shape=shape)
            flows = step_flow_metrics(reference=reference, fields=fields, native_terms=native_terms,
                native_flux=-face[positions[0]], forcing=forcing, metres_per_unit=metres_per_unit,
                budget_rtol=budget_rtol, budget_atol_m3=budget_atol_m3)
            if step["transient"] and not np.any(invalid_head_values(head=native_head)[model.active]):
                reference.previous = storage_previous_heads(case=case, previous=native_previous,
                                                             ss=model.ss, sy=model.sy)
                native_accumulation, unused = reference.storage(head=native_head)
                storage_error = (native_terms["STORAGE"] + native_accumulation)[reference.free]
                flows["native_storage_recomputed_error"] = describe(values=storage_error * metres_per_unit**3)
            cumulative_native += flows["native_signed_imbalance"] * step["dt"]
            cumulative_darcywarp += flows["darcywarp_signed_imbalance"] * step["dt"]
            native_throughput = sum(row["native_in"] + row["native_out"]
                                    for row in flows["packages"].values())
            darcywarp_throughput = sum(row["darcywarp_in"] + row["darcywarp_out"]
                                      for row in flows["packages"].values())
            volume_native += native_throughput * step["dt"]
            volume_darcywarp += darcywarp_throughput * step["dt"]
            native_global = abs(flows["native_signed_imbalance"])
            darcywarp_global = abs(flows["darcywarp_signed_imbalance"])
            global_passed = bool(
                native_global <= budget_atol_m3 + budget_rtol * native_throughput
                and darcywarp_global <= budget_atol_m3 + budget_rtol * darcywarp_throughput)
            accuracy = head_step_metrics(initial=model.initial, previous=previous,
                native_previous=native_previous, head=head, native=native_head,
                case=case, metres_per_unit=metres_per_unit, head_gate_m=head_gate_m,
                head_rms_gate_m=head_rms_gate_m, spatial_max=spatial_max)
            row = dict(kstp=step["kstp"], kper=step["kper"], time=time, dt=step["dt"],
                transient=step["transient"], accuracy=accuracy, flows=flows,
                physical_acceptance=checks["independent_accepted"],
                local_balance_valid=checks["local_balance_valid"],
                relative_cell_imbalance=checks["relative_cell_imbalance"],
                acceptance_head_residual_rms=checks["acceptance_head_residual_rms"],
                native_face_reciprocity_max=float(np.max(np.abs(face[positions[0]]+face[positions[1]]), initial=0.)),
                native_boundary_entries=entry_counts, native_cumulative_residual_m3=cumulative_native,
                darcywarp_cumulative_residual_m3=cumulative_darcywarp,
                native_throughput=native_throughput, darcywarp_throughput=darcywarp_throughput,
                global_balance_passed=global_passed, native_iterations=iteration_counts[(step["kstp"], step["kper"])],
                native_numerical_timing=native_timings.get((step["kstp"], step["kper"])),
                outer_iterations=step["outer_iterations"], krylov_iterations=step["krylov_iterations"],
                numerical_solution_seconds=step["numerical_solution_seconds"],
                passed=bool(accuracy["passed"] and flows["passed"] and global_passed
                            and checks["independent_accepted"]))
            records.append(row)
            observations.append(dict(time=time, darcywarp_head_m=(head.ravel()[cells]*metres_per_unit).tolist(),
                                     native_head_m=(native_head.ravel()[cells]*metres_per_unit).tolist()))
            previous = head
            native_previous = native_head
    cumulative_passed = (abs(cumulative_native) <= budget_atol_m3 * expected_times[-1] + budget_rtol * volume_native
                         and abs(cumulative_darcywarp) <= budget_atol_m3 * expected_times[-1] + budget_rtol * volume_darcywarp)
    result = dict(passed=bool(cumulative_passed and all(row["passed"] for row in records)), steps=records,
                  timestep_count=len(records), observed_cells_zero_based=observed,
                  cumulative_balance_passed=bool(cumulative_passed),
                  native_cumulative_throughput_m3=volume_native,
                  darcywarp_cumulative_throughput_m3=volume_darcywarp,
                  initial_observed_head_m=(model.initial.ravel()[cells]*metres_per_unit).tolist(),
                  observations=observations, elapsed_seconds=perf_counter()-started)
    (target / "qualification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.save(target / "max_head_difference_m.npy", np.where(model.active, spatial_max, np.nan))
    return result


def plot_case(*, directory, audit):
    """Plot representative heads, drawdown, cumulative balance and the max map.

    :param directory: External model output directory.
    :param audit: Completed independent time-series qualification result.
    """
    import matplotlib.pyplot as plt

    times = np.array([row["time"] for row in audit["observations"]])
    native = np.asarray([row["native_head_m"] for row in audit["observations"]])
    darcywarp = np.asarray([row["darcywarp_head_m"] for row in audit["observations"]])
    initial = np.asarray(audit["initial_observed_head_m"])
    fig, axes = plt.subplots(nrows=2, sharex=True, figsize=(8, 6), layout="constrained")
    for column, cell in enumerate(audit["observed_cells_zero_based"]):
        line, = axes[0].plot(times, darcywarp[:, column], label=str(tuple(cell)))
        colour = line.get_color()
        axes[0].plot(times, native[:, column], "--", color=colour)
        axes[1].plot(times, initial[column]-darcywarp[:, column], color=colour)
        axes[1].plot(times, initial[column]-native[:, column], "--", color=colour)
    axes[0].set(ylabel="Head (m)", title="DarcyWarp solid, MF6 dashed")
    axes[0].legend(title="Zero-based (layer, row, column)")
    axes[1].set(xlabel="Simulation time (model units)", ylabel="Drawdown (m)")
    fig.savefig(directory / "head_and_drawdown.png", dpi=150)
    plt.close(fig)

    maximum = np.load(directory / "max_head_difference_m.npy")
    columns = np.ma.masked_invalid(maximum).max(axis=0)
    fig, axis = plt.subplots(layout="constrained")
    image = axis.imshow(columns * 1000.)
    axis.set(xlabel="Column", ylabel="Row", title="Maximum head difference over timesteps and layers")
    fig.colorbar(image, ax=axis, label="Absolute head difference (mm)")
    fig.savefig(directory / "max_head_difference.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(layout="constrained")
    for label, key in (("DarcyWarp", "darcywarp_cumulative_residual_m3"),
                       ("MF6", "native_cumulative_residual_m3")):
        axis.plot(times, [row[key] for row in audit["steps"]], label=label)
    axis.set(xlabel="Simulation time (model units)", ylabel="Cumulative signed residual (m³)")
    axis.legend()
    fig.savefig(directory / "cumulative_water_balance.png", dpi=150)
    plt.close(fig)


def report_corpus(*, output, records, selected):
    """Summarise completed steps, retain failures, and plot measured scaling.

    :param output: External benchmark output directory.
    :param records: Inventory of the original model inputs.
    :param selected: Optional set of full case identifiers.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for record in records:
        name = record["case"]
        if selected and name not in selected:
            continue
        target = output / "cases" / name
        qualification = target / "qualification.json"
        row = dict(case=name, status="pending" if record["compatible"] else "incompatible",
                   details="; ".join(record["incompatibilities"]))
        rows.append(row)
        for phase in ("reference", "darcywarp", "qualify"):
            failure = target / f"{phase}_failure.json"
            if failure.is_file():
                row.update(status="failed", details=json.loads(failure.read_text())["error"])
        if not qualification.is_file():
            continue
        audit = json.loads(qualification.read_text())
        native = json.loads((target / "mf6" / "native_run.json").read_text())
        darcywarp = json.loads((target / "darcywarp" / "elapsed.json").read_text())
        steps = audit["steps"]
        model = record["models"][0]
        time_per_year = {"days": 365.25, "seconds": 365.25 * 86400., "minutes": 365.25 * 1440.,
                         "hours": 365.25 * 24., "years": 1.}.get(model["time_units"].lower())
        native_numerical = native["profile"].get("numerical_solution_wall_seconds")
        dw_numerical = darcywarp["numerical_solution_seconds"]
        timings = [step["native_numerical_timing"] for step in steps
                   if step["transient"] and step.get("native_numerical_timing") is not None]
        runtimes = [row["preparation_seconds"] + row["iteration_seconds"] for row in timings]
        row.update(status="passed" if audit["passed"] else "failed", active_cells=model["active_cells"],
            timesteps=len(steps), max_head_error_m=max(step["accuracy"]["head_m"]["max_abs"] for step in steps),
            max_step_head_rmse_m=max(step["accuracy"]["head_m"]["rms"] for step in steps),
            failing_steps=sum(not step["passed"] for step in steps),
            head_or_dry_state_failures=sum(not step["accuracy"]["passed"] for step in steps),
            gross_package_budget_failures=sum(not step["flows"]["passed"] for step in steps),
            local_physical_acceptance_failures=sum(not step["physical_acceptance"] for step in steps),
            global_water_balance_failures=sum(not step["global_balance_passed"] for step in steps),
            max_drying_disagreements=max(step["accuracy"]["drying_disagreements"] for step in steps),
            max_raw_drying_disagreements=max(step["accuracy"]["raw_drying_disagreements"] for step in steps),
            max_relative_imbalance=max(step["relative_cell_imbalance"] for step in steps),
            darcywarp_cumulative_balance_m3=steps[-1]["darcywarp_cumulative_residual_m3"],
            native_cumulative_balance_m3=steps[-1]["native_cumulative_residual_m3"],
            darcywarp_numerical_seconds=dw_numerical, native_measured_numerical_seconds=native_numerical,
            native_over_darcywarp_scope_ratio=None if native_numerical is None else native_numerical / dw_numerical,
            darcywarp_simulated_years_per_wall_second=None if time_per_year is None
                else model["duration"] / time_per_year / dw_numerical,
            darcywarp_wall_seconds=darcywarp["wall_seconds"], native_wall_seconds=native["seconds"],
            native_setup_seconds=native["profile"].get("numerical_setup_wall_seconds"),
            native_iteration_seconds=native["profile"].get("nonlinear_iteration_wall_seconds"),
            native_output_seconds=native["profile"].get("output_wall_seconds"),
            native_timestep_mean_seconds=float(np.mean(runtimes)) if runtimes else None,
            native_timestep_median_seconds=float(np.median(runtimes)) if runtimes else None,
            native_timestep_percentile_seconds=dict(zip((5, 25, 50, 75, 95),
                np.percentile(runtimes, (5, 25, 50, 75, 95)).tolist(), strict=True)) if runtimes else None,
            native_outer_iterations=sum(step["native_iterations"]["outer"] for step in steps),
            native_inner_iterations=sum(step["native_iterations"]["inner"] for step in steps),
            native_peak_rss_mib=native.get("child_process_peak_rss_mib"))
        for key in ("device", "initial_solver_setup_seconds", "timestep_mean_seconds",
                    "timestep_median_seconds", "timestep_percentile_seconds", "hierarchy_rebuilds",
                    "hierarchy_setup_seconds", "workspace_reuse_steps", "outer_iterations",
                    "hierarchy_coefficient_refreshes", "hierarchy_graph_captures", "hierarchy_graph_replays",
                    "krylov_iterations", "model_construction_seconds", "output_seconds",
                    "warp_pool_peak_mib", "python_process_peak_rss_mib"):
            row[f"darcywarp_{key}"] = darcywarp.get(key)
        plot_case(directory=target, audit=audit)
    cuda = [row for row in rows if (row.get("darcywarp_device") or "").startswith("cuda")
            and row["status"] == "passed"]
    paired = [row for row in cuda if row["native_measured_numerical_seconds"] is not None]
    for filename, source, x, y, xlabel, ylabel in (
        ("runtime_comparison.png", paired, "native_measured_numerical_seconds", "darcywarp_numerical_seconds",
         "MF6 measured numerical wall time (s)", "DarcyWarp numerical wall time (s)"),
        ("time_ratio_by_cells.png", paired, "active_cells", "native_over_darcywarp_scope_ratio",
         "Active cells", "Measured MF6 / DarcyWarp time ratio"),
        ("time_ratio_by_steps.png", paired, "timesteps", "native_over_darcywarp_scope_ratio",
         "Timesteps", "Measured MF6 / DarcyWarp time ratio"),
        ("gpu_memory_scaling.png", cuda, "active_cells", "darcywarp_warp_pool_peak_mib",
         "Active cells", "Warp device pool peak (MiB)"),
    ):
        points = [(row[x], row[y]) for row in source if row.get(x) and row.get(y)]
        if points:
            fig, axis = plt.subplots(layout="constrained")
            axis.scatter(*zip(*points, strict=True))
            axis.set(xscale="log", yscale="log", xlabel=xlabel, ylabel=ylabel)
            fig.savefig(output / filename, dpi=150)
            plt.close(fig)
    (output / "results.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    processor = next((line.split(":", 1)[1].strip()
                      for line in Path("/proc/cpuinfo").read_text().splitlines()
                      if line.startswith("model name")), None)
    hardware = dict(logical_cpus=os.cpu_count(), processor=processor,
                    installed_memory_bytes=os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    if shutil.which("nvidia-smi") is not None:
        result = subprocess.run(args=["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                     "--format=csv,noheader"],
                                capture_output=True, check=False, text=True)
        if result.returncode == 0:
            hardware["nvidia_devices"] = result.stdout.splitlines()
    (output / "hardware.json").write_text(json.dumps(hardware, indent=2) + "\n")
    return rows


def shift_period_blocks(*, path, skipped):
    """Move authored period blocks onto the post-steady time grid.

    :param path: Copied MF6 boundary, STO or OC package file.
    :param skipped: Number of leading steady periods omitted from the experiment.
    """
    text = path.read_text()
    expression = re.compile(
        r"(?ims)^([ \t]*BEGIN[ \t]+PERIOD[ \t]+)(\d+)([^\n]*\n)(.*?)(^[ \t]*END[ \t]+PERIOD\b)[^\n]*\n?")
    blocks = list(expression.finditer(text))
    if not blocks:
        return
    retained = [block for block in blocks if int(block[2]) > skipped]
    preceding = [block for block in blocks if int(block[2]) <= skipped]
    if preceding and (not retained or int(retained[0][2]) > skipped+1):
        retained.insert(0, preceding[-1])
    contents = [text[:blocks[0].start()]]
    for block in retained:
        period = max(1, int(block[2])-skipped)
        contents.append(f"{block[1]}{period}{block[3]}{block[4]}{block[5]}\n\n")
    contents.append(text[blocks[-1].end():])
    path.write_text("".join(contents))


def assert_retained_equations(*, directory, original, initial, skipped):
    """Require exact original stresses, geometry, time grid and shared heads.

    :param directory: Prepared transient-start input workspace.
    :param original: Imported original model.
    :param initial: Identical initial head field for the two solvers.
    :param skipped: Number of leading steady periods omitted.
    """
    staged = import_simulation(simulation=load_mf6_workspace(directory=directory))
    for field in ("active", "interfaces", "kx", "ky", "kz", "ss", "sy", "cell_type", "dx", "dy"):
        np.testing.assert_array_equal(getattr(staged, field), getattr(original, field), err_msg=field)
    np.testing.assert_array_equal(staged.initial[staged.active], initial[staged.active])
    if staged.newton_under_relaxation != original.newton_under_relaxation:
        raise ValueError("The staged workspace changed Newton under-relaxation")
    old = _schedules(model=original)
    new = _schedules(model=staged)
    for period, (actual_time, original_time) in enumerate(
            zip(staged.periods, original.periods[skipped:], strict=True)):
        np.testing.assert_array_equal(actual_time[1], original_time[1])
        if actual_time[0] != original_time[0]:
            raise ValueError("The staged workspace changed a steady/transient period flag")
        expected = _stress_period(model=original, schedules=old, kper=period+skipped)
        actual = _stress_period(model=staged, schedules=new, kper=period)
        for name, value in expected.items():
            if isinstance(value, (list, tuple)):
                if actual[name] != value:
                    raise ValueError(f"{name} entries changed in staged period {period+1}")
            else:
                np.testing.assert_array_equal(actual[name], value, err_msg=f"period {period+1} {name}")


def stage_shared_start(*, archive, output, heads):
    """Use the completed native steady endpoint as both transient initial states.

    :param archive: Original complete MF6 input directory.
    :param output: Unused destination for the matched transient inputs.
    :param heads: Native HEAD file at all timesteps of the original simulation.
    """
    import flopy

    receipt = output / "shared_initial_state.json"
    if receipt.is_file():
        return json.loads(receipt.read_text())
    simulation = load_mf6_workspace(directory=archive)
    original = import_simulation(simulation=simulation)
    skipped = next(index for index, (transient, unused) in enumerate(original.periods) if transient)
    if skipped == 0:
        raise ValueError("This workspace already starts transient from its supplied initial heads")
    last_step = len(original.periods[skipped-1][1]) - 1
    initial = simulation.get_model().get_package("ic").strt.array.copy()
    with flopy.utils.HeadFile(heads, precision="double") as reader:
        steady = reader.get_data(kstpkper=(last_step, skipped-1))
    initial[original.active] = steady[original.active]
    if np.any(invalid_head_values(head=initial)[original.active]):
        raise ValueError("The common start contains an invalid active head")
    shutil.copytree(src=archive, dst=output)
    groups, unused = groundwater_namefiles(workspace=output)
    unused, namefile, packages = groups[0]
    for kind, filename, *unused in packages:
        path = namefile.parent / filename
        if kind.upper() == "IC6":
            field = path.parent / "shared_initial_heads.txt"
            np.savetxt(field, initial.reshape(-1, initial.shape[-1]), fmt="%.17g")
            header = path.read_text()
            begin = re.search(r"(?im)^[ \t]*begin[ \t]+griddata\b", header)
            path.write_text(header[:begin.start()] + "\nBEGIN GRIDDATA\n  STRT\n"
                            f"    OPEN/CLOSE {field.name} FACTOR 1\nEND GRIDDATA\n")
        elif kind.upper() in {"STO6", "OC6", "CHD6", "GHB6", "WEL6", "RCH6", "RCHA6", "DRN6", "RIV6", "EVT6", "EVTA6"}:
            shift_period_blocks(path=path, skipped=skipped)
    timing = namefile_records(path=output / "mfsim.nam", block="TIMING")
    tdis = output / timing[0][1]
    remaining = simulation.get_package("tdis").perioddata.get_data()[skipped:]
    set_mf6_keywords(path=tdis, block="DIMENSIONS", entries={"NPER": len(remaining)})
    periods = "\n".join(f"  {float(length):.17g} {int(steps)} {float(multiplier):.17g}"
                        for length, steps, multiplier in remaining)
    text = tdis.read_text()
    block = re.compile(r"(?ims)^[ \t]*BEGIN[ \t]+PERIODDATA[^\n]*\n.*?^[ \t]*END[ \t]+PERIODDATA[^\n]*")
    text, count = block.subn(repl="BEGIN PERIODDATA\n"+periods+"\nEND PERIODDATA", string=text)
    if count != 1:
        raise ValueError("Expected one original TDIS period data block")
    tdis.write_text(text)
    assert_retained_equations(directory=output, original=original, initial=initial, skipped=skipped)
    result = dict(workspace=str(output), original=str(archive), native_heads=str(heads),
                  removed_steady_periods=skipped,
                  time_offset=sum(float(duration) for unused, lengths in original.periods[:skipped]
                                  for duration in lengths))
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    return result


def run_phase(*, phase, record, args):
    """Execute one benchmark stage for a validated inventory record.

    :param phase: Reference generation, DarcyWarp solve, or qualification.
    :param record: Compatible original-workspace inventory entry.
    :param args: Explicit run settings from the executable entry point.
    """
    archive = Path(record["workspace"])
    target = args.output / "cases" / record["case"]
    if phase == "stage-shared-start":
        return stage_shared_start(archive=archive, output=target / "shared_start_inputs",
                                  heads=target / "mf6" / "reference.hds")
    factor = metres_per_model_length(units=record["models"][0]["length_units"],
                                     unspecified_length_m=args.unspecified_length_m)
    if phase == "reference":
        return reference_run(archive=archive, output=target / "mf6",
            executable=args.executable.resolve(), units_per_metre=1. / factor,
            outer_m=args.reference_outer_m, inner_m=args.reference_inner_m,
            residual_m3_per_unit_time=args.reference_flow_m3,
            original_numerics=args.original_mf6_numerics)
    if phase == "darcywarp":
        return darcywarp_run(archive=archive, output=target / "darcywarp",
                            device=args.device, precision=args.precision)
    return qualify_transient(archive=archive, target=target, metres_per_unit=factor,
        head_gate_m=args.head_gate_m, head_rms_gate_m=args.head_rms_gate_m,
        budget_rtol=args.budget_relative, budget_atol_m3=args.budget_absolute_m3)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("inventory", "reference", "darcywarp", "qualify",
                                          "stage-shared-start", "report", "all"))
    parser.add_argument("--source", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--executable", type=Path, default=Path("/bin/modflow/mf6"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", default="mixed_fast")
    parser.add_argument("--unspecified-length-m", type=float, default=1.)
    parser.add_argument("--reference-outer-m", type=float, default=1.e-8)
    parser.add_argument("--reference-inner-m", type=float, default=1.e-9)
    parser.add_argument("--reference-flow-m3", type=float, default=1.e-7)
    parser.add_argument("--original-mf6-numerics", action="store_true",
                        help="Preserve the archived MF6 numerical settings in the all-step reference.")
    parser.add_argument("--head-gate-m", type=float, default=.005)
    parser.add_argument("--head-rms-gate-m", type=float, default=.0001)
    parser.add_argument("--budget-relative", type=float, default=.001)
    parser.add_argument("--budget-absolute-m3", type=float, default=1.e-6)
    args = parser.parse_args()
    sources = {}
    for setting in args.source:
        label, separator, path = setting.partition("=")
        if not separator or not label or not path or label in sources:
            parser.error(f"Expected a unique LABEL=PATH source, got {setting!r}")
        sources[label] = Path(path).resolve()
    inventory = args.output / "inventory.json"
    if args.phase == "inventory" or not inventory.is_file():
        records = inventory_corpus(sources=sources, selected=set())
        write_inventory(output=args.output, records=records)
    else:
        records = json.loads(inventory.read_text())
    selected = set(args.case)
    unknown = selected - {record["case"] for record in records}
    if unknown:
        parser.error(f"Unknown transient cases: {sorted(unknown)}")
    print(f"{len(records)} transient workspaces, {sum(row['compatible'] for row in records)} compatible")
    if args.phase == "report":
        rows = report_corpus(output=args.output, records=records, selected=selected)
        print(f"{sum(row['status'] == 'passed' for row in rows)} qualified")
    failed = False
    for record in records:
        if args.phase in {"inventory", "report"} or (selected and record["case"] not in selected):
            continue
        if not record["compatible"]:
            if selected:
                print(record["case"], "incompatible", record["incompatibilities"], flush=True)
                failed = True
            continue
        if args.phase == "stage-shared-start" and 1 in record["models"][0]["transient_periods"]:
            print(record["case"], "already starts from a common transient IC", flush=True)
            continue
        phases = ("reference", "darcywarp", "qualify") if args.phase == "all" else (args.phase,)
        for phase in phases:
            try:
                result = run_phase(phase=phase, record=record, args=args)
            except (ValueError, RuntimeError, OSError, KeyError) as error:
                target = args.output / "cases" / record["case"]
                target.mkdir(parents=True, exist_ok=True)
                failure = target / f"{phase}_failure.json"
                if not failure.exists():
                    failure.write_text(json.dumps(dict(error=str(error)), indent=2) + "\n")
                print(record["case"], phase, str(error), flush=True)
                failed = True
                break
            if phase == "qualify":
                print(record["case"], phase, result["passed"], result["timestep_count"], flush=True)
                failed |= not result["passed"]
            elif phase == "stage-shared-start":
                print(record["case"], phase, result["workspace"], flush=True)
            else:
                seconds = result["seconds"] if phase == "reference" else result["wall_seconds"]
                print(record["case"], phase, "elapsed seconds", seconds, flush=True)
    if args.phase == "all":
        rows = report_corpus(output=args.output, records=records, selected=selected)
        print(f"{sum(row['status'] == 'passed' for row in rows)} qualified")
    raise SystemExit(int(failed))
