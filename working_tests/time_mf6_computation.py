"""Measure MF6 work on staged inputs with solver listings and convergence CSV disabled."""

from argparse import ArgumentParser
from pathlib import Path
import json
import shutil

from working_tests.benchmark_regional_mf6 import run_native_workspace
from working_tests.benchmark_transient_mf6 import (
    groundwater_namefiles,
    namefile_records,
    set_mf6_keywords,
)
from working_tests.prepare_mf6_corpus import digest, write_record
from working_tests.run_mf6_corpus_case import native_times


def run_case(*, root, case, core, authored=False):
    """Reuse qualification inputs and measure the original forcing with quiet IMS.

    :param root: Persistent campaign root.
    :param case: Compiled case manifest.
    :param core: Logical CPU affinity.
    :param authored: Preserve all original IMS numerical controls.
    :return: None.
    """
    key = case["case"]
    output_key = key + "-authored" if authored else key
    receipt = root / "measurements/compute" / f"{output_key}.json"
    if receipt.exists():
        return
    staged = root / "timing" / output_key
    original = Path(case["source"])
    reference = root / "native" / key
    executable = root / "sources/modflow6/bin/mf6-compute"
    outcome = dict(
        case=key, setup_id=case["setup_id"], executable_sha256=digest(path=executable)
    )
    try:
        staged.mkdir(parents=True)
        groups, count = groundwater_namefiles(workspace=original)
        if count != 1:
            raise ValueError("A single GWF solution is required")
        simulation_name = original / "mfsim.nam"
        ims = next(
            row[1]
            for row in namefile_records(path=simulation_name, block="SOLUTIONGROUP")
            if row[0].upper() == "IMS6"
        )
        oc = next(row[1] for row in groups[0][2] if row[0].upper() == "OC6")
        # Preserve source inputs while keeping every generated file inside the timing workspace.
        for item in original.iterdir():
            if item.name in {"mfsim.nam", Path(ims).name, Path(oc).name}:
                continue
            if item.suffix.lower() in {
                ".hds",
                ".cbb",
                ".cbc",
                ".lst",
                ".grb",
                ".csv",
                ".log",
                ".out",
                ".json",
            }:
                continue
            if item.is_dir():
                shutil.copytree(src=item, dst=staged / item.name)
            else:
                (staged / item.name).symlink_to(item)
        shutil.copyfile(src=simulation_name, dst=staged / "mfsim.nam")
        ims_source = (
            original / ims if authored or key.startswith("zell/") else reference / ims
        )
        shutil.copyfile(src=ims_source, dst=staged / ims)
        (staged / oc).write_text("BEGIN OPTIONS\nEND OPTIONS\n")
        set_mf6_keywords(
            path=staged / "mfsim.nam",
            block="OPTIONS",
            entries={"PROFILE_OPTION": "DETAIL"},
            remove=("CONTINUE",),
        )
        set_mf6_keywords(
            path=staged / ims,
            block="OPTIONS",
            entries={"PRINT_OPTION": "NONE"},
            remove=("CSV_OUTPUT", "CSV_OUTER_OUTPUT", "CSV_INNER_OUTPUT"),
        )
        result = run_native_workspace(
            directory=staged,
            executable=executable,
            ims_dvclose=None,
            profile=True,
            cpu_core=core,
        )
        clocks = native_times(listing=staged / "mfsim.lst")
        clocks["post_construction_seconds"] -= clocks["scopes"]["Read output control"]
        # SFR and HFB still read legacy period records outside the input data manager.
        uncertain = sorted(set(case["packages"]) & {"sfr", "hfb"})
        outcome.update(
            authored_ims=authored or key.startswith("zell/"),
            status="completed",
            quiet_wall_seconds=result["seconds"],
            **clocks,
            cpu=core,
            legacy_input_packages=uncertain,
            matched_scope=not uncertain,
        )
    except Exception as error:
        outcome.update(status="failed", reason=str(error))
    write_record(path=receipt, data=outcome)
    print(
        key,
        outcome["status"],
        outcome.get("post_construction_seconds"),
        outcome.get("reason", ""),
        flush=True,
    )


def run(*, root, keys, core, authored=False):
    """Execute the selected models in sequence on one CPU.

    :param root: External campaign root.
    :param keys: Case identifiers.
    :param core: Logical CPU.
    :param authored: Time the published IMS controls.
    :return: None.
    """
    for key in keys:
        manifest = root / "manifest" / f"{key}.json"
        case = json.loads(manifest.read_text())
        run_case(root=root, case=case, core=core, authored=authored)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--authored", action="store_true")
    parser.add_argument("--cpu", required=True, type=int)
    args = parser.parse_args()
    run(
        root=args.root.resolve(), keys=args.cases, core=args.cpu, authored=args.authored
    )
