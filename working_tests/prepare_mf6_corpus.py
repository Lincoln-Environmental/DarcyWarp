"""Build persistent native model setups and record verified inputs for the MF6 corpus."""

from argparse import ArgumentParser
from contextlib import closing
from hashlib import file_digest, sha256
import json
from pathlib import Path
from shutil import copyfile
import sqlite3
from time import perf_counter
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np

from DARCY_WARP_PACKAGE.mf6_setup import _SetupValues, prepare_mf6_setup
from working_tests.benchmark_transient_mf6 import namefile_records


def digest(*, path):
    """Hash a file with bounded memory.

    :param path: Input file.
    :return: SHA-256 digest.
    """
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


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


def input_tree_digest(*, directory):
    """Hash the file names and contents of an immutable staged input tree.

    :param directory: Paired DEM or shared-start input folder.
    :return: SHA-256 identifier including every ordinary file.
    """
    fingerprint = sha256()
    for item in sorted(directory.rglob("*")):
        if item.is_file():
            fingerprint.update(item.relative_to(directory).as_posix().encode())
            fingerprint.update(b"\0")
            fingerprint.update(bytes.fromhex(digest(path=item)))
    return fingerprint.hexdigest()


def inventory_legacy_archive(*, root, archive, group):
    """Inventory archived MODFLOW namefiles without extracting their grids.

    :param root: Persistent corpus directory.
    :param archive: Local ZIP containing older namefiles.
    :param group: Collection identifier.
    :return: None.
    """
    identity = digest(path=archive)
    with ZipFile(archive) as packed:
        for name in sorted(packed.namelist()):
            if not name.lower().endswith(".nam"):
                continue
            packages = sorted(
                {
                    line.split()[0].upper()
                    for line in packed.read(name).decode().splitlines()
                    if line.strip() and not line.lstrip().startswith("#")
                }
            )
            if "BAS6" not in packages:
                continue
            key = f"{group}/{Path(name).parent.name}"
            write_record(
                path=root / "manifest" / f"{key}.json",
                data=dict(
                    case=key,
                    source=f"{archive}!/{name}",
                    source_identity=identity,
                    prepared=None,
                    declared_packages=packages,
                    status="unsupported",
                    reason="Legacy MODFLOW namefile with BAS6, UPW and NWT. The importer requires an MF6 GWF simulation.",
                ),
            )


def descriptors(*, root, project, group):
    """Resolve original sources, including the paired DEM initial conditions.

    :param root: External benchmark data root.
    :param project: Project containing archived USGS workspaces.
    :param group: Collection to inspect.
    :return: Iterable of case identifier, directory and source identity.
    """
    if group == "humboldt":
        source = project / "USGS_examples/model_tr"
        identity = digest(path=project / "USGS_examples/model.zip")
    elif group == "long-island":
        yield (
            group,
            project / "USGS_examples/model (2)/tr_LIRM",
            digest(path=project / "USGS_examples/longisland_model.zip"),
        )
        return
    elif group == "harney":
        source = root / "sources/harney"
        identity = digest(path=project / "USGS_examples/harney_basin.zip")
    elif group == "zell":
        source = project / "benchmark_results/usgs_full_suite_dem_cc3374b_01/inputs"
        identity = None
    else:
        paths = {
            "tests": (
                "modflow6-testmodels/mf6",
                "96a6d4fe015967972b051d311d34679224bc6d75",
            ),
            "large": (
                "modflow6-largetestmodels",
                "9984fd5a7f1a6f45b5a07eb6e7efc139e41ebb2e",
            ),
            "examples": (
                "official-examples",
                "cf40b4b900aa6ba19fbd108f0857b192ed90c8bed2a9ebdb7642565c1b9cc406",
            ),
            "shared": ("shared", None),
        }
        path, identity = paths[group]
        source = root / "sources" / path
    for manifest in sorted(source.rglob("mfsim.nam")):
        folder = manifest.parent
        if any(part.startswith(".") for part in folder.relative_to(source).parts):
            continue
        key = group + "/" + folder.relative_to(source).as_posix()
        if group == "zell":
            identity = json.loads((folder / "dem_start.json").read_text())[
                "initial_head_sha256"
            ]
        if group == "shared":
            identity = (
                digest(path=folder / "mfsim.nam")
                + ":"
                + digest(path=folder / "shared_initial_heads.txt")
            )
        yield key, folder, identity


def setup_metadata(*, path):
    """Check the compiled timestep count and read grid metadata without loading all fields.

    :param path: Prepared SQLite file.
    :return: Authored geometry, packages, timestep count and setup identity.
    """
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as database:
        meta = json.loads(database.execute("SELECT metadata FROM setup").fetchone()[0])
        active = _SetupValues(database=database).read(digest=meta["arrays"]["active"])
        steps = database.execute("SELECT count(*) FROM steps").fetchone()[0]
        if steps != sum(len(lengths) for _, lengths in meta["periods"]):
            raise ValueError("Incomplete prepared timestep schedule")
    return dict(
        setup_id=meta["id"],
        shape=meta["shape"],
        structured_cells=int(np.prod(meta["shape"])),
        active_cells=int(np.count_nonzero(active)),
        layers=meta["shape"][0],
        timesteps=steps,
        transient=any(transient for transient, _ in meta["periods"]),
        packages=sorted({p["package_type"] for p in meta["packages"]}),
        length_units=meta["length_units"],
    )


def compile_case(*, root, project, key, source, identity):
    """Compile or validate one model and keep a durable outcome.

    :param root: External benchmark root.
    :param project: Project containing the qualified Humboldt setup.
    :param key: Path-safe corpus identifier.
    :param source: Original workspace.
    :param identity: Source archive or DEM identifier.
    :return: Model receipt.
    """
    receipt = root / "manifest" / f"{key}.json"
    target = root / "prepared" / f"{key}.dw"
    outcome = dict(
        case=key, source=str(source), source_identity=identity, prepared=str(target)
    )
    if key.startswith(("zell/", "shared/")):
        outcome["input_tree_sha256"] = input_tree_digest(directory=source)
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if (
            previous.get("status") == "invalid_source"
            and previous.get("source_identity") == identity
        ):
            return previous
        if previous.get("source_identity") == identity and target.exists():
            checked = setup_metadata(path=target)
            if previous.get("setup_id") == checked["setup_id"]:
                fingerprint = outcome.get("input_tree_sha256")
                if fingerprint and previous.get("input_tree_sha256") not in (
                    None,
                    fingerprint,
                ):
                    raise ValueError(f"Prepared source contents changed for {key}")
                if fingerprint and "input_tree_sha256" not in previous:
                    previous["input_tree_sha256"] = fingerprint
                    write_record(path=receipt, data=previous)
                return previous
    already_prepared = target.exists()
    try:
        models = namefile_records(path=source / "mfsim.nam", block="MODELS")
        if len(models) != 1 or models[0][0].upper() != "GWF6":
            raise ValueError(
                "Requires one GWF model. Simulation declares "
                + ", ".join(row[0] for row in models)
            )
        packages = namefile_records(path=source / models[0][1], block="PACKAGES")
        outcome["declared_packages"] = sorted({row[0].upper() for row in packages})
        supported = {
            "DIS6",
            "IC6",
            "NPF6",
            "STO6",
            "CHD6",
            "GHB6",
            "WEL6",
            "HFB6",
            "RCH6",
            "RCHA6",
            "DRN6",
            "RIV6",
            "EVT6",
            "EVTA6",
            "SFR6",
            "SFRTAB6",
            "OC6",
            "OBS6",
            "TS6",
        }
        missing = sorted(set(outcome["declared_packages"]) - supported)
        if missing:
            raise ValueError("Unsupported packages: " + ", ".join(missing))
        target.parent.mkdir(parents=True, exist_ok=True)
        if key == "humboldt/tr_mf6_sim" and not already_prepared:
            copyfile(
                src=project / "benchmark_artifacts/humboldt_4997033/recompiled.dw",
                dst=target,
            )
            already_prepared = True
        if already_prepared and not receipt.exists():
            if key not in ("long-island", "humboldt/tr_mf6_sim"):
                raise ValueError("Existing setup has no source receipt")
        elif not already_prepared:
            outcome["compilation_seconds"] = prepare_mf6_setup(
                model_directory=source, setup_file=target
            )["compilation_seconds"]
        else:
            raise ValueError("Existing setup source identity differs from its manifest")
        outcome.update(
            setup_metadata(path=target), status="prepared", bytes=target.stat().st_size
        )
    except Exception as error:
        outcome.update(
            status="compile_failed",
            failure_type=type(error).__name__,
            reason=str(error),
        )
    write_record(path=receipt, data=outcome)
    return outcome


def run(*, root, project, group, only):
    """Publish each result immediately, then release model data between workspaces.

    :param root: Permanent benchmark root.
    :param project: Project root.
    :param group: Requested collection.
    :param only: Optional case selector.
    :return: None.
    """
    if group == "wake":
        inventory_legacy_archive(
            root=root, archive=project / "USGS_examples/wake_county.zip", group=group
        )
        return
    for key, source, identity in descriptors(root=root, project=project, group=group):
        if only is not None and key != only:
            continue
        started = perf_counter()
        print("Preparing", key, flush=True)
        outcome = compile_case(
            root=root, project=project, key=key, source=source, identity=identity
        )
        print(
            outcome["status"],
            key,
            round(perf_counter() - started, 2),
            outcome.get("reason", ""),
            flush=True,
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "group",
        choices=(
            "zell",
            "long-island",
            "humboldt",
            "tests",
            "large",
            "examples",
            "shared",
            "harney",
            "wake",
        ),
    )
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--only")
    args = parser.parse_args()
    run(
        root=args.root.resolve(),
        project=args.project.resolve(),
        group=args.group,
        only=args.only,
    )
