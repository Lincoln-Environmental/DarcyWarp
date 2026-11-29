"""Run the DEM-start USGS ensemble in isolated timing and qualification phases."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import file_digest
import json
import os
from pathlib import Path
from queue import Empty, Queue
from resource import RUSAGE_SELF, getrusage
from statistics import geometric_mean, median
import subprocess
from threading import Event, Thread
from time import perf_counter

import numpy as np

from working_tests.benchmark_regional_mf6 import audit, prepare_native_workspace, run_native_workspace
from working_tests.benchmark_usgs_remaining import consolidate, sample_gpu_memory


def write_record(*, path, record):
    """Persist a completed stage without overwriting an earlier measurement."""
    with path.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def dem_cases(*, manifest, inputs):
    """Resolve the 74 paired DEM inputs and require their original head receipts."""
    inventory = json.loads(manifest.read_text())
    names = inventory["cases"]
    if len(names) != 74 or len(set(names)) != 74:
        raise ValueError("The DEM inventory must contain 74 distinct models")
    archives = [inputs / model for model in names]
    for archive in archives:
        if not (archive / "dem_start.json").is_file():
            raise FileNotFoundError(archive / "dem_start.json")
    return archives


def tight_reference_roots(*, previous):
    """Recover the tight workspaces already used for the DEM qualification."""
    roots = set()
    cached = previous / "darcywarp_qualification" / "tight_references"
    for receipt in cached.glob("*/tight_reference.json"):
        record = json.loads(receipt.read_text())
        if record.get("reused_reference"):
            roots.add(Path(record["reused_reference"]).resolve().parent)
    return [previous / "native_tight_from_dem_endpoint", *sorted(roots)]


def native_worker(*, pending, core, executable):
    """Run independent native models in order on a fixed logical CPU."""
    while True:
        try:
            directory = pending.get_nowait()
        except Empty:
            return
        try:
            run_native_workspace(directory=directory, executable=executable,
                                 ims_dvclose=None, profile=True, cpu_core=core)
        except (RuntimeError, ValueError) as error:
            write_record(path=directory / "native_failure.json", record=dict(failure=str(error)))
        print("Finished MF6", directory.name, "CPU", core, flush=True)


def native_ensemble(*, archives, output, cores, executable):
    """Stage files, then time the actual serial or parallel native workload."""
    executable = executable.resolve(strict=True)
    with executable.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    compiler = subprocess.check_output(args=[str(executable), "-c"], text=True).strip()
    output.mkdir(parents=True, exist_ok=False)
    pending = Queue()
    for archive in archives:
        directory = output / archive.name
        prepare_native_workspace(archive=archive, directory=directory,
                                 save_saturation=True, ims_dvclose=None, profile=True)
        pending.put(directory)
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=len(cores)) as pool:
        jobs = [pool.submit(native_worker, pending=pending, core=core, executable=executable)
                for core in cores]
        for job in jobs:
            job.result()
    seconds = perf_counter() - started
    solved = sum((output / archive.name / "native_run.json").is_file() for archive in archives)
    write_record(path=output / "ensemble.json", record=dict(cores=list(cores),
        executable=str(executable), compiler=compiler, executable_sha256=checksum,
        models=len(archives), solved=solved, wall_seconds=seconds, models_per_minute=60.*solved/seconds))


def darcywarp_ensemble(*, archives, output, device, cores):
    """Time sequential CUDA solves with independent audits in a separate phase."""
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

    output.mkdir(parents=True, exist_ok=False)
    os.sched_setaffinity(0, cores)
    revision = subprocess.check_output(args=["git", "rev-parse", "HEAD"], text=True).strip()
    ensemble_started = perf_counter()
    solved = 0
    for archive in archives:
        directory = output / archive.name
        gpu_samples = []
        stop = Event()
        monitor = Thread(target=sample_gpu_memory, kwargs=dict(stop=stop, samples=gpu_samples,
                         device_index=int(device.split(":")[1])), daemon=True)
        monitor.start()
        started = perf_counter()
        failure = ""
        try:
            report = run_mf6_model(model_directory=archive, output_directory=directory,
                                   device=device, precision="mixed_fast", verbose=False)
            multigrid = report["resolved_solver_controls"]["npf_kcycle_controls"]
            if multigrid["levels"] != 5 or not multigrid["use_cuda_graph"]:
                raise RuntimeError("Expected five K-cycle levels and CUDA graphs")
            solved += 1
        except RuntimeError as error:
            failure = str(error)
        finally:
            seconds = perf_counter() - started
            stop.set()
            monitor.join()
        directory.mkdir(parents=True, exist_ok=True)
        write_record(path=directory / "run.json", record=dict(seconds=seconds, failure=failure,
            peak_gpu_mib=max(gpu_samples, default=None), gpu_memory_samples=len(gpu_samples),
            process_cumulative_peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss))
        print("Finished DarcyWarp", archive.name, "seconds", seconds, failure, flush=True)
    seconds = perf_counter() - ensemble_started
    write_record(path=output / "ensemble.json", record=dict(device=device, cores=list(cores),
        revision=revision, cudss_threading_lib=os.getenv("CUDSS_THREADING_LIB"),
        omp_num_threads=os.getenv("OMP_NUM_THREADS"),
        models=len(archives), solved=solved, wall_seconds=seconds, models_per_minute=60.*solved/seconds))


def compare_tight(*, archive, output, references, tolerances):
    """Reassess head-only mismatches using completed tight MF6 references."""
    solution = json.loads((output / "solution.json").read_text())
    failing = {name for name, gate in solution["gates"].items() if not gate["passed"]}
    if not solution["cpu"]["independent_accepted"] or not failing or (
            failing - {"datum-aligned head maximum", "datum-aligned head RMS"}):
        return None
    for root in references:
        directory = root / archive.name
        receipt = directory / "native_run.json"
        if not receipt.is_file():
            continue
        native = json.loads(receipt.read_text())
        tolerance = native.get("ims_dvclose")
        if tolerance is None or tolerance > 1.e-6:
            continue
        tight = output.parent / "tight_references" / archive.name
        comparison = tight / "solution"
        comparison.mkdir(parents=True, exist_ok=False)
        (comparison / "darcywarp.hds").symlink_to((output / "darcywarp.hds").resolve())
        status = "passed"
        try:
            audit(archive=archive, directory=directory, output=comparison,
                  device="cpu", use_darcywarp_heads=True, write_maps=False, **tolerances)
        except RuntimeError as error:
            status = str(error)
        write_record(path=tight / "tight_reference.json", record=dict(native=native,
                     reused_reference=str(directory), stages=dict(solution=status)))
        return status
    return None


def qualify_case(*, archive, suite, native_root, references, tolerances, native_audits=None):
    """Read the measured phases and audit the completed numerical endpoints."""
    name = archive.name
    output = suite / "darcywarp_qualification" / name
    receipt = output / "case_status.json"
    if receipt.is_file():
        return json.loads(receipt.read_text())
    native = native_root / name
    dw = json.loads((output / "run.json").read_text())
    serial = suite / "native_serial" / name / "native_run.json"
    native_receipt = native / "native_run.json"
    result = dict(model=name, status="failed", failure=dw["failure"],
                  darcywarp_wall_seconds=dw["seconds"], peak_gpu_mib=dw.get("peak_gpu_mib"))
    if serial.is_file():
        result["native"] = json.loads(serial.read_text())
    if native_receipt.is_file():
        native_record = json.loads(native_receipt.read_text())
        result["native_reference_seconds"] = native_record["seconds"]
        result["native_reference_version"] = native_record["version"]
        result["native_reference"] = str(native)
        if native_root == suite / "native_parallel":
            result["native_parallel_seconds"] = native_record["seconds"]
            if "native" not in result:
                result["native"] = native_record
    started = perf_counter()
    try:
        if not native_receipt.is_file():
            raise RuntimeError(f"No completed native MF6 run for {name}")
        cached_audit = native_audits / name / "native_heads.json" if native_audits else None
        if cached_audit is not None and cached_audit.is_file() and json.loads(cached_audit.read_text())["gates_passed"]:
            target = output / "native_heads.json"
            if not target.is_file():
                target.symlink_to(cached_audit.resolve())
            result["native_audit"] = str(cached_audit)
        else:
            audit(archive=archive, directory=native, output=output, device="cpu",
                  write_maps=False, **tolerances)
        if not dw["failure"]:
            try:
                audit(archive=archive, directory=native, output=output, device="cpu",
                      use_darcywarp_heads=True, write_maps=False, **tolerances)
                result["status"] = "passed"
            except RuntimeError as error:
                result["failure"] = str(error)
                if compare_tight(archive=archive, output=output, references=references,
                                 tolerances=tolerances) == "passed":
                    result.update(status="passed", failure="")
    except (RuntimeError, FileNotFoundError) as error:
        result["failure"] = str(error)
    result["qualification_seconds"] = perf_counter() - started
    write_record(path=receipt, record=result)
    print("Qualified", name, result["status"], flush=True)
    return result


def report_ensemble(*, suite, results, percentiles):
    """Summarise paired wall times and measured ensemble throughput."""
    ensemble = {}
    phases = ("native_serial", "native_parallel", "darcywarp_qualification")
    for phase in phases:
        receipt = suite / phase / "ensemble.json"
        if receipt.is_file():
            ensemble[phase] = json.loads(receipt.read_text())
    cpu_info = {}
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        name, separator, value = line.partition(":")
        if separator and name.strip() == "model name":
            cpu_info["name"] = value.strip()
            break
    cpu_info["logical_cpus"] = os.cpu_count()
    cpu_info["host_memory_bytes"] = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    gpu = subprocess.run(
        args=["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
        check=True, text=True, capture_output=True).stdout.splitlines()
    report = dict(qualified=sum(row["status"] == "passed" for row in results),
                  ensemble=ensemble, cpu=cpu_info, gpu=gpu)
    for category in ("end_to_end", "numerical"):
        paired = [row[f"paired_{category}_speedup"] for row in results
                  if row[f"paired_{category}_speedup"]]
        if paired:
            report[f"paired_{category}"] = dict(count=len(paired), median=median(paired),
                geometric_mean=geometric_mean(paired),
                percentiles=dict(zip(percentiles, np.percentile(paired, percentiles).tolist(), strict=True)))
    if all(phase in ensemble for phase in phases):
        dw = ensemble["darcywarp_qualification"]
        if dw["models"] == dw["solved"] and all(
                ensemble[phase]["solved"] == dw["solved"] for phase in phases[:2]):
            report["ensemble_wall_speedup"] = {phase: ensemble[phase]["wall_seconds"]/dw["wall_seconds"]
                                               for phase in phases[:2]}
    write_record(path=suite / "ensemble_comparison.json", record=report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("native_serial", "native_parallel", "darcywarp_qualification", "audit"))
    parser.add_argument("suite", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--executable", type=Path, default=Path("/bin/modflow/mf6"))
    parser.add_argument("--native-reference", type=Path)
    parser.add_argument("--tight-root", type=Path, action="append", default=[])
    args = parser.parse_args()

    repository = Path(__file__).resolve().parents[1]
    previous = repository / "benchmark_results" / "usgs_full_suite_dem_cc3374b_01"
    inputs = args.inputs if args.inputs is not None else previous / "inputs"
    native_cores = tuple(range(10))
    darcywarp_cores = tuple(range(10, 24))
    device = "cuda:0"
    tolerances = dict(head_gate=0.005, head_rmse_gate=1.e-4, saturation_head_gate=0.1,
                      flow_atol=1.e-6, flow_rtol=1.e-10, budget_rtol=1.e-3)
    percentiles = (5, 25, 50, 75, 95)
    references = [*tight_reference_roots(previous=previous), *args.tight_root]
    archives = dem_cases(manifest=previous / "manifest.json", inputs=inputs)
    if args.phase in {"native_serial", "native_parallel"}:
        cores = native_cores[:1] if args.phase == "native_serial" else native_cores
        native_ensemble(archives=archives, output=args.suite / args.phase,
                        cores=cores, executable=args.executable)
    elif args.phase == "darcywarp_qualification":
        darcywarp_ensemble(archives=archives, output=args.suite / args.phase,
                           device=device, cores=darcywarp_cores)
    else:
        measured_native = args.suite / "native_parallel"
        native_root = args.native_reference
        if native_root is None:
            native_root = measured_native if (measured_native / "ensemble.json").is_file() else previous / "native"
        native_audits = None
        if (native_root.resolve() == (previous / "native").resolve()
                and inputs.resolve() == (previous / "inputs").resolve()):
            native_audits = previous / "darcywarp_qualification"
        os.sched_setaffinity(0, native_cores)
        with ProcessPoolExecutor(max_workers=len(native_cores)) as pool:
            jobs = [pool.submit(qualify_case, archive=archive, suite=args.suite,
                                native_root=native_root, references=references,
                                tolerances=tolerances, native_audits=native_audits)
                    for archive in archives]
            results = [job.result() for job in jobs]
        rows = consolidate(results=results, output=args.suite / "darcywarp_qualification")
        report_ensemble(suite=args.suite, results=rows, percentiles=percentiles)
