"""Run the Hāwea assessment after the joint calibration in a fresh working copy."""

import argparse
from concurrent.futures import ThreadPoolExecutor

from assess_tangent import OUT, TAG, WORK, N
from joint import run
from joint_adjoint import CACHE


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    if not (CACHE / f"{TAG}_heads.npy").exists():
        raise FileNotFoundError("Run python joint.py calibrate first")
    if not (CACHE / f"{TAG}_fine_repeat.npz").exists():
        run("joint_fidelity", TAG, "repeat")
    if not (WORK / "tangent.npz").exists():
        run("assess_tangent")


def dispatch(jobs, workers):
    with ThreadPoolExecutor(workers) as pool:
        processes = [pool.submit(run, *args) for args in jobs]
        for task in processes:
            task.result()


def screening(workers):
    from assess_diagnostics import FINE
    from assess_fit import CASES
    from assess_impacts import SCALES, dry_period

    jobs = []
    dry = dry_period()
    for kind in ["later", dry, dry + "_fixed"]:
        for scale in SCALES:
            if not (WORK / f"{kind}_{scale}_response.npz").is_file():
                jobs.append(("assess_response", kind, scale))
    for scale in (100, 120):
        if not (WORK / f"later_{scale}_fine.npz").is_file():
            jobs.append(("assess_run", "later", scale / 100.0, "fine"))
    for case in CASES:
        if not (WORK / f"fit_{case}.npz").is_file():
            jobs.append(("assess_fit", case))
    dispatch(jobs, workers)
    jobs = [("assess_validate", "fd"), ("assess_validate", "centre")]
    jobs.extend(("assess_validate", "fit", k) for k in CASES)
    jobs.extend(
        ("assess_fit", "fine_" + k)
        for k in FINE
        if not (WORK / f"verify_{k}.npz").exists()
    )
    dispatch(jobs, workers)
    dispatch([("assess_validate", "verify", k) for k in FINE], workers)
    run("assess_audit")


def members(workers):
    folder = CACHE / f"{TAG}_members"
    pending = [i for i in range(N) if not (folder / f"{i:03d}_choice.npz").is_file()]
    jobs = [("assess_ies",)]
    for indices in [pending[i::workers] for i in range(workers)]:
        if indices:
            jobs.append(("assess_members", *indices))
    dispatch(jobs, workers)
    run("assess_ies", "global", workers)
    jobs = [
        ("assess_validate", method, *range(i, n, workers))
        for method, n in [("hybrid", N), ("ies", 16), ("global", 16)]
        for i in range(min(n, workers))
    ]
    dispatch(jobs, workers)


def analyse():
    for name in ["analysis", "diagnostics", "impacts", "residuals", "figures"]:
        run("assess_" + name)
    run("check_assessment")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("prepare", "screen", "ensemble", "analyse", "all")
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.stage in ("prepare", "all"):
        prepare()
    if args.stage in ("screen", "all"):
        screening(args.workers)
    if args.stage in ("ensemble", "all"):
        members(args.workers)
    if args.stage in ("analyse", "all"):
        analyse()
