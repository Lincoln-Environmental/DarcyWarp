"""Reproduce the Hāwea uniform and random starts and their independent checks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from blank_results import CASES, RANDOM, UNIFORM
from joint import run


def calibrate(case):
    run("blank_optimize", case, 9)
    run("blank_results", case)
    run("blank_export", case)


def differences():
    for iteration in (1, 5):
        for sign in (1, -1):
            run("blank_fd", sign, iteration)
        run("blank_fd", "compare", iteration)


def replay(case):
    run("blank_forecast", case)
    if case in CASES:
        run("blank_forecast", case, 1.2)


def uniform(library, pool):
    fine = pool.submit(run, "blank_run", "fine")
    weekly = pool.submit(run, "blank_run", "coarse")
    baseline = pool.submit(replay, "baseline")
    weekly.result()
    run("blank_adjoint")
    fits = [pool.submit(calibrate, case) for case in UNIFORM]
    fine.result()
    start = pool.submit(replay, "start")
    for fit in fits:
        fit.result()
    start.result()
    baseline.result()
    run("blank_export", "start")
    checks = [pool.submit(differences)]
    checks.extend(pool.submit(replay, case) for case in UNIFORM)
    checks.extend(
        pool.submit(run, "blank_mf6", case, library) for case in ("start", *UNIFORM)
    )
    for job in checks:
        job.result()
    run("blank_results", "uniform")
    run("blank_figures")


def screen(pool, workers):
    for args in [("order",), ()]:
        jobs = [
            pool.submit(run, "blank_screen", *args, i, workers) for i in range(workers)
        ]
        for job in jobs:
            job.result()
    run("blank_screen")


def multistart(library, pool):
    jobs = [pool.submit(calibrate, case) for case in RANDOM]
    later = []
    for case, job in zip(RANDOM, jobs, strict=True):
        job.result()
        later.append(pool.submit(replay, case))
        later.append(pool.submit(run, "blank_mf6", case, library))
    for job in later:
        job.result()
    run("blank_results")
    run("blank_compare")
    run("blank_figures")
    run("check_blank")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["uniform", "screen", "multi", "all"])
    p.add_argument(
        "--libmf6",
        type=Path,
        help="MODFLOW 6.6.2 shared library for independent verification",
    )
    p.add_argument("--workers", type=int, default=1, help="parallel CPU jobs")
    args = p.parse_args()
    if args.workers < 1:
        p.error("Use a positive worker count.")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.stage != "screen" and (
            args.libmf6 is None or not args.libmf6.is_file()
        ):
            p.error("Supply the path to the MODFLOW 6 shared library with --libmf6.")
        if args.stage in ("uniform", "all"):
            uniform(args.libmf6.resolve(), pool)
        if args.stage in ("screen", "all"):
            screen(pool, args.workers)
        if args.stage in ("multi", "all"):
            multistart(args.libmf6.resolve(), pool)
