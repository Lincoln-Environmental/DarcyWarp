"""Parallel CPU runners. Launch from benchmark_results/hawea."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from twin_rml import N
from twin_sensitivity import CACHE, LABELS


def execute(task):
    name, file, *args = task
    path = CACHE / (name + ".log")
    with path.open("w") as out:
        r = subprocess.run(
            [sys.executable, "-u", file + ".py", *map(str, args)],
            check=False,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    print(name, r.returncode, path.read_text().splitlines()[-1], flush=True)
    return r.returncode


def launch(tasks, workers):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        jobs = {ex.submit(execute, t): t for t in tasks}
        failed = [jobs[j][0] for j in as_completed(jobs) if j.result()]
    if failed:
        raise ArithmeticError(("see cache/twins logs", failed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["prepare", "members", "fidelity", "linear", "analyse", "all"]
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=N)
    args = p.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    if args.stage in ("prepare", "all"):
        launch(
            [
                (f"{name}_{draw}", file, draw)
                for file, name in [
                    ("twin_sensitivity", "sensitivity"),
                    ("twin_fd", "fd"),
                ]
                for draw in LABELS
            ],
            args.workers,
        )
        launch(
            [(f"check_{draw}", "twin_fd", draw, "check") for draw in LABELS],
            args.workers,
        )
    if args.stage in ("members", "all"):
        launch(
            [
                (f"m{draw}_{i:03}", "twin_rml", draw, i)
                for i in range(args.start, args.stop)
                for draw in LABELS
            ],
            args.workers,
        )
    if args.stage in ("fidelity", "all"):
        launch(
            [(f"fine_{draw}", "twin_fidelity", draw) for draw in LABELS], args.workers
        )
    if args.stage in ("linear", "all"):
        launch(
            [(f"linear_{draw}", "twin_linear", draw) for draw in LABELS], args.workers
        )
    if args.stage in ("analyse", "all"):
        for file in ("twin_report", "twin_figures", "check_twins"):
            subprocess.run([sys.executable, file + ".py"], check=True)


if __name__ == "__main__":
    main()
