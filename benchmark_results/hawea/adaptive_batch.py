"""Run the adaptive continuation from the released two-step Hāwea results."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from adaptive_centre import CACHE, OUT
from adaptive_rml import read
from blank_fit import Design
from blank_run import domain
from twin_rml import N
from twin_sensitivity import LABELS


def verify_centres():
    d = Design(domain(False))
    for draw in LABELS:
        a = read(OUT / f"centre_{draw}.npz")
        b = read(OUT / f"direction_{draw}.npz")
        np.testing.assert_array_equal(a["z"], b["z"])
        fd = (b["plus"] - b["minus"]) / (2 * b["step"])
        rel = np.linalg.norm(d.t.w * (fd - a["J"] @ b["v"])) / np.linalg.norm(d.t.w * fd)
        print("checks", draw, float(a["relative"]), rel, flush=True)
        if not (a["relative"] < 1.0e-7 and rel < 2.0e-4):
            raise ArithmeticError("local sensitivities failed verification")


def worker(task):
    name, script, *args = task
    log = CACHE / (name + ".log")
    with log.open("w") as f:
        result = subprocess.run(
            [sys.executable, "-u", script + ".py", *map(str, args)],
            stdout=f, stderr=subprocess.STDOUT, check=False,
        )
    text = log.read_text().splitlines()
    print(name, result.returncode, text[-1] if text else "", flush=True)
    return result.returncode


def launch(tasks, n):
    with ThreadPoolExecutor(max_workers=n) as executor:
        todo = {executor.submit(worker, task): task for task in tasks}
        bad = [todo[j][0] for j in as_completed(todo) if j.result()]
    if bad:
        raise RuntimeError(("See cache/adaptive logs", bad))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["prepare", "members", "fidelity", "points", "analyse", "all"]
    )
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=N)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.stage in ("prepare", "all"):
        launch(
            [
                (f"{kind}_{d}", "adaptive_centre", d, kind)
                for kind in ("derivative", "fd")
                for d in LABELS
            ],
            args.workers,
        )
    if args.stage in ("prepare", "members", "all"):
        verify_centres()
    if args.stage in ("members", "all"):
        launch(
            [
                (f"m{draw}_{i:03}", "adaptive_rml", draw, i)
                for i in range(args.start, args.stop)
                for draw in LABELS
            ],
            args.workers,
        )
    if args.stage in ("fidelity", "all"):
        launch(
            [(f"fine_{d}", "adaptive_fidelity", d) for d in LABELS], args.workers
        )
    if args.stage in ("points", "all"):
        launch([(f"point_{d}", "adaptive_point", d) for d in LABELS], args.workers)
    if args.stage in ("analyse", "all"):
        for script in ("adaptive_report", "adaptive_figures", "check_adaptive"):
            subprocess.run([sys.executable, script + ".py"], check=True)


if __name__ == "__main__":
    main()
