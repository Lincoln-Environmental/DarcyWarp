"""Reproduce the joint Hāwea benchmark in a clean working copy on CPU."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from joint_adjoint import CACHE, RESULT, seed

TAG = "joint1"


def run(script, *args):
    subprocess.run([sys.executable, "-u", script + ".py", *map(str, args)], check=True)


def calibration():
    from joint_fit import Fit
    from joint_physics import SCALE, Joint
    from joint_run import forward

    prev = Path("cache/continuous/second_states.npy")
    if not prev.is_file():
        # Rebuild only the accepted K-only field from its saved coefficients.
        m = Joint()
        m.set_field(seed(m), np.zeros(len(SCALE)))
        forward(m, "previous")
        prev = CACHE / "previous_heads.npy"
        del m
    run("joint_adjoint", prev)
    run("joint_prior")
    run("joint_physics", prev)
    run("joint_linear", prev)
    a = Fit()
    a.trial(TAG)
    a.refresh(TAG)
    z, pred, J = a.start(TAG)
    ref = a.score(*a.start()[:2])[2]
    score = a.score(z, pred)[2]
    step = a.solve(z, pred, J) - z
    projected = a.score(z + step, pred + J @ step)[2]
    if score >= ref or (1 - projected / score) > 0.01:
        raise ArithmeticError(
            "Results changed. Review the trial and first-order stopping test."
        )
    del a
    run("joint_export", TAG)
    run("joint_checks", TAG)
    run("joint_forecast", TAG)
    run("joint_reference", TAG)
    run("joint_draws")
    run("joint_covariance")
    from joint_hybrid import complement

    complement(TAG)
    run("joint_results", TAG)
    run("joint_profile")
    run("joint_bounds")


def ensemble(workers):
    # Preserve the pairing. Validation jobs 0 and 1 use the accepted member.
    jobs = [("joint_hybrid", i) for i in range(16)]
    with ThreadPoolExecutor(workers) as pool:
        states = [
            pool.submit(run, "joint_fidelity", TAG, case) for case in ["repeat", "pump"]
        ]
        sims = [pool.submit(run, script, TAG, i) for script, i in jobs]
        for i in [0, 1]:
            sims[i].result()
            states.append(pool.submit(run, "joint_fidelity", TAG, i))
        for task in [*sims, *states]:
            task.result()
    run("joint_ensemble", TAG, 16)


def mf6():
    from zipfile import ZipFile

    from joint_mf6 import compare

    dest = CACHE / "external"
    with ZipFile(RESULT / "fitted-mf6.zip") as arc:
        arc.extractall(dest)
    root = dest / "model"
    subprocess.run(["mf6"], cwd=root, check=True)
    compare(root, TAG)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["calibrate", "ensemble", "mf6", "all"])
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("calibrate", "all"):
        calibration()
    if args.stage in ("mf6", "all"):
        mf6()
    if args.stage in ("ensemble", "all"):
        ensemble(args.workers)
    if args.stage == "all":
        run("joint_figures")
        run("check_joint")
