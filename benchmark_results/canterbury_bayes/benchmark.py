"""Serial reproduction. Set DW_BAYES_OUT to a fresh directory before import."""

import os
from multiprocessing import get_context
from shutil import which

from . import diagnostics, errors, fit, ies, plots, prior, score, spatial, verify
from .model import OUT, STAGES


def isolated(fn, *args):
    worker = get_context("spawn").Process(target=fn, args=args)
    worker.start()
    worker.join()
    if worker.exitcode:
        raise RuntimeError(f"{fn.__name__}{args} returned {worker.exitcode}")


if __name__ == "__main__":
    if not os.environ.get("DW_BAYES_OUT") or OUT.exists():
        raise ValueError("Set DW_BAYES_OUT to a new, unused directory")
    if not which("pestpp-ies"):
        raise FileNotFoundError("pestpp-ies must be on PATH")
    isolated(prior.prior, -1, 64)
    prior.collect()
    isolated(errors.prepare)
    for stage in ("linked", "joint"):
        isolated(verify.check, stage)
    for fold in errors.FOLDS:
        isolated(fit.fit, fold)
    for stage in STAGES[:-1]:
        isolated(fit.fit, 0, stage)
    for fold in errors.FOLDS:
        for mode in ("measurement", "iid"):
            isolated(fit.fit, fold, "joint", mode)
        isolated(fit.fit, fold, "joint", "spatial", True)
    for fold, n in ((0, 64), (1, 16), (2, 16)):
        isolated(fit.rml, fold, 0, n)
        score.collect(fold, n)
        isolated(ies.run, fold, 16, 8 if fold == 0 else 6)
    for size in (32, 64):
        isolated(ies.run, 0, size, 6)
    isolated(ies.run, 0, 16, 6, True)
    isolated(diagnostics.prior_check)
    isolated(diagnostics.sensitivity)
    isolated(diagnostics.history)
    isolated(score.summarise)
    spatial.tiles()
    plots.render()
