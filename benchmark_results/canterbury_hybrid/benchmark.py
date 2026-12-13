"""Reproduce the comparison serially, with fresh process memory measurements."""

import os
import subprocess
import sys
from multiprocessing import get_context

from .ensembles import rml
from .hydraulics import OUT, ROOT
from .ies import run as run_ies
from .optimise import compare, extend_cells


def separate(function, *args):
    process = get_context("spawn").Process(target=function, args=args)
    process.start()
    process.join()
    if process.exitcode:
        raise RuntimeError((function.__name__, args, process.exitcode))


if __name__ == "__main__":
    if OUT == ROOT / "results" or (OUT.exists() and any(OUT.iterdir())):
        raise ValueError("Set DW_CANTERBURY_OUT to a fresh directory for a new run")
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["DW_CANTERBURY_OUT"] = str(OUT)
    package = "benchmark_results.canterbury_hybrid"
    subprocess.run([sys.executable, "-m", package + ".verify"], check=True)
    for kind in ("original", "fine", "cells"):
        methods = ["baseline", "hybrid"]
        if kind == "original":
            methods = ["baseline", "multi", "fixed", "adaptive", "cov", "hop", "hybrid"]
        for method in methods:
            separate(compare, kind, [method])
        if kind == "cells":
            for method in methods:
                separate(extend_cells, method)
        else:
            separate(run_ies, kind)
    for mode in ("local", "hybrid"):
        separate(rml, mode)
    for module in ("score", "plot"):
        subprocess.run([sys.executable, "-m", package + "." + module], check=True)
