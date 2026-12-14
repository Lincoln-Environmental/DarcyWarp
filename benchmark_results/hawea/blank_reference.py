"""Reconstruct the old arrays only as an independent test of the published masks and interpolation."""

import subprocess
import sys

import numpy as np
import pandas as pd

from blank_fit import Design
from blank_run import OUT, domain
from blank_zones import SOURCE


def check(root):
    path = "model_parameterisation/optimised_parameter_sets/3d_v1d_opt.par"
    text = subprocess.check_output(
        ["git", "-C", root, "show", f"{SOURCE}:{path}"], text=True
    )
    pars = {
        r.split()[0]: float(r.split()[1]) for r in text.splitlines()[1:] if r.strip()
    }
    m = domain()
    d = Design(m)
    k = np.exp(d.k @ np.log([pars["kh_" + x[3:]] for x in d.names[: d.a]]))
    ss = d.s @ np.array([pars["sy_" + x] for x in d.names[d.b : d.c]])
    sy = np.exp(
        d.y
        @ np.log(
            [
                pars["sy_sy_mor_l0" if x == "sy_mor_l0" else x]
                for x in d.names[d.a : d.b]
            ]
        )
    )
    sy[d.region[: m.unconf] == 4] = min(pars[i] for i in pars if i.startswith("sy_"))
    rows = []
    for key, ref, calc in [
        ("K", m.model.kx[m.active], k),
        ("Ss", m.model.ss[m.active], ss),
        ("Sy", m.model.sy[m.active][: m.unconf], sy),
    ]:
        err = abs(calc / ref - 1.0)
        np.testing.assert_allclose(calc, ref, rtol=1.0e-6, atol=0.0)
        rows.append(
            {
                "property": key,
                "cells": len(calc),
                "median_relative_error": np.median(err),
                "max_relative_error": err.max(),
            }
        )
    OUT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(OUT / "zone_check.csv", index=False)
    print(rows)


if __name__ == "__main__":
    check(sys.argv[1])
