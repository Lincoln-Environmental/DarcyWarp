# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small independent SFR2 inputs for the CPU and CUDA regression tests."""

from pathlib import Path

import numpy as np
from scipy.optimize import brentq


def make_case(
    directory,
    *,
    method=1,
    option=0,
    bed_k=1.0e-6,
    head=10.0,
    inflow=1.25,
    downstream=(0,),
    lateral=(0.0, 0.0, 0.0),
    periods=1,
    kstp=8,
    nwt=False,
    pumping=False,
):
    """One reach per segment. Groundwater cells have GHB conductance 0.01 m²/s."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    n = len(downstream)
    names = []

    def put(kind, unit, data):
        name = "check." + kind.lower()
        names.append(f"{kind} {unit} {name}")
        (directory / name).write_text(data.strip() + "\n")

    put(
        "DIS",
        11,
        f"""1 1 {max(2, n)} {periods} 1 2
0
CONSTANT 25.
CONSTANT 20.
CONSTANT 20.
CONSTANT 0.
"""
        + f"{86400 * kstp} {kstp} 1.0 TR\n" * periods,
    )
    put("BAS6", 12, f"FREE\nCONSTANT 1\n-999.\nCONSTANT {head}")
    prop_header = "0 -999.0 0 0" if nwt else "0 -999.0 0"
    put(
        "UPW" if nwt else "LPF",
        13,
        f"""{prop_header}
1
0
1.0
0
0
CONSTANT .0008
CONSTANT .00002
CONSTANT 0.
CONSTANT 0.2""",
    )
    if nwt:
        # XMD handles the initial zero source before the wetting front arrives.
        put(
            "NWT",
            14,
            "1e-6 .001 200 1e-5 2 1 1 SPECIFIED 0.99 .00001 0. .10 0 30 1.05 .9\n"
            "2 0 1 15 1 0.0 1 5.0e-3 1.0e-4 50",
        )
    else:
        put("PCG", 14, "200 100 1\n1e-6 1e-7 1 2 0 3 1.")
    if pumping:
        put("WEL", 18, "OPTIONS\nTABFILES 1 4\nEND\n1 0 0\n1\n19 4 1 1 1")
        put("DATA", 19, "0 -.008\n103680 -.001\n302400 -.012\n691200 -.004")
    put(
        "GHB",
        15,
        f"{n} 0\n{n} 0\n" + "".join(f"1 1 {j + 1} {head} .01\n" for j in range(n)) + "-1 0\n" * (periods - 1),
    )
    put(
        "OC",
        16,
        "HEAD SAVE UNIT 98\n"
        + "".join(
            f"PERIOD {p + 1} STEP {k + 1}\n SAVE HEAD\n SAVE BUDGET\n PRINT BUDGET\n"
            for p in range(periods)
            for k in range(kstp)
        ),
    )
    flags = " 10 5 20" if option >= 2 else ""
    lines = [f"-{n} {n} 0 0 1. 1e-6 97 96 {option}{flags} 0"]
    soil = " .3 .1 3.5" if option >= 2 else ""
    if option in (3, 5):
        soil += " .00002"
    for j in range(n):
        reach = f"1 1 {j + 1} {j + 1} 1 25."
        if option in (1, 2, 3):
            reach += f" 14. .001 1. {bed_k}" + soil
        lines.append(reach)
    lines.append(f"{n} 0 0")
    for j, target in enumerate(downstream):
        q = np.broadcast_to(inflow, (n,))[j]
        points = " 3" if method == 4 else ""
        pars = ["", " .03", " .03 .04", " .5 .4 3. .25", ""][method]
        lines.append(f"{j + 1} {method} {target} 0{points} {q} " + " ".join(map(str, lateral)) + pars)
        for top in (14.0125, 13.9875):
            endpoint = f"{bed_k} 1. {top}" if option in (0, 4, 5) else ""
            if method <= 1:
                endpoint += " 4."
            if method == 0:
                endpoint += " .5"
            if option in (4, 5):
                endpoint += soil
            if endpoint:
                lines.append(endpoint)
        if method == 2:
            lines.extend(["0 2 4 6 8 10 12 14", "6 4.5 3.5 0 .3 3.5 4.5 6"])
        if method == 4:
            lines.extend([".25 1 4", ".25 .5 1", "1 2 4"])
    lines.extend(["-1 0 0"] * (periods - 1))
    put("SFR", 17, "\n".join(lines))
    namefile = directory / "check.nam"
    namefile.write_text(
        "LIST 10 check.lst\n"
        + "\n".join(names)
        + "\nDATA 96 reach.out\nDATA(BINARY) 97 flows.bin REPLACE\n"
        + "DATA(BINARY) 98 heads.bin REPLACE\n"
    )
    return namefile


def analytical_depth(method, q):
    """Independent ratings in SI units for the nonleaking reach above."""
    if method == 0:
        return 0.5
    if method == 1:
        return (q * 0.03 / (4 * np.sqrt(0.001))) ** 0.6
    if method == 2:
        # Exact trapezoid plus the two bank triangles, valid for .3 < d < 3.5.
        def balance(d):
            area = (2 * d - 0.3) + d * d / 3.5 + (d - 0.3) ** 2 / 3.2
            wet = np.hypot(2.0, 0.3) + d * np.hypot(1.0, 2 / 3.5) + (d - 0.3) * np.hypot(1.0, 2 / 3.2)
            return area * (area / wet) ** (2.0 / 3.0) * np.sqrt(0.001) / 0.03 - q

        return brentq(balance, 0.3, 3.5)
    if method == 3:
        return 0.5 * q**0.4
    if method == 4:
        return 0.5 * np.sqrt(q)
    raise ValueError("Unknown ICALC")


def front_flux():
    """Independent Manning and Darcy solution at a 25 m losing reach."""

    def residual(depth):
        discharge = 4.0 * np.sqrt(0.001) * depth ** (5.0 / 3.0) / 0.03
        return discharge - 1.25 + 0.5 * 100.0 * 1.0e-6 * (1.0 + depth)

    return 1.0e-6 * (1.0 + brentq(residual, 0.0, 2.0))
