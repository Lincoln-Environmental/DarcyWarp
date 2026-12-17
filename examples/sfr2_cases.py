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
    numtim=0,
    weight=1.0,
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
    lines = ["TRANSROUTE"] if numtim else []
    routing = f"1 {numtim} {weight} 1e-8" if numtim else "0"
    lines.append(f"-{n} {n} 0 0 1. 1e-6 97 96 {option}{flags} {routing}")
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


def layered_case(directory, *, nwt=False, confined=False, kstp=6, bed=False):
    """Two columns, three layers and a well screened in the deepest layer."""
    path = make_case(directory, nwt=nwt, head=15.0, kstp=kstp, option=1)
    bottom = "CONSTANT 10.\n" + ("CONSTANT 9.\n" if bed else "")
    path.with_suffix(".dis").write_text(
        f"3 1 2 1 1 2\n{int(bed)} 0 0\nCONSTANT 25.\nCONSTANT 20.\nCONSTANT 20.\n"
        + bottom
        + "CONSTANT 5.\nCONSTANT 0.\n"
        + f"{86400 * kstp} {kstp} 1.0 TR\n"
    )
    path.with_suffix(".bas6").write_text("FREE\n" + "CONSTANT 1\n" * 3 + "-999.\n" + "CONSTANT 15.\n" * 3)
    properties = (
        "0 -999.0 0"
        + (" 0" if nwt else "")
        + f"\n{int(not confined)} 0 0\n0 0 0\n1.0 1.0 1.0\n0 1 0\n0 0 0\n"
    )
    for i in range(3):
        properties += "CONSTANT .0008\nCONSTANT " + ("40." if i == 1 else ".00002") + "\nCONSTANT .00001\n"
        if i == 0:
            if not confined:
                properties += "CONSTANT .2\n"
            if bed:
                properties += "CONSTANT .000001\n"
    path.with_suffix(".upw" if nwt else ".lpf").write_text(properties)
    path.with_suffix(".wel").write_text("1 0\n1 0\n3 1 2 -.001\n")
    with path.open("a") as f:
        f.write("WEL 18 check.wel\n")
    return path


def channel_case(directory, *, nwt=False, method=1, numtim=1, weight=1.0, kstp=8, bed_k=0.0):
    name = make_case(
        directory, method=method, nwt=nwt, kstp=kstp, bed_k=bed_k, option=1, numtim=numtim, weight=weight
    )
    dis = name.with_suffix(".dis")
    dis.write_text(dis.read_text().replace(str(86400 * kstp), str(90 * kstp)))
    return name


def rewet_case(directory):
    """Pumping dries the reach host. A raised neighbour rewets it the next period."""
    name = make_case(directory, periods=2, kstp=1, head=1.0, bed_k=1e-7)
    dis = name.with_suffix(".dis")
    dis.write_text(dis.read_text().replace("1 1 2 2 1 2", "1 1 3 2 1 2"))
    prop = name.with_suffix(".lpf")
    rows = prop.read_text().splitlines()
    rows[5:6] = ["1", ".5 1 1"]
    prop.write_text("\n".join(rows) + "\nCONSTANT 2.\n")
    name.with_suffix(".ghb").write_text("2 0\n2 0\n1 1 1 1 .01\n1 1 2 1 .01\n2 0\n1 1 1 5 .01\n1 1 2 5 .01\n")
    name.with_suffix(".wel").write_text("1 0\n1 0\n1 1 1 -.02\n0 0\n")
    with name.open("a") as f:
        f.write("WEL 18 check.wel\n")
    return name


def steady_start(directory, *, nwt=False, method=1):
    name = make_case(directory, periods=2, kstp=1, option=3, nwt=nwt, method=method)
    dis = name.with_suffix(".dis")
    dis.write_text(dis.read_text().replace(" TR", " SS", 1))
    return name


def diversion_case(directory, *, priority=0, request=0.4, nwt=False):
    name = make_case(
        directory, downstream=(3, 0, 0), inflow=[1.0, request, 0.0], option=1, bed_k=0.0, kstp=1, nwt=nwt
    )
    if nwt:
        # The bundled XMD solver divides by zero on this three-node system.
        name.with_suffix(".nwt").write_text("1e-6 .001 200 1e-5 1 1 1 COMPLEX\n")
    sfr = name.with_suffix(".sfr")
    sfr.write_text(sfr.read_text().replace("2 1 0 0 ", f"2 1 0 1 {priority} "))
    return name


def lake_case(directory, *, method=0):
    name = make_case(
        directory, downstream=(-1, 0), inflow=[0.002, 0.001], method=method, option=1, bed_k=0.0, kstp=4
    )
    sfr = name.with_suffix(".sfr")
    sfr.write_text(sfr.read_text().replace(f"2 {method} 0 0 ", f"2 {method} 0 -1 "))
    return name


def boundary_case(directory, *, nwt=False):
    name = make_case(directory, head=11.0, kstp=4, nwt=nwt, option=1)
    for unit, (kind, text) in enumerate(
        {
            "RCH": "3 0\n1 0\nCONSTANT 1.e-7",
            "DRN": "1 0\n1 0\n1 1 1 10. .0003",
            "RIV": "1 0\n1 0\n1 1 1 12. .0005 9.",
            "EVT": "3 0\n1 1 1 0\nCONSTANT 12.\nCONSTANT 2.e-7\nCONSTANT 2.",
            "CHD": "1 0\n1 0\n1 1 2 11. 11.5",
        }.items(),
        30,
    ):
        file = name.with_suffix("." + kind.lower())
        file.write_text(text + "\n")
        with name.open("a") as f:
            f.write(f"{kind} {unit} {file.name}\n")
    return name


def refined_options(method):
    """The same stream and pumping well on three nested grids."""
    from DARCY_WARP_PACKAGE import GridBuilder, RectilinearGrid

    if method == "rectilinear":
        grid = RectilinearGrid(delr=[5, 7, 13, 12.5, 12.5], delc=[10.0, 10.0])
    else:
        grid = (
            GridBuilder(extent=(0, 0, 50, 20), base_size=25)
            .refine_points([(5, 9)], cell_size=7)
            .build_local(method=method, block_size=1)
        )
    return {
        "grid": grid,
        "reach_lines": {(1, 1): [(0, 9), (25, 9)]},
        "well_points": {(0, 0, 1): (42.0, 12.0)},
    }


def refined_case(directory, method):
    """The common steady, wide-channel limit of MF6 SFR and legacy SFR2."""
    name = make_case(directory, head=13.5, inflow=50.0, option=1, kstp=1, bed_k=0.06)
    name.with_suffix(".dis").write_text(
        "1 1 2 1 4 2\n0\nCONSTANT 25.\nCONSTANT 20.\nCONSTANT 15.\nCONSTANT 0.\n1. 1 1. SS\n"
    )
    name.with_suffix(".lpf").write_text("0 -999. 0\n0\n0\n1.\n0\n0\nCONSTANT 3.\nCONSTANT 3.\n")
    name.with_suffix(".ghb").write_text("1 0\n1 0\n1 1 2 13.5 30.\n")
    name.with_suffix(".wel").write_text("1 0\n1 0\n1 1 2 -5.\n")
    with name.open("a") as f:
        f.write("WEL 18 check.wel\n")
    sfr = name.with_suffix(".sfr")
    sfr.write_text(sfr.read_text().replace("0 0 1. 1e-6", "0 0 86400. 1e-6"))
    return name, refined_options(method)


def refined_pulse_case(directory, method, rating):
    """Start dry, subcycle a losing channel and drain to a pumped aquifer."""
    name = make_case(directory, method=rating, option=3, numtim=2)
    name.with_suffix(".wel").write_text("1 0\n1 0\n1 1 2 -0.0001\n")
    with name.open("a") as f:
        f.write("WEL 18 check.wel\n")
    return name, refined_options(method)
