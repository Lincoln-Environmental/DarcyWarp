# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small UZF1 and LAK3 input decks shared by reference runs and regression tests."""

from functools import partial

import numpy as np

from examples.sfr2_cases import make_case, refined_options


def soil_case(root, nwt=False, mode=1, runoff=False, et=False, head=10.0):
    """Infiltration through a single column in a two-cell aquifer."""
    name = make_case(root, kstp=8, nwt=nwt, head=head, bed_k=0.0, option=1)
    lines = [
        f"1 {mode} {int(runoff)} {int(et)} 80 0" + (" 10 20" if mode > 0 else "") + " 0 0.2",
        "INTERNAL 1 (FREE) -1",
        "1 0",
    ]
    if runoff:
        lines += ["CONSTANT 1"]
    if abs(mode) == 1 or (mode == 0 and not nwt):
        lines += ["CONSTANT 0.00002"]
    if mode > 0:
        lines += ["CONSTANT 3.5", "CONSTANT 0.3", "CONSTANT 0.1"]
    lines += ["1", f"CONSTANT {0.00003 if runoff else 1.50e-6}"]
    if et:
        lines += ["1", "CONSTANT 0.0000002", "1", "CONSTANT 2.0"] + (
            ["1", "CONSTANT 0.101"] if mode > 0 else []
        )
    name.with_suffix(".uzf").write_text("\n".join(lines) + "\n")
    text = name.read_text()
    if not runoff:
        text = text.replace("SFR 17 check.sfr\n", "")
    name.write_text(text + "UZF 20 check.uzf\nDATA(BINARY) 80 uzf.bin REPLACE\n")
    return name


def lake_case(root, nwt=False, leak=0.000001, theta=1, head=10, table=False):
    """Two vertical contacts under a 1,000 square metre lake."""
    name = make_case(root, kstp=6, nwt=nwt, head=head, bed_k=0.0, option=1)
    name.with_suffix(".dis").write_text(
        "2 1 2 1 1 2\n0 0\nCONSTANT 25.\nCONSTANT 20.\nCONSTANT 20.\nCONSTANT 15.\nCONSTANT 0.\n518400 6 1 TR\n"
    )
    name.with_suffix(".bas6").write_text(
        "FREE\nCONSTANT 0\nCONSTANT 1\n-999.\nCONSTANT 17.0\nCONSTANT " + str(head) + "\n"
    )
    name.with_suffix(".ghb").write_text(f"2 0\n2 0\n2 1 1 {head} .01\n2 1 2 {head} .01\n")
    name.with_suffix(".upw" if nwt else ".lpf").write_text(
        "0 -999. 0"
        + (" 0" if nwt else "")
        + "\n1 1\n0 0\n1.0 1.0\n0 0\n0 0\n"
        + ("CONSTANT .0008\nCONSTANT .00002\nCONSTANT 0.00001\nCONSTANT 0.2\n" * 2)
    )
    name.with_suffix(".lak").write_text(
        ("TABLEINPUT\n" if table else "")
        + "1 80\n"
        + str(theta)
        + (" 100 1e-7 " if theta else "")
        + "\n17.0"
        + (" 93" if table else "")
        + "\n1 1 1\nCONSTANT 1\nCONSTANT 0\nCONSTANT "
        + str(leak)
        + "\nCONSTANT 0\n0\n1e-6 0.2e-6 0.001 0.0003\n"
    )
    name.with_suffix(".gage").write_text("1\n-1 90\n")
    text = name.read_text().replace("SFR 17 check.sfr\n", "")
    name.write_text(
        text
        + "LAK 20 check.lak\nDATA(BINARY) 80 lak.bin REPLACE\nGAGE 33 check.gage\nDATA 90 lake.gage REPLACE\n"
        + ("DATA 93 lake.tab\n" if table else "")
    )
    if table:
        h = np.linspace(0.0, 10.0, 151)
        np.savetxt(
            name.parent / "lake.tab",
            np.array([h + 15, h * (500 + 25 * h), 500 + 50 * h]).T,
        )
    return name


def _tighten_solver(name, nwt):
    if nwt:
        name.with_suffix(".nwt").write_text("1e-6 .00001 500 1e-5 1 1 1 COMPLEX\n")
    else:
        name.with_suffix(".pcg").write_text("600 300 1\n1e-5 1e-6 1 2 0 3 0.8\n")


def percolate(root, nwt=False):
    """Lake seepage traverses a five-metre dry layer before recharge."""
    name = lake_case(root, nwt)
    _tighten_solver(name, nwt)
    name.write_text(name.read_text() + "UZF 21 check.uzf\nDATA(BINARY) 81 uzf.bin REPLACE\n")
    name.with_suffix(".uzf").write_text(
        "3 1 0 0 81 0 10 20 0 0.001\nCONSTANT 1\nCONSTANT .00002\nCONSTANT 3.5\nCONSTANT 0.3\nCONSTANT 0.1\n1\nCONSTANT 0.0\n"
    )
    return name


def coupled(root, nwt=False):
    """Two stream segments with the lake between them."""
    name = lake_case(root, nwt)
    _tighten_solver(name, nwt)
    name.write_text(name.read_text() + "SFR 17 check.sfr\n")
    name.with_suffix(".sfr").write_text(
        "-2 2 0 0 1. 1e-6 97 96 1 0\n2 1 1 1 1 25. 18. .001 1. 0.0\n2 1 2 2 1 25. 15.5 .001 1. 0.0\n2 0 0\n1 1 -1 0 .003 0 0 0 .03\n 4.\n 4.\n2 0 0 -1 .002 0 0 0\n4. .1\n4. .1\n"
    )
    return name


def bank(root, nwt=False, stage=17.0):
    """One side face and one bottom face. At 16 m the bank nearly dries."""
    name = lake_case(root, nwt)
    _tighten_solver(name, nwt)
    name.with_suffix(".bas6").write_text(
        "FREE\nINTERNAL 1 (FREE) -1\n0 1\nCONSTANT 1\n-999.\nCONSTANT 16.0\nCONSTANT 10.0\n"
    )
    name.with_suffix(".ghb").write_text(f"3 0\n3 0\n1 1 2 {stage} .02\n2 1 1 10. .01\n2 1 2 10. .01\n")
    if stage == 16.0 and not nwt:
        # The LPF bank approaches zero thickness. Small head changes
        # strongly affect vertical conductance in the reference Picard solve.
        name.with_suffix(".pcg").write_text("5000 300 1\n1e-7 1e-10 1 2 0 3 1.\n")
    p = name.with_suffix(".lak")
    p.write_text(p.read_text().replace("CONSTANT 1\n", "INTERNAL 1 (FREE) -1\n1 0\n"))
    return name


def rain(root, nwt=False):
    """Runoff over the bank enters the same lake as the direct rainfall."""
    name = bank(root, nwt)
    name.write_text(name.read_text() + "UZF 21 check.uzf\nDATA(BINARY) 81 uzf.bin REPLACE\n")
    name.with_suffix(".uzf").write_text(
        "1 1 1 0 81 0 10 20 0 0.001\nINTERNAL 1 (FREE) -1\n0 1\nCONSTANT -1\nCONSTANT .000002\nCONSTANT 3.5\nCONSTANT 0.3\nCONSTANT 0.1\n1\nCONSTANT 0.000004\n"
    )
    return name


def pulse(root, nwt=False):
    """Three periods of infiltration, recession and renewed rainfall."""
    name = soil_case(root, nwt)
    name.with_suffix(".dis").write_text(
        "1 1 2 3 1 2\n0\nCONSTANT 25.\nCONSTANT 20.\nCONSTANT 20.\nCONSTANT 0.\n432000 5 1 TR\n864000 10 1 TR\n432000 5 1 TR\n"
    )
    with name.with_suffix(".ghb").open("a") as f:
        f.write("-1 0\n-1 0\n")
    with name.with_suffix(".uzf").open("a") as f:
        f.write("1\nCONSTANT 0.0\n1\nCONSTANT .000003\n")
    name.with_suffix(".oc").write_text(
        "HEAD SAVE UNIT 98\n"
        + "".join(
            f"PERIOD {p} STEP {k + 1}\n SAVE HEAD\n SAVE BUDGET\n"
            for p in range(1, 4)
            for k in range(10 if p == 2 else 5)
        )
    )
    return name


def steady(root, nwt=False):
    """Free steady stage with bounds spanning the equilibrium."""
    name = lake_case(root, nwt)
    dis = name.with_suffix(".dis")
    dis.write_text(dis.read_text().replace("6 1 TR", "1 1 SS"))
    lak = name.with_suffix(".lak")
    lak.write_text(lak.read_text().replace("17.0", "17.0 15.0 20.0").replace("0.0003", "0.0003 15.0 20.0"))
    prop = name.with_suffix(".upw" if nwt else ".lpf")
    prop.write_text(prop.read_text().replace("CONSTANT 0.00001\nCONSTANT 0.2\n", ""))
    return name


def drain(root, nwt=False):
    """Requested withdrawal exceeds the available volume on day one."""
    name = lake_case(root, nwt)
    lak = name.with_suffix(".lak")
    lak.write_text(lak.read_text().replace("0.0003", "0.03"))
    return name


def paired(root, nwt=False):
    """Independent stages and lake stresses in neighboring cells."""
    name = lake_case(root, nwt)
    name.with_suffix(".lak").write_text(
        "2 80\n1 100 1e-7\n17.0\n17.5\n1 1 1\nINTERNAL 1 (FREE) -1\n1 2\nCONSTANT 0\nCONSTANT 1e-6\nCONSTANT 0\n0\n1e-6 0.2e-6 0.001 0.0003\n2e-6 0.2e-6 0.001 0.0003\n"
    )
    name.with_suffix(".gage").write_text("2\n-1 90\n-2 91\n")
    with name.open("a") as f:
        f.write("DATA 91 other.gage REPLACE\n")
    return name


CASES = {
    "front": soil_case,
    "grid_k": partial(soil_case, mode=2),
    "instant": partial(soil_case, mode=0),
    "pulse": pulse,
    "runoff": partial(soil_case, runoff=True),
    "roots": partial(soil_case, et=True),
    "shallow": partial(soil_case, mode=-1, et=True, head=19.95),
    "vertical": lake_case,
    "explicit": partial(lake_case, theta=0),
    "centred": partial(lake_case, theta=0.5),
    "gain": partial(lake_case, head=19.0),
    "drain": drain,
    "steady": steady,
    "paired": paired,
    "table": partial(lake_case, table=True),
    "connected": partial(lake_case, head=16.0),
    "percolation": percolate,
    "stream": coupled,
    "bank": bank,
    "thin_bank": partial(bank, stage=16.0),
    "rain": rain,
}


def grid_options(case, grid):
    if grid == "legacy":
        return {}
    options = refined_options(grid)
    options.pop("well_points")
    if case == "stream":
        options["reach_lines"][2, 1] = [(25.0, 9.0), (50.0, 9.0)]
    elif case != "runoff":
        options.pop("reach_lines")
    return options


def wetting_time():
    """Rankine-Hugoniot arrival (days) for a dry column, before the water table moves."""
    q = 1.5e-6
    theta = 0.2 * (q / 2.0e-5) ** (1.0 / 3.5)
    return (20.0 - 0.1 - 10.0) * theta / q / 86400.0


def implicit_stage(days):
    """Constant area, unit implicit weight. Resistance includes half the aquifer cell."""
    dt, area = 86400.0, 1000.0
    supply = (1.0e-6 - 2.0e-7) * area + 0.001 - 0.0003
    resistance = 1.0 / 1.0e-6 + 7.5 / 2.0e-5
    equilibrium = resistance * supply / area
    return (
        15.0 + equilibrium + (2.0 - equilibrium) * (1.0 + dt / resistance) ** (-np.asarray(days, dtype=float))
    )
