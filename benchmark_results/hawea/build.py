"""Translate ORC's Hāwea final v1d NWT archive into a structured MF6 GWF simulation."""

import argparse
from pathlib import Path

import numpy as np


def build(root, data, *, listed_rates=False):
    """Translate the pinned three-layer ORC grid only."""
    count = 259
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)

    def write(name, text):
        (root / name).write_text(text.strip() + "\n")

    m = data
    ib = m["ib"]
    _nlay, _nrow, _ncol = ib.shape
    assert (
        ib.shape == (3, 235, 170)
        and np.array_equal(ib[0], ib[1])
        and np.array_equal(ib[1], ib[2])
    )
    active = ib > 0
    periods = range(count)
    period = [(1.0, 1, 1.0)] + [(7.0, 7, 1.2)] * 258

    def grid(f, key, v, integer=False):
        if v.ndim == 3:
            f.write("  " + key + " LAYERED\n")
            for a in v:
                f.write("    INTERNAL\n")
                np.savetxt(f, a, fmt="%i" if integer else "%.12g")
        else:
            f.write("  " + key + "\n    INTERNAL\n")
            np.savetxt(f, v, fmt="%i" if integer else "%.12g")

    write(
        "mfsim.nam",
        """BEGIN OPTIONS
END OPTIONS
BEGIN TIMING
  TDIS6 hawea.tdis
END TIMING
BEGIN MODELS
  GWF6 hawea.nam hawea
END MODELS
BEGIN EXCHANGES
END EXCHANGES
BEGIN SOLUTIONGROUP 1
  IMS6 hawea.ims hawea
END SOLUTIONGROUP 1""",
    )
    write(
        "hawea.tdis",
        f"""BEGIN OPTIONS
 TIME_UNITS DAYS
END OPTIONS
BEGIN DIMENSIONS
 NPER {count}
END DIMENSIONS
BEGIN PERIODDATA
"""
        + "".join(f" {dt:g} {n} {a:g}\n" for dt, n, a in period)
        + "END PERIODDATA",
    )
    write(
        "hawea.ims",
        """BEGIN OPTIONS
 PRINT_OPTION SUMMARY
 COMPLEXITY MODERATE
END OPTIONS
BEGIN NONLINEAR
 OUTER_DVCLOSE 0.001
 OUTER_MAXIMUM 400
 UNDER_RELAXATION DBD
 UNDER_RELAXATION_THETA 0.7
 UNDER_RELAXATION_KAPPA 0.08
 UNDER_RELAXATION_GAMMA 0.0
 UNDER_RELAXATION_MOMENTUM 0.0
 BACKTRACKING_NUMBER 0
 BACKTRACKING_TOLERANCE 1.05
 BACKTRACKING_REDUCTION_FACTOR 0.5
 BACKTRACKING_RESIDUAL_LIMIT 1e-5
END NONLINEAR
BEGIN LINEAR
 INNER_MAXIMUM 220
 PRECONDITIONER_LEVELS 7
 PRECONDITIONER_DROP_TOLERANCE 1e-4
 INNER_DVCLOSE 0.0001
 INNER_RCLOSE 0.5
 LINEAR_ACCELERATION BICGSTAB
 RELAXATION_FACTOR 0.0
 REORDERING_METHOD RCM
END LINEAR""",
    )
    boundary = "ghb"
    write(
        "hawea.nam",
        """BEGIN OPTIONS
 SAVE_FLOWS
 NEWTON
END OPTIONS
BEGIN PACKAGES
"""
        + "".join(
            "  " + k.upper() + "6 hawea." + k + " " + k + "\n"
            for k in ["dis", "ic", "npf", "sto", boundary, "wel", "rch", "sfr", "oc"]
        )
        + "END PACKAGES",
    )
    with (root / "hawea.dis").open("w") as f:
        f.write("""BEGIN OPTIONS
 LENGTH_UNITS METERS
 XORIGIN 1296251
 YORIGIN 5032425
END OPTIONS
BEGIN DIMENSIONS
 NLAY 3
 NROW 235
 NCOL 170
END DIMENSIONS
BEGIN GRIDDATA
 DELR
   CONSTANT 100
 DELC
   CONSTANT 100
""")
        grid(f, "TOP", m["top"])
        grid(f, "BOTM", m["bot"])
        grid(f, "IDOMAIN", ib, True)
        f.write("END GRIDDATA\n")
    with (root / "hawea.ic").open("w") as f:
        a = m["strt"]
        f.write("BEGIN OPTIONS\nEND OPTIONS\nBEGIN GRIDDATA\n")
        grid(f, "STRT", a)
        f.write("END GRIDDATA\n")
    with (root / "hawea.npf").open("w") as f:
        f.write(
            "BEGIN OPTIONS\nEND OPTIONS\nBEGIN GRIDDATA\n ICELLTYPE LAYERED\n   CONSTANT 1\n   CONSTANT 0\n   CONSTANT 0\n"
        )
        grid(f, "K", np.where(active, m["hk"], 1.0))
        f.write("END GRIDDATA\n")
    with (root / "hawea.sto").open("w") as f:
        f.write(
            "BEGIN OPTIONS\nEND OPTIONS\nBEGIN GRIDDATA\n ICONVERT LAYERED\n   CONSTANT 1\n   CONSTANT 0\n   CONSTANT 0\n"
        )
        grid(f, "SS", m["ss"])
        grid(
            f, "SY", np.stack([m["sy"], np.zeros_like(m["sy"]), np.zeros_like(m["sy"])])
        )
        f.write("END GRIDDATA\n")
        f.write("BEGIN PERIOD 1\n  STEADY-STATE\nEND PERIOD\n")
        f.write("BEGIN PERIOD 2\n  TRANSIENT\nEND PERIOD\n")
    for key in ["ghb", "wel"]:
        a = m[key]
        ids = a[0, :, :3].astype(int) - 1
        valid = active[tuple(ids.T)]
        assert np.all(a[:, :, :3] == ids + 1)
        name = boundary if key == "ghb" else "wel"
        options = (
            " AUTO_FLOW_REDUCE 0.05\n" if key == "wel" and not listed_rates else ""
        )
        with (root / ("hawea." + name)).open("w") as f:
            f.write(
                f"BEGIN OPTIONS\n{options}END OPTIONS\nBEGIN DIMENSIONS\n MAXBOUND {valid.sum()}\nEND DIMENSIONS\n"
            )
            for ip, p in enumerate(periods, 1):
                f.write(f"BEGIN PERIOD {ip}\n")
                values = a[p, valid, :]
                np.savetxt(
                    f, values, fmt=["%d"] * 3 + ["%.14g"] * (values.shape[1] - 3)
                )
                f.write("END PERIOD\n")
    with (root / "hawea.rch").open("w") as f:
        f.write("BEGIN OPTIONS\n READASARRAYS\nEND OPTIONS\n")
        recharge = m["rech"]
        for ip, p in enumerate(periods, 1):
            f.write(f"BEGIN PERIOD {ip}\n")
            a = np.where(active[0], recharge[p], 0.0)
            assert np.isfinite(a).all()
            grid(f, "RECHARGE", a)
            f.write("END PERIOD\n")
    s = m["streams"]
    assert (np.ptp(s, axis=0)[:, [0, 1, 2, 3, 4, 7, 8, 9]] == 0).all() and not s[
        :, s[0, :, 4] > 1, 5
    ].any()
    assert ((s[:, :, 6] - s[:, :, 8]) > 0.1).all()
    reaches = s[0]
    with (root / "hawea.sfr").open("w") as f:
        f.write(f"""BEGIN OPTIONS
 SAVE_FLOWS
 BUDGET FILEOUT hawea.sfr.bud
 UNIT_CONVERSION 86400
END OPTIONS
BEGIN DIMENSIONS
 NREACHES {len(reaches)}
END DIMENSIONS
BEGIN PACKAGEDATA
""")
        conns = []
        for j, row in enumerate(reaches):
            k, i, l, seg, rid = row[:5].astype(int)
            conn = []
            if rid > 1:
                conn.append(str(j))
            if j + 1 < len(reaches) and reaches[j + 1, 3] == seg:
                conn.append(str(-j - 2))
            conns.append(f" {j + 1} " + " ".join(conn) + "\n")
            # Under SIMPLE, preserve bottom elevation, conductance, prescribed
            # stage and routed inflow. No slope-based stage calculation is used.
            f.write(
                f" {j + 1} {k} {i} {l} 100 1 0.001 {row[8] + 0.1:.13g} 0.1 {row[7] * 0.001:.13g} 0.03 {len(conn)} 1.0 0\n"
            )
        f.write(
            "END PACKAGEDATA\nBEGIN CONNECTIONDATA\n"
            + "".join(conns)
            + "END CONNECTIONDATA\n"
        )
        for ip, p in enumerate(periods, 1):
            f.write(f"BEGIN PERIOD {ip}\n")
            for j, row in enumerate(s[p], 1):
                if ip == 1:
                    f.write(f" {j} STATUS SIMPLE\n")
                if row[4] == 1:
                    f.write(f" {j} INFLOW {row[5]:.14g}\n")
                f.write(f" {j} STAGE {row[6]:.14g}\n")
            f.write("END PERIOD\n")
    with (root / "hawea.oc").open("w") as f:
        f.write(
            "BEGIN OPTIONS\n HEAD FILEOUT hawea.hds\n BUDGET FILEOUT hawea.cbc\n BUDGETCSV FILEOUT hawea.bud.csv\nEND OPTIONS\n"
        )
        for ip, p in enumerate(periods, 1):
            n = 5 if p else 1
            f.write(
                f"BEGIN PERIOD {ip}\n SAVE HEAD STEPS {n}\n SAVE BUDGET STEPS {n}\n PRINT BUDGET STEPS {n}\nEND PERIOD\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--listed-rates",
        action="store_true",
        help="Diagnostic only. Pump at full demand even when the top cell dries.",
    )
    args = parser.parse_args()
    build("model", np.load("data/nwt.npz"), listed_rates=args.listed_rates)
