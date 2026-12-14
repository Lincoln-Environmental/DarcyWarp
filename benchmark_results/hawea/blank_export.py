"""Build reproducible Hāwea DW and MF6 models for the independent starting and fitted fields."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup

from blank_fit import Design
from blank_run import OUT, domain
from joint_export import write_array
from joint_physics import RID, Joint
from run_dw import setup


def build(tag, z=None):
    OUT.mkdir(exist_ok=True, parents=True)
    m = domain()
    d = Design(m)
    if z is None:
        z = np.zeros(d.n) if tag == "start" else np.load(OUT / f"{tag}.npz")["z"]
    k, sy, ss = d.apply(z)
    active = m.active

    def unpack(x):
        a = np.zeros(active.shape)
        a[active] = x
        return a

    with TemporaryDirectory() as tmp, ZipFile("hawea-mf6.zip") as src:
        root = Path(tmp) / "model"
        root.mkdir()
        for name in src.namelist():
            if name.startswith("model/"):
                (root / Path(name).name).write_bytes(src.read(name))
        (root / "hawea.ic").write_text(
            f"BEGIN OPTIONS\nEND OPTIONS\nBEGIN GRIDDATA\n  STRT\n    CONSTANT {m.period(0).lake[m.period(0).ghb > 0].mean():.17g}\nEND GRIDDATA\n"
        )
        npf = root / "hawea.npf"
        header = npf.read_text().split("  K LAYERED")[0]
        with npf.open("w") as f:
            f.write(header + "  K LAYERED\n")
            write_array(f, unpack(k))
            f.write("END GRIDDATA\n")
        sto = root / "hawea.sto"
        data = sto.read_text()
        with sto.open("w") as f:
            f.write(data.split("  SS LAYERED")[0] + "  SS LAYERED\n")
            write_array(f, unpack(ss))
            f.write("  SY LAYERED\n")
            write_array(f, unpack(sy))
            f.write("END GRIDDATA" + data.split("END GRIDDATA")[1])
        sfr = root / "hawea.sfr"
        lines = sfr.read_text().splitlines()
        start = lines.index("BEGIN PACKAGEDATA") + 1
        for j, group in enumerate(RID):
            row = lines[start + j].split()
            assert int(row[0]) == j + 1
            row[9] = format(float(row[9]) * m.mult[group], ".17g")
            lines[start + j] = " " + " ".join(row)
        sfr.write_text("\n".join(lines) + "\n")
        with (root / "hawea.rch").open("w") as f:
            f.write("BEGIN OPTIONS\n READASARRAYS\nEND OPTIONS\n")
            for p in range(259):
                g = unpack(m.period(p).recharge / (m.model.dx * m.model.dy))
                assert not g[1:].any()
                f.write(f"BEGIN PERIOD {p + 1}\n  RECHARGE\n")
                write_array(f, g[:1])
                f.write("END PERIOD\n")
        wel = root / "hawea.wel"
        lines = wel.read_text().splitlines()
        for i, line in enumerate(lines):
            row = line.split()
            if len(row) == 4 and row[0].isdigit() and float(row[3]) > 0:
                cell = m.ids[tuple(int(v) - 1 for v in row[:3])]
                assert cell >= 0 and m.inlet[cell] >= 0
                row[3] = format(
                    float(row[3]) * m.mult[9] * m.pieces[m.inlet[cell]], ".17g"
                )
                lines[i] = " ".join(row)
        wel.write_text("\n".join(lines) + "\n")
        with ZipFile(OUT / f"{tag}-mf6.zip", "w", compression=ZIP_DEFLATED) as arc:
            for path in sorted(root.iterdir()):
                arc.write(path, "model/" + path.name)
            arc.writestr("ORC-LICENSE.txt", src.read("ORC-LICENSE.txt"))
            arc.writestr(
                "CREDIT.txt",
                src.read("CREDIT.txt")
                + b"\nIndependent Hawea calibration experiment. Aquifer properties, leakage and inflows were reset and may be recalibrated. See BLANK.md.\n",
            )
        path = (OUT / f"{tag}.dw").resolve()
        prepare_mf6_setup(model_directory=root, setup_file=path, overwrite=True)
    return verify(m, k, sy, ss, path)


def verify(m, k, sy, ss, path):
    check = Joint()
    check.prepared = setup(path)
    for name, v in [("kx", k), ("ky", k), ("kz", k), ("ss", ss), ("sy", sy)]:
        np.testing.assert_allclose(
            getattr(check.prepared.model, name)[m.active], v, rtol=1.0e-12, atol=0.0
        )
    for p in range(259):
        ref = m.period(p)
        new = check.period(p)
        for field in (
            "rhs",
            "recharge",
            "injection",
            "abstraction",
            "ghb",
            "lake",
            "wells",
            "nodes",
            "stage",
            "inflow",
            "conduct",
        ):
            np.testing.assert_allclose(
                getattr(ref, field), getattr(new, field), rtol=2.0e-12, atol=1.0e-10
            )
    print("Checked fields and 259 sets of boundary data", path, flush=True)


if __name__ == "__main__":
    build(sys.argv[1])
