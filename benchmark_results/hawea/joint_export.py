"""Write the joint MF6 inputs and DW setup and verify the exported forcing."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup

from joint_adjoint import CACHE
from joint_fit import Fit
from joint_physics import RID, Joint
from run_dw import setup, simulation, steady_seed


def write_array(dst, values):
    for layer in values:
        dst.write("    INTERNAL\n")
        np.savetxt(dst, layer, fmt="%.17g")


def build(tag):
    fit = Fit()
    z = np.load(CACHE / f"{tag}_z.npy")
    k, x = fit.field(z)
    d = fit.dom
    d.set_field(k, x)
    m = d.model
    a = d.active
    hk = m.kx.copy()
    hk[a] *= np.exp(k)
    ss = m.ss.copy()
    ss[a] = d.ss
    sy = m.sy.copy()
    sy[a] = d.sy
    with TemporaryDirectory() as tmp, ZipFile("hawea-mf6.zip") as src:
        model = Path(tmp) / "model"
        model.mkdir()
        for item in src.namelist():
            if item.startswith("model/"):
                (model / Path(item).name).write_bytes(src.read(item))
        npf = model / "hawea.npf"
        header = npf.read_text().split("  K LAYERED")[0]
        with npf.open("w") as out:
            out.write(header + "  K LAYERED\n")
            write_array(out, hk)
            out.write("END GRIDDATA\n")
        sto = model / "hawea.sto"
        text = sto.read_text()
        with sto.open("w") as out:
            out.write(text.split("  SS LAYERED")[0] + "  SS LAYERED\n")
            write_array(out, ss)
            out.write("  SY LAYERED\n")
            write_array(out, sy)
            out.write("END GRIDDATA" + text.split("END GRIDDATA")[1])
        sfr = model / "hawea.sfr"
        lines = sfr.read_text().splitlines()
        start = lines.index("BEGIN PACKAGEDATA") + 1
        for j, group in enumerate(RID):
            parts = lines[start + j].split()
            assert int(parts[0]) == j + 1
            parts[9] = format(float(parts[9]) * d.mult[group], ".17g")
            lines[start + j] = " " + " ".join(parts)
        sfr.write_text("\n".join(lines) + "\n")
        if d.mult[6] != 1.0:
            with (model / "hawea.rch").open("w") as out:
                out.write("BEGIN OPTIONS\n READASARRAYS\nEND OPTIONS\n")
                for p in range(259):
                    g = np.zeros(a.shape)
                    g[a] = d.period(p).recharge / (m.dx * m.dy)
                    assert not np.any(g[1:])
                    out.write(f"BEGIN PERIOD {p + 1}\n  RECHARGE\n")
                    write_array(out, g[:1])
                    out.write("END PERIOD\n")
        if d.mult[9] != 1.0:
            wel = model / "hawea.wel"
            lines = wel.read_text().splitlines()
            for i, line in enumerate(lines):
                parts = line.split()
                if len(parts) == 4 and parts[0].isdigit() and float(parts[3]) > 0:
                    parts[3] = format(float(parts[3]) * d.mult[9], ".17g")
                    lines[i] = " ".join(parts)
            wel.write_text("\n".join(lines) + "\n")
        with ZipFile(CACHE / f"{tag}_mf6.zip", "w", compression=ZIP_DEFLATED) as arc:
            for path in sorted(model.iterdir()):
                arc.write(path, "model/" + path.name)
        setup_file = (CACHE / f"{tag}.dw").resolve()
        prepare_mf6_setup(model_directory=model, setup_file=setup_file, overwrite=True)
    prepared = setup(setup_file)
    for field, val in (("kx", hk), ("ky", hk), ("kz", hk), ("ss", ss), ("sy", sy)):
        np.testing.assert_allclose(
            getattr(prepared.model, field)[a], val[a], atol=0, rtol=1e-12
        )
    check = Joint()
    check.prepared = prepared
    for p in range(259):
        f, g = d.period(p), check.period(p)
        for name in (
            "rhs",
            "conduct",
            "stage",
            "inflow",
            "wells",
            "nodes",
            "recharge",
            "injection",
            "ghb",
            "lake",
            "abstraction",
        ):
            np.testing.assert_allclose(
                getattr(f, name), getattr(g, name), rtol=1e-11, atol=1e-10
            )
    print("Verified 259 periods", setup_file, flush=True)


def verify(tag, states=None):
    fit = Fit()
    z = np.load(CACHE / f"{tag}_z.npy")
    dom = fit.dom
    dom.set_field(*fit.field(z))
    t = fit.t
    prepared = setup(CACHE / f"{tag}.dw")
    m, a = prepared.model, dom.active
    if states is None:
        states = np.load(CACHE / f"{tag}_heads.npy", mmap_mode="r")
    guess = m.initial.copy()
    out = np.full(t.number, np.nan)
    trace = []
    with simulation(prepared, steady_seed(), m.kx) as (solver, advance):
        for i, (p, s, _) in enumerate(dom.seq):
            guess[a] = states[i]
            if not np.isfinite(guess[a]).all() or not np.any(guess[a]):
                raise ArithmeticError("missing head")
            h, metrics = advance(p, s, guess=guess)
            router = solver._session._npf662_workspace_holder["workspace"].sfr_routers[
                0
            ]
            q = -router.exchange.numpy().copy()
            q0, dq, cross = dom.leakage(dom.period(p), h[a])
            metrics["max_head_difference"] = np.max(abs(h[a] - guess[a]))
            metrics["max_sfr_difference"] = np.max(abs(q - q0))
            if s == 4:
                ix, y, *_ = t.operator(p, h[a], (q, dq, cross))
                out[ix] = y
            trace.append(metrics)
            if i % 200 == 0:
                print("verify", i, metrics, flush=True)
    frame = pd.DataFrame(trace)
    if not np.isfinite(frame.to_numpy()).all() or not np.isfinite(out).all():
        raise ArithmeticError("non-finite result")
    if (
        frame.relative_imbalance.max() > 2e-6
        or frame.head_residual.max() > 1e-6
        or frame.max_head_difference.max() > 2e-6
        or frame.max_sfr_difference.max() > 1e-5
    ):
        raise ArithmeticError(frame.max())
    print(frame.max(), fit.score(z, out))
    frame.to_csv(CACHE / f"{tag}_balance.csv", index=False, float_format="%.12g")
    np.save(CACHE / f"{tag}_verified.npy", out)


if __name__ == "__main__":
    import sys

    build(sys.argv[1])
    verify(sys.argv[1])
