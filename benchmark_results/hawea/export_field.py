"""Prepare and verify an experimental DW setup with just K replaced."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup, prepare_mf6_setup

from linearize import basis, evaluate
from run_dw import setup
from windows import design


def write_setup(src, hk, target):
    m = src.model
    with TemporaryDirectory() as tmp, ZipFile("hawea-mf6.zip") as archive:
        model = Path(tmp) / "model"
        model.mkdir()
        for item in archive.namelist():
            if not item.startswith("model/"):
                continue
            (model / Path(item).name).write_bytes(archive.read(item))
        npf = model / "hawea.npf"
        header = npf.read_text().split("  K LAYERED\n")[0]
        with npf.open("w") as stream:
            stream.write(header + "  K LAYERED\n")
            for v in hk:
                stream.write("    INTERNAL\n")
                np.savetxt(stream, v, fmt="%.17g")
            stream.write("END GRIDDATA\n")
        prepare_mf6_setup(model_directory=model, setup_file=target, overwrite=True)
    dst = PreparedSetup(path=target.resolve())
    assert len(dst.model.periods) == 259
    for name in ("kx", "ky", "kz"):
        np.testing.assert_array_equal(getattr(dst.model, name)[m.active], hk[m.active])
    for name in ("active", "interfaces", "ss", "sy", "initial", "cell_type"):
        np.testing.assert_array_equal(getattr(dst.model, name), getattr(m, name))
    return dst


def export(which, half=False):
    obs = design(which)
    p = int(obs.nper.min())
    obs = obs[(obs.nper == p) & (obs.split == "fit")]
    out = Path("results") / which
    src = setup()
    m = src.model
    logk = basis(m) @ np.load(out / "controls.npy")
    if half:
        logk *= 0.5
    suffix = "_half" if half else ""
    hk = m.kx.copy()
    hk[m.active] *= np.exp(logk)
    target = out / f"experimental{suffix}.dw"
    dst = write_setup(src, hk, target)
    baseline = evaluate(src, logk, obs, p, p)[0]
    check = evaluate(dst, np.zeros_like(logk), obs, p, p)[0]
    np.testing.assert_allclose(check, baseline, rtol=0, atol=1.0e-8)
    pd.DataFrame(
        {"name": obs.name, "in_memory": baseline, "from_export": check}
    ).to_csv(out / f"export_check{suffix}.csv", index=False, float_format="%.12g")
    print(target, len(check), np.max(abs(check - baseline)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["temporal", "spatial"])
    parser.add_argument(
        "--half", action="store_true", help="apply half of the log K change"
    )
    args = parser.parse_args()
    export(args.experiment, half=args.half)
