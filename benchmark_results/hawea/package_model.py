"""Compile the stand-alone DW file and make a deterministic MF6 input ZIP."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup


def package():
    names = ["mfsim.nam"] + [
        "hawea." + ext
        for ext in [
            "nam",
            "tdis",
            "ims",
            "dis",
            "ic",
            "npf",
            "sto",
            "ghb",
            "wel",
            "rch",
            "sfr",
            "oc",
        ]
    ]
    with ZipFile("hawea-mf6.zip", "w") as archive:
        for name in names:
            path = Path("model") / name
            archive.writestr(
                ZipInfo(str(path)),
                path.read_bytes(),
                compress_type=ZIP_DEFLATED,
                compresslevel=9,
            )
        archive.writestr(
            ZipInfo("ORC-LICENSE.txt"), Path("ORC-LICENSE.txt").read_bytes()
        )
        archive.writestr(
            ZipInfo("CREDIT.txt"),
            "ORC Hāwea, 3d_v1d. © 2023 Otago Regional Council, CC BY 4.0.\nConverted from MODFLOW-NWT to MODFLOW 6 using SFR SIMPLE and Newton NPF.\nhttps://creativecommons.org/licenses/by/4.0/\nhttps://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/tree/1e76483203312c3666c8fc54b441df96a1f33a8d\n",
        )
    path = Path("model.dw")
    prepare_mf6_setup(model_directory="model", setup_file=path, overwrite=True)
    print("Wrote", path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    package()
