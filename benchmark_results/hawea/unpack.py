import shutil
import tempfile
from pathlib import Path

import py7zr


def unpack(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    seen = set()
    for f in sorted(folder.glob("final_opt_model.*.7z*")):
        with py7zr.SevenZipFile(f) as z, tempfile.TemporaryDirectory() as temp:
            name = f.name.split(".7z")[0]
            assert z.getnames() == [name] and z.archiveinfo().uncompressed < 60_000_000
            z.extractall(path=temp)
            with (
                (Path(temp) / name).open("rb") as src,
                (out / name).open("ab" if name in seen else "wb") as dst,
            ):
                shutil.copyfileobj(src, dst)
            seen.add(name)


if __name__ == "__main__":
    unpack(Path("source/optimisation/final_opt_models/3d_v1d"), Path("nwt"))
