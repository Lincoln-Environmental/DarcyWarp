"""Read the archived final Hāwea v1d NWT arrays, retaining printed precision."""

from pathlib import Path

import flopy
import numpy as np


def read(root):
    root = Path(root)

    def file(k):
        return root / ("final_opt_model." + k)

    def grids(k):
        out = []
        with file(k).open() as f:
            for line in f:
                if not line.startswith("INTERNAL"):
                    continue
                grid = np.fromstring("".join(next(f) for i in range(235)), sep=" ")
                out.append(grid.reshape(235, 170))
        return np.array(out)

    def lists(k, n, c):
        blocks = []
        with file(k).open() as f:
            next(f)
            next(f)
            for p in range(259):
                row = next(f)
                assert int(row.split()[0]) == n
                blocks.append(
                    np.fromstring("".join(next(f) for i in range(n)), sep=" ").reshape(
                        n, c
                    )
                )
        return np.array(blocks)

    schedule = [line.split() for line in file("dis").read_text().splitlines()[-259:]]
    expected = [(1.0, 1, 1.2, "SS")] + [(7.0, 7, 1.2, "TR")] * 258
    assert [(float(a), int(b), float(c), f) for a, b, c, f in schedule] == expected
    assert all(
        float(row.split()[1]) == 1
        for row in file("upw").read_text().splitlines()
        if row.startswith("CONSTANT")
    )
    levels = grids("dis")
    bas = grids("bas")
    upw = grids("upw")
    ib = bas[:3].astype("i4")
    model = {
        "ib": ib,
        "top": levels[0],
        "bot": levels[1:],
        "strt": bas[3:],
        "hk": upw[[0, 3, 5]],
        "ss": upw[[1, 4, 6]],
        "sy": upw[2],
        "rech": grids("rch"),
        "ghb": lists("ghb", 2672, 5),
        "wel": lists("wel", 534, 4),
        "streams": lists("str", 419, 10),
    }
    assert model["rech"].shape == (259, 235, 170)
    hds = flopy.utils.HeadFile(file("hds"))
    assert hds.get_kstpkper() == [(0, 0)] + [(4, p) for p in range(1, 259)]
    model.update(head=hds.get_alldata(), time=np.array(hds.get_times()))
    return model


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    m = read("nwt")
    np.savez("data/nwt.npz", **m)
