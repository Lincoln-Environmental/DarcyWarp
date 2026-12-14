"""Rebuild ORC zone masks and pilot locations without reading any calibrated parameters."""

import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator

from run_dw import setup

SOURCE = "1e76483203312c3666c8fc54b441df96a1f33a8d"
FILE = Path("blank_zones.npz")
INFLOW = ["main", "mang", "se", "all"]


def build(root):
    def read(name):
        if "/" not in name:
            name = "model_build/processed_input_data/" + name
        return io.BytesIO(
            subprocess.check_output(
                ["git", "-C", str(root), "show", f"{SOURCE}:{name}"]
            )
        )

    pilots = pd.read_csv(
        read("model_parameterisation/processed_data/pilot_points.csv"), index_col=0
    )
    pilots = pilots.drop([f"h_flat{n}" for n in range(40, 45)])
    active = setup().model.active[0]
    lake = (np.loadtxt(read("lake_array.txt")) >= 0) & active
    moraine = np.loadtxt(read("model_build/base_data/moraine.txt")) == 1
    terrace = np.loadtxt(read("zone_terrace.txt")) == 1
    special = np.loadtxt(read("param_zones.txt")).astype(int)
    bar = np.zeros_like(lake)
    i, j = np.where(lake)
    for col in np.unique(j):
        bar[i[j == col].max(), col] = True
    for row in np.unique(i):
        if not bar[row].any():
            bar[row, j[i == row].max()] = True
    hill = pd.read_csv(read("catchment_locs.csv"), index_col=0).drop(
        ["Grandview Creek", "John Creek"]
    )
    race = pd.read_csv(read("race_loc_data.csv"), index_col=0)
    inlet = np.full((3, *active.shape), -1, np.int8)
    for a in pd.concat([hill, race]).itertuples():
        ix = a.k, a.i, a.j
        assert active[a.i, a.j] and inlet[ix] in (-1, INFLOW.index(a.param))
        inlet[ix] = INFLOW.index(a.param)
    np.savez_compressed(
        FILE,
        point=pilots[["i", "j"]].to_numpy(int),
        names=np.asarray(pilots.index, dtype=str),
        terrace_point=(pilots.group == "ter").to_numpy(),
        lake=lake,
        bar=bar,
        moraine=moraine,
        terrace=terrace,
        special=special,
        inlet=inlet,
    )
    print(
        "pilots, bar, lake, moraine", len(pilots), bar.sum(), lake.sum(), moraine.sum()
    )


def maps(m):
    with np.load(FILE) as data:
        a = m.active[0]
        rows = np.argwhere(a)
        terrace = data["terrace"][a]
        lake = data["lake"][a]
        bar = data["bar"][a]
        mor = data["moraine"][a]
        pts = data["point"]
        names = data["names"].tolist()
        inlet = data["inlet"][m.active]
        point = data["terrace_point"]
        special = data["special"][a]
    k = np.zeros((len(rows), len(pts) + 3))
    for group in [True, False]:
        chosen = np.where(point == group)[0]
        use = terrace == group
        rb = RBFInterpolator(
            pts[chosen], np.eye(len(chosen)), kernel="multiquadric", epsilon=1
        )
        k[np.ix_(use, chosen)] = rb(rows[use])
    k[lake] = 0.0
    k[lake, -3] = 1.0
    region = np.where(terrace, 1, np.maximum(0, special + 1))
    region[lake] = 4
    region = np.tile(region, 3)
    k = np.tile(k, (3, 1))
    low = np.r_[np.zeros_like(bar), bar | mor, bar]
    high = np.r_[mor, np.zeros(2 * len(bar), dtype=bool)]
    for ix, flag in [(-2, high), (-1, low)]:
        k[flag] = 0.0
        k[flag, ix] = 1.0
        region[flag] = 7 + ix
    np.testing.assert_allclose(k.sum(1), 1.0, atol=1.0e-10)
    sy = k[: m.unconf, :-1].copy()
    sy[:, -2] = 0.0  # lake stage is prescribed. Keep uniform yield there.
    sy = np.delete(sy, -2, axis=1)
    ss = np.eye(3)[np.where(low, 2, np.where(high, 1, 0))]
    return names, k, sy, ss, region, inlet


if __name__ == "__main__":
    import sys

    build(sys.argv[1])
