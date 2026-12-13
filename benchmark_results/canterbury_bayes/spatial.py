"""Attribute held-out error to tiles after the fits are frozen."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .errors import FOLDS
from .model import OUT
from .score import archive, conditioning, observations


def members(fold):
    yield "centre+GP", np.load(OUT / "prior.npz")["pred"][:1]
    df, _, pred = archive(f"map{fold}_joint_spatial")
    yield "MAP", pred[[df.loss.idxmin()]]
    path = OUT / f"rml{fold}.csv"
    if path.exists():
        df = pd.read_csv(path)
        saved = np.load(OUT / f"rml{fold}_0.npz")["pred"]
        yield "RML", saved[df[df.member < 16].groupby("member").loss.idxmin()]
    stem = f"ies{fold}_16"
    if (OUT / f"{stem}.npz").exists():
        table = pd.read_csv(OUT / f"{stem}_accepted.csv")
        with np.load(OUT / f"{stem}.npz") as saved:
            match = saved["indices"][table.step == 6]
            if len(match):
                yield "IES", saved["pred"][match[0]]


def tiles():
    _, xy, y, _, _ = observations()
    result = []
    for fold in FOLDS:
        e, gain, s = conditioning(fold, "spatial")
        where = xy[e.test]
        dist = cKDTree(e.xy).query(where)[0] * 0.1
        for method, pred in members(fold):
            raw = pred[:, e.test].mean(axis=0)
            mu = raw + gain @ (e.y - pred[:, e.train].mean(axis=0))
            error = mu - y[e.test]
            for tile in np.unique(e.blocks[e.test]):
                keep = e.blocks[e.test] == tile
                row, col = (where[keep][0] // 20) * 20
                result.append(
                    {
                        "fold": fold,
                        "method": method,
                        "tile": tile,
                        "row": row,
                        "col": col,
                        "n": int(keep.sum()),
                        "nearest_km": dist[keep].mean(),
                        "discrepancy_sd": s[keep].mean(),
                        "bias": error[keep].mean(),
                        "raw_rmse": np.sqrt(
                            np.mean((raw[keep] - y[e.test][keep]) ** 2)
                        ),
                        "rmse": np.sqrt(np.mean(error[keep] ** 2)),
                        "sse_share": np.sum(error[keep] ** 2) / np.sum(error**2),
                    }
                )
    df = pd.DataFrame(result)
    df.to_csv(OUT / "tiles.csv", index=False, float_format="%.11g")
    print(
        df.sort_values("sse_share")
        .groupby(["fold", "method"])
        .tail(1)
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    tiles()
