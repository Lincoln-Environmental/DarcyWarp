"""All folds and IES sizes share exactly one prior simulation per draw."""

import numpy as np
import pandas as pd

from .model import CACHE, OUT, Clock, Model


def draws(n, d):
    return np.random.default_rng(71117).normal(size=(n, d))


def prior(start, stop):
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    model = Model()
    try:
        x = draws(stop, model.map.n)
        for i in range(start, stop):
            path = CACHE / f"prior{i}.npz"
            if path.exists():
                continue
            z = np.zeros(model.map.n) if i < 0 else x[i]
            clock = Clock(model)
            pred = model.predict(z)
            np.savez(
                path, pred=pred, z=z, **model.stats, **clock.read(), build=model.build_s
            )
            if i % 8 == 0 or i < 0:
                print(i, model.stats, clock.read(), flush=True)
    finally:
        model.close()


def collect():
    rows, x, pred = [], [], []
    for i in range(-1, 64):
        with np.load(CACHE / f"prior{i}.npz") as f:
            rows.append(
                dict(
                    member=i,
                    **{k: f[k].item() for k in f.files if k not in ("z", "pred")},
                )
            )
            x.append(f["z"])
            pred.append(f["pred"])
    pd.DataFrame(rows).to_csv(OUT / "prior.csv", index=False)
    np.savez_compressed(OUT / "prior.npz", z=x, pred=pred)


if __name__ == "__main__":
    prior(-1, 64)
    collect()
