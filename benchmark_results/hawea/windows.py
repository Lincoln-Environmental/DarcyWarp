"""Select ORC targets without inspecting later residuals. Zero-based periods."""

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from linearize import basis, evaluate
from run_dw import saved_head, setup


def design(which):
    h = pd.read_csv("heads.csv")
    hf = h.group.isin(["h_hf", "h_hf_riv"])
    if which == "temporal":
        t = h[hf & h.nper.isin(range(1, 259, 13))].sort_values(["nper", "site"]).copy()
        t["split"] = np.where(t.nper <= 118, "fit", "later")
    elif which == "spatial":
        t = (
            h[
                ((h.group == "h_piezo") & (h.nper == 211))
                | (hf & h.nper.between(211, 215))
            ]
            .sort_values(["nper", "site"])
            .copy()
        )
        t["split"] = "fit"
        t.loc[t[t.group == "h_piezo"].index[::4], "split"] = "other_sites"
        t.loc[t.nper > 211, "split"] = "forecast"
        # Both original dry locations shown separately. Never fit a dry-cell sentinel.
        t.loc[
            t.site.isin(["h_g40_0013", "h_g40_0039"]) & (t.group == "h_piezo"), "split"
        ] = "dry"
    else:
        raise ValueError(which)
    assert t.sigma.gt(0).all() and t.weight.gt(0).all()
    return t.reset_index(drop=True)


def windows(t, which):
    if which == "spatial":
        yield 211, t.nper.max(), t
    else:
        for p, obs in t.groupby("nper"):
            yield p, p, obs


def fingerprint(model_path="model.dw"):
    h = hashlib.sha256()
    for name in [model_path, "heads.csv", "linearize.py", "direct.py", "run_dw.py"]:
        h.update(Path(name).read_bytes())
    return h.digest()


class Trial:
    def __init__(self, which, root=Path("cache")):
        self.model = setup()
        self.which = which
        self.B = basis(self.model.model)
        self.t = design(which)
        self.cache = root / which
        self.cache.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint()
        self.zero = np.zeros(self.B.shape[1])

    def simulate(self, z, t, derivatives=True):
        y = []
        wet = []
        g = []
        data = []
        logk = self.B @ z
        for start, stop, obs in windows(t, self.which):
            init = saved_head(start - 1)
            h = hashlib.sha256(self.fingerprint)
            h.update(init.tobytes())
            h.update(logk.tobytes())
            h.update(" ".join(obs.name).encode())
            base = self.cache / f"{start}_{stop}_{h.hexdigest()[:20]}"
            path = base.with_suffix(".npz")
            if not derivatives and not path.exists():
                path = base.with_suffix(".forward.npz")
            if not path.exists():
                before = time.time()
                res = evaluate(
                    self.model,
                    logk,
                    obs,
                    start,
                    stop,
                    derivatives=derivatives,
                    initial=init,
                )
                values = {
                    "pred": res[0],
                    "wet": res[1],
                    "stats": pd.DataFrame(res[2]).to_numpy(),
                }
                if derivatives:
                    values["G"] = (self.B.T @ res[3].T).T
                np.savez(path, **values)
                print(
                    "solved",
                    start,
                    stop,
                    len(obs),
                    derivatives,
                    round(time.time() - before, 1),
                    flush=True,
                )
            with np.load(path) as x:
                y.append(x["pred"])
                wet.append(x["wet"])
                data.append(x["stats"])
                if derivatives:
                    g.append(x["G"])
        return (
            np.concatenate(y),
            np.concatenate(wet),
            np.vstack(g) if derivatives else None,
            np.vstack(data),
        )
