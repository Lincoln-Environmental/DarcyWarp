"""Centred hydraulic derivatives with simultaneous nonzero T, source and river changes."""

import json

import numpy as np

from .errors import Errors
from .fit import Problem, innovations
from .model import OUT, Clock, Model


def check(stage):
    m = Model(stage)
    try:
        clock = Clock(m)
        p = Problem(m, Errors(0))
        rng = np.random.default_rng(823)
        z = rng.normal(size=m.map.n) * 0.25
        p.noise = innovations(0, 1, len(p.e.y))[0]
        p.prior = rng.normal(size=m.map.n)
        v = rng.normal(size=m.map.n)
        w = rng.normal(size=len(p.e.y))
        rec = {}
        for cutoff in (None, 2.0):
            p.cutoff = cutoff
            _, g = p.cost(z)
            dirs = {"joint": v}
            if cutoff is None:
                a, b = p.jvp(v) @ w, p.vjp(w) @ v
                rec["transpose"] = abs(a - b) / max(abs(a), abs(b))
                if stage == "joint":
                    for key, s in m.map.parts.items():
                        d = np.zeros_like(v)
                        d[s] = v[s]
                        dirs[key] = d
            for key, d in dirs.items():
                step = 2.0e-5
                fd = (p.cost(z + step * d, False) - p.cost(z - step * d, False)) / (
                    2 * step
                )
                rec[key if cutoff is None else "robust"] = {
                    "fd": fd,
                    "grad": g @ d,
                    "error": abs(fd - g @ d) / max(abs(fd), 1.0e-8),
                }
        print(stage, rec, clock.read(), flush=True)
        assert rec["transpose"] < 1.0e-6 and all(
            r["error"] < 1.0e-5 for r in rec.values() if isinstance(r, dict)
        )
        (OUT / f"check_{stage}.json").write_text(
            json.dumps(dict(**rec, **clock.read()), indent=2) + "\n"
        )
    finally:
        m.close()


if __name__ == "__main__":
    check("joint")
    check("linked")
