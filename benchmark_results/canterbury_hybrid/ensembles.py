"""Paired prior and observation draws for localised PEST++ IES and RML."""

import numpy as np


def draws(p, n):
    prior = np.random.default_rng(4200).normal(size=(n, p.map.n))
    prior = np.clip(3.0 + prior @ p.map.root().T, *p.map.bounds)
    noise = np.random.default_rng(4201).normal(size=(n, len(p.y)))
    return prior, p.y + noise / p.w


def rml(mode, kind="original", n=16, pairs=12, width=12):
    """Fit paired perturbed targets with bound constraints in pilot coordinates."""
    import json

    import pandas as pd

    from .explore import contract, factor
    from .hydraulics import OUT
    from .optimise import Limits, Run
    from .problem import Problem

    stem = f"{kind}_rml_{mode}"
    base = f"{kind}_flat_baseline"
    p = Problem(kind)
    x = np.load(OUT / f"{base}.npz")["best"]
    try:
        setup = Run(p)
        prior, targets = draws(p, n)
        root = p.map.root()
        filename = OUT / f"{kind}_laplace.npz"
        if not filename.exists():
            sketch = factor(p, x, width)
            meta = setup.clock()
            np.savez_compressed(
                filename,
                s=sketch["s"],
                basis=sketch["basis"],
                dot=sketch["dot"],
                centre=x,
                **meta,
            )
        with np.load(filename) as data:
            np.testing.assert_array_equal(x, data["centre"])
            s, b = data["s"], data["basis"]
            if len(s) != width:
                raise ValueError("Mismatched sketch")
            meta = {k: data[k].item() for k in setup.clock()}
        rows, parameters, predictions = [], [], []
        for i in range(n):
            run = Run(p, Limits(pairs=pairs), seed=200 + i)
            p.target = targets[i]
            p.centre = prior[i]
            draw = np.linalg.solve(root, prior[i] - 3.0)
            step = root @ contract(draw, s, b)
            start = np.clip(x + step, *p.map.bounds)
            if mode == "local":
                run.stage(start, pairs, "rml")
            elif mode == "hybrid":
                # A paired sign probe in weak directions. Keep the same prior
                # target and perturbed head data through selection and refinement.
                from .explore import probe

                probe(run, start, "positive")
                probe(run, np.clip(x - step, *p.map.bounds), "negative")
                run.stage(run.best[1], pairs, "refine")
            else:
                raise ValueError(mode)
            for row in run.rows:
                rows.append(dict(member=i, **row))
            parameters.extend(run.params)
            predictions.extend(run.predictions)
            print(stem, i, run.best[0], run.clock(), flush=True)
        pd.DataFrame(rows).to_csv(
            OUT / f"{stem}.csv", index=False, float_format="%.12g"
        )
        np.savez_compressed(
            OUT / f"{stem}.npz",
            x=parameters,
            pred=predictions,
            prior=prior,
            targets=targets,
        )
        (OUT / f"{stem}.json").write_text(
            json.dumps(
                {"source": base, "sketch": meta, "members": n, "pairs": pairs}, indent=2
            )
            + "\n"
        )
    finally:
        p.flow.close()
