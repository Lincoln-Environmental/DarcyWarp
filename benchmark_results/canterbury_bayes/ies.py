"""Localised IES on standard-normal controls and symmetrically whitened innovations."""

import resource
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from ..canterbury_hybrid.ies import prepare, simulate
from ..freyberg.localizer import taper
from .errors import Errors
from .fit import innovations, save
from .model import CACHE, COUNTS, OUT, Model


def localizer(m, xy):
    weights = np.ones((len(xy), m.map.n))
    for name, field in m.map.fields.items():
        s = m.map.parts[name]
        if field.n > 1:
            weights[:, s.start + 1 : s.stop] = taper(cdist(xy, field.positions) / 20.0)
    return weights


class Driver:
    def __init__(self, fold, n):
        self.model = Model()
        self.flow = self.model.flow
        self.err = Errors(fold)
        self.map = SimpleNamespace(n=self.model.map.n, bounds=(-12.0, 12.0))
        self.y = np.zeros(len(self.err.y))
        self.w = np.ones(len(self.y))
        self.prior = (
            pd.read_csv(OUT / "prior.csv").iloc[1 : n + 1].reset_index(drop=True)
        )
        with np.load(OUT / "prior.npz") as data:
            self.x = data["z"][1 : n + 1]
            self.h = data["pred"][1 : n + 1]
        self.lookup = {round(z[0], 10): i for i, z in enumerate(self.x)}
        self.hits = []

    def evaluate(self, z, gradient=False):
        if self.lookup:
            i = self.lookup.pop(round(z[0], 10))
            np.testing.assert_allclose(z, self.x[i], atol=1.0e-10, rtol=1.0e-10)
            self.hits.append(i)
            self.pred = self.h[i]
            self.stats = (
                self.prior.iloc[i]
                .drop(["member", "build", "wall", "numerical", "peak_mib", *COUNTS])
                .to_dict()
            )
        else:
            self.pred = self.model.predict(z)
            self.stats = self.model.stats.copy()
        r = self.err.residual(self.pred)
        self.stats.update(
            loss=0.5 * (r @ r + z @ z),
            data=0.5 * r @ r,
            penalty=0.5 * z @ z,
            train_rmse=np.sqrt(np.mean((self.pred[self.err.train] - self.err.y) ** 2)),
        )


def run(fold, n, steps, regularised=False):
    start = perf_counter()
    stem = f"ies{fold}_{n}" + ("_reg" if regularised else "")
    if (OUT / f"{stem}.npz").exists():
        raise FileExistsError(stem)
    root = CACHE / stem
    root.mkdir(parents=True)
    p = Driver(fold, n)
    try:
        noise = innovations(fold, n, len(p.y))
        names = prepare(
            p,
            root,
            n,
            steps,
            initial=0.0,
            ensembles=(p.x, noise),
            localisation=localizer(p.model, p.err.xy),
            options={
                "par_sigma_range": 24,
                "ies_reg_factor": 1.0,
                "ies_use_approx": False,
                "ies_use_prior_scaling": True,
            }
            if regularised
            else None,
        )
        prep = perf_counter() - start
        frame, xs, preds, ends = simulate(p, root, 1800.0, n, transform=p.err.residual)
        if len(p.hits) != n:
            raise RuntimeError("Initial ensemble mismatch")
        # Charge cached common forwards as if this experiment ran in isolation.
        for key in ("wall", "numerical", "forward"):
            prefix = np.cumsum(p.prior[key].to_numpy()[p.hits])
            frame[key] += prefix[np.minimum(np.arange(len(frame)), n - 1)]
        frame["prep"] = prep
        frame["child_mib"] = (
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
        )
        save(stem + "_trials", frame, xs, preds, CACHE)
        accepted(
            stem,
            n,
            p.err,
            names,
            frame,
            xs,
            preds,
            np.asarray(ends) + p.prior.wall.sum(),
        )
    finally:
        p.model.close()


def accepted(stem, n, err, names, frame, xs, preds, ends):
    root = CACHE / stem
    record = []
    indices = []
    phi = pd.read_csv(root / "case.phi.actual.csv")
    for row in phi.itertuples():
        runs, it = int(row.total_runs), int(row.iteration)
        if runs > len(ends) * n:
            continue
        pars = pd.read_csv(root / f"case.{it}.par.csv", index_col=0)[names].to_numpy()
        distances = cdist(pars, xs[:runs], metric="chebyshev")
        match = np.argmin(distances, axis=1)
        # PEST++ exports six significant figures. Compare to full model inputs.
        np.testing.assert_allclose(pars, xs[match], atol=1.0e-9, rtol=5.1e-6)
        if len(match) != n or runs % n:
            raise RuntimeError("Unmatched accepted ensemble")
        sim = pd.read_csv(root / f"case.{it}.obs.csv", index_col=0)[
            [f"h{i}" for i in range(len(err.y))]
        ].to_numpy()
        expected = (preds[match][:, err.train] - err.y) @ err.white.T
        np.testing.assert_allclose(sim, expected, atol=1.0e-5, rtol=1.0e-5)
        indices.append(match)
        record.append(
            {
                "step": it,
                "runs": runs,
                "wall": ends[runs // n - 1],
                "numerical": frame.numerical.iloc[runs - 1],
                "prep": frame.prep.iloc[0],
                "mean_phi": row.mean,
            }
        )
    if not record:
        raise RuntimeError("No completed ensemble")
    pd.DataFrame(record).to_csv(OUT / f"{stem}_accepted.csv", index=False)
    frame.to_csv(OUT / f"{stem}.csv", index=False, float_format="%.12g")
    save_ensemble(stem, xs, preds, indices)
    print(stem, record[-1], flush=True)


def save_ensemble(stem, xs, preds, indices):
    """Keep large FP64 trial arrays in blocks of whole ensembles."""
    chunk = 128 if len(xs) > 144 else len(xs)
    for i in range(chunk, len(xs), chunk):
        np.savez_compressed(
            OUT / f"{stem}_trial{i}.npz", z=xs[i : i + chunk], pred=preds[i : i + chunk]
        )
    np.savez_compressed(
        OUT / f"{stem}.npz", z=xs[:chunk], pred=preds[:chunk], indices=indices
    )
