"""Continuous nonlinear Hāwea runs and water budgets for joint calibration."""

import time

import numpy as np
from scipy.sparse.linalg import splu

from history import Solves, Targets
from joint_adjoint import CACHE
from joint_physics import GROUPS, RID, Joint
from run_dw import steady_seed

FLUX = ["recharge", "injection", "pumped", "lake", "storage", *GROUPS, "closure"]
SITES = ["h_g40_0041", "h_g40_0366", "h_g40_0367", "h_g40_0415", "h_g40_0416"]


class Stepper:
    """Modified Newton with factor refresh and residual-based acceptance."""

    def __init__(self, d):
        self.dom = d
        self.solver = Solves(d)
        self.stats = []
        self.retries = []

    def advance(self, old, step, guess=None, tol=8.0e-11):
        try:
            return self._newton(old, step, guess, tol)
        except ArithmeticError as error:
            if not isinstance(error.args[0], tuple) or error.args[0][0] not in (
                "step descent",
                "step failure",
            ):
                raise
        # Large changes in saturation sometimes defeat the Newton line search.
        # Use shorter implicit durations only to construct starting guesses. The
        # accepted step must solve the unmodified balance from the same old heads.
        m = self.dom
        original = m.seq[step]
        p, s, factor = original
        count = len(self.stats)
        self.retries.append(step)
        print("retry", step, p, flush=True)
        try:
            for levels in (
                (0.25, 0.5),
                (0.015625, 0.0625, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875),
            ):
                trial = old
                try:
                    for duration in levels:
                        m.seq[step] = (
                            p,
                            s,
                            (factor or m.model.dx * m.model.dy / 7.0) / duration,
                        )
                        trial, _ = self._newton(old, step, trial, tol)
                        del self.stats[count:]
                    m.seq[step] = original
                    return self._newton(old, step, trial, tol)
                except ArithmeticError:
                    del self.stats[count:]
            m.seq[step] = original
            return self._newton(old, step, old, tol, limited=True)
        finally:
            m.seq[step] = original

    def _newton(self, old, step, guess, tol, limited=False):
        m = self.dom
        h = old.copy() if guess is None else guess.copy()
        factor = None
        refresh = 0
        last = np.inf
        base = 0
        for n in range(120 if limited else 55):
            d = m.evaluate(h, old, step)
            err = np.max(abs(d.rhs / d.diag))
            if err < tol and n:
                if not np.isfinite(h).all() or np.max(abs(h)) > 1e5:
                    raise ArithmeticError("invalid head")
                self.stats.append([step, n, refresh, err, np.max(abs(d.rhs))])
                return h, d
            if factor is None or err > 0.18 * last or n - base >= 6 or n >= 12:
                engine = self.solver.engine
                if engine is not None and not d.cross:
                    factor = engine.factor(d)
                else:
                    factor = splu(
                        m.matrix(d),
                        permc_spec="MMD_AT_PLUS_A",
                        diag_pivot_thresh=0.0,
                        options={"SymmetricMode": True},
                    )
                base = n
                refresh += 1
            change = factor.solve(d.rhs)
            if limited:
                change *= min(1.0, 2.0 / max(1.0e-15, np.max(abs(change))))
            if n >= 10 or np.max(abs(change)) > 80:
                start = np.linalg.norm(d.rhs / d.diag)
                for power in range(14):
                    trial = h + change * (0.5**power)
                    f = m.evaluate(trial, old, step)
                    if np.linalg.norm(f.rhs / d.diag) < start:
                        h = trial
                        break
                else:
                    if n != base:
                        factor = None
                        continue
                    raise ArithmeticError(("step descent", step, n, err))
            else:
                h += change
            last = err
        raise ArithmeticError(("step failure", step, err))


def budget(dom, h, d, p):
    f = dom.period(p)
    w = f.wells
    y = np.clip((h[f.ids] - w[:, 3]) / (w[:, 2] - w[:, 3]), 0.0, 1.0)
    pump = f.abstraction.sum() + np.sum(w[:, 1] * y * y * (3.0 - 2.0 * y))
    lake = np.sum(f.ghb * (f.lake - h))
    storage = dom.stor.numpy().sum()
    river = np.bincount(RID, weights=d.q, minlength=6)
    rch = f.recharge.sum()
    plus = f.injection.sum()
    closure = rch + plus - pump + lake - storage + river.sum()
    return np.r_[rch, plus, pump, lake, storage, river, closure]


def indices(t):
    return np.array([t.cell[t.h.index[t.h.site == name][0]] for name in SITES])


def forward(dom, tag=None, limit=None, tol=8e-11):
    t = Targets(dom)
    old = steady_seed()[dom.active]
    n = len(dom.seq) if limit is None else limit
    if tag:
        saved = np.lib.format.open_memmap(
            CACHE / f"{tag}_heads.npy", mode="w+", dtype=float, shape=(n, dom.n)
        )
    stepper = Stepper(dom)
    out = np.full(t.number, np.nan)
    cells = indices(t)
    gauge = []
    flux = []
    start = time.perf_counter()
    for step, (p, s, _) in enumerate(dom.seq[:n]):
        h, d = stepper.advance(old, step, tol=tol)
        if tag:
            saved[step] = h
            if step % 20 == 0 or step == n - 1:
                saved.flush()
                (CACHE / f"{tag}.progress").write_text(str(step))
        flux.append(budget(dom, h, d, p))
        if s == 4:
            ix, y, *_ = t.operator(p, h, (d.q, d.dq, d.cross))
            out[ix] = y
            gauge.append(h[cells])
        old = h
        if step % 100 == 0 or step == n - 1:
            print(
                tag,
                step,
                round(time.perf_counter() - start, 2),
                np.mean(stepper.stats, axis=0)[1:3],
                flush=True,
            )
    if limit is None and not np.isfinite(out).all():
        raise ArithmeticError("missing predictions")
    return {
        "pred": out,
        "end": old,
        "trace": np.asarray(stepper.stats),
        "retries": np.asarray(stepper.retries, dtype=int),
        "heads": np.asarray(gauge),
        "flux": np.asarray(flux),
        "elapsed": time.perf_counter() - start,
    }


if __name__ == "__main__":
    from joint_adjoint import seed

    d = Joint()
    d.set_field(seed(d), np.zeros(10))
    result = forward(d, limit=101)
    y = result["pred"]
    good = np.isfinite(y)
    print(
        "head delta", np.max(abs(y[good] - np.load(CACHE / "gradient.npz")["y"][good]))
    )
    print("worst closure", abs(result["flux"][:, -1]).max())
