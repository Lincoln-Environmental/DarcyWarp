"""Full-time multiple right-hand-side adjoint and tangent for the Hāwea fit."""

import os
import time
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from all_targets import Targets
from full_operator import Domain
from linearize import basis

WORK = Path("cache/continuous")
OUT = Path("results/continuous")


class Solves:
    """Sparse solves with a true residual check on every right-hand side."""

    def __init__(self, domain):
        self.domain = domain
        self.engine = None
        self.error = 0.0
        if os.getenv("HAWEA_FRONT") == "1":
            from front_solve import Direct

            self.engine = Direct(domain)

    def solve(self, d, b, transpose=False):
        a = self.domain.matrix(d)
        if transpose:
            a = a.T
        engine = self.engine
        if engine is None or d.cross:
            factor = splu(
                a.tocsc(),
                permc_spec="MMD_AT_PLUS_A",
                diag_pivot_thresh=0.0,
                options={"SymmetricMode": True},
            )
        else:
            factor = engine.factor(d, transpose)
        x = factor.solve(b)
        base = np.maximum(np.linalg.norm(b, axis=0), 1e-20)
        for n in range(3):
            residual = b - a @ x
            ratio = np.max(np.linalg.norm(residual, axis=0) / base)
            if ratio < 1e-8:
                self.error = max(self.error, float(ratio))
                return x
            if n < 2:
                x += factor.solve(residual)
        raise ArithmeticError(("linear residual", ratio))


def progress(step, start, linear):
    if step % 50 == 0 or step == 1806:
        print(
            "step",
            step,
            round(time.perf_counter() - start, 2),
            "max solve error",
            linear.error,
            flush=True,
        )


def reverse(domain, states, terms, weights):
    """A(t)^T lambda(t) = projected data seed + old-storage carry from t+1."""
    linear = Solves(domain)
    gradient = np.zeros((domain.n, weights.shape[1]))
    carry = np.zeros_like(gradient)
    start = time.perf_counter()
    max_rhs = 0.0
    for step in reversed(range(len(domain.seq))):
        p, s, _ = domain.seq[step]
        old = states[max(0, step - 1)]
        d = domain.evaluate(states[step], old, step)
        max_rhs = max(max_rhs, np.max(abs(d.rhs / d.diag)))
        if s == 4:
            i, j, v = terms[p]
            np.add.at(carry, j, v[:, None] * weights[i])
        lam = linear.solve(d, carry, True)
        gradient += domain.k_matrix(d).T @ lam
        carry = domain.storage_old(old, step)[:, None] * lam
        progress(step, start, linear)
    print("max restored diagonal-scaled residual", max_rhs, flush=True)
    return gradient, linear.error, max_rhs


def tangent(domain, states, terms, directions, ntarget):
    linear = Solves(domain)
    x = np.zeros_like(directions)
    out = np.zeros((ntarget, directions.shape[1]))
    start = time.perf_counter()
    for step, (p, s, _) in enumerate(domain.seq):
        old = states[max(0, step - 1)]
        d = domain.evaluate(states[step], old, step)
        rhs = (
            domain.storage_old(old, step)[:, None] * x + domain.k_matrix(d) @ directions
        )
        x = linear.solve(d, rhs)
        if s == 4:
            i, j, v = terms[p]
            np.add.at(out, i, v[:, None] * x[j])
        progress(step, start, linear)
    return out, linear.error


def baseline():
    """Save every accepted native DW head, including steady state."""
    from run_dw import simulation, steady_seed

    domain = Domain()
    WORK.mkdir(parents=True, exist_ok=True)
    states = np.lib.format.open_memmap(
        WORK / "states.npy",
        mode="w+",
        dtype="float64",
        shape=(len(domain.seq), domain.n),
    )
    with simulation(domain.prepared, steady_seed(), domain.model.kx) as (_, advance):
        for step, (p, s, _) in enumerate(domain.seq):
            h, _ = advance(p, s)
            states[step] = h[domain.active]
            if s == 4 or step == 0:
                print("prior", p, s, flush=True)
    states.flush()


def pullback():
    domain = Domain()
    targets = Targets(domain)
    states = np.load(WORK / "states.npy", mmap_mode="r")
    pred, terms = targets.predict(domain, lambda p: states[7 * p - 2])
    q = targets.projection(pred)
    wq = targets.w[:, None] * q
    gradient, err, scaled = reverse(domain, states, terms, wq)
    B = basis(domain.model)
    G = B.T @ gradient
    u, s, _ = np.linalg.svd(G, full_matrices=False)
    V = u[:, s > s[0] * 1e-10]
    print(
        "singular values",
        s,
        "control gradient",
        np.linalg.norm(G @ (q.T @ (targets.w * (pred - targets.y)))),
        flush=True,
    )
    np.savez(
        WORK / "reverse.npz",
        q=q,
        pred=pred,
        gradient=gradient,
        V=V,
        err=err,
        scaled=scaled,
    )
    return domain, targets, states, terms, B


def pushforward(domain, targets, states, terms, B):
    with np.load(WORK / "reverse.npz") as r:
        directions = B @ r["V"]
        comparison = r["gradient"].T @ directions
        q = r["q"]
    J, err = tangent(domain, states, terms, directions, targets.number)
    check = q.T @ (targets.w[:, None] * J)
    relative = np.linalg.norm(comparison - check) / np.linalg.norm(check)
    print("adjoint-tangent discrepancy", relative, flush=True)
    if not relative < 1e-7:
        raise ArithmeticError("full-time dot product check failed")
    np.savez(WORK / "tangent.npz", J=J, err=err, relative=relative)


if __name__ == "__main__":
    pushforward(*pullback())
