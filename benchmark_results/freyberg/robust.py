"""Small-observation, cellwise Freyberg inversion with uncertainty in recharge."""

import sys
import time

import numpy as np
from scipy.optimize import minimize

from freyberg.adjoint import ForwardFailure, Inverse, misfit
from freyberg.design import MONTHS, SIGMA
from freyberg.rank_test import contract
from freyberg.stress import data, prior

CUTOFF = 2.0


def linear_fit(j, b, draw, cutoff=CUTOFF):
    """Solve 0.5 ||z-draw||^2 + rho(Jz-b) by reweighting in observation space."""
    if (
        j.ndim != 2
        or draw.shape != (j.shape[1],)
        or b.shape != (j.shape[0],)
        or not all(np.isfinite(x).all() for x in (j, b, draw))
    ):
        raise ValueError("Expected a finite Jacobian, target and prior draw")
    if cutoff is not None and (not np.isfinite(cutoff) or cutoff <= 0):
        raise ValueError("Invalid loss cutoff")
    gram = j @ j.T
    rhs = b - j @ draw
    scale = np.ones(len(rhs))
    for _ in range(15):
        a = np.linalg.solve(gram + np.diag(scale), rhs)
        if cutoff is None:
            break
        next_scale = np.hypot(1.0, (gram @ a - rhs) / cutoff)
        if np.max(abs(scale - next_scale)) < 1e-7:
            break
        scale = next_scale
    return draw + j.T @ a


def measured(inv, z, ix):
    return inv.solve(z)[MONTHS][:, ix]


def objective(residual, z, cutoff):
    return misfit(residual, SIGMA, cutoff)[0] + 0.5 * z @ z


def linearize(inv, z, ix, y):
    j = inv.solve(z, (ix, y), jacobian=True) / SIGMA
    if not np.isfinite(j).all():
        raise ArithmeticError("Invalid observation Jacobian")
    return j


def initialize(*, reuse=None):
    p, ix, y = data()
    inv = Inverse(regional=True, fast=True)
    start = time.process_time()
    z = np.zeros(3 * inv.d.n + 4)
    sim = measured(inv, z, ix)
    if reuse is None:
        j = linearize(inv, z, ix, y)
    else:
        # At z=0 the observation Jacobian depends only on the cells, never on y.
        old_ix, j = reuse
        np.testing.assert_array_equal(old_ix, ix)
    print("prior J", p, time.process_time() - start, flush=True)
    new = linear_fit(j, ((y - sim) / SIGMA).ravel(), z)
    cost = objective(sim - y, z, CUTOFF)
    for factor in (1.0, 0.5, 0.25, 0.125):
        trial = new * factor
        if abs(trial).max() > 6:
            continue
        try:
            h = measured(inv, trial, ix)
        except (ForwardFailure, ArithmeticError):
            continue
        if objective(h - y, trial, CUTOFF) < cost:
            z, sim = trial, h
            break
    print("init", objective(sim - y, z, CUTOFF), z[-4:], flush=True)
    np.savez(
        "initial.npz", z=z, sim=sim, j=j, cpu=time.process_time() - start, ix=ix, y=y
    )
    jac = linearize(inv, z, ix, y)
    np.savez(
        "second.npz", z=z, sim=sim, j=jac, cpu=time.process_time() - start, ix=ix, y=y
    )
    print("second J", time.process_time() - start, flush=True)
    return ix, j


def preconditioner(j):
    # Thin SVD includes all observable directions, even when columns are correlated.
    _, s, v = np.linalg.svd(j, full_matrices=False)
    return lambda x: contract(x, s, v)


def optimize(inv, ix, y, draw, start, transform, limit, cutoff=CUTOFF):
    """Use a finite feasible iterate even if a nonlinear line search fails."""
    best = None
    initial = None
    rejected = 0
    if limit < 1:
        raise ValueError("Expected a positive step budget")
    calls = steps = 0
    fallbacks = inv.fallbacks

    class RejectedTrial(Exception):
        pass

    def fun(u):
        nonlocal best, rejected, initial, calls
        calls += 1
        try:
            with np.errstate(over="raise", invalid="raise"):
                z = start + transform(u)
            if not np.isfinite(z).all():
                raise ArithmeticError("Nonfinite parameter step")
            if abs(z).max() > 6:
                raise FloatingPointError("Latent trust region exceeded")
            value, grad = inv.solve(z, (ix, y), cutoff=cutoff)
            delta = z - draw
            value += 0.5 * delta @ delta
            grad = transform(grad + delta)
            if not np.isfinite(value) or not np.isfinite(grad).all():
                raise ArithmeticError("Nonfinite objective")
        except (ArithmeticError, ForwardFailure):
            # A bad trial must not replace a valid solution. A bad starting
            # point has no safe fallback and is reported to the caller.
            if best is None:
                raise
            rejected += 1
            raise RejectedTrial from None
        if best is None or value < best[0]:
            best = (value, z.copy(), np.linalg.norm(grad), u.copy(), grad.copy())
        if initial is None:
            initial = value
        return value, grad

    def accepted(_x):
        nonlocal steps
        steps += 1

    u = np.zeros_like(start)
    status = "step budget exhausted"
    while steps < limit:
        try:
            result = minimize(
                fun,
                u,
                jac=True,
                method="L-BFGS-B",
                callback=accepted,
                options={"maxiter": limit - steps, "gtol": 1e-5, "ftol": 1e-10},
            )
            status = str(result.message)
            break
        except RejectedTrial:
            # A numerical failure is not evidence of convergence. Use a
            # bounded backtrack in whitened coordinates and reset L-BFGS.
            value, _, norm, u, g = best
            if norm <= 1e-5:
                status = "small gradient at best feasible point"
                break
            for k in range(1, 13):
                trial = u - g * (2.0 ** (-k) / max(1.0, norm))
                try:
                    trial_cost, _ = fun(trial)
                except RejectedTrial:
                    continue
                if trial_cost < value:
                    u = trial
                    steps += 1
                    break
            else:
                status = "stalled after 12 backtracks"
                break
    if best is None:
        raise ArithmeticError("No valid iterate")
    return best[1], {
        "cost": best[0],
        "initial": initial,
        "fallbacks": inv.fallbacks - fallbacks,
        "rejected": rejected,
        "nfev": calls,
        "nit": steps,
        "status": status,
        "gradient": best[2],
    }


def center(cutoff=CUTOFF, *, posterior=True):
    p, ix, y = data()
    with np.load("second.npz") as a:
        np.testing.assert_array_equal(a["ix"], ix)
        np.testing.assert_array_equal(a["y"], y)
        z, h, j, base = a["z"], a["sim"], a["j"], float(a["cpu"])
    inv = Inverse(regional=True, fast=True)
    start = time.process_time()
    zero = np.zeros_like(z)
    proposal = linear_fit(j, (y - h).ravel() / SIGMA + j @ z, zero, cutoff)
    if abs(proposal).max() <= 6:
        try:
            sim = measured(inv, proposal, ix)
        except (ForwardFailure, ArithmeticError):
            pass
        else:
            if objective(sim - y, proposal, cutoff) < objective(h - y, z, cutoff):
                z = proposal
    z, info = optimize(inv, ix, y, zero, z, preconditioner(j), 30, cutoff)
    sim = measured(inv, z, ix)
    elapsed = base + time.process_time() - start
    print("map", p, elapsed, info, z[-4:], flush=True)
    tag = "map" if cutoff is not None else "gaussian"
    np.savez(f"{tag}.npz", z=z, sim=sim, cpu=elapsed, **info)
    if posterior and cutoff is not None:
        jac = linearize(inv, z, ix, y)
        np.savez(
            "linear.npz",
            j=jac,
            cpu=base + time.process_time() - start,
            ix=ix,
            y=y,
            z=z,
            sim=sim,
        )


def ensemble(first=0, end=32):
    p, ix, y = data()
    d = prior(ix)
    inv = Inverse(regional=True, fast=True)
    with np.load("linear.npz") as a:
        np.testing.assert_array_equal(a["ix"], ix)
        np.testing.assert_array_equal(a["y"], y)
        j, z, h = a["j"], a["z"], a["sim"]
    start = time.process_time()
    transform = preconditioner(j)
    for i in range(first, end):
        draw = d.prior[i]
        target = y + d.noise[i][:, ix]
        init = linear_fit(j, (target - h).ravel() / SIGMA + j @ z, draw)
        if abs(init).max() > 6:
            init = z
        try:
            fit, info = optimize(inv, ix, target, draw, init, transform, 8)
        except (ForwardFailure, ArithmeticError):
            # Keep the member's requested prior and data perturbations. Only
            # the starting location changes. Never drop a difficult member.
            fit, info = optimize(inv, ix, target, draw, z, transform, 8)
            info["rejected"] += 1
        sim = measured(inv, fit, ix)
        cpu = time.process_time() - start
        np.savez(f"rml{i}.npz", z=fit, sim=sim, cpu=cpu, **info)
        print(
            "fit",
            p,
            i,
            cpu,
            info["initial"],
            info["cost"],
            info["rejected"],
            flush=True,
        )
        start = time.process_time()


if __name__ == "__main__":
    if sys.argv[1] == "init":
        initialize()
    elif sys.argv[1] == "map":
        center()
    elif sys.argv[1] == "gaussian":
        center(None)
    elif sys.argv[1] == "ensemble":
        ensemble(*map(int, sys.argv[2:]))
    else:
        raise ValueError(sys.argv[1])
