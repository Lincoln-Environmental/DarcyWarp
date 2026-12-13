"""Transient native NPF adjoint for the no-channel-storage Freyberg setup."""

import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from DARCY_WARP_PACKAGE.mf6_import import _update_forcing
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization, observation_loss
from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
from freyberg.design import HDS, MONTHS, SIGMA, Design, bounded_yield, heads

REGIONAL = np.array([0.35, 0.35, 0.35, 0.20])


def misfit(residual, sigma=SIGMA, cutoff=None):
    """Cost and derivative wrt simulated heads for Gaussian or soft-L1 errors."""
    residual = np.asarray(residual, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if (
        sigma.shape not in ((), residual.shape)
        or not np.isfinite(sigma).all()
        or np.any(sigma <= 0)
    ):
        raise ValueError("Expected finite positive observation errors")
    with np.errstate(over="raise", invalid="raise"):
        cost, influence = observation_loss(residual / sigma, cutoff=cutoff)
        return cost, influence / sigma


class ForwardFailure(RuntimeError):
    """The nonlinear forward solve failed its acceptance check."""


class Inverse:
    def __init__(self, *, regional=False, fast=False):
        self.regional = regional
        self.fallbacks = 0
        self.options = (
            {
                "npf_kcycle_controls": NPF662KCycleControls(
                    cycle_kind="v", levels=4, coarse_sweeps=6
                )
            }
            if fast
            else {}
        )
        self.d = d = Design("model")
        self.setup = PreparedSetup(path=Path("frey.dw").resolve())
        m = self.setup.model
        assert np.array_equal(m.active, d.active)
        assert (
            len(self.setup.schedules) == 1
            and self.setup.schedules[0][2]["storage_weight"] is None
        )
        assert all(len(lengths) == 1 for _, lengths in m.periods)
        self.ref = heads(Path("model") / HDS)[:, d.active]
        self.forcings = []
        with self.setup.for_run(routing_backend="cpu") as reader:
            for p in range(max(MONTHS) + 1):
                f, _ = reader.read(kper=p, kstp=0)
                assert not f["bc_mask"].any()
                self.forcings.append(f)

        if regional:
            # On this specific input RHS consists solely of recharge, with WEL separate.
            for t, f in enumerate(self.forcings):
                rates = np.loadtxt(
                    Path("model") / f"freyberg6.rch_recharge_{t + 1}.txt"
                )
                expected = np.zeros(m.shape)
                expected[0] = np.where(d.active[0], rates * m.dx * m.dy, 0.0)
                np.testing.assert_allclose(
                    f["rhs"][d.active], expected[d.active], rtol=1e-7, atol=1e-12
                )

    def solve(
        self, z, targets=None, *, jacobian=False, linear=None, sigma=SIGMA, cutoff=None
    ):
        kwargs = {
            "jacobian": jacobian,
            "linear": linear,
            "sigma": sigma,
            "cutoff": cutoff,
        }
        try:
            return self._solve(z, targets, options=self.options, **kwargs)
        except (ForwardFailure, ArithmeticError):
            # Retry a failed short V-cycle solve with the standard K-cycle.
            # Keep exactly the same physics, model and acceptance tolerances.
            if not self.options or linear is not None:
                raise
            self.fallbacks += 1
            return self._solve(z, targets, options={}, **kwargs)

    def _solve(self, z, targets, *, options, jacobian, linear, sigma, cutoff):
        d = self.d
        m = self.setup.model
        a = m.active
        n = 3 * d.n
        z = np.asarray(z, dtype=float)
        if z.shape != (n + 4 * self.regional,) or not np.isfinite(z).all():
            raise ValueError("Expected one finite latent parameter vector")
        if targets is None and (linear is not None or jacobian):
            raise ValueError("Observation indices required")
        if targets is not None:
            idx, y = map(np.asarray, targets)
            if (
                idx.ndim != 1
                or not idx.size
                or idx.dtype.kind not in "iu"
                or np.any(idx < 0)
                or np.any(idx >= d.n)
                or np.unique(idx).size != idx.size
                or y.shape != (len(MONTHS), len(idx))
                or not np.isfinite(y).all()
            ):
                raise ValueError(
                    "Expected unique active indices and finite monthly observations"
                )
        shifts = REGIONAL * z[n:] if self.regional else np.zeros(4)
        with np.errstate(over="raise", invalid="raise", under="raise"):
            h, r, s = np.exp(d.properties(z[:n]) + shifts[:3, None])
            forcings = (
                [dict(f, rhs=f["rhs"] * np.exp(shifts[3])) for f in self.forcings]
                if self.regional
                else self.forcings
            )
        hk, kz, ss, sy = [x.copy() for x in (m.kx, m.kz, m.ss, m.sy)]
        hk[a], kz[a], ss[a] = h, h * r, s
        sy[a], sy_slope = bounded_yield(m.sy[a] * s / m.ss[a])
        nz, ny, nx = m.shape
        states = []
        history = []
        head = m.initial.copy()
        op = None
        with WarpDarcySolver3D(
            nx=nx,
            ny=ny,
            nz=nz,
            dx=m.dx,
            dy=m.dy,
            device="cpu",
            formulation="mf6_6_6_2_npf",
            implementation="fast",
            solver="kcycle",
        ) as solver:
            try:
                for t, forcing in enumerate(forcings):
                    if t == 0:
                        solver.build_from_layers(
                            z_interfaces=m.interfaces,
                            kx_field=hk,
                            ky_field=hk,
                            kz_field=kz,
                            active=a,
                            initial_head=head,
                            pass_through=m.pass_through,
                            **forcing,
                        )
                    else:
                        _update_forcing(
                            solver=solver,
                            forcing=forcing,
                            previous=forcings[t - 1],
                            previous_ghb=True,
                        )
                        solver.update_initial_head(initial_head=head)
                    transient, lengths = m.periods[t]
                    controls = (
                        {"dt": float(lengths[0]), "head_prev": head, "ss": ss, "sy": sy}
                        if transient
                        else {}
                    )
                    head, info = solver.solve(
                        unconfined=True,
                        npf_cell_type=m.cell_type,
                        transient=transient,
                        npf_layout="dense",
                        npf_final_relative_tolerance=1.0e-10,
                        acceptance_mode="independent",
                        return_info=True,
                        **options,
                        **controls,
                    )
                    if not info["converged"]:
                        raise ForwardFailure((t, info["stop_reason"]))
                    if not np.isfinite(head[a]).all() or np.any(abs(head[a]) >= 1.0e10):
                        raise ForwardFailure((t, "invalid active head"))
                    history.append(head[a])
                    if targets is not None:
                        if op is None:
                            op = NPFLinearization(solver)
                        else:
                            op.refresh(conductivity_changed=False)
                        states.append(op.checkpoint())
                if targets is None:
                    return np.array(history)
                residual = np.zeros((len(history), d.n))
                residual[np.ix_(MONTHS, idx)] = np.asarray(history)[MONTHS][:, idx] - y

                def reverse(forcing):
                    grad = np.zeros((3, d.n))
                    seed = np.zeros(m.shape)
                    recharge = 0.0
                    for t in reversed(range(len(states))):
                        op.restore(states[t])
                        seed[a] += forcing[t]
                        fields = (
                            ("conductivity", "previous", "ss", "sy")
                            if t
                            else ("conductivity",)
                        )
                        if self.regional:
                            fields += ("source",)
                        g = op.vjp(seed, fields=fields)
                        if self.regional:
                            recharge += np.sum(g["source"] * forcings[t]["rhs"])
                        dk = g["conductivity"][a] * np.stack([h, h, h * r], axis=1)
                        grad[0] += dk.sum(axis=1)
                        grad[1] += dk[:, 2]
                        if t:
                            grad[2] += s * g["ss"][a] + sy_slope * g["sy"][a]
                            seed = g["previous"].copy()
                    local = (d.L.T @ grad.T).T.ravel()
                    if self.regional:
                        return np.r_[
                            local, REGIONAL * np.r_[grad.sum(axis=1), recharge]
                        ]
                    return local

                if linear is not None:

                    def transpose(w):
                        forcing = np.zeros_like(residual)
                        forcing[np.ix_(MONTHS, idx)] = w.reshape(y.shape)
                        return reverse(forcing)

                    def tangent(v):
                        shift = REGIONAL * v[n:] if self.regional else np.zeros(4)
                        dh, dr, ds = (d.L @ v[:n].reshape(3, -1).T).T + shift[:3, None]
                        dk = np.zeros(m.shape + (3,))
                        dk[a] = np.column_stack((h * dh, h * dh, h * r * (dh + dr)))
                        dss, dsy = np.zeros(m.shape), np.zeros(m.shape)
                        dss[a], dsy[a] = s * ds, sy_slope * ds
                        result = []
                        direction = {"conductivity": dk}
                        for t, state in enumerate(states):
                            op.restore(state)
                            if self.regional:
                                direction["source"] = forcings[t]["rhs"] * shift[3]
                            change = op.jvp(direction)
                            if t in MONTHS:
                                result.append(change[a][idx])
                            direction.update(previous=change, ss=dss, sy=dsy)
                        return np.concatenate(result)

                    return linear(tangent, transpose)

                if jacobian:
                    # One unit seed per observed head, reusing forward checkpoints.
                    rows = []
                    unit = np.zeros_like(residual)
                    for month in MONTHS:
                        for cell in idx:
                            unit[month, cell] = 1.0
                            rows.append(reverse(unit))
                            unit[month, cell] = 0.0
                    return np.stack(rows)
                cost, pullback = misfit(residual[np.ix_(MONTHS, idx)], sigma, cutoff)
                residual[np.ix_(MONTHS, idx)] = pullback
                return cost, reverse(residual)
            finally:
                if op is not None:
                    op.close()

    def fit(self, p, i, limit=10, cpu_budget=None):
        d = self.d
        idx = d.select(p)
        z0 = d.prior[i]
        target = (self.ref[MONTHS] + d.noise[i])[:, idx]
        trace = []

        def obj(z):
            val, g = self.solve(z, (idx, target))
            delta = z - z0
            trace.append(val)
            print("evaluation", p, i, len(trace), val, flush=True)
            return (val + 0.5 * (delta @ delta)) / target.size, (
                g + delta
            ) / target.size

        def accepted(xk):
            elapsed = time.process_time() - start
            if (
                cpu_budget is not None
                and elapsed + 0.5 * elapsed / len(trace) >= cpu_budget
            ):
                raise StopIteration

        start = time.process_time()
        t = time.perf_counter()
        result = minimize(
            obj,
            z0,
            jac=True,
            callback=accepted,
            method="L-BFGS-B",
            bounds=[(-6.0, 6.0)] * z0.size,
            options={"maxiter": limit, "ftol": 1.0e-10},
        )
        print(
            p,
            i,
            result.nit,
            result.nfev,
            result.message,
            trace[0],
            trace[-1],
            flush=True,
        )
        np.savez(
            f"adj_{p}_{i}.npz",
            z=result.x,
            seconds=time.perf_counter() - t,
            cpu=time.process_time() - start,
            nfev=result.nfev,
            status=str(result.message),
            trace=trace,
            nit=result.nit,
        )


def check():
    inv = Inverse()
    d = inv.d
    z = d.prior[0]
    ix = d.select(10)
    y = inv.ref[MONTHS][:, ix]
    t = time.perf_counter()
    val, g = inv.solve(z, (ix, y))
    print("gradient", time.perf_counter() - t, val, flush=True)
    for block in np.eye(3):
        v = np.repeat(block, d.n) * np.random.default_rng(75).normal(size=z.size)

        def cost(x):
            return 0.5 * np.sum(((inv.solve(x)[MONTHS][:, ix] - y) / SIGMA) ** 2)

        fd = (cost(z + 1.0e-4 * v) - cost(z - 1.0e-4 * v)) / 2.0e-4
        print(
            "fd", fd, "adjoint", v @ g, "error", abs(v @ g - fd) / abs(fd), flush=True
        )
        np.testing.assert_allclose(v @ g, fd, rtol=1.0e-4)


if __name__ == "__main__":
    check()
