"""Transient native NPF adjoint for the no-channel-storage Freyberg setup."""

import time
from pathlib import Path

import numpy as np
from DARCY_WARP_PACKAGE.mf6_import import _update_forcing
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
from scipy.optimize import minimize

from freyberg.design import HDS, MONTHS, SIGMA, Design, heads


class Inverse:
    def __init__(self):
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

    def solve(self, z, targets=None, *, jacobian=False, linear=None):
        d = self.d
        m = self.setup.model
        a = m.active
        h, r, s = np.exp(d.properties(z))
        hk, kz, ss, sy = [x.copy() for x in (m.kx, m.kz, m.ss, m.sy)]
        hk[a], kz[a], ss[a], sy[a] = h, h * r, s, m.sy[a] * s / m.ss[a]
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
                for t, forcing in enumerate(self.forcings):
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
                            previous=self.forcings[t - 1],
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
                        **controls,
                    )
                    if not info["converged"]:
                        raise RuntimeError((t, info["stop_reason"]))
                    history.append(head[a])
                    if targets is not None:
                        if op is None:
                            op = NPFLinearization(solver)
                        else:
                            op.refresh(conductivity_changed=False)
                        states.append(op.checkpoint())
                if targets is None:
                    return np.array(history)
                idx, y = targets
                residual = np.zeros((len(history), d.n))
                residual[np.ix_(MONTHS, idx)] = np.asarray(history)[MONTHS][:, idx] - y

                def reverse(forcing):
                    grad = np.zeros((3, d.n))
                    seed = np.zeros(m.shape)
                    for t in reversed(range(len(states))):
                        op.restore(states[t])
                        seed[a] += forcing[t]
                        fields = (
                            ("conductivity", "previous", "ss", "sy")
                            if t
                            else ("conductivity",)
                        )
                        g = op.vjp(seed, fields=fields)
                        dk = g["conductivity"][a] * np.stack([h, h, h * r], axis=1)
                        grad[0] += dk.sum(axis=1)
                        grad[1] += dk[:, 2]
                        if t:
                            grad[2] += s * g["ss"][a] + sy[a] * g["sy"][a]
                            seed = g["previous"].copy()
                    return (d.L.T @ grad.T).T.ravel()

                if linear is not None:

                    def transpose(w):
                        forcing = np.zeros_like(residual)
                        forcing[np.ix_(MONTHS, idx)] = w.reshape(y.shape)
                        return reverse(forcing)

                    def tangent(v):
                        dh, dr, ds = (d.L @ v.reshape(3, -1).T).T
                        dk = np.zeros(m.shape + (3,))
                        dk[a] = np.column_stack((h * dh, h * dh, h * r * (dh + dr)))
                        dss, dsy = np.zeros(m.shape), np.zeros(m.shape)
                        dss[a], dsy[a] = s * ds, sy[a] * ds
                        result = []
                        direction = {"conductivity": dk}
                        for t, state in enumerate(states):
                            op.restore(state)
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
                return 0.5 * np.sum((residual / SIGMA) ** 2), reverse(
                    residual / SIGMA**2
                )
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
