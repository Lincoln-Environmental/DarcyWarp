"""The 100 m Canterbury confined flow equations on the native packed NPF path."""

import os
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from DARCY_WARP_PACKAGE.canterbury_case_study import Canterbury_case_study as study
from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls
from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

ROOT = Path(__file__).resolve().parent
ARCHIVE = Path(study.__file__).parent / "results"
OUT = Path(os.environ.get("DW_CANTERBURY_OUT", ROOT / "results")).resolve()


def case_data():
    return study.load_case_inputs(grid_size=100, boundary_policy="legacy_archive")


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class Native:
    def __init__(self, case):
        self.case = c = case
        self.active = a = c.active.astype(bool)
        fixed = c.bc_mask.astype(bool)
        self.free = free = a & ~fixed
        self.factor = np.where(free, c.gh_width.astype(float) * (2 * c.dx / 300), 0.0)
        self.rhs = np.where(free, c.recharge_base.astype(float) * (0.5 * c.dx**2), 0.0)
        self.shape = (1, c.ny, c.nx)
        self.stage = c.gh_head[None].astype(float)
        self.model = WarpDarcySolver3D(
            nx=c.nx,
            ny=c.ny,
            nz=1,
            dx=c.dx,
            dy=c.dx,
            device="cpu",
            formulation="mf6_6_6_2_npf",
            implementation="fast",
            solver="kcycle",
        )
        top = np.where(a, c.model_top, 0.0).astype(float)
        k = np.full(self.shape, 1000.0 / 300)
        self.model.build_from_layers(
            z_interfaces=np.stack([top, top - 300.0]),
            kx_field=k,
            ky_field=k,
            kz_field=k,
            active=a[None],
            bc_mask=fixed[None],
            bc_values=c.bc_values[None],
            initial_head=top[None],
            rhs=self.rhs[None],
            ghb_conductance=1000 * self.factor[None],
            ghb_head=self.stage,
        )
        self.custom_source = False
        self.op = None
        self.seconds = 0.0
        self.counts = {"forward": 0, "adjoint": 0, "tangent": 0}

    def forward(self, t, *, source=None, conductance=None):
        k = np.ones(self.shape)
        k[0, self.active] = t / 300.0
        self.model.update_K_fields(kx_field=k, ky_field=k, kz_field=k)
        if source is not None or self.custom_source:
            self.model.update_rhs(self.rhs[None] if source is None else source)
            self.custom_source = source is not None
        if conductance is None:
            conductance = 300 * k * self.factor
        self.model.update_ghb(ghb_conductance=conductance, ghb_head=self.stage)
        head, info = self.model.solve(
            npf_layout="packed",
            max_outer=20,
            max_cycles=200,
            krylov_restart=10,
            npf_preconditioner="kcycle",
            acceptance_mode="independent",
            npf_newton_controls=NPF662NewtonControls(
                max_head_change_m=5000.0, inner_forcing=1.0e-9
            ),
        )
        if not (
            info["converged"]
            and info["independent_acceptance"]["independent_accepted"]
            and info["npf_layout"] == "packed"
        ):
            raise RuntimeError(str(info["physical_acceptance"]))
        self.info = info
        self.seconds += info["seconds"]
        self.counts["forward"] += 1
        return head[0, self.active]

    def bind(self):
        if self.op is None:
            self.op = NPFLinearization(self.model, rtol=2.0e-10, restart=10)
        else:
            self.op.refresh()

    def vjp(self, seed):
        f = np.zeros(self.shape)
        f[0, self.active] = seed
        start = perf_counter()
        g = self.op.vjp(f, fields=("conductivity", "ghb_conductance"))
        self.seconds += perf_counter() - start
        self.counts["adjoint"] += 1
        self.ghb_gradient = (
            g["ghb_conductance"][0, self.active] * self.factor[self.active]
        )
        return (
            g["conductivity"][0, self.active].sum(axis=-1) / 300.0 + self.ghb_gradient
        )

    def jvp(self, dt):
        dk = np.zeros(self.shape)
        dk[0, self.active] = dt / 300.0
        start = perf_counter()
        v = self.op.jvp(
            {
                "conductivity": np.repeat(dk[..., None], 3, axis=-1),
                "ghb_conductance": dk * 300 * self.factor,
            }
        )
        self.seconds += perf_counter() - start
        self.counts["tangent"] += 1
        return v[0, self.active]

    def close(self):
        if self.op is not None:
            self.op.close()
        self.model.close()


class Budget:
    """Independent face check. Positive flows leave the free groundwater cells."""

    def __init__(self, native):
        c = native.case
        a = native.active
        self.free = native.free[a]
        self.q = native.rhs[a]
        self.factor = native.factor[a]
        self.stage = c.gh_head[a].astype(float)
        self.sea = np.isfinite(c.fixed_sea[a]) & (c.fixed_sea[a] != 0.0)
        self.fixed = c.bc_values[a].astype(float)
        idx = np.full(a.shape, -1, dtype=np.int32)
        idx[a] = np.arange(a.sum())
        left = np.r_[idx[:, :-1].ravel(), idx[:-1].ravel()]
        right = np.r_[idx[:, 1:].ravel(), idx[1:].ravel()]
        live = (left >= 0) & (right >= 0)
        self.left, self.right = left[live], right[live]
        self.coast = (self.free[self.left] & self.sea[self.right]).astype(int) - (
            self.free[self.right] & self.sea[self.left]
        )

    def check(self, t, h, *, source=None, conductance=None):
        i, j = self.left, self.right
        face = 2.0 * (h[i] - h[j]) / (1.0 / t[i] + 1.0 / t[j])
        q = self.q if source is None else source
        c = self.factor * t if conductance is None else conductance
        river = c * (h - self.stage)
        div = np.bincount(i, face, len(h)) - np.bincount(j, face, len(h))
        r = (div + river - q)[self.free]
        rms = np.sqrt(np.mean(r * r))
        rel = abs(r.sum()) / q.sum()
        fixed_error = np.max(abs((h - self.fixed)[~self.free]))
        if not (rms < 1.0e-5 and rel < 1.0e-7 and fixed_error < 1.0e-10):
            raise ArithmeticError((rms, rel, fixed_error))
        return {
            "river": river.sum(),
            "coast": np.sum(face * self.coast),
            "gaining": np.maximum(0.0, river).sum(),
            "losing": np.maximum(0.0, -river).sum(),
            "residual_rms": rms,
            "imbalance": rel,
        }
