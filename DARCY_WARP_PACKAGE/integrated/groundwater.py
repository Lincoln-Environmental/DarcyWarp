# SPDX-License-Identifier: AGPL-3.0-only
"""One replayable NPF/STO step with optional stream routing, lengths m, time days."""

from dataclasses import dataclass, replace

import numpy as np

from .. import WarpDarcySolver3D
from ..physics.sfr import SFRPackage
from .balance import BalanceError, Residual, check, paired
from .mapping import Grid


class RejectedStep(RuntimeError):
    """No accepted common physical endpoint."""


@dataclass(frozen=True)
class GroundStep:
    head: np.ndarray
    channel: object
    pumping: np.ndarray
    stage: np.ndarray
    stream_gain: np.ndarray
    outlet: np.ndarray
    upstream: float
    boundary_in: float
    boundary_out: float
    aquifer_change: float
    channel_change: float
    worst: Residual

    @property
    def worst_cell_error(self):
        return self.worst.magnitude


def _audit_reaches(receipt, delivered):
    if not len(delivered):
        return np.empty(0), np.empty(0), np.empty(0), 0.0, 0.0, Residual()
    entries = receipt.package_entries["sfr"]
    dt = receipt.dt
    meta = entries.metadata

    def field(key):
        return np.array([row[key] for row in meta])

    def volume(key):
        return field(key + "_rate") * dt

    gain = -entries.rates * dt
    lateral = volume("runoff")
    paired("reach delivery", delivered, lateral)
    upstream = volume("external_inflow")
    outlet = volume("outlet")
    storage = -volume("channel_storage")
    incoming = upstream.copy()
    outgoing = outlet.copy()
    for i, row in enumerate(meta):
        for j, q in zip(row["downstream_reaches"], row["connection_rates"], strict=True):
            incoming[j] += q * dt
            outgoing[i] += q * dt
    paired("reach connections in", incoming, volume("upstream"))
    paired("reach connections out", outgoing, volume("downstream"))
    worst = check(
        "reach water",
        incoming + lateral + gain - outgoing - storage,
        incoming + lateral + abs(gain) + outgoing + abs(storage),
    )
    return field("stage"), gain, outlet, upstream.sum(), storage.sum(), worst


def _audit_cells(r, recharge, wells, pumping, active):
    dt = r.dt
    applied = r.source_components["recharge"].injection_rate * dt
    expected = np.zeros_like(applied)
    np.put_along_axis(expected, np.argmax(active, axis=0)[None], recharge[None], axis=0)
    paired("groundwater recharge", expected, applied)
    if wells:
        entries = r.package_entries["wel"]
        expected = np.array([np.ravel_multi_index(w, r.shape) for w in wells])
        if not np.array_equal(entries.cells, expected):
            raise BalanceError("well cell identity mismatch")
        paired("well receipts", pumping, -entries.rates * dt)
    div = np.diff(r.qx_rate, axis=2) + np.diff(r.qy_rate, axis=1) + np.diff(r.qz_rate, axis=0)
    np.add.at(div.reshape(-1), r.link_from_cell, r.link_rate)
    np.add.at(div.reshape(-1), r.link_to_cell, -r.link_rate)
    worst = check(
        "groundwater cell",
        (r.injection_rate - r.extraction_rate - div - r.storage_uptake_rate) * dt,
        (r.injection_rate + r.extraction_rate + abs(div) + abs(r.storage_uptake_rate)) * dt,
    )
    chd = r.source_components["chd"]
    return chd.injection_rate.sum() * dt, chd.extraction_rate.sum() * dt, worst


@dataclass(frozen=True)
class Aquifer:
    """Structured aquifer. Fixed heads use the supplied initial values."""

    grid: Grid
    interfaces: np.ndarray
    initial_head: np.ndarray
    k: object
    ss: object
    sy: object = 0.0
    kz: object = None
    active: object = True
    fixed: object = False
    convertible: object = False
    sfr: SFRPackage | None = None
    pass_through: object = False

    def __post_init__(self):
        shape = np.shape(self.initial_head)
        if len(shape) != 3 or not shape[0] or shape[1:] != self.grid.shape:
            raise ValueError("heads must have shape (layers, rows, columns)")
        for name in (
            "initial_head",
            "interfaces",
            "k",
            "kz",
            "active",
            "fixed",
            "ss",
            "sy",
            "convertible",
            "pass_through",
        ):
            raw = getattr(self, name)
            if raw is None and name == "kz":
                raw = self.k
            dims = (shape[0] + 1, *shape[1:]) if name == "interfaces" else shape
            mask = name in ("active", "fixed", "convertible", "pass_through")
            if mask and not np.isin(raw, [0, 1]).all():
                raise ValueError(f"invalid {name} mask")
            value = np.broadcast_to(np.asarray(raw, bool if mask else float), dims).copy()
            if not np.isfinite(value).all():
                raise ValueError(f"nonfinite {name}")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if (
            np.any(self.fixed & ~self.active)
            or np.any(self.active & self.pass_through)
            or not self.active.any()
            or np.any(self.ss < 0)
            or np.any((self.sy < 0) | (self.sy > 1))
        ):
            raise ValueError("invalid mask or storage")
        if self.sfr is not None:
            pkg = self.sfr
            if (
                pkg.unit_conversion != 86400.0
                or np.any(pkg.reach_status != 1)
                or np.any(pkg.evaporation)
                or np.any(pkg.rainfall)
                or np.any(pkg.lateral)
                or pkg.previous is not None
            ):
                raise ValueError(
                    "active SFR in m/day requires unit_conversion=86400 and driver-owned lateral forcing"
                )

    @property
    def nreach(self):
        return 0 if self.sfr is None else len(self.sfr.network.reaches)

    @property
    def receivers(self):
        upper = np.argmax(self.active, axis=0)[None]
        return self.active.any(axis=0) & ~np.take_along_axis(self.fixed, upper, axis=0)[0]

    def solve(self, *, head, channel, seconds, recharge, wells, pumping, lateral):
        """All supplied flux arrays are volumes. Failed trials cannot advance a cached model."""
        dt = seconds / 86400.0
        recharge, pumping, lateral = (np.asarray(v, float) for v in (recharge, pumping, lateral))
        if (
            not np.isfinite(dt)
            or dt <= 0
            or np.shape(recharge) != self.grid.shape
            or np.shape(lateral) != (self.nreach,)
            or np.shape(pumping) != (len(wells),)
            or any(
                not np.isfinite(v).all() or np.any(np.asarray(v) < 0)
                for v in (recharge, pumping, lateral)
            )
        ):
            raise ValueError("invalid exchange volumes or duration")
        if np.any(recharge[~self.receivers]):
            raise ValueError("no recharge receiver")
        for cell in wells:
            if (
                len(cell) != 3
                or min(cell) < 0
                or any(i >= n for i, n in zip(cell, self.active.shape, strict=True))
                or not self.active[cell]
                or self.fixed[cell]
            ):
                raise ValueError("well needs an active free cell")
        nz, ny, nx = self.active.shape
        entries = [(cell, -v / dt) for cell, v in zip(wells, pumping, strict=True)]
        packages = () if self.sfr is None else (replace(self.sfr, lateral=lateral / dt),)
        dx, dy = np.diff(self.grid.x), np.diff(self.grid.y)
        with WarpDarcySolver3D(
            nx=nx,
            ny=ny,
            nz=nz,
            dx=dx,
            dy=dy,
            device="cpu",
            formulation="mf6_6_6_2_npf",
            implementation="fast",
        ) as model:
            model.build_from_layers(
                z_interfaces=self.interfaces,
                initial_head=head,
                kx_field=self.k,
                ky_field=self.k,
                kz_field=self.kz,
                active=self.active,
                bc_mask=self.fixed,
                bc_values=self.initial_head,
                pass_through=self.pass_through,
                wel_entries=entries or None,
                sfr_packages=packages,
            )
            model.enable_water_receipts()
            if channel is not None:
                model.restore_sfr_state(states=(channel,))
            heads, info = model.solve_transient_npf(
                dt=[dt],
                head_prev=head,
                ss=self.ss,
                sy=self.sy,
                unconfined=bool(np.any(self.convertible)),
                npf_cell_type=self.convertible.astype(int),
                recharge_rates=recharge / self.grid.area / dt,
                wel_rates=[entries or None],
                sfr_forcing=[packages],
                acceptance_mode="independent",
                npf_final_relative_tolerance=1e-11,
            )
            if info["accepted_steps"] != 1 or not info["converged"]:
                raise RejectedStep("groundwater did not accept the requested interval")
            period = info["periods"][0]
            r = model.accepted_water_receipt(head=heads[0], info=period)
            if entries:
                applied = -model.accepted_wel_rates(head=heads[0], info=period) * dt
                paired("well withdrawals", pumping, applied)
            else:
                applied = np.empty(0)
            state = model.sfr_state()[0] if packages else None
        if r.dt != dt or not np.isfinite(heads[0]).all():
            raise BalanceError("invalid receipt time or endpoint")
        b_in, b_out, worst = _audit_cells(r, recharge, wells, applied, self.active)
        stage, gain, outlet, upstream, change, stream_error = _audit_reaches(r, lateral)
        return GroundStep(
            heads[0].copy(),
            state,
            applied,
            stage,
            gain,
            outlet,
            upstream,
            b_in,
            b_out,
            r.storage_uptake_rate.sum() * dt,
            change,
            max(worst, stream_error),
        )
