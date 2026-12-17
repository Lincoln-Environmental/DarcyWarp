# SPDX-License-Identifier: AGPL-3.0-or-later
"""Owned groundwater transfers on an extruded block or quadtree grid."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .transport_receipts import (
    WaterPackageEntries,
    WaterSourceRates,
    _copy_package_entries,
    _dense_entries,
    _readonly,
    entry_source_rates,
    sfr_package_entries,
)


@dataclass(frozen=True, eq=False)
class Plan:
    """Plan geometry shared by all layers. A face can span part of a cell side."""

    n: int
    widths: np.ndarray
    areas: np.ndarray
    centres: np.ndarray
    level: np.ndarray
    left: np.ndarray
    right: np.ndarray
    axis: np.ndarray
    span: np.ndarray


def dis_plan(dx, dy):
    """Keep native increasing row, column and layer signs for all DIS face rates."""
    nx, ny = len(dx), len(dy)
    ids = np.arange(nx * ny).reshape(ny, nx)
    x, y = ids[:, :-1].ravel(), ids[:-1].ravel()
    widths = np.column_stack((np.tile(dx, ny), np.repeat(dy, nx)))
    # DIS row zero is the north side in the refinement builder.
    centres = np.column_stack(
        (np.tile(np.cumsum(dx) - dx / 2, ny), np.repeat(dy / 2 - np.cumsum(dy), nx))
    )
    return Plan(
        nx * ny,
        widths,
        widths.prod(axis=1),
        centres,
        np.zeros(nx * ny, dtype=int),
        np.r_[x, y],
        np.r_[x + 1, y + nx],
        np.r_[np.zeros_like(x), np.ones_like(y)],
        np.r_[widths[x, 1], widths[y, 0]],
    )


@dataclass(frozen=True, eq=False)
class LocalMesh:
    plan: Plan
    idomain: np.ndarray
    thickness: np.ndarray
    bottom: np.ndarray
    active: np.ndarray
    prescribed: np.ndarray
    left: np.ndarray
    right: np.ndarray
    axis: np.ndarray

    @classmethod
    def from_model(cls, model):
        grid = model.grid
        plan = Plan(
            grid.n,
            *(
                _readonly(getattr(grid, name))
                for name in ("widths", "areas", "centres", "level", "left", "right", "axis", "span")
            ),
        )
        return cls(
            plan,
            model._idomain,
            model._thickness,
            _readonly(model.bottom.reshape(model.shape)),
            _readonly(model.active),
            _readonly(model.fixed),
            _readonly(model.faces.left),
            _readonly(model.faces.right),
            _readonly(model.faces.axis),
        )


@dataclass(frozen=True, eq=False)
class LocalWaterReceipt:
    """An accepted step, in (layer, leaf) order and native hydraulic units.

    Each face rate points from mesh.left to mesh.right, including every
    coarse/fine subface. Gross injection and extraction are both positive.
    """

    mesh: LocalMesh
    dt: float | None
    head_start: np.ndarray
    head_end: np.ndarray
    saturated_thickness_start: np.ndarray
    saturated_thickness_end: np.ndarray
    hydraulic_thickness_start: np.ndarray
    hydraulic_thickness_end: np.ndarray
    face_rate: np.ndarray
    injection_rate: np.ndarray
    extraction_rate: np.ndarray
    storage_uptake_rate: np.ndarray
    cell_residual_rate: np.ndarray
    source_components: MappingProxyType
    package_entries: MappingProxyType
    dimension = 3

    @property
    def shape(self):
        return self.mesh.active.shape

    @property
    def active(self):
        return self.mesh.active

    @property
    def prescribed(self):
        return self.mesh.prescribed


def record_water(model, result, previous, dt, entries, streams, sfr2=None):
    """Retain individual entries before opposite exchanges cancel within a cell."""
    if model._water_mesh is None:
        model._water_mesh = LocalMesh.from_model(model)
    mesh = model._water_mesh
    shape = model.shape
    packages = {
        name: WaterPackageEntries(cells, rates, tuple(f"{name}:{i}" for i in range(len(cells))))
        for name, (cells, rates) in entries.items()
    }
    for name, budget in (("volumetric", "SOURCE"), ("recharge", "RCH"), ("chd", "CHD")):
        packages[name] = _dense_entries(name=name, rate=result.budget[budget])
    if streams:
        packages["sfr"] = sfr_package_entries(
            packages=[p for p, _ in streams],
            results=result.sfr_results,
            active=model.active,
            prescribed=model.fixed,
            timestep=dt,
        )
    if sfr2 is not None:
        packages["sfr"] = sfr2.transfers()
    storage = -result.budget["STO-SS"] - result.budget["STO-SY"]
    divergence = (model.faces.incidence.T @ result.face_flow).reshape(shape)
    start = result.head if dt is None else previous.reshape(shape)

    def saturated(head):
        thickness = np.where(
            model.convertible, np.clip(head.ravel() - model.bottom, 0.0, model.dz), model.dz
        )
        return np.where(mesh.active, thickness.reshape(shape), 0.0)

    def hydraulic(head):
        from .local_flow import _saturation

        fraction, _ = _saturation(head.ravel(), model.bottom, model.dz, model.convertible)
        return np.where(mesh.active, fraction.reshape(shape) * mesh.thickness, 0.0)

    return pack_receipt(
        mesh,
        dt,
        start,
        result.head,
        (saturated(start), saturated(result.head)),
        (hydraulic(start), hydraulic(result.head)),
        result.face_flow,
        storage,
        divergence,
        packages,
    )


def pack_receipt(mesh, dt, start, end, saturated, hydraulic, flow, storage, divergence, packages):
    """Freeze the same per-package, cell and face ledger for both flow formulations."""
    shape = mesh.active.shape
    components = {}
    incoming, outgoing = np.zeros(shape), np.zeros(shape)
    for name, package in packages.items():
        gross = entry_source_rates(entries=package, shape=shape)
        incoming += gross.injection_rate
        outgoing += gross.extraction_rate
        components[name] = WaterSourceRates(
            _readonly(gross.injection_rate), _readonly(gross.extraction_rate)
        )
    residual = incoming - outgoing - divergence - storage
    return LocalWaterReceipt(
        mesh=mesh,
        dt=dt,
        head_start=_readonly(start),
        head_end=_readonly(end),
        saturated_thickness_start=_readonly(saturated[0]),
        saturated_thickness_end=_readonly(saturated[1]),
        hydraulic_thickness_start=_readonly(hydraulic[0]),
        hydraulic_thickness_end=_readonly(hydraulic[1]),
        face_rate=_readonly(flow),
        injection_rate=_readonly(incoming),
        extraction_rate=_readonly(outgoing),
        storage_uptake_rate=_readonly(storage),
        cell_residual_rate=_readonly(residual),
        source_components=MappingProxyType(components),
        package_entries=MappingProxyType(
            {name: _copy_package_entries(p) for name, p in packages.items()}
        ),
    )
