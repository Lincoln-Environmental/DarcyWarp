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


def record_water(model, result, previous, dt, entries, streams):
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
    components = {}
    incoming, outgoing = np.zeros(shape), np.zeros(shape)
    for name, package in packages.items():
        gross = entry_source_rates(entries=package, shape=shape)
        incoming += gross.injection_rate
        outgoing += gross.extraction_rate
        components[name] = WaterSourceRates(
            _readonly(gross.injection_rate), _readonly(gross.extraction_rate)
        )
    storage = -result.budget["STO-SS"] - result.budget["STO-SY"]
    divergence = (model.faces.incidence.T @ result.face_flow).reshape(shape)
    residual = incoming - outgoing - divergence - storage
    start = result.head if dt is None else previous.reshape(shape)

    def saturated(head):
        thickness = np.where(
            model.convertible, np.clip(head.ravel() - model.bottom, 0.0, model.dz), model.dz
        )
        return _readonly(np.where(mesh.active, thickness.reshape(shape), 0.0))

    def hydraulic(head):
        from .local_flow import _saturation

        fraction, _ = _saturation(head.ravel(), model.bottom, model.dz, model.convertible)
        return _readonly(np.where(mesh.active, fraction.reshape(shape) * mesh.thickness, 0.0))

    return LocalWaterReceipt(
        mesh=mesh,
        dt=dt,
        head_start=_readonly(start),
        head_end=_readonly(result.head),
        saturated_thickness_start=saturated(start),
        saturated_thickness_end=saturated(result.head),
        hydraulic_thickness_start=hydraulic(start),
        hydraulic_thickness_end=hydraulic(result.head),
        face_rate=_readonly(result.face_flow),
        injection_rate=_readonly(incoming),
        extraction_rate=_readonly(outgoing),
        storage_uptake_rate=_readonly(storage),
        cell_residual_rate=_readonly(residual),
        source_components=MappingProxyType(components),
        package_entries=MappingProxyType(
            {name: _copy_package_entries(p) for name, p in packages.items()}
        ),
    )
