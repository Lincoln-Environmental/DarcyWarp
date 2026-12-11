"""Explicit mobile-pore-volume mass transport over independent hydraulics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ..particles.flow import ParticleFlowInterval
from ..particles.model import readonly
from ..transport.model import _dispersion_tensor, _field

SIDES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")


@dataclass(frozen=True, slots=True)
class RandomWalkFlowInterval:
    """Mass-carrying forcing with an explicit pore-volume storage convention.

    Solute inventory is ``M = W*C`` using the supplied physical mobile pore
    volume. Hydraulic accumulation is independently validated by hydraulics;
    it never becomes an invented solute source or sink. Consequently uniform
    volumetric concentration need not remain uniform when hydraulic storage
    and mobile pore-volume change differ. Dry solute is retained.

    Layered geometry selects the layer-following logical diffusion operator.
    Physical tensor components are transformed within each cell; interfaces
    follow the declared DIS connections, including zero-residence pass links.

    :param hydraulics: Accepted physical geometry, water transfers and storage.
    :param storage_convention: Explicit ``mobile_pore_volume`` mass definition.
    :param dispersion: Physical symmetric dispersion tensor, m2/s.
    :param injection_concentration: Incoming cell-source concentration, kg/m3.
    :param mass_loading: Additional interval solute mass per cell, kg.
    :param inflow_concentrations: Physical side concentrations for advective inflow.
    :param dispersion_boundaries: Optional zero-concentration absorbing sides.
    """

    hydraulics: ParticleFlowInterval
    _: KW_ONLY
    storage_convention: str
    dispersion: Any = 0.0
    injection_concentration: Any = 0.0
    mass_loading: Any = 0.0
    inflow_concentrations: Mapping[str, Any] | None = None
    dispersion_boundaries: Mapping[str, Any] | None = None

    def __post_init__(self):
        if not isinstance(self.hydraulics, ParticleFlowInterval):
            raise TypeError(
                "RandomWalkFlowInterval requires ParticleFlowInterval hydraulics."
            )
        if self.storage_convention != "mobile_pore_volume":
            raise ValueError(
                "storage_convention must explicitly be mobile_pore_volume."
            )
        for name in ("dispersion", "injection_concentration", "mass_loading"):
            values = np.asarray(getattr(self, name), dtype=np.float64)
            if np.any(~np.isfinite(values)):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, readonly(values))
        for name in ("inflow_concentrations", "dispersion_boundaries"):
            supplied = getattr(self, name)
            if supplied is None:
                continue
            if not isinstance(supplied, Mapping) or any(
                side not in SIDES for side in supplied
            ):
                raise ValueError(f"{name} must map recognised physical side names.")
            copied = {}
            for side, values in supplied.items():
                array = np.asarray(values, dtype=np.float64)
                if np.any(~np.isfinite(array)) or np.any(array < 0):
                    raise ValueError(f"{name}[{side}] must be finite and nonnegative.")
                copied[side] = readonly(array)
            object.__setattr__(self, name, MappingProxyType(copied))

    @property
    def start_time(self):
        """Accepted physical interval start, seconds."""
        return self.hydraulics.start_time

    @property
    def end_time(self):
        """Accepted physical interval end, seconds."""
        return self.hydraulics.end_time

    def prepare(self, grid, *, water_balance_atol=1e-12, water_balance_rtol=1e-10):
        """Validate owned hydraulic, dispersion and physical mass-source arrays.

        :param grid: Physical structured or layered particle geometry.
        :param water_balance_atol: Absolute hydraulic rate tolerance, m3/s.
        :param water_balance_rtol: Relative hydraulic tolerance.
        """
        return _PreparedRandomWalkFlowInterval(
            self, grid, water_balance_atol, water_balance_rtol
        )


class _PreparedRandomWalkFlowInterval:
    def __init__(self, interval, grid, atol, rtol):
        self.interval = interval
        self.hydraulics = interval.hydraulics.prepare(
            grid, water_balance_atol=atol, water_balance_rtol=rtol
        )
        for name in (
            "grid",
            "shape",
            "active",
            "start_time",
            "end_time",
            "duration",
            "water_start",
            "water_end",
            "water_rate",
            "injection_volume",
            "extraction_volume",
            "evaporation_volume",
            "cell_lower",
            "cell_width",
            "geometry_start_lower",
            "geometry_start_width",
            "neighbours",
            "face_rates",
        ):
            setattr(self, name, getattr(self.hydraulics, name))
        self.dispersion = readonly(_dispersion_tensor(interval.dispersion, grid.shape))
        self.injection_concentration = readonly(
            _field(
                interval.injection_concentration, grid.shape, "injection_concentration"
            ).reshape(-1)
        )
        self.mass_loading = readonly(
            _field(interval.mass_loading, grid.shape, "mass_loading").reshape(-1)
        )
        if np.any(self.mass_loading[~self.active] != 0):
            raise ValueError("Mass loading must vanish in inactive cells.")
        self.boundary_inflows = []
        indices = np.arange(grid.size).reshape(grid.shape)
        slices = (
            (slice(None), slice(None), 0),
            (slice(None), slice(None), -1),
            (slice(None), 0, slice(None)),
            (slice(None), -1, slice(None)),
            (0, slice(None), slice(None)),
            (-1, slice(None), slice(None)),
        )
        for face, (side, selection) in enumerate(zip(SIDES, slices)):
            cells = indices[selection]
            rates = self.face_rates[cells, face]
            incoming = (rates > 0) if face % 2 == 0 else (rates < 0)
            supplied = interval.inflow_concentrations or {}
            if side not in supplied:
                if np.any(incoming):
                    raise ValueError(
                        f"Missing advective inflow concentration on {side}."
                    )
                continue
            concentration = _field(
                supplied[side], cells.shape, f"inflow_concentrations[{side}]"
            )
            amounts = np.abs(rates) * self.duration * concentration
            if np.any(~np.isfinite(amounts)):
                raise ValueError("Advective inflow source mass is not finite.")
            for cell, amount in zip(
                cells[incoming].reshape(-1), amounts[incoming].reshape(-1)
            ):
                if amount > 0:
                    self.boundary_inflows.append((int(cell), face, float(amount)))
        self.boundary_inflows = tuple(self.boundary_inflows)
