"""Soil acceptance/commit interface for an externally owned surface domain.

No D8 routing, runoff generation, channel or surface depression store is used.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .regional_session import RegionalSoilConfig, RegionalSoilSession


@dataclass(frozen=True)
class SoilAcceptance:
    """Interval rate [m/s], remaining receiving depth [m], duration [s]."""

    capacity_m_per_s: np.ndarray
    receiving_depth_m: np.ndarray
    timestep_seconds: float


@dataclass(frozen=True)
class SurfaceSoilStep:
    """Accepted soil input and soil outputs; all depth arrays have soil shape."""

    accepted_infiltration_m: np.ndarray
    percolation_mm: np.ndarray
    recharge_mm: np.ndarray
    root_et_mm: np.ndarray
    direct_et_mm: np.ndarray
    cell_residual_m3: np.ndarray


class SurfaceSoilSession(RegionalSoilSession):
    """Reuse Rushton soil equations with one external authoritative surface store.

    Capacity uses the regional moisture-capacity closure.
    """

    _state_names = RegionalSoilSession._state_names + ("daily_actual_direct_et_mm",)

    def __init__(self, parameters, *, cell_area_m2, config=None, initial_smd_mm=0):
        selected = config or RegionalSoilConfig()
        super().__init__(
            parameters=parameters,
            cell_area_m2=cell_area_m2,
            config=selected,
            initial_smd_mm=initial_smd_mm,
        )
        self._signature = hashlib.sha256(
            ("surface-soil-v1:" + self._signature).encode()
        ).hexdigest()
        self._pending_acceptance = None
        self._pending_old_storage = None

    def direct_et_remaining_mm(self):
        """Remaining daily demand; a diagnostic budget, never stored water."""
        demand = self.daily_pet_mm * self.parameters.kc.ravel() * self.coefficients["pet_factor"]
        return np.maximum(demand - self.daily_actual_direct_et_mm, 0).reshape(self.shape)

    def begin_interval(self, *, timestep_seconds, pet_mm_day=None) -> SoilAcceptance:
        if self._pending_acceptance is not None:
            raise ValueError("a soil acceptance interval is already pending")
        dt = float(timestep_seconds)
        remaining = 86400 - self.elapsed_seconds % 86400
        if not np.isfinite(dt) or dt <= 0 or dt > remaining + 1e-7:
            raise ValueError("interval must be positive and not cross daily ET boundaries")
        if pet_mm_day is not None:
            self.begin_day(pet_mm_day=pet_mm_day)
        if not self._pet_registered:
            raise ValueError("register daily PET before soil acceptance")
        self._pending_old_storage = self.storage_mm()
        indices = np.flatnonzero(self.active)
        self._refill_root_zone(indices=indices)
        capacity = np.zeros(self.active.size)
        budget = np.zeros_like(capacity)
        capacity[indices] = self._moisture_capacity_mm(indices=indices, day_fraction=1) / 86400000
        budget[indices] = (
            self.smd_mm[indices]
            + np.maximum(
                self.coefficients["mobile_capacity_mm"][indices] - self.mobile_mm[indices], 0
            )
        ) / 1000
        capacity = capacity.reshape(self.shape)
        budget = budget.reshape(self.shape)
        capacity.setflags(write=False)
        budget.setflags(write=False)
        self._pending_acceptance = SoilAcceptance(capacity, budget, dt)
        return self._pending_acceptance

    def commit_interval(self, *, accepted_infiltration_m, direct_et_m=0) -> SurfaceSoilStep:
        offer = self._pending_acceptance
        if offer is None:
            raise ValueError("begin an acceptance interval before committing infiltration")
        for name, value in (("infiltration", accepted_infiltration_m), ("direct ET", direct_et_m)):
            raw = np.broadcast_to(np.asarray(value), self.shape).ravel()
            if np.any(raw[~self.active] != 0):
                raise ValueError(f"{name} must be zero on inactive cells")
        actual = self._field(values=accepted_infiltration_m, name="accepted_infiltration_m")
        direct = self._field(values=direct_et_m, name="direct_et_m")
        maximum = np.minimum(
            offer.receiving_depth_m, offer.capacity_m_per_s * offer.timestep_seconds
        ).ravel()
        if np.any(actual > maximum + 1e-12):
            raise ValueError("accepted infiltration exceeds offered capacity or receiving storage")
        if np.any(direct * 1000 > self.direct_et_remaining_mm().ravel() + 1e-9):
            raise ValueError("direct ET exceeds remaining daily PET demand")
        indices = np.flatnonzero(self.active)
        fraction = offer.timestep_seconds / 86400
        infiltration = actual * 1000
        self._commit_infiltration_mm(indices=indices, infiltration=infiltration[indices])
        self.daily_actual_direct_et_mm += direct * 1000
        percolation, recharge = self._drain_unsaturated(indices=indices, day_fraction=fraction)
        root_et = np.zeros(self.active.size)
        remaining = 86400 - self.elapsed_seconds % 86400
        day_end = abs(offer.timestep_seconds - remaining) < 1e-7
        if day_end:
            root_et[indices] = self._root_et(
                indices=indices, remaining_demand=self.direct_et_remaining_mm().ravel()[indices]
            )
            self.daily_actual_direct_et_mm[:] = 0
            self.daily_pet_mm[:] = 0
            self._pet_registered = False
        self.elapsed_seconds += remaining if day_end else offer.timestep_seconds
        percolation_full = np.zeros(self.active.size)
        recharge_full = np.zeros_like(percolation_full)
        percolation_full[indices] = percolation
        recharge_full[indices] = recharge
        residual = (
            (
                self._pending_old_storage.ravel()
                + infiltration
                - root_et
                - recharge_full
                - self.storage_mm().ravel()
            )
            * self.area
            / 1000
        )
        self._pending_acceptance = None
        self._pending_old_storage = None
        return SurfaceSoilStep(
            actual.reshape(self.shape),
            percolation_full.reshape(self.shape),
            recharge_full.reshape(self.shape),
            root_et.reshape(self.shape),
            direct.reshape(self.shape) * 1000,
            residual.reshape(self.shape),
        )
