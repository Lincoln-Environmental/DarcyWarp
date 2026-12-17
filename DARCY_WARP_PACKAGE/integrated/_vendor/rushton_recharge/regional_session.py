# SPDX-License-Identifier: AGPL-3.0-only
"""Optional bounded-memory regional water balance with subdaily rainfall.

This conceptual model retains Rushton's root-zone SMD and ET stress. Water
above field capacity occupies a finite mobile soil store, then percolates
into a delayed vadose store before becoming aquifer recharge. Parameters
are effective regional properties requiring calibration, not Richards physics.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import numpy as np

from .data import GriddedRushtonParameters
from .model import stress_coefficient


@dataclass(frozen=True)
class RegionalSoilConfig:
    """Effective soil and drainage properties, in mm and days.

    Numeric parameters may be scalars or arrays broadcast to the soil shape.

    :param conductivity_mm_day: saturated surface conductivity.
    :param moisture_enhancement: dry-soil capacity multiplier minus one.
    :param mobile_capacity_mm: drainable pore storage above field capacity.
    :param percolation_mm_day: maximum mobile-soil drainage rate.
    :param recharge_mm_day: maximum vadose-to-aquifer drainage rate.
    :param vadose_capacity_mm: finite storage above the aquifer.
    :param recharge_delay_days: vadose linear-reservoir timescale.
    :param root_depth_m: depth used to screen near-surface groundwater.
    :param pet_factor: daily PET multiplier, in addition to existing Kc.
    """

    conductivity_mm_day: float = 20.0
    moisture_enhancement: float = 2.0
    mobile_capacity_mm: float = 30.0
    percolation_mm_day: float = 10.0
    recharge_mm_day: float = 5.0
    recharge_delay_days: float = 2.0
    vadose_capacity_mm: float = 100.0
    root_depth_m: float = 1.0
    pet_factor: float = 1.0

    def __post_init__(self):
        for name, value in asdict(self).items():
            values = np.asarray(value, dtype=np.float64)
            if not np.all(np.isfinite(values)) or np.any(values < 0.0):
                raise ValueError(f"{name} must be finite and non-negative")
        for name in (
            "recharge_delay_days",
            "root_depth_m",
        ):
            if np.any(np.asarray(getattr(self, name)) <= 0.0):
                raise ValueError(f"{name} must be positive")


class RegionalSoilSession:
    """Moisture-capacity and delayed drainage subset for surface coupling."""

    _state_names = ("smd_mm", "mobile_mm", "vadose_mm", "daily_pet_mm")

    def __init__(
        self,
        parameters: GriddedRushtonParameters,
        *,
        cell_area_m2,
        config: RegionalSoilConfig | None = None,
        initial_smd_mm=0.0,
    ):
        self.parameters = parameters
        self.config = config or RegionalSoilConfig()
        self.shape = parameters.shape
        self.active = parameters.active_mask.ravel().copy()
        self.area = self._field(cell_area_m2, "cell_area_m2")
        self.coefficients = {
            name: self._field(value, name) for name, value in asdict(self.config).items()
        }
        if np.any(self.area[self.active] <= 0.0):
            raise ValueError("cell_area_m2 must be positive")
        self.paw = parameters.paw_mm.ravel()
        self.raw = parameters.raw_mm.ravel()
        self.smd_mm = self._field(initial_smd_mm, "initial_smd_mm")
        if np.any(self.smd_mm[self.active] > self.paw[self.active]):
            raise ValueError("initial SMD exceeds PAW")
        for name in self._state_names[1:]:
            setattr(self, name, np.zeros(self.active.size))
        self.elapsed_seconds = 0.0
        self._pet_registered = False
        self._signature = self._fingerprint()

    def _field(self, values, name):
        a = np.broadcast_to(np.asarray(values, dtype=np.float64), self.shape).ravel().copy()
        if not np.all(np.isfinite(a[self.active])) or np.any(a[self.active] < 0.0):
            raise ValueError(f"{name} must be finite and non-negative on active cells")
        a[~self.active] = 0.0
        return a

    def _fingerprint(self):
        digest = hashlib.sha256(b"integrated-soil-moisture-capacity-v1")
        for name, value in self.coefficients.items():
            digest.update(name.encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        for field in (
            self.active,
            self.area,
            self.paw,
            self.raw,
            self.parameters.kc.ravel(),
        ):
            digest.update(np.ascontiguousarray(field).tobytes())
        return digest.hexdigest()

    def storage_mm(self):
        """Water held in the root, mobile and vadose stores."""
        return np.where(
            self.active,
            self.paw - self.smd_mm + self.mobile_mm + self.vadose_mm,
            0.0,
        ).reshape(self.shape)

    def begin_day(self, pet_mm_day):
        """Register daily PET once, allowing repeated identical values."""
        pet = self._field(pet_mm_day, "pet_mm_day")
        if self._pet_registered and not np.array_equal(pet, self.daily_pet_mm):
            raise ValueError("daily PET cannot change after registration")
        self.daily_pet_mm[:] = pet
        self._pet_registered = True

    def _refill_root_zone(self, *, indices):
        refill = np.minimum(self.smd_mm[indices], self.mobile_mm[indices])
        self.smd_mm[indices] -= refill
        self.mobile_mm[indices] -= refill

    def _moisture_capacity_mm(self, *, indices, day_fraction):
        moisture = np.divide(
            self.smd_mm[indices],
            self.paw[indices],
            out=np.zeros_like(self.smd_mm[indices]),
            where=self.paw[indices] > 0,
        )
        return (
            self.coefficients["conductivity_mm_day"][indices]
            * day_fraction
            * (1 + self.coefficients["moisture_enhancement"][indices] * moisture)
        )

    def _commit_infiltration_mm(self, *, indices, infiltration):
        root_fill = np.minimum(infiltration, self.smd_mm[indices])
        self.smd_mm[indices] -= root_fill
        self.mobile_mm[indices] += infiltration - root_fill

    def _drain_unsaturated(self, *, indices, day_fraction):
        fields = self.coefficients
        free_vadose = np.maximum(
            fields["vadose_capacity_mm"][indices] - self.vadose_mm[indices],
            0,
        )
        percolation = np.minimum(
            self.mobile_mm[indices],
            np.minimum(fields["percolation_mm_day"][indices] * day_fraction, free_vadose),
        )
        self.mobile_mm[indices] -= percolation
        self.vadose_mm[indices] += percolation
        decay = -np.expm1(-day_fraction / fields["recharge_delay_days"][indices])
        recharge = np.minimum(
            self.vadose_mm[indices] * decay, fields["recharge_mm_day"][indices] * day_fraction
        )
        self.vadose_mm[indices] -= recharge
        return percolation, recharge

    def _root_et(self, *, indices, remaining_demand):
        root_et = np.minimum(
            np.maximum(remaining_demand, 0)
            * stress_coefficient(
                self.smd_mm[indices],
                self.raw[indices],
                self.paw[indices],
            ),
            self.paw[indices] - self.smd_mm[indices],
        )
        self.smd_mm[indices] += root_et
        return root_et
