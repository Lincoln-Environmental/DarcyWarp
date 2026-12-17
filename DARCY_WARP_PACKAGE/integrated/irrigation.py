# SPDX-License-Identifier: AGPL-3.0-only
"""Daily demand, rate limits and gross deliveries to individual soil cells."""

from dataclasses import dataclass

import numpy as np

from ._vendor.irrigation_demand.controller import IrrigationController, IrrigationSystem
from ._vendor.irrigation_demand.crops import CropDefinition


@dataclass(frozen=True)
class Well:
    """Supply fractions by field cell, with optional linear operating head range."""

    cell: tuple[int, int, int]
    shares: object
    capacity_m3_day: float
    quota_m3_day: float
    operating_heads: tuple[float, float] | None = None

    def __post_init__(self):
        if len(self.cell) != 3 or any(not isinstance(i, int) or i < 0 for i in self.cell):
            raise ValueError("invalid well index")
        for cap in (self.capacity_m3_day, self.quota_m3_day):
            if not np.isfinite(cap) or cap < 0:
                raise ValueError("well limits must be finite and nonnegative")
        if self.operating_heads is not None:
            low, high = self.operating_heads
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError("operating heads must increase")

    def availability(self, head):
        if self.operating_heads is None:
            return 1.0
        low, high = self.operating_heads
        return np.clip((head[self.cell] - low) / (high - low), 0.0, 1.0)


@dataclass(frozen=True)
class Irrigation:
    """One crop and system. Lower integer priorities take precedence at each well."""

    crop: CropDefinition
    system: IrrigationSystem
    wells: tuple[Well, ...] = ()
    duration_s: int = 86400
    priority: object = 0

    def __post_init__(self):
        if not isinstance(self.duration_s, int) or not 0 < self.duration_s <= 86400:
            raise ValueError("application must fit in one model day")


class Schedule:
    """One soil pixel is one management unit. Ties split remaining supply pro rata."""

    def __init__(self, irrigation, land, aquifer, dates):
        self.config = irrigation
        self.controller = IrrigationController(irrigation.crop, irrigation.system)
        self.profile = irrigation.crop.evaluate(dates)
        self.season = self.controller.season_active(dates)
        self.shape = land.grid.shape
        self.area = land.soil_area
        self.active = land.active
        self.shares = np.empty((len(irrigation.wells), *self.shape))
        for i, w in enumerate(irrigation.wells):
            self.shares[i] = w.shares
            if (
                any(k >= size for k, size in zip(w.cell, aquifer.active.shape, strict=True))
                or not aquifer.active[w.cell]
                or aquifer.fixed[w.cell]
            ):
                raise ValueError("well must use an active free cell")
        if (
            not np.isfinite(self.shares).all()
            or np.any(self.shares < 0)
            or np.any(self.shares[:, ~self.active])
        ):
            raise ValueError("invalid well shares")
        sums = self.shares.sum(axis=0)
        self.irrigated = sums > 0
        self.priority = np.broadcast_to(irrigation.priority, self.shape).copy()
        if self.priority.dtype.kind not in "iu" or np.any(self.priority < 0):
            raise ValueError("priorities must be nonnegative integers")
        if np.any(abs(sums[self.irrigated] - 1) > 1e-12):
            raise ValueError("well shares must sum to one on every irrigated cell")
        self.limits = np.array(
            [
                min(w.quota_m3_day, w.capacity_m3_day * irrigation.duration_s / 86400)
                for w in irrigation.wells
            ]
        )

    def decide(self, day, soil, days_since):
        profile = self.profile
        mask = self.active.ravel()
        decision = self.controller.decide(
            current_smd_mm=soil.smd_mm[mask],
            root_zone_capacity_mm=soil.paw[mask],
            days_since_last_irrigation=days_since.ravel()[mask],
            in_season=bool(self.season[day] and profile.in_crop_season[day]),
            trigger_depletion_fraction=profile.trigger_depletion_fraction[day],
            target_depletion_fraction=profile.target_depletion_fraction[day],
        )
        request, gross = np.zeros(self.shape), np.zeros(self.shape)
        request[self.active] = decision.net_irrigation_requested_mm * self.area / 1000
        request[~self.irrigated] = 0.0
        gross[self.active] = decision.gross_irrigation_delivered_mm * self.area / 1000
        allocations = self.shares * gross
        remaining = self.limits.copy()
        for rank in np.unique(self.priority[self.irrigated]):
            mask = self.irrigated & (self.priority == rank)
            totals = allocations[:, mask].sum(axis=1)
            scale = np.divide(remaining, totals, out=np.ones_like(totals), where=totals > 0)
            allocations[:, mask] *= np.minimum(1.0, scale)[:, None]
            remaining = np.maximum(0.0, remaining - totals)
        return request, allocations
