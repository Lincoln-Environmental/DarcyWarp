# SPDX-License-Identifier: AGPL-3.0-only
"""Fixed 24-hour model days and accepted exchanges."""

from dataclasses import dataclass
from datetime import datetime, time, timedelta

import numpy as np

from .balance import Budget
from .groundwater import GroundStep
from .land import LandStep


@dataclass(frozen=True)
class Weather:
    """Integrated mm over a piecewise-constant interval, and daily reference ET in mm."""

    start: datetime
    seconds: int
    rain_mm: object
    reference_et_mm_day: object


@dataclass(frozen=True)
class Controls:
    groundwater_seconds: int = 21600
    soil_seconds: int = 3600
    min_seconds: int = 60
    max_retries: int = 5
    feedback_iterations: int = 48
    damping: float = 0.5
    minimum_clearance_m: float = 1.0

    def __post_init__(self):
        for k in (
            "groundwater_seconds",
            "soil_seconds",
            "min_seconds",
            "feedback_iterations",
            "max_retries",
        ):
            value = getattr(self, k)
            if type(value) is not int or value < int(k != "max_retries"):
                raise ValueError(f"invalid {k}")
        if (
            not 0 < self.damping <= 1
            or not np.isfinite(self.minimum_clearance_m)
            or self.minimum_clearance_m < 0
        ):
            raise ValueError("invalid controls")


@dataclass(frozen=True)
class Interval:
    """Accepted water volumes in m³. Array indices preserve input cell and well order."""

    start: datetime
    seconds: int
    land: LandStep
    groundwater: GroundStep
    budget: Budget
    requested_net: np.ndarray
    delivered_net: np.ndarray
    unmet_net: np.ndarray
    by_well: np.ndarray
    recharge: np.ndarray
    lateral: np.ndarray
    iterations: int
    retries: int
    precipitation: np.ndarray
    planned_by_well: np.ndarray
    seed: int


def timeline(weather, active):
    forcing = []
    end = None
    last_day, last_pet = None, None
    for row in weather:
        if (
            not isinstance(row.start, datetime)
            or row.start.tzinfo is not None
            or row.start.microsecond
            or type(row.seconds) is not int
            or row.seconds <= 0
        ):
            raise ValueError("use fixed model time with integral seconds")
        if not forcing:
            if row.start.time() != time.min:
                raise ValueError("start on a model midnight")
        elif row.start != end:
            raise ValueError("weather gap or overlap")
        rain, pet = (
            np.broadcast_to(np.asarray(v, float), active.shape).copy()
            for v in (row.rain_mm, row.reference_et_mm_day)
        )
        for a in (rain, pet):
            if np.any(a < 0) or not np.isfinite(a).all():
                raise ValueError("weather must be nonnegative and finite")
            a[~active] = 0.0
            a.setflags(write=False)
        if row.start.date() == last_day and not np.array_equal(last_pet, pet):
            raise ValueError("reference ET changed within a day")
        end = row.start + timedelta(seconds=row.seconds)
        last_day = (end - timedelta(seconds=1)).date()
        last_pet = pet
        forcing.append(Weather(row.start, row.seconds, rain, pet))
    if not forcing:
        raise ValueError("no weather supplied")
    return tuple(forcing)
