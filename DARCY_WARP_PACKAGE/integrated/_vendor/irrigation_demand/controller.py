# SPDX-License-Identifier: AGPL-3.0-only
"""Irrigation system description and the irrigation scheduling controller.

The controller is deliberately independent of any soil-water backend: it
is a pure, vectorised function of the start-of-day root-zone state, the
calendar date, and its own return-interval memory.  It never sees, and
cannot implicitly use, the rainfall that falls later in the day.

Definitions (fixed throughout the package):

.. code:: text

    gross irrigation    = water abstracted / supplied by the system
    effective irrigation = gross irrigation * application_efficiency
    net irrigation       = root-zone refill depth the crop demands
                           (current deficit minus target deficit)

Units: all water depths in mm (per day for fluxes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .crops import CropDefinition

_DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _validate_season_bound(name: str, bound: tuple[int, int]) -> None:
    """Validate a (month, day) irrigation-season bound.

    :param name: field name for the error message.
    :param bound: ``(month, day)`` tuple.
    :raises ValueError: on a malformed or out-of-calendar bound.
    """
    if not (isinstance(bound, tuple) and len(bound) == 2):
        raise ValueError(f"{name} must be a (month, day) tuple")
    month, day = bound
    if not (isinstance(month, (int, np.integer))
            and isinstance(day, (int, np.integer))):
        raise ValueError(f"{name} month and day must be integers")
    if not 1 <= int(month) <= 12:
        raise ValueError(f"{name} month must be in 1..12, got {month}")
    if not 1 <= int(day) <= _DAYS_IN_MONTH[int(month) - 1]:
        raise ValueError(
            f"{name} day {day} is invalid for month {month}"
        )


@dataclass(frozen=True)
class IrrigationSystem:
    """Irrigation system properties (application and restriction rules).

    :param application_efficiency: effective irrigation per unit of gross
        (abstracted/supplied) irrigation delivered [-]; in (0, 1].
        ``effective = gross_delivered * application_efficiency``.  Where
        the effective water is applied (root zone vs surface) is the
        backend's application mode, not the efficiency's business.
    :param max_gross_application_mm_day: maximum gross application the
        system can supply in one day [mm/day]; > 0.
    :param minimum_return_interval_days: minimum number of days between
        successive irrigations on the same cell [days]; integer >= 0.
        A cell that irrigated today may irrigate again after this many
        elapsed days (0 = no restriction, 1 = daily irrigation possible).
    :param season_start: irrigation-season start as ``(month, day)``
        (inclusive), or None.  Both bounds must be given together; a
        wrapping window (e.g. Sep 1 to May 31) is supported.  When both
        are None irrigation is permitted year-round.
    :param season_end: irrigation-season end as ``(month, day)``
        (inclusive), or None.
    :raises ValueError: on any invalid value.
    """

    application_efficiency: float
    max_gross_application_mm_day: float
    minimum_return_interval_days: int = 0
    season_start: tuple[int, int] | None = None
    season_end: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        efficiency = float(self.application_efficiency)
        capacity = float(self.max_gross_application_mm_day)
        if not np.isfinite(efficiency):
            raise ValueError("application_efficiency must be finite")
        if not 0.0 < efficiency <= 1.0:
            raise ValueError(
                "application_efficiency must be in (0, 1]"
            )
        if not np.isfinite(capacity):
            raise ValueError("max_gross_application_mm_day must be finite")
        if capacity <= 0.0:
            raise ValueError(
                "max_gross_application_mm_day must be greater than zero"
            )
        interval = self.minimum_return_interval_days
        if isinstance(interval, bool) or not isinstance(interval, (int, np.integer)):
            raise ValueError(
                "minimum_return_interval_days must be a non-negative integer"
            )
        if int(interval) < 0:
            raise ValueError(
                "minimum_return_interval_days must be a non-negative integer"
            )
        object.__setattr__(self, "application_efficiency", efficiency)
        object.__setattr__(self, "max_gross_application_mm_day", capacity)
        object.__setattr__(self, "minimum_return_interval_days", int(interval))
        if (self.season_start is None) != (self.season_end is None):
            raise ValueError(
                "season_start and season_end must be given together"
            )
        if self.season_start is not None:
            _validate_season_bound("season_start", self.season_start)
        if self.season_end is not None:
            _validate_season_bound("season_end", self.season_end)


@dataclass(frozen=True)
class IrrigationDecision:
    """One day's irrigation decision, per active cell.

    :param trigger_smd_mm: trigger threshold [mm],
        ``trigger_depletion_fraction * root_zone_capacity``.
    :param target_smd_mm: refill target [mm],
        ``target_depletion_fraction * root_zone_capacity``.
    :param net_irrigation_requested_mm: requested root-zone refill [mm].
    :param gross_irrigation_requested_mm: abstraction needed to deliver
        the requested refill [mm],
        ``net / application_efficiency``.
    :param gross_irrigation_delivered_mm: gross abstraction actually
        supplied [mm], limited by ``max_gross_application_mm_day``.
    :param effective_irrigation_mm: effective irrigation [mm],
        ``gross_delivered * application_efficiency`` (its root-zone /
        surface partition is the backend's application mode).
    :param unmet_net_irrigation_mm: requested refill not met [mm],
        ``net_requested - effective_irrigation``.
    :param irrigated: boolean per-cell flag, True where a non-zero
        application was delivered this day.
    """

    trigger_smd_mm: np.ndarray
    target_smd_mm: np.ndarray
    net_irrigation_requested_mm: np.ndarray
    gross_irrigation_requested_mm: np.ndarray
    gross_irrigation_delivered_mm: np.ndarray
    effective_irrigation_mm: np.ndarray
    unmet_net_irrigation_mm: np.ndarray
    irrigated: np.ndarray


class IrrigationController:
    """Vectorised irrigation scheduling controller.

    The controller decides, from the start-of-day root-zone deficit, the
    crop's depletion thresholds, the irrigation season, and the
    per-cell return-interval memory, how much irrigation to request and
    deliver.  It holds no soil-water model knowledge.

    :param crop: the crop definition (depletion fractions).
    :param irrigation_system: the irrigation system (efficiency,
        capacity, return interval, season).
    """

    def __init__(
        self, crop: CropDefinition, irrigation_system: IrrigationSystem
    ) -> None:
        self.crop = crop
        self.irrigation_system = irrigation_system

    def season_active(self, dates: np.ndarray) -> np.ndarray:
        """Evaluate the irrigation season over a daily date axis.

        :param dates: ``datetime64[D]`` dates of any length.
        :return: boolean array, True where the date lies inside the
            irrigation season (bounds inclusive; a wrapping window is
            handled).  Year-round True when no season is configured.
        """
        dates = np.asarray(dates, dtype="datetime64[D]")
        if self.irrigation_system.season_start is None:
            return np.ones(dates.shape, dtype=bool)
        months = (
            dates.astype("datetime64[M]").astype(np.int64) % 12
        ) + 1
        days = (
            dates - dates.astype("datetime64[M]")
        ).astype(np.int64) + 1
        ordinal = months * 100 + days
        start = self.irrigation_system.season_start
        end = self.irrigation_system.season_end
        start_ordinal = int(start[0]) * 100 + int(start[1])
        end_ordinal = int(end[0]) * 100 + int(end[1])
        if start_ordinal <= end_ordinal:
            return (ordinal >= start_ordinal) & (ordinal <= end_ordinal)
        return (ordinal >= start_ordinal) | (ordinal <= end_ordinal)

    def initial_days_since_last_irrigation(
        self, n_cells: int
    ) -> np.ndarray:
        """Fresh return-interval memory for a simulation start.

        :param n_cells: number of active cells.
        :return: float64 array of ``n_cells`` initialised to the minimum
            return interval, i.e. irrigation is permitted from day one
            (no prior irrigation is remembered).
        """
        return np.full(
            n_cells, float(self.irrigation_system.minimum_return_interval_days),
            dtype=np.float64,
        )

    def decide(
        self,
        *,
        current_smd_mm: np.ndarray,
        root_zone_capacity_mm: np.ndarray,
        in_season: bool,
        days_since_last_irrigation: np.ndarray,
        trigger_depletion_fraction: float | np.ndarray | None = None,
        target_depletion_fraction: float | np.ndarray | None = None,
    ) -> IrrigationDecision:
        """Decide one day of irrigation, vectorised over all cells.

        Irrigation is requested only when the deficit STRICTLY exceeds
        the trigger threshold (``SMD > trigger``, not ``>=``), the date
        is in the irrigation season, and the minimum return interval
        since the last irrigation has elapsed.  The requested refill is
        ``current_smd - target_smd``, converted to a gross abstraction
        through the application efficiency and limited by the daily
        system capacity.

        :param current_smd_mm: start-of-day root-zone deficit [mm],
            per-cell array, >= 0.
        :param root_zone_capacity_mm: root-zone water capacity [mm],
            per-cell array, > 0.
        :param in_season: whether the current date is inside the
            irrigation season.
        :param days_since_last_irrigation: elapsed days since the last
            irrigation day, per-cell array, >= 0 (1 on the day after an
            irrigation).
        :param trigger_depletion_fraction: optional scalar or per-cell
            trigger depletion fraction [-]; defaults to
            ``self.crop.trigger_depletion_fraction``.
        :param target_depletion_fraction: optional scalar or per-cell
            refill target depletion fraction [-]; defaults to
            ``self.crop.target_depletion_fraction``.
        :return: the per-cell :class:`IrrigationDecision`.
        :raises ValueError: on shape mismatch or invalid values.
        """
        smd = np.asarray(current_smd_mm, dtype=np.float64)
        capacity = np.asarray(root_zone_capacity_mm, dtype=np.float64)
        days_since = np.asarray(
            days_since_last_irrigation, dtype=np.float64
        )
        if smd.ndim != 1 or capacity.shape != smd.shape \
                or days_since.shape != smd.shape:
            raise ValueError(
                "current_smd_mm, root_zone_capacity_mm and "
                "days_since_last_irrigation must be matching 1-D arrays, "
                f"got {smd.shape}, {capacity.shape}, {days_since.shape}"
            )
        if not (
            np.all(np.isfinite(smd)) and np.all(np.isfinite(capacity))
            and np.all(np.isfinite(days_since))
        ):
            raise ValueError(
                "controller inputs must be finite (no NaN or infinity)"
            )
        if np.any(smd < 0.0):
            raise ValueError("current_smd_mm must be non-negative")
        if np.any(capacity <= 0.0):
            raise ValueError("root_zone_capacity_mm must be positive")
        if np.any(days_since < 0.0):
            raise ValueError(
                "days_since_last_irrigation must be non-negative"
            )

        system = self.irrigation_system

        trig_val = (
            self.crop.trigger_depletion_fraction
            if trigger_depletion_fraction is None
            else trigger_depletion_fraction
        )
        targ_val = (
            self.crop.target_depletion_fraction
            if target_depletion_fraction is None
            else target_depletion_fraction
        )

        trig_arr = np.asarray(trig_val, dtype=np.float64)
        targ_arr = np.asarray(targ_val, dtype=np.float64)

        if not (np.all(np.isfinite(trig_arr)) and np.all(np.isfinite(targ_arr))):
            raise ValueError("depletion fractions must be finite")
        if (
            np.any(targ_arr < 0.0)
            or np.any(trig_arr > 1.0)
            or np.any(targ_arr > trig_arr)
        ):
            raise ValueError(
                "depletion fractions must satisfy "
                "0 <= target_depletion_fraction <= trigger_depletion_fraction <= 1"
            )
        if trig_arr.ndim > 0 and trig_arr.shape != capacity.shape:
            raise ValueError(
                f"trigger_depletion_fraction shape {trig_arr.shape} must match "
                f"capacity shape {capacity.shape}"
            )
        if targ_arr.ndim > 0 and targ_arr.shape != capacity.shape:
            raise ValueError(
                f"target_depletion_fraction shape {targ_arr.shape} must match "
                f"capacity shape {capacity.shape}"
            )

        trigger_smd = trig_arr * capacity
        target_smd = targ_arr * capacity

        # Strictly greater than: SMD exactly at the trigger does NOT
        # irrigate (a deliberate, tested boundary convention).
        needs_water = smd > trigger_smd
        interval_elapsed = (
            days_since >= float(system.minimum_return_interval_days)
        )
        permitted = (
            needs_water & interval_elapsed & bool(in_season)
        )

        net_requested = np.where(
            permitted, np.maximum(smd - target_smd, 0.0), 0.0
        )
        gross_requested = net_requested / system.application_efficiency
        gross_delivered = np.minimum(
            gross_requested, system.max_gross_application_mm_day
        )
        effective = gross_delivered * system.application_efficiency
        unmet = net_requested - effective

        return IrrigationDecision(
            trigger_smd_mm=trigger_smd,
            target_smd_mm=target_smd,
            net_irrigation_requested_mm=net_requested,
            gross_irrigation_requested_mm=gross_requested,
            gross_irrigation_delivered_mm=gross_delivered,
            effective_irrigation_mm=effective,
            unmet_net_irrigation_mm=unmet,
            irrigated=gross_delivered > 0.0,
        )
