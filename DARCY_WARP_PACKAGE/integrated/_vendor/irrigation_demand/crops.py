# SPDX-License-Identifier: AGPL-3.0-only
"""Crop definition and phenology for irrigation-demand modelling.

The crop definition carries plant/crop concepts: crop factor Kc(t), rooting
depth Zr(t), stage phenology, and the depletion fractions that drive the
irrigation trigger and refill target.  Soil water-holding properties (PAW,
RAW, hydraulic parameters) and irrigation-system properties (efficiency,
capacity) do NOT belong here; they live in the soil-water backend and the
:class:`~irrigation_demand.controller.IrrigationSystem` respectively.

Supported crop representations:
1. Constant crop: fixed Kc, root depth, and depletion fractions.
2. FAO-56 4-stage phenology (:class:`CropGrowthStages`): initial, development,
   mid-season, and late-season growth with linear parameter interpolation and
   recurring annual or explicit calendar planting dates.
3. Monthly/seasonal curve (:class:`MonthlyCropCurve`): 12 monthly values with
   either smooth mid-month circular linear interpolation or monthly step mode.
4. Daily series: explicit daily arrays of Kc, root depth, and depletion fractions.

All crop representations evaluate to a unified :class:`DailyCropProfile`
over the simulation date axis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

_DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _validate_month_day(name: str, bound: tuple[int, int]) -> None:
    """Validate a (month, day) tuple.

    :param name: field name for error message.
    :param bound: ``(month, day)`` tuple.
    :raises ValueError: on an invalid month or day.
    """
    if not (isinstance(bound, tuple) and len(bound) == 2):
        raise ValueError(f"{name} must be a (month, day) tuple")
    month, day = bound
    if not (
        isinstance(month, (int, np.integer))
        and isinstance(day, (int, np.integer))
    ):
        raise ValueError(f"{name} month and day must be integers")
    if not 1 <= int(month) <= 12:
        raise ValueError(f"{name} month must be in 1..12, got {month}")
    if not 1 <= int(day) <= _DAYS_IN_MONTH[int(month) - 1]:
        raise ValueError(f"{name} day {day} is invalid for month {month}")


@dataclass(frozen=True)
class DailyCropProfile:
    """Evaluated daily time-series of crop properties across simulation dates.

    :param dates: calendar dates as ``datetime64[D]`` array of shape ``(time,)``.
    :param kc: daily crop factor Kc [-] applied to reference ET; shape ``(time,)``.
    :param root_depth_m: daily rooting depth [m]; shape ``(time,)``.
    :param trigger_depletion_fraction: daily irrigation trigger depletion fraction [-];
        shape ``(time,)``.
    :param target_depletion_fraction: daily irrigation refill target depletion fraction [-];
        shape ``(time,)``.
    :param in_crop_season: boolean flag indicating if the crop is active/growing on each day;
        shape ``(time,)``.
    :raises ValueError: on invalid shapes, non-finite values, negative Kc, non-positive
        root depth, or depletion fractions outside [0, 1] or violating target <= trigger.
    """

    dates: np.ndarray
    kc: np.ndarray
    root_depth_m: np.ndarray
    trigger_depletion_fraction: np.ndarray
    target_depletion_fraction: np.ndarray
    in_crop_season: np.ndarray

    def __post_init__(self) -> None:
        d = np.asarray(self.dates, dtype="datetime64[D]")
        if d.ndim != 1 or d.size == 0:
            raise ValueError("dates must be a non-empty 1-D datetime64[D] array")
        if np.any(np.isnat(d)):
            raise ValueError("dates must not contain NaT")
        n = d.shape[0]

        kc_arr = np.asarray(self.kc, dtype=np.float64)
        rd_arr = np.asarray(self.root_depth_m, dtype=np.float64)
        trig_arr = np.asarray(self.trigger_depletion_fraction, dtype=np.float64)
        targ_arr = np.asarray(self.target_depletion_fraction, dtype=np.float64)
        in_season_arr = np.asarray(self.in_crop_season, dtype=bool)

        for name, arr in (
            ("kc", kc_arr),
            ("root_depth_m", rd_arr),
            ("trigger_depletion_fraction", trig_arr),
            ("target_depletion_fraction", targ_arr),
            ("in_crop_season", in_season_arr),
        ):
            if arr.shape != (n,):
                raise ValueError(
                    f"{name} shape {arr.shape} must match dates shape ({n},)"
                )

        for name, arr in (
            ("kc", kc_arr),
            ("root_depth_m", rd_arr),
            ("trigger_depletion_fraction", trig_arr),
            ("target_depletion_fraction", targ_arr),
        ):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must be finite (no NaN or infinity)")

        if np.any(kc_arr < 0.0):
            raise ValueError("kc must be non-negative")
        if np.any(rd_arr <= 0.0):
            raise ValueError("root_depth_m must be greater than zero")
        if (
            np.any(targ_arr < 0.0)
            or np.any(trig_arr > 1.0)
            or np.any(targ_arr > trig_arr)
        ):
            raise ValueError(
                "depletion fractions must satisfy "
                "0 <= target_depletion_fraction <= trigger_depletion_fraction <= 1"
            )

        object.__setattr__(self, "dates", d)
        object.__setattr__(self, "kc", kc_arr)
        object.__setattr__(self, "root_depth_m", rd_arr)
        object.__setattr__(self, "trigger_depletion_fraction", trig_arr)
        object.__setattr__(self, "target_depletion_fraction", targ_arr)
        object.__setattr__(self, "in_crop_season", in_season_arr)


@dataclass(frozen=True)
class CropGrowthStages:
    """FAO-56 4-stage crop growth phenology.

    Represents the four FAO-56 crop growth stages:
    1. Initial stage (L_ini days): Kc = kc_ini, root_depth = root_depth_ini_m.
    2. Development stage (L_dev days): Kc increases linearly from kc_ini to kc_mid;
       root_depth increases linearly from root_depth_ini_m to root_depth_max_m.
    3. Mid-season stage (L_mid days): Kc = kc_mid, root_depth = root_depth_max_m.
    4. Late-season stage (L_late days): Kc decreases linearly from kc_mid to kc_end;
       root_depth = root_depth_max_m.
    5. Fallow / out-of-season: Kc = kc_fallow, root_depth = root_depth_fallow_m
       (or root_depth_ini_m), in_crop_season = False.

    :param stage_lengths_days: tuple of 4 non-negative integers
        ``(L_ini, L_dev, L_mid, L_late)`` where L_ini >= 1, L_mid >= 1.
    :param kc_ini: initial stage crop factor [-]; >= 0.
    :param kc_mid: mid-season stage crop factor [-]; >= 0.
    :param kc_end: end-of-season crop factor [-]; >= 0.
    :param root_depth_ini_m: initial rooting depth [m]; > 0.
    :param root_depth_max_m: maximum rooting depth [m]; >= root_depth_ini_m.
    :param planting_date: planting date as ``(month, day)`` for recurring annual
        planting, or explicit ISO date string / ``datetime64[D]`` for a single
        calendar cycle.
    :param kc_fallow: crop factor during fallow/out-of-season days [-]; >= 0. Default 0.0.
    :param root_depth_fallow_m: rooting depth during fallow days [m]; > 0. If None,
        defaults to root_depth_ini_m.
    :param trigger_depletion_fraction: trigger depletion fraction [-], either a float
        applied to all stages or a 4-tuple of floats for the 4 stages. Default 0.5.
    :param target_depletion_fraction: target depletion fraction [-], either a float
        applied to all stages or a 4-tuple of floats for the 4 stages. Default 0.0.
    :raises ValueError: on invalid stage lengths, non-finite values, or invalid bounds.
    """

    stage_lengths_days: tuple[int, int, int, int]
    kc_ini: float
    kc_mid: float
    kc_end: float
    root_depth_ini_m: float
    root_depth_max_m: float
    planting_date: tuple[int, int] | np.datetime64 | str
    kc_fallow: float = 0.0
    root_depth_fallow_m: float | None = None
    trigger_depletion_fraction: float | tuple[float, float, float, float] = 0.5
    target_depletion_fraction: float | tuple[float, float, float, float] = 0.0

    def __post_init__(self) -> None:
        if not (
            isinstance(self.stage_lengths_days, tuple)
            and len(self.stage_lengths_days) == 4
        ):
            raise ValueError(
                "stage_lengths_days must be a 4-tuple of integers "
                "(L_ini, L_dev, L_mid, L_late)"
            )
        for i, length in enumerate(self.stage_lengths_days):
            if isinstance(length, bool) or not isinstance(length, (int, np.integer)):
                raise ValueError("stage lengths must be integers")
            if int(length) < 0:
                raise ValueError("stage lengths must be non-negative")
        l_ini, l_dev, l_mid, l_late = (int(x) for x in self.stage_lengths_days)
        if l_ini < 1:
            raise ValueError("L_ini must be at least 1 day")
        if l_mid < 1:
            raise ValueError("L_mid must be at least 1 day")
        total_len = l_ini + l_dev + l_mid + l_late
        object.__setattr__(
            self, "stage_lengths_days", (l_ini, l_dev, l_mid, l_late)
        )

        for name, val in (
            ("kc_ini", self.kc_ini),
            ("kc_mid", self.kc_mid),
            ("kc_end", self.kc_end),
            ("kc_fallow", self.kc_fallow),
        ):
            f_val = float(val)
            if not np.isfinite(f_val):
                raise ValueError(f"{name} must be finite")
            if f_val < 0.0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, f_val)

        r_ini = float(self.root_depth_ini_m)
        r_max = float(self.root_depth_max_m)
        if not (np.isfinite(r_ini) and np.isfinite(r_max)):
            raise ValueError("root depths must be finite")
        if r_ini <= 0.0 or r_max <= 0.0:
            raise ValueError("root depths must be greater than zero")
        if r_ini > r_max:
            raise ValueError("root_depth_ini_m cannot exceed root_depth_max_m")
        object.__setattr__(self, "root_depth_ini_m", r_ini)
        object.__setattr__(self, "root_depth_max_m", r_max)

        if self.root_depth_fallow_m is None:
            r_fallow = r_ini
        else:
            r_fallow = float(self.root_depth_fallow_m)
            if not np.isfinite(r_fallow) or r_fallow <= 0.0:
                raise ValueError("root_depth_fallow_m must be finite and positive")
        object.__setattr__(self, "root_depth_fallow_m", r_fallow)

        # Depletion fractions
        def normalize_depletion(name: str, val: float | tuple[float, float, float, float]) -> tuple[float, float, float, float]:
            if isinstance(val, (int, float, np.floating, np.integer)) and not isinstance(val, bool):
                f = float(val)
                return (f, f, f, f)
            if isinstance(val, (tuple, list)) and len(val) == 4:
                return tuple(float(x) for x in val)
            raise ValueError(
                f"{name} must be a float or a 4-tuple of floats"
            )

        trig = normalize_depletion("trigger_depletion_fraction", self.trigger_depletion_fraction)
        targ = normalize_depletion("target_depletion_fraction", self.target_depletion_fraction)

        for i in range(4):
            if not (np.isfinite(trig[i]) and np.isfinite(targ[i])):
                raise ValueError("depletion fractions must be finite")
            if not (0.0 <= targ[i] <= trig[i] <= 1.0):
                raise ValueError(
                    f"stage {i + 1} depletion fractions must satisfy "
                    f"0 <= target <= trigger <= 1, got target={targ[i]}, trigger={trig[i]}"
                )
        object.__setattr__(self, "trigger_depletion_fraction", trig)
        object.__setattr__(self, "target_depletion_fraction", targ)

        # Planting date
        if isinstance(self.planting_date, tuple):
            _validate_month_day("planting_date", self.planting_date)
            if total_len > 365:
                raise ValueError(
                    f"total crop cycle length ({total_len} days) cannot exceed 365 days "
                    "for recurring annual planting"
                )
        else:
            try:
                p_date = np.datetime64(self.planting_date, "D")
            except Exception as e:
                raise ValueError(f"invalid planting_date: {self.planting_date}") from e
            if np.isnat(p_date):
                raise ValueError(f"invalid planting_date: {self.planting_date}")
            object.__setattr__(self, "planting_date", p_date)

    def evaluate(self, dates: np.ndarray) -> DailyCropProfile:
        """Evaluate the FAO-56 crop growth curve across the given dates.

        :param dates: calendar dates as ``datetime64[D]`` 1-D array.
        :return: evaluated :class:`DailyCropProfile`.
        """
        d_arr = np.asarray(dates, dtype="datetime64[D]")
        if d_arr.ndim != 1 or d_arr.size == 0:
            raise ValueError("dates must be a non-empty 1-D datetime64[D] array")
        n = d_arr.shape[0]

        l_ini, l_dev, l_mid, l_late = self.stage_lengths_days
        total_len = l_ini + l_dev + l_mid + l_late

        kc = np.full(n, self.kc_fallow, dtype=np.float64)
        root_depth = np.full(n, self.root_depth_fallow_m, dtype=np.float64)
        trig = np.full(n, self.trigger_depletion_fraction[0], dtype=np.float64)
        targ = np.full(n, self.target_depletion_fraction[0], dtype=np.float64)
        in_crop = np.zeros(n, dtype=bool)

        planting_instances: list[np.datetime64] = []
        if isinstance(self.planting_date, tuple):
            m, d = self.planting_date
            y_start = d_arr[0].astype("datetime64[Y]").astype(int) + 1970
            y_end = d_arr[-1].astype("datetime64[Y]").astype(int) + 1970
            for y in range(y_start - 1, y_end + 2):
                planting_instances.append(np.datetime64(f"{y:04d}-{m:02d}-{d:02d}", "D"))
        else:
            planting_instances.append(self.planting_date)

        b1 = l_ini
        b2 = b1 + l_dev
        b3 = b2 + l_mid

        for p_date in planting_instances:
            cycle_start = p_date
            cycle_end = p_date + np.timedelta64(total_len, "D")
            if cycle_end <= d_arr[0] or cycle_start > d_arr[-1]:
                continue
            idx = (d_arr >= cycle_start) & (d_arr < cycle_end)
            if not np.any(idx):
                continue

            days_elapsed = (
                d_arr[idx] - cycle_start
            ).astype("timedelta64[D]").astype(np.int64)

            kc_stage = np.empty_like(days_elapsed, dtype=np.float64)
            rd_stage = np.empty_like(days_elapsed, dtype=np.float64)
            trig_stage = np.empty_like(days_elapsed, dtype=np.float64)
            targ_stage = np.empty_like(days_elapsed, dtype=np.float64)

            # Stage 1: Initial
            m1 = days_elapsed < b1
            kc_stage[m1] = self.kc_ini
            rd_stage[m1] = self.root_depth_ini_m
            trig_stage[m1] = self.trigger_depletion_fraction[0]
            targ_stage[m1] = self.target_depletion_fraction[0]

            # Stage 2: Development
            m2 = (days_elapsed >= b1) & (days_elapsed < b2)
            if np.any(m2):
                if l_dev > 0:
                    frac2 = (days_elapsed[m2] - b1 + 1.0) / float(l_dev)
                    kc_stage[m2] = self.kc_ini + frac2 * (self.kc_mid - self.kc_ini)
                    rd_stage[m2] = self.root_depth_ini_m + frac2 * (
                        self.root_depth_max_m - self.root_depth_ini_m
                    )
                else:
                    kc_stage[m2] = self.kc_mid
                    rd_stage[m2] = self.root_depth_max_m
                trig_stage[m2] = self.trigger_depletion_fraction[1]
                targ_stage[m2] = self.target_depletion_fraction[1]

            # Stage 3: Mid-season
            m3 = (days_elapsed >= b2) & (days_elapsed < b3)
            if np.any(m3):
                kc_stage[m3] = self.kc_mid
                rd_stage[m3] = self.root_depth_max_m
                trig_stage[m3] = self.trigger_depletion_fraction[2]
                targ_stage[m3] = self.target_depletion_fraction[2]

            # Stage 4: Late-season
            m4 = days_elapsed >= b3
            if np.any(m4):
                if l_late > 0:
                    frac4 = (days_elapsed[m4] - b3 + 1.0) / float(l_late)
                    kc_stage[m4] = self.kc_mid - frac4 * (self.kc_mid - self.kc_end)
                else:
                    kc_stage[m4] = self.kc_end
                rd_stage[m4] = self.root_depth_max_m
                trig_stage[m4] = self.trigger_depletion_fraction[3]
                targ_stage[m4] = self.target_depletion_fraction[3]

            kc[idx] = kc_stage
            root_depth[idx] = rd_stage
            trig[idx] = trig_stage
            targ[idx] = targ_stage
            in_crop[idx] = True

        return DailyCropProfile(
            dates=d_arr,
            kc=kc,
            root_depth_m=root_depth,
            trigger_depletion_fraction=trig,
            target_depletion_fraction=targ,
            in_crop_season=in_crop,
        )


@dataclass(frozen=True)
class MonthlyCropCurve:
    """Monthly crop curve for perennial or seasonal crops.

    Provides monthly values for Kc, rooting depth and depletion fractions,
    with either linear mid-month circular interpolation or monthly step interpolation.

    :param monthly_kc: 12 monthly Kc values (for Jan..Dec); non-negative.
    :param monthly_root_depth_m: 12 monthly rooting depths [m], or a single float
        for a constant rooting depth; > 0.
    :param interpolation: interpolation mode, either ``"linear"`` (default, smooth
        mid-month circular interpolation) or ``"step"`` (constant value across each month).
    :param trigger_depletion_fraction: trigger depletion fraction [-], either a float
        or 12 monthly values in [0, 1]. Default 0.5.
    :param target_depletion_fraction: target depletion fraction [-], either a float
        or 12 monthly values in [0, 1] with target <= trigger. Default 0.0.
    :param active_months: tuple of active month integers (1..12), or None if active all year.
    :raises ValueError: on invalid lengths, out-of-range values, or unknown interpolation mode.
    """

    monthly_kc: tuple[float, ...]
    monthly_root_depth_m: float | tuple[float, ...] = 1.0
    interpolation: str = "linear"
    trigger_depletion_fraction: float | tuple[float, ...] = 0.5
    target_depletion_fraction: float | tuple[float, ...] = 0.0
    active_months: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.monthly_kc, (tuple, list)) or len(self.monthly_kc) != 12:
            raise ValueError("monthly_kc must contain exactly 12 values (Jan..Dec)")
        kc_tuple = tuple(float(x) for x in self.monthly_kc)
        for val in kc_tuple:
            if not np.isfinite(val):
                raise ValueError("monthly_kc values must be finite")
            if val < 0.0:
                raise ValueError("monthly_kc values must be non-negative")
        object.__setattr__(self, "monthly_kc", kc_tuple)

        if isinstance(self.monthly_root_depth_m, (tuple, list)):
            if len(self.monthly_root_depth_m) != 12:
                raise ValueError("monthly_root_depth_m sequence must have 12 values")
            rd_tuple = tuple(float(x) for x in self.monthly_root_depth_m)
            for val in rd_tuple:
                if not np.isfinite(val) or val <= 0.0:
                    raise ValueError("monthly_root_depth_m values must be positive and finite")
            object.__setattr__(self, "monthly_root_depth_m", rd_tuple)
        else:
            rd_val = float(self.monthly_root_depth_m)
            if not np.isfinite(rd_val) or rd_val <= 0.0:
                raise ValueError("monthly_root_depth_m must be positive and finite")
            object.__setattr__(self, "monthly_root_depth_m", rd_val)

        if self.interpolation not in ("linear", "step"):
            raise ValueError(
                f"interpolation must be 'linear' or 'step', got '{self.interpolation}'"
            )

        def normalize_monthly_depletion(name: str, val: float | tuple[float, ...]) -> float | tuple[float, ...]:
            if isinstance(val, (int, float, np.floating, np.integer)) and not isinstance(val, bool):
                return float(val)
            if isinstance(val, (tuple, list)) and len(val) == 12:
                return tuple(float(x) for x in val)
            raise ValueError(f"{name} must be a float or a 12-tuple of floats")

        trig = normalize_monthly_depletion("trigger_depletion_fraction", self.trigger_depletion_fraction)
        targ = normalize_monthly_depletion("target_depletion_fraction", self.target_depletion_fraction)

        for i in range(12):
            trig_i = trig[i] if isinstance(trig, tuple) else trig
            targ_i = targ[i] if isinstance(targ, tuple) else targ
            if not (np.isfinite(trig_i) and np.isfinite(targ_i)):
                raise ValueError("depletion fractions must be finite")
            if not (0.0 <= targ_i <= trig_i <= 1.0):
                raise ValueError(
                    f"month {i + 1} depletion fractions must satisfy "
                    f"0 <= target <= trigger <= 1, got target={targ_i}, trigger={trig_i}"
                )
        object.__setattr__(self, "trigger_depletion_fraction", trig)
        object.__setattr__(self, "target_depletion_fraction", targ)

        if self.active_months is not None:
            if not isinstance(self.active_months, (tuple, list)):
                raise ValueError("active_months must be a tuple/list of integers")
            months_set = tuple(int(x) for x in self.active_months)
            for m in months_set:
                if not 1 <= m <= 12:
                    raise ValueError(f"active_months must be in 1..12, got {m}")
            object.__setattr__(self, "active_months", months_set)

    def evaluate(self, dates: np.ndarray) -> DailyCropProfile:
        """Evaluate the monthly crop curve across the given dates.

        :param dates: calendar dates as ``datetime64[D]`` 1-D array.
        :return: evaluated :class:`DailyCropProfile`.
        """
        d_arr = np.asarray(dates, dtype="datetime64[D]")
        if d_arr.ndim != 1 or d_arr.size == 0:
            raise ValueError("dates must be a non-empty 1-D datetime64[D] array")
        n = d_arr.shape[0]

        months = (d_arr.astype("datetime64[M]").astype(np.int64) % 12) + 1

        if self.active_months is None:
            in_crop = np.ones(n, dtype=bool)
        else:
            in_crop = np.isin(months, self.active_months)

        if self.interpolation == "step":
            kc = np.array([self.monthly_kc[m - 1] for m in months], dtype=np.float64)

            if isinstance(self.monthly_root_depth_m, tuple):
                root_depth = np.array(
                    [self.monthly_root_depth_m[m - 1] for m in months], dtype=np.float64
                )
            else:
                root_depth = np.full(n, self.monthly_root_depth_m, dtype=np.float64)

            if isinstance(self.trigger_depletion_fraction, tuple):
                trig = np.array(
                    [self.trigger_depletion_fraction[m - 1] for m in months], dtype=np.float64
                )
            else:
                trig = np.full(n, self.trigger_depletion_fraction, dtype=np.float64)

            if isinstance(self.target_depletion_fraction, tuple):
                targ = np.array(
                    [self.target_depletion_fraction[m - 1] for m in months], dtype=np.float64
                )
            else:
                targ = np.full(n, self.target_depletion_fraction, dtype=np.float64)

        else:
            # Linear circular mid-month interpolation
            y_start = d_arr[0].astype("datetime64[Y]").astype(int) + 1970
            y_end = d_arr[-1].astype("datetime64[Y]").astype(int) + 1970

            anchor_dates_list = []
            anchor_kc_list = []
            anchor_rd_list = []
            anchor_trig_list = []
            anchor_targ_list = []

            for y in range(y_start - 1, y_end + 2):
                for m in range(1, 13):
                    anchor_dates_list.append(f"{y:04d}-{m:02d}-15")
                    anchor_kc_list.append(self.monthly_kc[m - 1])
                    if isinstance(self.monthly_root_depth_m, tuple):
                        anchor_rd_list.append(self.monthly_root_depth_m[m - 1])
                    if isinstance(self.trigger_depletion_fraction, tuple):
                        anchor_trig_list.append(self.trigger_depletion_fraction[m - 1])
                    if isinstance(self.target_depletion_fraction, tuple):
                        anchor_targ_list.append(self.target_depletion_fraction[m - 1])

            anchor_days = np.array(anchor_dates_list, dtype="datetime64[D]").astype(np.int64)
            d_days = d_arr.astype(np.int64)

            kc = np.interp(d_days, anchor_days, anchor_kc_list)

            if isinstance(self.monthly_root_depth_m, tuple):
                root_depth = np.interp(d_days, anchor_days, anchor_rd_list)
            else:
                root_depth = np.full(n, self.monthly_root_depth_m, dtype=np.float64)

            if isinstance(self.trigger_depletion_fraction, tuple):
                trig = np.interp(d_days, anchor_days, anchor_trig_list)
            else:
                trig = np.full(n, self.trigger_depletion_fraction, dtype=np.float64)

            if isinstance(self.target_depletion_fraction, tuple):
                targ = np.interp(d_days, anchor_days, anchor_targ_list)
            else:
                targ = np.full(n, self.target_depletion_fraction, dtype=np.float64)

        return DailyCropProfile(
            dates=d_arr,
            kc=kc,
            root_depth_m=root_depth,
            trigger_depletion_fraction=trig,
            target_depletion_fraction=targ,
            in_crop_season=in_crop,
        )


@dataclass(frozen=True)
class CropDefinition:
    """Crop definition for irrigation-demand simulation.

    Carries plant/crop concepts: crop factor, root depth, depletion
    fractions, and optional time-varying growth stages or seasonal curves.

    Depletion fractions are expressed as fractions of the root-zone
    capacity supplied by the soil-water backend (for the Rushton backend,
    PAW).  The irrigation controller computes::

        trigger_smd = trigger_depletion_fraction * root_zone_capacity
        target_smd  = target_depletion_fraction  * root_zone_capacity

    :param name: human-readable crop name (non-empty string).
    :param kc: baseline or constant crop factor [-]; finite and >= 0.
    :param root_depth_m: baseline or constant rooting depth [m]; finite and > 0.
    :param trigger_depletion_fraction: baseline root-zone depletion fraction [-]
        above which irrigation is requested; in [0, 1].
    :param target_depletion_fraction: baseline root-zone depletion fraction [-]
        refilled to when irrigating; in [0, 1] and
        ``<= trigger_depletion_fraction``.
    :param growth_stages: optional FAO-56 4-stage phenology (:class:`CropGrowthStages`).
    :param monthly_curve: optional monthly perennial curve (:class:`MonthlyCropCurve`).
    :param daily_profile: optional explicit daily time series (:class:`DailyCropProfile`).
    :raises ValueError: on any invalid value or if more than one dynamic
        specification is supplied.
    """

    name: str
    kc: float = 1.0
    root_depth_m: float = 1.0
    trigger_depletion_fraction: float = 0.5
    target_depletion_fraction: float = 0.0
    growth_stages: CropGrowthStages | None = None
    monthly_curve: MonthlyCropCurve | None = None
    daily_profile: DailyCropProfile | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("crop name must be a non-empty string")

        dynamic_count = sum(
            x is not None
            for x in (self.growth_stages, self.monthly_curve, self.daily_profile)
        )
        if dynamic_count > 1:
            raise ValueError(
                "cannot specify more than one of growth_stages, monthly_curve, daily_profile"
            )

        if self.growth_stages is not None and not isinstance(
            self.growth_stages, CropGrowthStages
        ):
            raise ValueError("growth_stages must be an instance of CropGrowthStages")
        if self.monthly_curve is not None and not isinstance(
            self.monthly_curve, MonthlyCropCurve
        ):
            raise ValueError("monthly_curve must be an instance of MonthlyCropCurve")
        if self.daily_profile is not None and not isinstance(
            self.daily_profile, DailyCropProfile
        ):
            raise ValueError("daily_profile must be an instance of DailyCropProfile")

        for field in (
            "kc",
            "root_depth_m",
            "trigger_depletion_fraction",
            "target_depletion_fraction",
        ):
            value = float(getattr(self, field))
            if not np.isfinite(value):
                raise ValueError(f"{field} must be finite")
        if float(self.kc) < 0.0:
            raise ValueError("kc must be non-negative")
        if float(self.root_depth_m) <= 0.0:
            raise ValueError("root_depth_m must be greater than zero")
        trigger = float(self.trigger_depletion_fraction)
        target = float(self.target_depletion_fraction)
        if not 0.0 <= target <= trigger <= 1.0:
            raise ValueError(
                "depletion fractions must satisfy "
                "0 <= target_depletion_fraction <= trigger_depletion_fraction"
                " <= 1"
            )

    @property
    def is_dynamic(self) -> bool:
        """True if the crop definition specifies time-varying phenology."""
        return (
            self.growth_stages is not None
            or self.monthly_curve is not None
            or self.daily_profile is not None
        )

    def evaluate(self, dates: np.ndarray) -> DailyCropProfile:
        """Evaluate crop properties over a daily date axis.

        :param dates: calendar dates as ``datetime64[D]`` array of shape ``(time,)``.
        :return: evaluated :class:`DailyCropProfile`.
        """
        d_arr = np.asarray(dates, dtype="datetime64[D]")
        if d_arr.ndim != 1 or d_arr.size == 0:
            raise ValueError("dates must be a non-empty 1-D datetime64[D] array")

        if self.growth_stages is not None:
            return self.growth_stages.evaluate(d_arr)
        if self.monthly_curve is not None:
            return self.monthly_curve.evaluate(d_arr)
        if self.daily_profile is not None:
            if not np.array_equal(self.daily_profile.dates, d_arr):
                raise ValueError(
                    "crop daily_profile dates do not match simulation dates"
                )
            return self.daily_profile

        # Constant crop definition
        n = d_arr.shape[0]
        return DailyCropProfile(
            dates=d_arr,
            kc=np.full(n, float(self.kc), dtype=np.float64),
            root_depth_m=np.full(n, float(self.root_depth_m), dtype=np.float64),
            trigger_depletion_fraction=np.full(
                n, float(self.trigger_depletion_fraction), dtype=np.float64
            ),
            target_depletion_fraction=np.full(
                n, float(self.target_depletion_fraction), dtype=np.float64
            ),
            in_crop_season=np.ones(n, dtype=bool),
        )

    @classmethod
    def from_growth_stages(
        cls,
        name: str,
        *,
        stage_lengths_days: tuple[int, int, int, int],
        kc_ini: float,
        kc_mid: float,
        kc_end: float,
        root_depth_ini_m: float,
        root_depth_max_m: float,
        planting_date: tuple[int, int] | np.datetime64 | str,
        kc_fallow: float = 0.0,
        root_depth_fallow_m: float | None = None,
        trigger_depletion_fraction: float | tuple[float, float, float, float] = 0.5,
        target_depletion_fraction: float | tuple[float, float, float, float] = 0.0,
    ) -> CropDefinition:
        """Create a crop definition with FAO-56 4-stage phenology.

        :param name: human-readable crop name.
        :param stage_lengths_days: stage lengths ``(L_ini, L_dev, L_mid, L_late)``.
        :param kc_ini: initial stage crop factor.
        :param kc_mid: mid-season crop factor.
        :param kc_end: end-of-season crop factor.
        :param root_depth_ini_m: initial rooting depth [m].
        :param root_depth_max_m: maximum rooting depth [m].
        :param planting_date: ``(month, day)`` or explicit calendar date.
        :param kc_fallow: crop factor during fallow/out-of-season periods.
        :param root_depth_fallow_m: rooting depth during fallow periods [m].
        :param trigger_depletion_fraction: trigger depletion fraction (scalar or 4-tuple).
        :param target_depletion_fraction: target depletion fraction (scalar or 4-tuple).
        :return: configured :class:`CropDefinition`.
        """
        stages = CropGrowthStages(
            stage_lengths_days=stage_lengths_days,
            kc_ini=kc_ini,
            kc_mid=kc_mid,
            kc_end=kc_end,
            root_depth_ini_m=root_depth_ini_m,
            root_depth_max_m=root_depth_max_m,
            planting_date=planting_date,
            kc_fallow=kc_fallow,
            root_depth_fallow_m=root_depth_fallow_m,
            trigger_depletion_fraction=trigger_depletion_fraction,
            target_depletion_fraction=target_depletion_fraction,
        )
        return cls(
            name=name,
            kc=float(stages.kc_mid),
            root_depth_m=float(stages.root_depth_max_m),
            trigger_depletion_fraction=float(stages.trigger_depletion_fraction[2]),
            target_depletion_fraction=float(stages.target_depletion_fraction[2]),
            growth_stages=stages,
        )

    @classmethod
    def from_monthly(
        cls,
        name: str,
        *,
        monthly_kc: Sequence[float],
        monthly_root_depth_m: float | Sequence[float] = 1.0,
        interpolation: str = "linear",
        trigger_depletion_fraction: float | Sequence[float] = 0.5,
        target_depletion_fraction: float | Sequence[float] = 0.0,
        active_months: tuple[int, ...] | None = None,
    ) -> CropDefinition:
        """Create a perennial crop definition from 12 monthly values.

        :param name: human-readable crop name.
        :param monthly_kc: 12 monthly Kc values (Jan..Dec).
        :param monthly_root_depth_m: 12 monthly rooting depths [m] or constant float.
        :param interpolation: ``"linear"`` (mid-month circular) or ``"step"``.
        :param trigger_depletion_fraction: scalar or 12 monthly values.
        :param target_depletion_fraction: scalar or 12 monthly values.
        :param active_months: tuple of active month integers (1..12), or None if active all year.
        :return: configured :class:`CropDefinition`.
        """
        curve = MonthlyCropCurve(
            monthly_kc=tuple(float(x) for x in monthly_kc),
            monthly_root_depth_m=(
                tuple(float(x) for x in monthly_root_depth_m)
                if isinstance(monthly_root_depth_m, (tuple, list))
                else float(monthly_root_depth_m)
            ),
            interpolation=interpolation,
            trigger_depletion_fraction=(
                tuple(float(x) for x in trigger_depletion_fraction)
                if isinstance(trigger_depletion_fraction, (tuple, list))
                else float(trigger_depletion_fraction)
            ),
            target_depletion_fraction=(
                tuple(float(x) for x in target_depletion_fraction)
                if isinstance(target_depletion_fraction, (tuple, list))
                else float(target_depletion_fraction)
            ),
            active_months=active_months,
        )
        base_rd = (
            float(np.mean(curve.monthly_root_depth_m))
            if isinstance(curve.monthly_root_depth_m, tuple)
            else float(curve.monthly_root_depth_m)
        )
        base_trig = (
            float(np.mean(curve.trigger_depletion_fraction))
            if isinstance(curve.trigger_depletion_fraction, tuple)
            else float(curve.trigger_depletion_fraction)
        )
        base_targ = (
            float(np.mean(curve.target_depletion_fraction))
            if isinstance(curve.target_depletion_fraction, tuple)
            else float(curve.target_depletion_fraction)
        )
        return cls(
            name=name,
            kc=float(np.mean(curve.monthly_kc)),
            root_depth_m=base_rd,
            trigger_depletion_fraction=base_trig,
            target_depletion_fraction=base_targ,
            monthly_curve=curve,
        )

    @classmethod
    def from_daily_series(
        cls,
        name: str,
        *,
        dates: np.ndarray | Sequence,
        kc: np.ndarray | Sequence,
        root_depth_m: np.ndarray | Sequence | float = 1.0,
        trigger_depletion_fraction: np.ndarray | Sequence | float = 0.5,
        target_depletion_fraction: np.ndarray | Sequence | float = 0.0,
        in_crop_season: np.ndarray | Sequence | None = None,
    ) -> CropDefinition:
        """Create a crop definition with an explicit daily time-series profile.

        :param name: human-readable crop name.
        :param dates: daily dates array or sequence.
        :param kc: daily Kc array or sequence.
        :param root_depth_m: daily rooting depth array or constant float.
        :param trigger_depletion_fraction: daily trigger depletion fraction or constant float.
        :param target_depletion_fraction: daily target depletion fraction or constant float.
        :param in_crop_season: daily boolean flag, or None (defaults to all True).
        :return: configured :class:`CropDefinition`.
        """
        d_arr = np.asarray(dates, dtype="datetime64[D]")
        n = d_arr.shape[0]

        kc_arr = np.asarray(kc, dtype=np.float64)

        if isinstance(root_depth_m, (int, float, np.floating, np.integer)) and not isinstance(
            root_depth_m, bool
        ):
            rd_arr = np.full(n, float(root_depth_m), dtype=np.float64)
        else:
            rd_arr = np.asarray(root_depth_m, dtype=np.float64)

        if isinstance(
            trigger_depletion_fraction, (int, float, np.floating, np.integer)
        ) and not isinstance(trigger_depletion_fraction, bool):
            trig_arr = np.full(n, float(trigger_depletion_fraction), dtype=np.float64)
        else:
            trig_arr = np.asarray(trigger_depletion_fraction, dtype=np.float64)

        if isinstance(
            target_depletion_fraction, (int, float, np.floating, np.integer)
        ) and not isinstance(target_depletion_fraction, bool):
            targ_arr = np.full(n, float(target_depletion_fraction), dtype=np.float64)
        else:
            targ_arr = np.asarray(target_depletion_fraction, dtype=np.float64)

        if in_crop_season is None:
            in_season_arr = np.ones(n, dtype=bool)
        else:
            in_season_arr = np.asarray(in_crop_season, dtype=bool)

        profile = DailyCropProfile(
            dates=d_arr,
            kc=kc_arr,
            root_depth_m=rd_arr,
            trigger_depletion_fraction=trig_arr,
            target_depletion_fraction=targ_arr,
            in_crop_season=in_season_arr,
        )
        return cls(
            name=name,
            kc=float(np.mean(profile.kc)),
            root_depth_m=float(np.mean(profile.root_depth_m)),
            trigger_depletion_fraction=float(np.mean(profile.trigger_depletion_fraction)),
            target_depletion_fraction=float(np.mean(profile.target_depletion_fraction)),
            daily_profile=profile,
        )
