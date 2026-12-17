# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-compartment kinematic waves from USGS MODFLOW-NWT 1.3.0 SFR2.

Ported from UZFLOW, LEADWAVE and TRAILWAVE in gwf2sfr7_NWT.f,
MODFLOW-ORG/mfnwt commit d21872ae899b2401680a7213211f774443521853.
Wave arrays use the native order with index 1 holding the bottom interval.
Explicit int constructors mark mutable loop variables in Warp kernels.
Index 0 and two extra work slots are outside the physical state.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.physics.sfr2_waves import (
    _water_content,
    unsaturated_conductivity,
)

_NEAR_ZERO = wp.constant(wp.float64(1.e-30))
_CLOSE_ZERO = wp.constant(wp.float64(float(np.float32(1.e-15))))
_TRAIL_FIRST_WEIGHT = wp.constant(wp.float64(float(np.float32(.495))))
_TRAIL_SECOND_WEIGHT = wp.constant(wp.float64(float(np.float32(1.) - np.float32(.495))))
_NO_EVENT = wp.constant(wp.float64(float(np.float32(1.e30))))


@wp.struct
class WaveColumn:
    waves: wp.array2d(dtype=wp.vec4d)
    flags: wp.array2d(dtype=wp.vec2i)
    arrivals: wp.array2d(dtype=wp.float64)
    intercepts: wp.array2d(dtype=wp.int32)
    residual: wp.float64
    saturated: wp.float64
    exponent: wp.float64
    conductivity: wp.float64


@wp.func
def _wave_speed(column: WaveColumn, theta: wp.float64) -> wp.float64:
    relative = wp.max((theta - column.residual) / (column.saturated - column.residual), wp.float64(0.))
    return column.exponent * column.conductivity * relative ** (column.exponent - wp.float64(1.)) / (
        column.saturated - column.residual)


@wp.func
def _append_trailing(column: WaveColumn, cell: int, count: int, surface: wp.float64,
                     trailing: int, capacity: int) -> int:
    old = column.waves[cell, count][0]
    target = _water_content(surface, column.residual, column.saturated, column.conductivity, column.exponent)
    additions = int(1)  # noqa: RUF046, UP018
    increment = wp.float64(0.)
    if old - target > wp.float64(1.e-6):
        additions = trailing
        increment = (old - target) / (wp.float64(trailing * (trailing + 1)) * wp.float64(.5) - wp.float64(1.))
    if count + additions > capacity:
        return -1
    theta = old
    for j in range(additions):
        if additions > 1:
            if j == 0:
                theta = old - wp.float64(1.e-8)
            else:
                theta -= wp.float64(j + 1) * increment
            theta = wp.max(theta, column.residual + wp.float64(1.e-6))
        flux = unsaturated_conductivity(theta, column.residual, column.saturated,
                                        column.conductivity, column.exponent)
        speed = wp.float64(0.)
        if j == 0:
            speed = _wave_speed(column, theta)
        column.waves[cell, count + 1 + j] = wp.vec4d(theta, flux, speed, wp.float64(0.))
        family = int(0)  # noqa: RUF046, UP018
        if j == 1:
            family = additions - 1
        column.flags[cell, count + 1 + j] = wp.vec2i(family, int(j == 0))
    return count + additions


@wp.func
def _trailing_fraction(column: WaveColumn, cell: int, first: int, wave: int) -> wp.float64:
    moisture = (_TRAIL_FIRST_WEIGHT * column.waves[cell, wave][0]
                + _TRAIL_SECOND_WEIGHT * column.waves[cell, wave - 1][0] - column.residual)
    return wp.max(moisture / (column.waves[cell, first][0] - column.residual), wp.float64(0.)) ** (
        column.exponent - wp.float64(1.))


@wp.func
def _advance_depths(column: WaveColumn, cell: int, count: int, duration: wp.float64):
    j = int(2)  # noqa: RUF046, UP018
    while j <= count:
        group = column.flags[cell, j][0]
        if group == 0:
            wave = column.waves[cell, j]
            wave[3] += wave[2] * duration
            column.waves[cell, j] = wave
            j += 1
        else:
            lead = column.waves[cell, j - 1]
            if lead[0] - column.residual > _CLOSE_ZERO:
                for k in range(j, j + group):
                    wave = column.waves[cell, k]
                    wave[3] = lead[3] * _trailing_fraction(column, cell, j - 1, k)
                    column.waves[cell, k] = wave
            j += group


@wp.func
def _shift_waves(column: WaveColumn, cell: int, start: int, count: int):
    for k in range(start, count + 1):
        column.waves[cell, k - 1] = column.waves[cell, k]
        column.flags[cell, k - 1] = column.flags[cell, k]


@wp.func
def _detach_trailing(column: WaveColumn, cell: int, start: int, stop: int):
    for k in range(start, stop):
        wave = column.waves[cell, k]
        below = column.waves[cell, k - 1]
        if wp.abs(wave[0] - below[0]) < _CLOSE_ZERO:
            relative_k = ((wave[0] - column.residual) / (column.saturated - column.residual)) ** column.exponent
            wave[2] = ((column.exponent * column.conductivity) / (column.saturated - column.residual)
                * wp.max(relative_k, wp.float64(0.)) ** (column.exponent - wp.float64(1.)))
        else:
            first = wp.float32(unsaturated_conductivity(below[0], column.residual, column.saturated,
                                                       column.conductivity, column.exponent))
            second = wp.float32(unsaturated_conductivity(wave[0], column.residual, column.saturated,
                                                        column.conductivity, column.exponent))
            wave[2] = wp.float64(first - second) / (below[0] - wave[0])
        column.waves[cell, k] = wave
        column.flags[cell, k] = wp.vec2i(0, 1)


@wp.func
def _shorten_trailing_family(column: WaveColumn, cell: int, wave: int) -> bool:
    k = wave - 1
    while k > 0:
        flag = column.flags[cell, k]
        if flag[0] > 0:
            if wave - k == flag[0]:
                flag[0] -= 1
                column.flags[cell, k] = flag
                return True
            return False
        k -= 1
    return False


@wp.func
def _merged_speed(column: WaveColumn, cell: int, j: int, bottom: wp.vec4d, use_trailing: bool) -> wp.vec4d:
    wave = column.waves[cell, j]
    below = bottom
    if j > 3:
        below = column.waves[cell, j - 2]
    if wp.float32(wp.abs(wave[0] - below[0])) <= wp.float32(1.e-9):
        wave[0] = below[0] - wp.float64(1.e-9)
    if wp.float32(wp.abs(wave[1] - below[1])) <= wp.float32(1.e-15):
        wave[1] = below[1] - wp.float64(1.e-15)
    wave[2] = (wave[1] - below[1]) / (wave[0] - below[0])
    if use_trailing and wave[1] < below[1]:
        wave[2] = _wave_speed(column, wave[0])
        column.flags[cell, j] = wp.vec2i(column.flags[cell, j][0], 1)
    return wave


@wp.func
def _intercept_waves(column: WaveColumn, cell: int, count: int, bottom: wp.vec4d) -> int:
    removed = int(0)  # noqa: RUF046, UP018
    j = int(3)  # noqa: RUF046, UP018
    while j <= count:
        if column.intercepts[cell, j] == 1:
            start = j
            current = column.flags[cell, j]
            family = column.flags[cell, j + 1][0]
            if current[1] != 1:
                _shorten_trailing_family(column, cell, j)
                column.waves[cell, j] = _merged_speed(column, cell, j, bottom, False)
            elif family > 0:
                if wp.abs(column.waves[cell, j - 1][2]) > _CLOSE_ZERO:
                    _detach_trailing(column, cell, j + 1, j + 1 + family)
                    column.flags[cell, j] = wp.vec2i(current[0], 0)
                    column.waves[cell, j] = _merged_speed(column, cell, j, bottom, True)
                _shorten_trailing_family(column, cell, j)
                j += column.flags[cell, j + 2][0] + 2
            else:
                column.flags[cell, j] = wp.vec2i(current[0], 0)
                column.flags[cell, j + 1] = wp.vec2i(0, column.flags[cell, j + 1][1])
                wave = _merged_speed(column, cell, j, bottom, False)
                if _shorten_trailing_family(column, cell, j) and wave[0] <= column.waves[cell, j - 2][0]:
                    column.flags[cell, j] = wp.vec2i(current[0], 1)
                    wave[2] = _wave_speed(column, wave[0])
                column.waves[cell, j] = wave
            _shift_waves(column, cell, start, count)
            removed += 1
        elif column.flags[cell, j][0] > 0:
            j += column.flags[cell, j][0] - 1
        j += 1
    return removed


@wp.func
def _wave_pair_interception(column: WaveColumn, cell: int, j: int) -> wp.float64:
    lower = column.waves[cell, j - 1]
    upper = column.waves[cell, j]
    difference = lower[2] - upper[2]
    if wp.abs(difference) > _CLOSE_ZERO:
        return (upper[3] - lower[3]) / difference
    return _NO_EVENT


@wp.func
def _next_interception(column: WaveColumn, cell: int, count: int, remaining: wp.float64) -> wp.float64:
    for k in range(1, count + 1):
        column.arrivals[cell, k] = wp.float64(0.)
        column.intercepts[cell, k] = 0
    j = int(2)  # noqa: RUF046, UP018
    while j <= count:
        if j < count and column.flags[cell, j][1] != 0 and column.flags[cell, j + 1][0] > 0:
            while j < count and column.flags[cell, j][1] != 0 and column.flags[cell, j + 1][0] > 0:
                first = j
                tail = column.flags[cell, j + 1][0]
                pair = _NO_EVENT
                if j > 2:
                    pair = _wave_pair_interception(column, cell, j)
                column.arrivals[cell, j] = pair
                if count > j + tail:
                    j += tail + 1
                    fraction = wp.float64(0.)
                    lead = column.waves[cell, first]
                    if wp.abs(lead[0] - column.residual) > _CLOSE_ZERO:
                        fraction = _trailing_fraction(column, cell, first, j - 1)
                    upper = column.waves[cell, j]
                    speed = lead[2] * fraction - upper[2]
                    if speed != wp.float64(0.):
                        column.arrivals[cell, j] = (upper[3] - lead[3] * fraction) / speed
                else:
                    j += 1
        else:
            column.arrivals[cell, j] = _wave_pair_interception(column, cell, j)
        j += 1
    earliest = remaining
    for j in range(count, 2, -1):
        arrival = column.arrivals[cell, j]
        if arrival >= _NEAR_ZERO and arrival <= earliest:
            column.intercepts[cell, j] = 1
            earliest = arrival
    for j in range(3, count + 1):
        if column.arrivals[cell, j] > earliest:
            column.intercepts[cell, j] = 0
    return earliest


@wp.func
def _propagate(column: WaveColumn, cell: int, count: int, duration: wp.float64) -> wp.vec2d:
    elapsed = wp.float64(0.)
    infiltration_to_table = wp.float64(0.)
    bottom = column.waves[cell, 1]
    events = int(0)  # noqa: RUF046, UP018
    # Each nonterminal event removes a wave. The bound detects malformed states.
    limit = count + 1
    while duration - elapsed > wp.float64(1.e-7) and count > 1:
        if events >= limit:
            return wp.vec2d(wp.float64(-1.), wp.float64(-1.))
        events += 1
        remaining = duration - elapsed
        interception = _next_interception(column, cell, count, remaining)
        arriving = column.waves[cell, 2]
        travel = _NO_EVENT
        if arriving[2] > _NEAR_ZERO:
            travel = (column.waves[cell, 1][3] - arriving[3]) / arriving[2]
            if travel <= wp.float64(0.):
                travel = wp.float64(1.e-12)
        held_flux = column.waves[cell, 1][1]
        if travel < interception and elapsed + travel <= duration:
            _advance_depths(column, cell, count, travel)
            bottom = column.waves[cell, 2]
            family = column.flags[cell, 3][0]
            _shift_waves(column, cell, 2, count)
            count -= 1
            if family == 1:
                wave = column.waves[cell, 2]
                wave[2] = _wave_speed(column, wave[0])
                column.waves[cell, 2] = wave
                column.flags[cell, 2] = wp.vec2i(0, 1)
            elif family > 1:
                _detach_trailing(column, cell, 2, 2 + family)
            wave = column.waves[cell, 1]
            wave[2] = wp.float64(0.)
            column.waves[cell, 1] = wave
            column.flags[cell, 1] = wp.vec2i(column.flags[cell, 1][0], 0)
            elapsed += travel
            infiltration_to_table += held_flux * travel
        elif count > 2 and (interception < remaining or interception < wp.float64(1.e-7)):
            _advance_depths(column, cell, count, interception)
            count -= _intercept_waves(column, cell, count, bottom)
            elapsed += interception
            infiltration_to_table += held_flux * interception
        else:
            _advance_depths(column, cell, count, remaining)
            infiltration_to_table += held_flux * remaining
            elapsed = duration
    if count == 1:
        infiltration_to_table += (duration - elapsed) * column.waves[cell, 1][1]
    return wp.vec2d(wp.float64(count), infiltration_to_table)


@wp.func
def _column_water(column: WaveColumn, cell: int, count: int, first_depth: wp.float64,
                  last_depth: wp.float64) -> wp.float64:
    """Integrate excess moisture over the requested range of column depths."""
    volume = wp.float64(0.)
    for j in range(1, count + 1):
        wave = column.waves[cell, j]
        lower = wp.min(first_depth, wave[3])
        upper = last_depth
        if j < count:
            upper = wp.max(last_depth, column.waves[cell, j + 1][3])
        volume += wp.max(lower - upper, wp.float64(0.)) * (wave[0] - column.residual)
    return wp.max(volume, wp.float64(0.))


@wp.func
def _rise_to_depth(column: WaveColumn, cell: int, count: int, depth: wp.float64) -> int:
    deepest = int(1)  # noqa: RUF046, UP018
    for j in range(2, count + 1):
        if column.waves[cell, j][3] >= depth:
            deepest = j
    wave = column.waves[cell, deepest]
    group = int(0)  # noqa: RUF046, UP018
    for j in range(1, deepest + 2):
        family = column.flags[cell, j][0]
        if j + family - 1 > deepest and family > 0:
            group = j + family - 1 - deepest
    for j in range(deepest + 1, count + 1):
        column.waves[cell, j - deepest + 1] = column.waves[cell, j]
        column.flags[cell, j - deepest + 1] = column.flags[cell, j]
    wave[2] = wp.float64(0.)
    wave[3] = depth
    column.waves[cell, 1] = wave
    column.flags[cell, 1] = wp.vec2i(0, 0)
    if group > 0:
        _detach_trailing(column, cell, 2, 2 + group)
    return count - deepest + 1


@wp.func
def _route_column(cell: int, column: WaveColumn, counts: wp.array(dtype=wp.int32),
                  depth: wp.array(dtype=wp.float64), surface: wp.array(dtype=wp.float64),
                  conductivity: wp.array(dtype=wp.float64), areas: wp.array(dtype=wp.float64),
                  previous_storage: wp.array(dtype=wp.float64),
                  dt: wp.float64, trailing: int, capacity: int, budget: wp.array(dtype=wp.vec4d),
                  tolerance: wp.float64):
    column.conductivity = conductivity[cell]
    count = counts[cell]
    old_bottom = column.waves[cell, 1]
    old_depth = old_bottom[3]
    new_depth = depth[cell]
    flux = surface[cell]
    if flux < _NEAR_ZERO:
        flux = wp.float64(0.)
    if new_depth <= _CLOSE_ZERO and old_depth <= _CLOSE_ZERO:
        budget[cell] = wp.vec4d(flux * areas[cell], flux * areas[cell], wp.float64(0.), wp.float64(0.))
        return
    if new_depth - old_depth > tolerance:
        if wp.abs(old_bottom[0] - column.residual) > wp.float64(1.e-6):
            if count == capacity:
                counts[cell] = -1
                return
            for j in range(count, 0, -1):
                column.waves[cell, j + 1] = column.waves[cell, j]
                column.flags[cell, j + 1] = column.flags[cell, j]
            old_bottom[2] = old_bottom[1] / (old_bottom[0] - column.residual)
            column.waves[cell, 2] = old_bottom
            column.flags[cell, 2] = wp.vec2i(column.flags[cell, 2][0], 0)
            count += 1
            column.waves[cell, 1] = wp.vec4d(column.residual, wp.float64(0.), wp.float64(0.), new_depth)
        else:
            old_bottom[3] = new_depth
            column.waves[cell, 1] = old_bottom
    top_wave = column.waves[cell, count]
    change = flux - top_wave[1]
    if change < -tolerance:
        count = _append_trailing(column, cell, count, flux, trailing, capacity)
    elif change > tolerance:
        if count == capacity:
            counts[cell] = -1
            return
        moisture = _water_content(flux, column.residual, column.saturated, column.conductivity, column.exponent)
        if moisture - top_wave[0] > wp.float64(1.e-7):
            speed = (flux - top_wave[1]) / (moisture - top_wave[0])
            count += 1
            column.waves[cell, count] = wp.vec4d(moisture, flux, speed, wp.float64(0.))
            column.flags[cell, count] = wp.vec2i(0, 0)
    if count < 1:
        counts[cell] = -1
        return
    integrated = _propagate(column, cell, count, dt)
    count = int(integrated[0])
    if count < 1:
        counts[cell] = -1
        return
    recharge_depth = integrated[1]
    if new_depth < old_depth - tolerance:
        recharge_depth += _column_water(column, cell, count, column.waves[cell, 1][3], new_depth)
        count = _rise_to_depth(column, cell, count, new_depth)
    if new_depth <= _CLOSE_ZERO:
        count = 1
        column.waves[cell, 1] = wp.vec4d(column.residual, wp.float64(0.), wp.float64(0.), wp.float64(0.))
        column.flags[cell, 1] = wp.vec2i(0, 0)
    water = _column_water(column, cell, count, column.waves[cell, 1][3], wp.float64(0.))
    area = areas[cell]
    budget[cell] = wp.vec4d(flux * area, wp.max(recharge_depth, wp.float64(0.)) * area / dt,
                           water * area, (water * area - previous_storage[cell]) / dt)
    counts[cell] = count


@wp.kernel(enable_backward=False)
def _route_columns(column: WaveColumn, counts: wp.array(dtype=wp.int32),
                   depth: wp.array(dtype=wp.float64), surface: wp.array(dtype=wp.float64),
                   conductivity: wp.array(dtype=wp.float64), areas: wp.array(dtype=wp.float64),
                   previous_storage: wp.array(dtype=wp.float64),
                   dt: wp.float64, trailing: int, capacity: int, budget: wp.array(dtype=wp.vec4d)):
    _route_column(wp.tid(), column, counts, depth, surface, conductivity, areas,
                  previous_storage, dt, trailing, capacity, budget,
                  wp.max(wp.float64(1.e-12) / dt, wp.float64(1.e-8)))


@dataclass(frozen=True, eq=False)
class SFR2WaveState:
    """Immutable wave counts, moisture, flux, speed, depth and native flags."""

    counts: np.ndarray
    waves: np.ndarray
    flags: np.ndarray
    storage: np.ndarray

    def __post_init__(self):
        counts = np.array(self.counts, dtype=np.int32, copy=True)
        waves = np.array(self.waves, dtype=np.float64, copy=True)
        flags = np.array(self.flags, dtype=np.int32, copy=True)
        storage = np.array(self.storage, dtype=np.float64, copy=True)
        if (counts.ndim != 1 or not counts.size or waves.ndim != 3 or waves.shape[0] != counts.size
                or waves.shape[-1] != 4 or flags.shape != (*waves.shape[:2], 2)
                or np.any((counts < 1) | (counts > waves.shape[1] - 3))
                or not np.all(np.isfinite(waves)) or storage.shape != counts.shape
                or not np.all(np.isfinite(storage) & (storage >= 0.))):
            raise ValueError("Invalid SFR2 wave checkpoint")
        for name, values in (("counts", counts), ("waves", waves), ("flags", flags), ("storage", storage)):
            values.setflags(write=False)
            object.__setattr__(self, name, values)

    def save(self, *, path: Path):
        """Write an accepted column checkpoint.

        :param path: Destination for the NumPy checkpoint archive.
        :return: None.
        """
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as staging:
                temporary = Path(staging.name)
                np.savez(staging, version=1, counts=self.counts, waves=self.waves,
                         flags=self.flags, storage=self.storage)
                staging.flush()
                os.fsync(staging.fileno())
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, *, path: Path):
        """Restore immutable column state from a checkpoint of the same geometry.

        :param path: Saved per-compartment NumPy checkpoint.
        :return: Validated wave state.
        """
        with np.load(path, allow_pickle=False) as data:
            if data["version"].item() != 1:
                raise ValueError("Unsupported SFR2 wave checkpoint version")
            return cls(counts=data["counts"], waves=data["waves"], flags=data["flags"], storage=data["storage"])


@dataclass(frozen=True)
class SFR2WaveBudget:
    """Column water rates [L³/T] and endpoint storage [L³]."""

    infiltration: np.ndarray
    recharge: np.ndarray
    storage: np.ndarray
    storage_rate: np.ndarray

    @property
    def residual(self):
        """Return the native compartment discretization's water-balance residual."""
        return self.infiltration - self.recharge - self.storage_rate


def initialize_wave_columns(*, depth, residual, capacity):
    """Allocate initially dry native wave columns, indexed like UZFLOW.

    :param depth: Initial depth to water beneath each infiltration compartment [L].
    :param residual: Initial residual water content.
    :param capacity: Native NSTRAIL times NSFRSETS wave capacity per compartment.
    :return: An immutable physical state suitable for trial routing or restart.
    """
    depth = np.asarray(depth, dtype=np.float64)
    if (depth.ndim != 1 or not depth.size or not np.all(np.isfinite(depth) & (depth >= 0.))
            or not 0. <= residual < 1. or not isinstance(capacity, int) or capacity < 2):
        raise ValueError("Invalid SFR2 initial column geometry or capacity")
    waves = np.zeros((depth.size, capacity + 3, 4))
    waves[:, 1, 0] = residual
    waves[:, 1, 3] = depth
    flags = np.zeros((depth.size, capacity + 3, 2), dtype=np.int32)
    return SFR2WaveState(counts=np.ones(depth.size, dtype=np.int32), waves=waves, flags=flags,
                         storage=np.zeros_like(depth))


def route_wave_columns(*, previous, depth, infiltration_flux, conductivity, area,
                       residual, saturated, exponent, trailing, dt, device="cpu"):
    """Propagate native SFR2 columns from an immutable accepted state.

    :param previous: Accepted :class:`SFR2WaveState` at the beginning of this step.
    :param depth: Current depth to the water table [L] per compartment.
    :param infiltration_flux: Streambed infiltration per unit area [L/T].
    :param conductivity: Saturated vertical hydraulic conductivity [L/T].
    :param area: Compartment plan area [L²].
    :param residual: Residual water content.
    :param saturated: Saturated water content.
    :param exponent: Legacy Brooks–Corey conductivity exponent.
    :param trailing: Legacy NSTRAIL wave count.
    :param dt: Physical timestep in the same time unit as conductivity.
    :param device: Warp CPU or CUDA device.
    :return: Trial wave state and independently integrated recharge and storage.
    """
    count = previous.counts.size
    capacity = previous.waves.shape[1] - 3
    depths = np.broadcast_to(np.asarray(depth, dtype=np.float64), (count,))
    seepage = np.broadcast_to(np.asarray(infiltration_flux, dtype=np.float64), (count,))
    vertical_k = np.broadcast_to(np.asarray(conductivity, dtype=np.float64), (count,))
    areas = np.broadcast_to(np.asarray(area, dtype=np.float64), (count,))
    if (not np.all(np.isfinite([residual, saturated, exponent, dt]))
            or not 0. <= residual < saturated <= 1. or exponent <= 1. or dt <= 0.
            or not isinstance(trailing, int) or not 2 <= trailing <= capacity
            or not np.all(np.isfinite(depths) & (depths >= 0.))
            or not np.all(np.isfinite(vertical_k) & (vertical_k > 0.))
            or not np.all(np.isfinite(areas) & (areas >= 0.))
            or not np.all(np.isfinite(seepage) & (seepage >= 0.) & (seepage <= vertical_k))):
        raise ValueError("Invalid SFR2 compartment routing inputs")
    column = WaveColumn()
    column.waves = wp.array(data=previous.waves, dtype=wp.vec4d, device=device)
    column.flags = wp.array(data=previous.flags, dtype=wp.vec2i, device=device)
    column.arrivals = wp.empty((count, capacity + 3), dtype=wp.float64, device=device)
    column.intercepts = wp.empty((count, capacity + 3), dtype=wp.int32, device=device)
    column.residual = residual
    column.saturated = saturated
    column.exponent = exponent
    column.conductivity = 0.
    counts = wp.array(data=previous.counts, dtype=wp.int32, device=device)
    previous_storage = wp.array(data=previous.storage, dtype=wp.float64, device=device)
    budget = wp.empty(count, dtype=wp.vec4d, device=device)
    fields = [wp.array(data=values, dtype=wp.float64, device=device)
              for values in (depths, seepage, vertical_k, areas)]
    wp.launch(kernel=_route_columns, dim=count, device=device,
              inputs=[column, counts, *fields, previous_storage, dt, trailing, capacity, budget])
    counts_host = counts.numpy()
    if np.any(counts_host < 1):
        raise RuntimeError(f"SFR2 wave capacity or event limit at columns {np.flatnonzero(counts_host < 1).tolist()}")
    inflow, recharge, water, rate = budget.numpy().T
    state = SFR2WaveState(counts=counts_host, waves=column.waves.numpy(), flags=column.flags.numpy(), storage=water)
    return state, SFR2WaveBudget(infiltration=inflow, recharge=recharge, storage=water, storage_rate=rate)
