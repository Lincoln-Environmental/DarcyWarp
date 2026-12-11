"""Exact orthogonal cell traversal for affine-water flow intervals."""

from __future__ import annotations

import math

import numpy as np

from .model import ParticleSegment, ParticleStatus, STATE_FIELDS


_EPS = np.finfo(np.float64).eps


def _water(segment: ParticleSegment, cell: int, time: float) -> float:
    if time == segment.start_time:
        return float(segment.water_start[cell])
    if time == segment.end_time:
        return float(segment.water_end[cell])
    fraction = (time - segment.start_time) / (segment.end_time - segment.start_time)
    return float(
        (1.0 - fraction) * segment.water_start[cell]
        + fraction * segment.water_end[cell]
    )


def _clock(water: float, end_water: float, rate: float, duration: float) -> float:
    if end_water == 0.0:
        return math.inf
    if rate == 0.0:
        return duration / water
    ratio = rate * duration / water
    if ratio <= -1.0:
        return (math.log(end_water) - math.log(water)) / rate
    correction = 1.0 if ratio == 0.0 else math.log1p(ratio) / ratio
    return duration / water * correction


def _exit_clock(fraction: float, left: float, right: float, direction: int) -> tuple:
    velocity = direction * ((1.0 - fraction) * left + fraction * right)
    gradient = direction * (right - left)
    if velocity == 0.0:
        return math.inf, -1, velocity, gradient
    side = int(velocity > 0.0)
    distance = float(side) - fraction
    if distance == 0.0:
        return 0.0, side, velocity, gradient
    boundary_velocity = direction * (right if side else left)
    if (velocity > 0.0 and boundary_velocity <= 0.0) or (
        velocity < 0.0 and boundary_velocity >= 0.0
    ):
        return math.inf, side, velocity, gradient
    if gradient == 0.0:
        return distance / velocity, side, velocity, gradient
    base_clock = distance / velocity
    ratio = gradient * base_clock
    if abs(ratio) < 0.5:
        correction = 1.0 if ratio == 0.0 else math.log1p(ratio) / ratio
        return base_clock * correction, side, velocity, gradient
    clock = (math.log(abs(boundary_velocity)) - math.log(abs(velocity))) / gradient
    return clock, side, velocity, gradient


def _advance_fraction(
    fraction: float, velocity: float, gradient: float, clock: float
) -> float:
    if velocity == 0.0:
        return fraction
    if math.isinf(clock):
        if gradient < 0.0:
            return fraction - velocity / gradient
        raise RuntimeError("Unbounded trajectory remained in a cell at a dry endpoint.")
    if gradient == 0.0:
        return fraction + velocity * clock
    argument = gradient * clock
    correction = 1.0 if argument == 0.0 else math.expm1(argument) / argument
    return fraction + velocity * clock * correction


def _bounded_fraction(value: float) -> float:
    if not math.isfinite(value):
        raise RuntimeError("A particle coordinate became nonfinite.")
    if value < 0.0:
        if value >= -32.0 * _EPS:
            return 0.0
        raise RuntimeError("Particle coordinate crossed an unselected cell face.")
    if value > 1.0:
        if value <= 1.0 + 32.0 * _EPS:
            return 1.0
        raise RuntimeError("Particle coordinate crossed an unselected cell face.")
    return value


def _one_particle(
    state: dict[str, np.ndarray],
    particle: int,
    segment: ParticleSegment,
    start_time: float,
    end_time: float,
    direction: int,
    sink_policy: str,
    max_crossings: int,
) -> None:
    if state["status"][particle] != ParticleStatus.ACTIVE:
        return
    position = state["positions"][particle].copy()
    cell = int(state["cells"][particle])
    time = start_time
    crossed = 0
    status = ParticleStatus.ACTIVE
    exit_face = -1
    while direction * (end_time - time) > 0.0:
        water = _water(segment, cell, time)
        if water == 0.0:
            status = ParticleStatus.DRY
            break
        lower = segment.cell_lower[cell]
        width = segment.cell_width[cell]
        fraction = (position - lower) / width
        exit_clocks = np.empty(3, dtype=np.float64)
        exit_sides = np.empty(3, dtype=np.int32)
        velocities = np.empty(3, dtype=np.float64)
        gradients = np.empty(3, dtype=np.float64)
        for axis in range(3):
            fraction[axis] = _bounded_fraction(float(fraction[axis]))
            values = _exit_clock(
                float(fraction[axis]),
                float(segment.face_rates[cell, 2 * axis]),
                float(segment.face_rates[cell, 2 * axis + 1]),
                direction,
            )
            exit_clocks[axis], exit_sides[axis], velocities[axis], gradients[axis] = (
                values
            )
        exit_clock = float(np.min(exit_clocks))
        simultaneous = np.zeros(3, dtype=bool)
        if math.isfinite(exit_clock):
            for component in range(3):
                candidate = float(exit_clocks[component])
                if math.isfinite(candidate):
                    tolerance = 64.0 * _EPS * max(abs(candidate), abs(exit_clock))
                    simultaneous[component] = abs(candidate - exit_clock) <= tolerance
            axis = int(np.flatnonzero(simultaneous)[0])
        else:
            axis = 0
        # At an exact face, resolve outward ownership before applying a
        # distributed sink. A following interval may reverse the flow.
        if exit_clock != 0.0 and sink_policy == "stop":
            if direction == 1 and segment.extraction[cell]:
                status = ParticleStatus.SINK
                break
            if direction == -1 and segment.injection[cell]:
                status = ParticleStatus.SOURCE
                break
        duration = direction * (end_time - time)
        end_water = _water(segment, cell, end_time)
        water_rate = direction * float(segment.water_rate[cell])
        available_clock = _clock(water, end_water, water_rate, duration)
        reaches_face = math.isfinite(exit_clock) and exit_clock <= available_clock
        if math.isfinite(exit_clock) and math.isfinite(available_clock):
            tolerance = 64.0 * _EPS * max(abs(exit_clock), abs(available_clock))
            reaches_face |= exit_clock - available_clock <= tolerance
        clock = min(exit_clock, available_clock) if reaches_face else available_clock
        for component in range(3):
            if reaches_face and simultaneous[component]:
                # A corner is one simultaneous geometric event. Identify its
                # axes within roundoff and put every tied coordinate exactly
                # on its physical face before choosing deterministic ownership.
                fraction[component] = float(exit_sides[component])
            else:
                fraction[component] = _bounded_fraction(
                    _advance_fraction(
                        float(fraction[component]),
                        float(velocities[component]),
                        float(gradients[component]),
                        clock,
                    )
                )
        position = lower + width * fraction
        if not reaches_face:
            time = end_time
            if end_water == 0.0:
                status = ParticleStatus.DRY
            break
        if water_rate == 0.0:
            elapsed = water * clock
        else:
            argument = water_rate * clock
            correction = 1.0 if argument == 0.0 else math.expm1(argument) / argument
            elapsed = water * clock * correction
        tolerance = 64.0 * _EPS * max(duration, abs(elapsed))
        at_endpoint = elapsed >= duration or duration - elapsed <= tolerance
        next_time = end_time if at_endpoint else time + direction * elapsed
        face = 2 * axis + int(exit_sides[axis])
        neighbour = int(segment.neighbours[cell, face])
        if neighbour < 0 and at_endpoint:
            time = end_time
            if end_water == 0.0:
                status = ParticleStatus.DRY
            break
        if crossed >= max_crossings:
            raise RuntimeError(
                "Particle cell-crossing limit exceeded; accepted state is unchanged."
            )
        crossed += 1
        time = next_time
        if neighbour < 0:
            status = ParticleStatus.EXITED
            exit_face = face
            break
        if not segment.active[neighbour]:
            raise RuntimeError("A particle crossed into an inactive cell.")
        if segment.layer_following:
            # DIS layer following preserves tangential local coordinates.
            # In particular, a lateral connection preserves fractional z,
            # while a vertical connection enters the opposite target face.
            fraction[axis] = 1.0 - float(exit_sides[axis])
            position = (
                segment.cell_lower[neighbour] + segment.cell_width[neighbour] * fraction
            )
        cell = neighbour
        if at_endpoint:
            if _water(segment, cell, time) == 0.0:
                status = ParticleStatus.DRY
            break
    state["positions"][particle] = position
    state["cells"][particle] = cell
    state["status"][particle] = int(status)
    state["times"][particle] = time
    state["crossing_counts"][particle] += crossed
    state["exit_faces"][particle] = exit_face


class NumpyParticleBackend:
    """Independent NumPy reference using exact per-cell analytical trajectories.

    :param grid: Physical structured grid, retained by the controller.
    """

    def __init__(self, grid) -> None:
        self.grid = grid
        self.device = "cpu"
        self.state: dict[str, np.ndarray] = {}

    def reset(self, state: dict[str, np.ndarray]) -> None:
        """Replace state with independent arrays.

        :param state: Validated complete particle state.
        """
        self.state = {name: np.asarray(state[name]).copy() for name in STATE_FIELDS}

    def snapshot(self) -> dict[str, np.ndarray]:
        """Return independent copies of all accepted state arrays."""
        return {name: values.copy() for name, values in self.state.items()}

    def checkpoint(self) -> dict[str, np.ndarray]:
        """Copy complete accepted arrays for backend-local restoration."""
        return self.snapshot()

    def restore(self, checkpoint: dict[str, np.ndarray]) -> None:
        """Restore a complete backend-local checkpoint.

        :param checkpoint: Arrays produced by this backend's checkpoint method.
        """
        self.reset(checkpoint)

    def statistics(self) -> np.ndarray:
        """Return five status counts and the cumulative face-crossing count."""
        result = np.empty(6, dtype=np.int64)
        for status in ParticleStatus:
            result[int(status)] = np.count_nonzero(self.state["status"] == int(status))
        result[5] = np.sum(self.state["crossing_counts"], dtype=np.int64)
        return result

    def remap_geometry(
        self, old_lower, old_width, new_lower, new_width, time, dry_cells=None
    ) -> None:
        """Atomically preserve local coordinates across a hydraulic geometry jump.

        :param old_lower: Original per-cell lower xyz bounds.
        :param old_width: Original per-cell xyz widths.
        :param new_lower: Destination per-cell lower xyz bounds.
        :param new_width: Destination per-cell xyz widths, permitting dry zero z.
        :param time: Physical time of the geometry transition.
        :param dry_cells: Optional additional physical zero-water cell flags.
        """
        trial = self.snapshot()
        for particle in range(trial["cells"].size):
            if trial["status"][particle] != ParticleStatus.ACTIVE:
                continue
            cell = int(trial["cells"][particle])
            if (
                old_width[cell, 2] == 0
                or new_width[cell, 2] == 0
                or (dry_cells is not None and dry_cells[cell])
            ):
                trial["positions"][particle, 2] = new_lower[cell, 2]
                trial["status"][particle] = int(ParticleStatus.DRY)
                trial["times"][particle] = time
                continue
            fraction = (trial["positions"][particle] - old_lower[cell]) / old_width[
                cell
            ]
            for axis in range(3):
                fraction[axis] = _bounded_fraction(float(fraction[axis]))
            position = new_lower[cell] + new_width[cell] * fraction
            if np.any(~np.isfinite(position)):
                raise RuntimeError(
                    "Particle geometry remapping produced nonfinite coordinates."
                )
            trial["positions"][particle] = position
        self.state = trial

    def advance(
        self,
        segment: ParticleSegment,
        start_time: float,
        end_time: float,
        direction: int,
        sink_policy: str,
        max_crossings: int,
    ) -> None:
        """Commit all particles only after every trajectory succeeds.

        :param segment: Validated affine-water hydraulic packet.
        :param start_time: Current accepted tracker clock.
        :param end_time: Requested later or earlier physical clock.
        :param direction: +1 forward, -1 backward.
        :param sink_policy: Explicit stop or pass distributed-source convention.
        :param max_crossings: Maximum face crossings per particle in this call.
        """
        trial = self.snapshot()
        for particle in range(trial["cells"].size):
            _one_particle(
                trial,
                particle,
                segment,
                start_time,
                end_time,
                direction,
                sink_policy,
                max_crossings,
            )
        self.state = trial
