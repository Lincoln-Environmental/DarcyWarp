"""NumPy reference for exact advective paths and reversible dispersive jumps."""

import math

import numpy as np

from ..particles.cpu_backend import (
    _advance_fraction,
    _bounded_fraction,
    _clock,
    _exit_clock,
    _water,
)
from .model import STATE_FIELDS, WalkPacket
from .rng import normal3, uniform

_EPS = np.finfo(float).eps


def _advect(state, particle, packet, start, end, base_crossings, max_crossings):
    if state["status"][particle] != 0:
        return
    segment = packet.hydraulics
    time = max(start, float(state["activation_times"][particle]))
    if time >= end:
        return
    position = state["logical_positions"][particle].copy()
    cell = int(state["cells"][particle])
    mass = float(state["masses"][particle])
    extracted = float(state["extracted_mass"][particle])
    crossed = int(state["crossing_counts"][particle])
    status, exit_face = 0, -1
    while time < end:
        water = _water(segment, cell, time)
        if water == 0.0:
            status = 2
            break
        lower, width = segment.cell_lower[cell], segment.cell_width[cell]
        fraction = (position - lower) / width
        clocks = np.empty(3)
        sides = np.empty(3, dtype=np.int32)
        velocities = np.empty(3)
        gradients = np.empty(3)
        for axis in range(3):
            fraction[axis] = _bounded_fraction(float(fraction[axis]))
            clocks[axis], sides[axis], velocities[axis], gradients[axis] = _exit_clock(
                fraction[axis],
                segment.face_rates[cell, 2 * axis],
                segment.face_rates[cell, 2 * axis + 1],
                1,
            )
        earliest = float(np.min(clocks))
        tied = np.zeros(3, dtype=bool)
        if math.isfinite(earliest):
            for axis in range(3):
                candidate = float(clocks[axis])
                tied[axis] = math.isfinite(candidate) and abs(candidate - earliest) <= (
                    64 * _EPS * max(abs(candidate), abs(earliest))
                )
            axis = int(np.flatnonzero(tied)[0])
        else:
            axis = 0
        duration = end - time
        end_water = _water(segment, cell, end)
        rate = float(segment.water_rate[cell])
        available = _clock(water, end_water, rate, duration)
        reaches = math.isfinite(earliest) and earliest <= available
        if math.isfinite(earliest) and math.isfinite(available):
            reaches |= earliest - available <= 64 * _EPS * max(
                abs(earliest), abs(available)
            )
        clock = min(earliest, available) if reaches else available
        if packet.extraction_rate[cell] > 0.0 and clock > 0.0:
            remaining = mass * math.exp(-float(packet.extraction_rate[cell]) * clock)
            extracted += mass - remaining
            mass = remaining
        for component in range(3):
            if reaches and tied[component]:
                fraction[component] = float(sides[component])
            else:
                fraction[component] = _bounded_fraction(
                    _advance_fraction(
                        fraction[component],
                        velocities[component],
                        gradients[component],
                        clock,
                    )
                )
        position = lower + width * fraction
        if not reaches:
            time = end
            if end_water == 0.0:
                status = 2
            break
        if rate == 0.0:
            elapsed = water * clock
        else:
            argument = rate * clock
            correction = 1.0 if argument == 0.0 else math.expm1(argument) / argument
            elapsed = water * clock * correction
        at_end = elapsed >= duration or duration - elapsed <= 64 * _EPS * max(
            duration, abs(elapsed)
        )
        next_time = end if at_end else time + elapsed
        face = 2 * axis + int(sides[axis])
        neighbour = int(segment.neighbours[cell, face])
        if neighbour < 0 and at_end:
            time = end
            if end_water == 0.0:
                status = 2
            break
        if crossed - base_crossings >= max_crossings:
            raise RuntimeError("Random-walk cell-crossing limit exceeded.")
        crossed += 1
        time = next_time
        if neighbour < 0:
            status, exit_face = 1, face
            break
        if not segment.active[neighbour]:
            raise RuntimeError("Advective path entered an inactive cell.")
        if segment.layer_following:
            fraction[axis] = 1.0 - float(sides[axis])
            position = (
                segment.cell_lower[neighbour] + segment.cell_width[neighbour] * fraction
            )
        cell = neighbour
        if at_end:
            if _water(segment, cell, time) == 0.0:
                status = 2
            break
    state["logical_positions"][particle] = position
    state["cells"][particle] = cell
    state["masses"][particle] = mass
    state["extracted_mass"][particle] = extracted
    state["status"][particle] = status
    state["times"][particle] = time
    state["crossing_counts"][particle] = crossed
    state["exit_faces"][particle] = exit_face


def _trace(packet, position, displacement, cell, time, limit):
    """Trace an unwrapped logical proposal across reciprocal face connections."""
    segment = packet.hydraulics
    current, crossed = cell, 0
    origin = position.copy()
    previous_fraction = 0.0
    while True:
        lower = segment.cell_lower[current]
        width = segment.cell_width[current]
        fractions = np.full(3, math.inf)
        sides = np.zeros(3, dtype=np.int32)
        for axis in range(3):
            if displacement[axis] != 0.0:
                sides[axis] = int(displacement[axis] > 0.0)
                boundary = lower[axis] + sides[axis] * width[axis]
                fractions[axis] = (boundary - origin[axis]) / displacement[axis]
        first = float(np.min(fractions))
        if first >= 1.0:
            return 0, current, origin + displacement, crossed, -1, 1.0
        if first < previous_fraction - 64 * _EPS * max(1.0, abs(previous_fraction)):
            raise RuntimeError("Dispersive segment lost physical cell ownership.")
        first = max(first, previous_fraction)
        tied = []
        for axis in range(3):
            if math.isfinite(fractions[axis]) and abs(fractions[axis] - first) <= (
                64 * _EPS * max(1.0, abs(first))
            ):
                tied.append(axis)
        if crossed + len(tied) > limit:
            raise RuntimeError("Random-walk dispersive cell-crossing limit exceeded.")
        outside = -1
        destination = current
        full_shift = 0.0
        for subset in range(1, 1 << len(tied)):
            touched = current
            shift = 0.0
            for bit, axis in enumerate(tied):
                if subset & (1 << bit):
                    face = 2 * axis + int(sides[axis])
                    previous = touched
                    touched = int(segment.neighbours[previous, face])
                    if touched < 0:
                        if packet.boundary_modes[face] == 0:
                            return 1, cell, position, 0, -1, first
                        if outside < 0:
                            outside = face
                        break
                    if axis == 2 and segment.layer_following:
                        old_face = (
                            segment.cell_lower[previous, 2]
                            + sides[axis] * segment.cell_width[previous, 2]
                        )
                        new_face = (
                            segment.cell_lower[touched, 2]
                            + (1 - sides[axis]) * segment.cell_width[touched, 2]
                        )
                        shift += new_face - old_face
            if touched >= 0:
                if (
                    not segment.active[touched]
                    or packet.rank[touched] == 0
                    or _water(segment, touched, time) <= 0
                ):
                    return 1, cell, position, 0, -1, first
                if subset == (1 << len(tied)) - 1:
                    destination = touched
                    full_shift = shift
        if outside >= 0:
            return (
                2,
                current,
                origin + first * displacement,
                crossed + len(tied),
                outside,
                first,
            )
        crossed += len(tied)
        current = destination
        origin[2] += full_shift
        previous_fraction = first


def _diffuse(
    state, particle, packet, start, end, seed, step_index, base_crossings, max_crossings
):
    if state["status"][particle] != 0:
        return
    begins = max(start, float(state["activation_times"][particle]))
    age = end - begins
    cell = int(state["cells"][particle])
    if age <= 0.0 or packet.rank[cell] == 0:
        return
    frozen_time = 0.5 * (begins + end)
    segment = packet.hydraulics
    if _water(segment, cell, frozen_time) <= 0.0:
        return
    particle_id = int(state["particle_ids"][particle])
    noise = normal3(seed, particle_id, step_index)
    delta = math.sqrt(2.0 * age) * (packet.factor[cell] @ noise)
    if np.any(~np.isfinite(delta)):
        raise RuntimeError("A random-walk displacement became nonfinite.")
    state["diffusion_attempts"][particle] += 1
    position = state["logical_positions"][particle]
    limit = max_crossings - (int(state["crossing_counts"][particle]) - base_crossings)
    event, target, candidate, crossed, face, fraction = _trace(
        packet,
        position,
        delta,
        cell,
        frozen_time,
        limit,
    )
    if event == 1:
        state["diffusion_rejections"][particle] += 1
        return
    if event == 2:
        state["logical_positions"][particle] = candidate
        state["cells"][particle] = target
        state["status"][particle] = 1
        state["exit_faces"][particle] = face
        origin = max(0.5 * (start + end), begins)
        state["times"][particle] = origin + fraction * (end - origin)
        state["crossing_counts"][particle] += crossed
        return
    if segment.layer_following:
        reverse_event, reverse_cell, reverse_point, _, _, _ = _trace(
            packet, candidate, -delta, target, frozen_time, limit
        )
        tolerance = (
            256
            * _EPS
            * np.maximum.reduce(
                (
                    np.ones(3),
                    np.abs(position),
                    np.abs(reverse_point),
                    segment.cell_width[cell],
                )
            )
        )
        if (
            reverse_event != 0
            or reverse_cell != cell
            or np.any(np.abs(reverse_point - position) > tolerance)
        ):
            state["diffusion_rejections"][particle] += 1
            return
    forward = float(delta @ packet.inverse[cell] @ delta)
    reverse = float(delta @ packet.inverse[target] @ delta)
    logratio = (
        math.log(_water(segment, target, frozen_time))
        - math.log(packet.cell_volumes[target])
        - math.log(_water(segment, cell, frozen_time))
        + math.log(packet.cell_volumes[cell])
        + 0.5 * (packet.logdet[cell] - packet.logdet[target])
        - (reverse - forward) / (4.0 * age)
    )
    if math.log(uniform(seed, particle_id, step_index, 4)) < min(0.0, logratio):
        state["logical_positions"][particle] = candidate
        state["cells"][particle] = target
        state["crossing_counts"][particle] += crossed
    else:
        state["diffusion_rejections"][particle] += 1


class NumpyRandomWalkBackend:
    """Independent explicit NumPy mass-parcel backend.

    :param grid: Physical orthogonal geometry.
    """

    def __init__(self, grid):
        self.grid = grid
        self.state = {}

    @property
    def count(self):
        return len(self.state.get("masses", ()))

    def reset(self, state):
        self.state = {name: np.asarray(state[name]).copy() for name in STATE_FIELDS}

    def append(self, state):
        if len(state["masses"]):
            self.state = {
                name: np.concatenate((self.state[name], state[name]), axis=0)
                for name in STATE_FIELDS
            }

    def snapshot(self):
        return {name: values.copy() for name, values in self.state.items()}

    def checkpoint(self):
        return self.snapshot()

    def restore(self, checkpoint):
        self.reset(checkpoint)

    def statistics(self):
        result = {}
        for name, status in (("mobile", 0), ("exited", 1), ("retained", 2)):
            selected = self.state["status"] == status
            result[name] = int(np.count_nonzero(selected))
            result[name + "_mass"] = math.fsum(self.state["masses"][selected])
        result["extracted_mass"] = math.fsum(self.state["extracted_mass"])
        result["crossings"] = int(np.sum(self.state["crossing_counts"], dtype=np.int64))
        for name in ("diffusion_attempts", "diffusion_rejections"):
            result[name] = int(np.sum(self.state[name], dtype=np.int64))
        return result

    def advance(self, packet: WalkPacket, start, end, seed, step_index, max_crossings):
        trial = self.snapshot()
        midpoint = 0.5 * (start + end)
        for particle in range(self.count):
            cell = int(trial["cells"][particle])
            if trial["status"][particle] == 2:
                if _water(packet.hydraulics, cell, start) > 0.0:
                    trial["status"][particle] = 0
                    trial["activation_times"][particle] = max(
                        start, trial["release_times"][particle]
                    )
                elif _water(packet.hydraulics, cell, end) > 0.0:
                    trial["status"][particle] = 0
                    trial["activation_times"][particle] = max(
                        midpoint, trial["release_times"][particle]
                    )
            base = int(trial["crossing_counts"][particle])
            _advect(trial, particle, packet, start, midpoint, base, max_crossings)
            _diffuse(
                trial,
                particle,
                packet,
                start,
                end,
                seed,
                step_index,
                base,
                max_crossings,
            )
            _advect(trial, particle, packet, midpoint, end, base, max_crossings)
            if trial["status"][particle] != 1:
                trial["times"][particle] = end
            if self.state["status"][particle] != 1:
                cell = int(trial["cells"][particle])
                logical = trial["logical_positions"][particle]
                if packet.logical_map:
                    fraction = (
                        logical - packet.hydraulics.cell_lower[cell]
                    ) / packet.hydraulics.cell_width[cell]
                    trial["positions"][particle] = (
                        packet.physical_lower[cell]
                        + packet.physical_width[cell] * fraction
                    )
                else:
                    trial["positions"][particle] = logical
        if np.any(~np.isfinite(trial["masses"])) or np.any(trial["masses"] < 0.0):
            raise RuntimeError("A particle mass became invalid.")
        self.state = trial
