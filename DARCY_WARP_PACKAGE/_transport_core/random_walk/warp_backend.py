"""Persistent Warp mass-carrying random walks with exact cellwise advection.

The dispersive proposal is Metropolis-Hastings corrected for physical water
capacity and heterogeneous full tensors. Stochastic steps and checkpoints stay
on device; only compact deterministic diagnostics are transferred normally.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..particles.warp_backend import (
    _advance_fraction,
    _clock_budget,
    _exit_clock,
    _physical_duration,
    _water_at,
    wp,
)

_FLOAT_FIELDS = (
    "positions",
    "logical_positions",
    "masses",
    "extracted_mass",
    "times",
    "release_times",
    "activation_times",
)
_INT_FIELDS = ("cells", "status", "exit_faces")
_LONG_FIELDS = (
    "particle_ids",
    "source_ids",
    "crossing_counts",
    "diffusion_attempts",
    "diffusion_rejections",
)
_FIELDS = _FLOAT_FIELDS + _INT_FIELDS + _LONG_FIELDS
_CHUNK = 256
_MASS_COLUMNS = 4
_COUNT_COLUMNS = 6


@wp.func
def _uniform(
    seed: wp.uint64, particle_id: wp.int64, step: wp.int64, draw: wp.int64
) -> wp.float64:
    key = (
        seed
        ^ (wp.uint64(particle_id + wp.int64(1)) * wp.uint64(0x9E3779B97F4A7C15))
        ^ (wp.uint64(step + wp.int64(1)) * wp.uint64(0xD1B54A32D192ED03))
        ^ (wp.uint64(draw + wp.int64(1)) * wp.uint64(0x94D049BB133111EB))
    )
    z = key + wp.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> wp.uint64(30))) * wp.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> wp.uint64(27))) * wp.uint64(0x94D049BB133111EB)
    z = z ^ (z >> wp.uint64(31))
    return (wp.float64(z >> wp.uint64(12)) + wp.float64(0.5)) * wp.float64(
        2.220446049250313e-16
    )


@wp.func
def _normal(seed: wp.uint64, particle_id: wp.int64, step: wp.int64) -> wp.vec3d:
    radius = wp.sqrt(
        wp.float64(-2.0) * wp.log(_uniform(seed, particle_id, step, wp.int64(0)))
    )
    angle = wp.float64(6.283185307179586) * _uniform(
        seed, particle_id, step, wp.int64(1)
    )
    radius_two = wp.sqrt(
        wp.float64(-2.0) * wp.log(_uniform(seed, particle_id, step, wp.int64(2)))
    )
    angle_two = wp.float64(6.283185307179586) * _uniform(
        seed, particle_id, step, wp.int64(3)
    )
    return wp.vec3d(
        radius * wp.cos(angle), radius * wp.sin(angle), radius_two * wp.cos(angle_two)
    )


@wp.kernel
def _remobilise(
    water_start: wp.array(dtype=wp.float64),
    water_end: wp.array(dtype=wp.float64),
    parameters: wp.array(dtype=wp.float64),
    cells: wp.array(dtype=wp.int32),
    status: wp.array(dtype=wp.int32),
    activation: wp.array(dtype=wp.float64),
    times: wp.array(dtype=wp.float64),
):
    particle = wp.tid()
    if status[particle] == 2:
        cell = cells[particle]
        a = parameters[0]
        b = parameters[1]
        wa = _water_at(
            a, parameters[3], parameters[4], water_start[cell], water_end[cell]
        )
        wb = _water_at(
            b, parameters[3], parameters[4], water_start[cell], water_end[cell]
        )
        if wa > wp.float64(0.0):
            status[particle] = 0
            activation[particle] = wp.max(a, activation[particle])
        elif wb > wp.float64(0.0):
            status[particle] = 0
            activation[particle] = wp.max(parameters[2], activation[particle])
        times[particle] = b


@wp.kernel
def _advect(
    lower: wp.array2d(dtype=wp.float64),
    width: wp.array2d(dtype=wp.float64),
    neighbours: wp.array2d(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    flows: wp.array2d(dtype=wp.float64),
    water_start: wp.array(dtype=wp.float64),
    water_end: wp.array(dtype=wp.float64),
    water_rate: wp.array(dtype=wp.float64),
    extraction_rate: wp.array(dtype=wp.float64),
    parameters: wp.array(dtype=wp.float64),
    integer_parameters: wp.array(dtype=wp.int64),
    first_half: int,
    positions: wp.array2d(dtype=wp.float64),
    cells: wp.array(dtype=wp.int32),
    status: wp.array(dtype=wp.int32),
    masses: wp.array(dtype=wp.float64),
    extracted: wp.array(dtype=wp.float64),
    times: wp.array(dtype=wp.float64),
    activation: wp.array(dtype=wp.float64),
    crossings: wp.array(dtype=wp.int64),
    original_crossings: wp.array(dtype=wp.int64),
    exit_faces: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
):
    particle = wp.tid()
    position = wp.vec3d(
        positions[particle, 0], positions[particle, 1], positions[particle, 2]
    )
    cell = cells[particle]
    condition = status[particle]
    time = times[particle]
    total_crossings = crossings[particle]
    exit_face = exit_faces[particle]
    mass = masses[particle]
    removed_mass = extracted[particle]
    start = parameters[2]
    target = parameters[1]
    if first_half != 0:
        start = parameters[0]
        target = parameters[2]
    interval_start = parameters[3]
    interval_end = parameters[4]
    maximum = integer_parameters[1]
    running = condition == 0
    if running:
        time = wp.max(start, activation[particle])
    coordinate_tolerance = wp.float64(32.0 * 2.220446049250313e-16)
    infinite = wp.float64(1.7976931348623157e308)
    while running and time < target:
        water = _water_at(
            time, interval_start, interval_end, water_start[cell], water_end[cell]
        )
        if water <= wp.float64(0.0):
            condition = 2
            break
        remaining = target - time
        local = wp.vec3d(wp.float64(0.0))
        left = wp.vec3d(wp.float64(0.0))
        right = wp.vec3d(wp.float64(0.0))
        clocks = wp.vec3d(infinite)
        sides = wp.vec3i(-1)
        selected_clock = infinite
        selected_axis = int(-1)
        selected_side = int(-1)
        for axis in range(3):
            fraction = (position[axis] - lower[cell, axis]) / width[cell, axis]
            if (
                not wp.isfinite(fraction)
                or fraction < -coordinate_tolerance
                or fraction > wp.float64(1.0) + coordinate_tolerance
            ):
                wp.atomic_max(failure, 0, 2)
                running = False
            fraction = wp.min(wp.max(fraction, wp.float64(0.0)), wp.float64(1.0))
            local[axis] = fraction
            left[axis] = flows[cell, 2 * axis]
            right[axis] = flows[cell, 2 * axis + 1]
            candidate = _exit_clock(fraction, left[axis], right[axis])
            clocks[axis] = candidate
            velocity = (wp.float64(1.0) - fraction) * left[axis] + fraction * right[
                axis
            ]
            sides[axis] = 0
            if velocity > wp.float64(0.0):
                sides[axis] = 1
            if candidate < selected_clock:
                selected_clock = candidate
                selected_axis = axis
        if selected_axis >= 0:
            selected_axis = -1
            for axis in range(3):
                tolerance = wp.float64(64.0 * 2.220446049250313e-16) * wp.max(
                    wp.abs(clocks[axis]), wp.abs(selected_clock)
                )
                if (
                    selected_axis < 0
                    and clocks[axis] < infinite
                    and wp.abs(clocks[axis] - selected_clock) <= tolerance
                ):
                    selected_axis = axis
                    selected_side = 2 * axis + sides[axis]
        if not running:
            break
        final_water = _water_at(
            target, interval_start, interval_end, water_start[cell], water_end[cell]
        )
        rate = water_rate[cell]
        budget = _clock_budget(water, final_water, rate, remaining)
        crossing = False
        if selected_axis >= 0:
            if budget == infinite:
                crossing = True
            else:
                tolerance = wp.float64(64.0 * 2.220446049250313e-16) * wp.max(
                    wp.abs(selected_clock), wp.abs(budget)
                )
                crossing = selected_clock <= budget + tolerance
        used_clock = budget
        elapsed = remaining
        if crossing:
            used_clock = wp.min(selected_clock, budget)
            elapsed = _physical_duration(water, rate, used_clock)
            if elapsed < wp.float64(0.0) or not wp.isfinite(elapsed):
                wp.atomic_max(failure, 0, 3)
                break
            tolerance = wp.float64(64.0 * 2.220446049250313e-16) * wp.max(
                remaining, wp.abs(elapsed)
            )
            if elapsed >= remaining or remaining - elapsed <= tolerance:
                elapsed = remaining
        if extraction_rate[cell] > wp.float64(0.0):
            remaining_mass = wp.float64(0.0)
            if used_clock != infinite:
                hazard = extraction_rate[cell] * used_clock
                remaining_mass = mass * wp.exp(-hazard)
            removed_mass += mass - remaining_mass
            mass = remaining_mass
        for axis in range(3):
            fraction = _advance_fraction(
                local[axis], left[axis], right[axis], used_clock
            )
            if crossing:
                tolerance = wp.float64(64.0 * 2.220446049250313e-16) * wp.max(
                    wp.abs(clocks[axis]), wp.abs(selected_clock)
                )
                if (
                    clocks[axis] < infinite
                    and wp.abs(clocks[axis] - selected_clock) <= tolerance
                ):
                    fraction = wp.float64(sides[axis])
            if (
                not wp.isfinite(fraction)
                or fraction < -coordinate_tolerance
                or fraction > wp.float64(1.0) + coordinate_tolerance
            ):
                wp.atomic_max(failure, 0, 2)
                running = False
            fraction = wp.min(wp.max(fraction, wp.float64(0.0)), wp.float64(1.0))
            local[axis] = fraction
            position[axis] = lower[cell, axis] + width[cell, axis] * fraction
        if not running:
            break
        next_time = time + elapsed
        if elapsed == remaining:
            next_time = target
        time = next_time
        if not crossing:
            if final_water <= wp.float64(0.0):
                condition = 2
            break
        position[selected_axis] = lower[cell, selected_axis] + width[
            cell, selected_axis
        ] * wp.float64(selected_side % 2)
        neighbour = neighbours[cell, selected_side]
        if neighbour < 0 and time == target:
            if final_water <= wp.float64(0.0):
                condition = 2
            break
        if total_crossings - original_crossings[particle] >= maximum:
            wp.atomic_max(failure, 0, 1)
            break
        total_crossings += wp.int64(1)
        if neighbour < 0:
            condition = 1
            exit_face = selected_side
            break
        if active[neighbour] == 0:
            wp.atomic_max(failure, 0, 2)
            break
        if integer_parameters[2] != wp.int64(0):
            local[selected_axis] = wp.float64(1 - selected_side % 2)
            for axis in range(3):
                position[axis] = (
                    lower[neighbour, axis] + width[neighbour, axis] * local[axis]
                )
        cell = neighbour
        if time == target:
            if _water_at(
                time, interval_start, interval_end, water_start[cell], water_end[cell]
            ) <= wp.float64(0.0):
                condition = 2
            break
    if first_half == 0 and condition != 1:
        time = parameters[1]
        if condition == 0:
            final_water = _water_at(
                time, interval_start, interval_end, water_start[cell], water_end[cell]
            )
            if final_water <= wp.float64(0.0):
                condition = 2
    for axis in range(3):
        if not wp.isfinite(position[axis]):
            wp.atomic_max(failure, 0, 2)
        positions[particle, axis] = position[axis]
    cells[particle] = cell
    status[particle] = condition
    times[particle] = time
    crossings[particle] = total_crossings
    exit_faces[particle] = exit_face
    masses[particle] = mass
    extracted[particle] = removed_mass
    if not wp.isfinite(mass) or not wp.isfinite(removed_mass) or mass < wp.float64(0.0):
        wp.atomic_max(failure, 0, 4)


@wp.struct
class _TraceResult:
    position: wp.vec3d
    cell: int
    event: int
    crossed: int
    face: int
    fraction: wp.float64
    failure: int


@wp.func
def _trace(
    lower: wp.array2d(dtype=wp.float64),
    width: wp.array2d(dtype=wp.float64),
    neighbours: wp.array2d(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    water_start: wp.array(dtype=wp.float64),
    water_end: wp.array(dtype=wp.float64),
    rank: wp.array(dtype=wp.int32),
    boundary_modes: wp.array(dtype=wp.int32),
    parameters: wp.array(dtype=wp.float64),
    position: wp.vec3d,
    delta: wp.vec3d,
    cell: int,
    frozen: wp.float64,
    limit: wp.int64,
    layer_following: wp.int64,
) -> _TraceResult:
    result = _TraceResult()
    result.position = position
    result.cell = cell
    result.event = 0
    result.crossed = 0
    result.face = -1
    result.fraction = wp.float64(1.0)
    result.failure = 0
    origin = position
    current = cell
    crossed = int(0)
    previous_fraction = wp.float64(0.0)
    infinite = wp.float64(1.7976931348623157e308)
    tracing = True
    while tracing:
        fractions = wp.vec3d(infinite)
        sides = wp.vec3i(0)
        first = infinite
        for axis in range(3):
            if delta[axis] != wp.float64(0.0):
                if delta[axis] > wp.float64(0.0):
                    sides[axis] = 1
                boundary = (
                    lower[current, axis]
                    + wp.float64(sides[axis]) * width[current, axis]
                )
                fractions[axis] = (boundary - origin[axis]) / delta[axis]
                first = wp.min(first, fractions[axis])
        if first >= wp.float64(1.0):
            result.position = origin + delta
            result.cell = current
            result.crossed = crossed
            return result
        tolerance = wp.float64(64.0 * 2.220446049250313e-16) * wp.max(
            wp.float64(1.0), wp.abs(previous_fraction)
        )
        if first < previous_fraction - tolerance:
            result.failure = 2
            return result
        first = wp.max(first, previous_fraction)
        tied = wp.vec3i(0)
        number_tied = int(0)
        for axis in range(3):
            if fractions[axis] < infinite and wp.abs(fractions[axis] - first) <= (
                wp.float64(64.0 * 2.220446049250313e-16)
                * wp.max(wp.float64(1.0), wp.abs(first))
            ):
                tied[axis] = 1
                number_tied += 1
        if number_tied == 0:
            result.failure = 2
            return result
        if wp.int64(crossed + number_tied) > limit:
            result.failure = 1
            return result
        outside = int(-1)
        destination = current
        full_shift = wp.float64(0.0)
        # Check every touched subset at a corner. A direct vertical link
        # translates the proposal origin, preserving its unwrapped increment.
        for subset in range(1, 8):
            permitted = True
            all_tied = True
            for axis in range(3):
                included = (subset & (1 << axis)) != 0
                if included and tied[axis] == 0:
                    permitted = False
                if tied[axis] != 0 and not included:
                    all_tied = False
            if permitted:
                touched = current
                shift = wp.float64(0.0)
                for axis in range(3):
                    if (subset & (1 << axis)) != 0 and touched >= 0:
                        face = 2 * axis + sides[axis]
                        previous = touched
                        touched = neighbours[previous, face]
                        if touched < 0:
                            if boundary_modes[face] == 0:
                                result.event = 1
                                result.fraction = first
                                return result
                            elif outside < 0:
                                outside = face
                        elif axis == 2 and layer_following != wp.int64(0):
                            old_face = (
                                lower[previous, 2]
                                + wp.float64(sides[axis]) * width[previous, 2]
                            )
                            new_face = (
                                lower[touched, 2]
                                + wp.float64(1 - sides[axis]) * width[touched, 2]
                            )
                            shift += new_face - old_face
                if touched >= 0:
                    touched_water = _water_at(
                        frozen,
                        parameters[3],
                        parameters[4],
                        water_start[touched],
                        water_end[touched],
                    )
                    if (
                        active[touched] == 0
                        or rank[touched] == 0
                        or touched_water <= wp.float64(0.0)
                    ):
                        result.event = 1
                        result.fraction = first
                        return result
                    if all_tied:
                        destination = touched
                        full_shift = shift
        if outside >= 0:
            result.event = 2
            result.position = origin + first * delta
            result.cell = current
            result.face = outside
            result.fraction = first
            result.crossed = crossed + number_tied
            return result
        crossed += number_tied
        current = destination
        origin[2] += full_shift
        previous_fraction = first
    return result


@wp.kernel
def _diffuse(
    lower: wp.array2d(dtype=wp.float64),
    width: wp.array2d(dtype=wp.float64),
    neighbours: wp.array2d(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    water_start: wp.array(dtype=wp.float64),
    water_end: wp.array(dtype=wp.float64),
    volumes: wp.array(dtype=wp.float64),
    factor: wp.array3d(dtype=wp.float64),
    inverse: wp.array3d(dtype=wp.float64),
    logdet: wp.array(dtype=wp.float64),
    rank: wp.array(dtype=wp.int32),
    boundary_modes: wp.array(dtype=wp.int32),
    parameters: wp.array(dtype=wp.float64),
    integer_parameters: wp.array(dtype=wp.int64),
    seed: wp.array(dtype=wp.uint64),
    positions: wp.array2d(dtype=wp.float64),
    cells: wp.array(dtype=wp.int32),
    status: wp.array(dtype=wp.int32),
    times: wp.array(dtype=wp.float64),
    activation: wp.array(dtype=wp.float64),
    particle_ids: wp.array(dtype=wp.int64),
    crossings: wp.array(dtype=wp.int64),
    original_crossings: wp.array(dtype=wp.int64),
    attempts: wp.array(dtype=wp.int64),
    rejections: wp.array(dtype=wp.int64),
    exit_faces: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
):
    particle = wp.tid()
    if status[particle] != 0:
        return
    begins = wp.max(parameters[0], activation[particle])
    age = parameters[1] - begins
    cell = cells[particle]
    if age <= wp.float64(0.0) or rank[cell] == 0:
        return
    frozen = wp.float64(0.5) * (begins + parameters[1])
    original_water = _water_at(
        frozen, parameters[3], parameters[4], water_start[cell], water_end[cell]
    )
    if original_water <= wp.float64(0.0):
        return
    noise = _normal(seed[0], particle_ids[particle], integer_parameters[0])
    delta = wp.vec3d(wp.float64(0.0))
    scale = wp.sqrt(wp.float64(2.0) * age)
    for row in range(3):
        for col in range(3):
            delta[row] += factor[cell, row, col] * noise[col]
        delta[row] *= scale
        if not wp.isfinite(delta[row]):
            wp.atomic_max(failure, 0, 4)
            return
    attempts[particle] += wp.int64(1)
    origin = wp.vec3d(
        positions[particle, 0], positions[particle, 1], positions[particle, 2]
    )
    limit = integer_parameters[1] - (crossings[particle] - original_crossings[particle])
    traced = _trace(
        lower,
        width,
        neighbours,
        active,
        water_start,
        water_end,
        rank,
        boundary_modes,
        parameters,
        origin,
        delta,
        cell,
        frozen,
        limit,
        integer_parameters[2],
    )
    if traced.failure != 0:
        wp.atomic_max(failure, 0, traced.failure)
        return
    if traced.event == 1:
        rejections[particle] += wp.int64(1)
        return
    candidate = traced.position
    current = traced.cell
    crossed = traced.crossed
    if traced.event == 2:
        for axis in range(3):
            positions[particle, axis] = candidate[axis]
        cells[particle] = current
        status[particle] = 1
        exit_faces[particle] = traced.face
        time_origin = wp.max(parameters[2], begins)
        times[particle] = time_origin + traced.fraction * (parameters[1] - time_origin)
        crossings[particle] += wp.int64(crossed)
        return
    if integer_parameters[2] != wp.int64(0):
        reversed_path = _trace(
            lower,
            width,
            neighbours,
            active,
            water_start,
            water_end,
            rank,
            boundary_modes,
            parameters,
            candidate,
            -delta,
            current,
            frozen,
            limit,
            integer_parameters[2],
        )
        if reversed_path.failure != 0:
            wp.atomic_max(failure, 0, reversed_path.failure)
            return
        reversible = reversed_path.event == 0 and reversed_path.cell == cell
        for axis in range(3):
            tolerance = wp.float64(256.0 * 2.220446049250313e-16) * wp.max(
                wp.max(wp.float64(1.0), width[cell, axis]),
                wp.max(wp.abs(origin[axis]), wp.abs(reversed_path.position[axis])),
            )
            if wp.abs(reversed_path.position[axis] - origin[axis]) > tolerance:
                reversible = False
        if not reversible:
            rejections[particle] += wp.int64(1)
            return
    target_water = _water_at(
        frozen, parameters[3], parameters[4], water_start[current], water_end[current]
    )
    forward = wp.float64(0.0)
    reverse = wp.float64(0.0)
    for row in range(3):
        for col in range(3):
            forward += delta[row] * inverse[cell, row, col] * delta[col]
            reverse += delta[row] * inverse[current, row, col] * delta[col]
    logratio = (
        wp.log(target_water)
        - wp.log(volumes[current])
        - wp.log(original_water)
        + wp.log(volumes[cell])
        + wp.float64(0.5) * (logdet[cell] - logdet[current])
        - (reverse - forward) / (wp.float64(4.0) * age)
    )
    if not wp.isfinite(logratio):
        wp.atomic_max(failure, 0, 4)
        return
    if wp.log(
        _uniform(seed[0], particle_ids[particle], integer_parameters[0], wp.int64(4))
    ) < wp.min(wp.float64(0.0), logratio):
        for axis in range(3):
            positions[particle, axis] = candidate[axis]
        cells[particle] = current
        crossings[particle] += wp.int64(crossed)
    else:
        rejections[particle] += wp.int64(1)


@wp.kernel
def _physical_positions(
    lower: wp.array2d(dtype=wp.float64),
    width: wp.array2d(dtype=wp.float64),
    physical_lower: wp.array2d(dtype=wp.float64),
    physical_width: wp.array2d(dtype=wp.float64),
    parameters: wp.array(dtype=wp.int64),
    original_status: wp.array(dtype=wp.int32),
    cells: wp.array(dtype=wp.int32),
    logical: wp.array2d(dtype=wp.float64),
    positions: wp.array2d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
):
    particle = wp.tid()
    if original_status[particle] == 1:
        return
    cell = cells[particle]
    for axis in range(3):
        value = logical[particle, axis]
        if parameters[3] != wp.int64(0):
            fraction = (value - lower[cell, axis]) / width[cell, axis]
            value = physical_lower[cell, axis] + physical_width[cell, axis] * fraction
        if not wp.isfinite(value):
            wp.atomic_max(failure, 0, 2)
        positions[particle, axis] = value


@wp.kernel
def _mass_partials(
    status: wp.array(dtype=wp.int32),
    masses: wp.array(dtype=wp.float64),
    extracted: wp.array(dtype=wp.float64),
    count: int,
    partials: wp.array2d(dtype=wp.float64),
):
    block, column = wp.tid()
    value = wp.float64(0.0)
    compensation = wp.float64(0.0)
    for particle in range(block * _CHUNK, wp.min((block + 1) * _CHUNK, count)):
        item = wp.float64(0.0)
        if column == 0 and status[particle] == 0:
            item = masses[particle]
        elif column == 1 and status[particle] == 2:
            item = masses[particle]
        elif column == 2 and status[particle] == 1:
            item = masses[particle]
        elif column == 3:
            item = extracted[particle]
        adjusted = item - compensation
        updated = value + adjusted
        compensation = (updated - value) - adjusted
        value = updated
    partials[block, column] = value


@wp.kernel
def _integer_partials(
    status: wp.array(dtype=wp.int32),
    crossings: wp.array(dtype=wp.int64),
    attempts: wp.array(dtype=wp.int64),
    rejections: wp.array(dtype=wp.int64),
    count: int,
    partials: wp.array2d(dtype=wp.int64),
):
    block, column = wp.tid()
    value = wp.int64(0)
    for particle in range(block * _CHUNK, wp.min((block + 1) * _CHUNK, count)):
        if column == 0 and status[particle] == 0:
            value += wp.int64(1)
        elif column == 1 and status[particle] == 2:
            value += wp.int64(1)
        elif column == 2 and status[particle] == 1:
            value += wp.int64(1)
        elif column == 3:
            value += crossings[particle]
        elif column == 4:
            value += attempts[particle]
        elif column == 5:
            value += rejections[particle]
    partials[block, column] = value


@wp.kernel
def _reduce_masses(
    source: wp.array2d(dtype=wp.float64),
    count: int,
    output: wp.array2d(dtype=wp.float64),
):
    block, column = wp.tid()
    value = wp.float64(0.0)
    compensation = wp.float64(0.0)
    for row in range(block * _CHUNK, wp.min((block + 1) * _CHUNK, count)):
        adjusted = source[row, column] - compensation
        updated = value + adjusted
        compensation = (updated - value) - adjusted
        value = updated
    output[block, column] = value


@wp.kernel
def _reduce_integers(
    source: wp.array2d(dtype=wp.int64),
    count: int,
    output: wp.array2d(dtype=wp.int64),
):
    block, column = wp.tid()
    value = wp.int64(0)
    for row in range(block * _CHUNK, wp.min((block + 1) * _CHUNK, count)):
        value += source[row, column]
    output[block, column] = value


@wp.kernel
def _copy_summary(source: wp.array2d(dtype=Any), output: wp.array(dtype=Any)):
    column = wp.tid()
    output[column] = source[0, column]


class WarpRandomWalkBackend:
    """Device-resident conservative random-walk state and trial buffers.

    :param grid: Fixed orthogonal geometry used by the controller.
    :param device: Warp execution device, including CPU for kernel verification.
    :param use_cuda_graphs: Capture eligible repeated stochastic steps on CUDA.
    """

    def __init__(
        self, grid: Any, device: str = "cpu", use_cuda_graphs: bool = True
    ) -> None:
        self.grid = grid
        wp.init()
        self.device = wp.get_device(device)
        self.graphs_enabled = bool(use_cuda_graphs and self.device.is_cuda)
        self._accepted: dict[str, Any] = {}
        self._trial: dict[str, Any] = {}
        self._packet: dict[str, Any] = {}
        self._prepared_packet = None
        self._count = 0
        self._graph = None
        self._parameters = wp.zeros(5, dtype=wp.float64, device=self.device)
        self._integer_parameters = wp.zeros(4, dtype=wp.int64, device=self.device)
        self._seed = wp.zeros(1, dtype=wp.uint64, device=self.device)
        self._failure = wp.zeros(1, dtype=wp.int32, device=self.device)
        self._mass_statistics = wp.zeros(
            _MASS_COLUMNS, dtype=wp.float64, device=self.device
        )
        self._integer_statistics = wp.zeros(
            _COUNT_COLUMNS, dtype=wp.int64, device=self.device
        )
        self._blocks = 0
        self._mass_partials_a = None
        self._mass_partials_b = None
        self._integer_partials_a = None
        self._integer_partials_b = None
        self._last_statistics = None

    @property
    def count(self) -> int:
        """Number of tracked parcels, including retained and exported parcels."""
        return self._count

    def _dtype(self, name: str) -> Any:
        if name in _INT_FIELDS:
            return wp.int32
        if name in _LONG_FIELDS:
            return wp.int64
        return wp.float64

    def _resize_statistics(self) -> None:
        blocks = max(1, (self._count + _CHUNK - 1) // _CHUNK)
        if blocks != self._blocks:
            self._blocks = blocks
            self._mass_partials_a = wp.zeros(
                (blocks, _MASS_COLUMNS), dtype=wp.float64, device=self.device
            )
            self._mass_partials_b = wp.empty_like(self._mass_partials_a)
            self._integer_partials_a = wp.zeros(
                (blocks, _COUNT_COLUMNS), dtype=wp.int64, device=self.device
            )
            self._integer_partials_b = wp.empty_like(self._integer_partials_a)

    def reset(self, state: dict[str, np.ndarray]) -> None:
        """Replace accepted state with validated host arrays.

        :param state: All physical state, IDs, ages and counters from the controller.
        """
        count = len(state["masses"])
        if count != self._count or not self._accepted:
            self._graph = None
            self._accepted = {}
            self._trial = {}
            self._count = count
            for name in _FIELDS:
                self._accepted[name] = wp.array(
                    np.ascontiguousarray(state[name]),
                    dtype=self._dtype(name),
                    device=self.device,
                )
                self._trial[name] = wp.empty_like(self._accepted[name])
            self._resize_statistics()
        else:
            for name in _FIELDS:
                self._accepted[name].assign(np.ascontiguousarray(state[name]))
        self._last_statistics = None

    def append(self, state: dict[str, np.ndarray]) -> None:
        """Append new source parcels without downloading existing particles.

        :param state: Validated new parcel state, possibly empty.
        """
        count = len(state["masses"])
        if count == 0:
            return
        self._graph = None
        previous_count = self._count
        self._count += count
        for name in _FIELDS:
            vector = name in ("positions", "logical_positions")
            shape = (self._count, 3) if vector else (self._count,)
            destination = wp.empty(shape, dtype=self._dtype(name), device=self.device)
            old = self._accepted[name]
            if old.size:
                wp.copy(destination, old, count=old.size)
            incoming = wp.array(
                np.ascontiguousarray(state[name]),
                dtype=self._dtype(name),
                device=self.device,
            )
            offset = previous_count * 3 if vector else previous_count
            wp.copy(destination, incoming, dest_offset=offset, count=incoming.size)
            self._accepted[name] = destination
            self._trial[name] = wp.empty_like(destination)
        self._resize_statistics()
        self._last_statistics = None

    def snapshot(self) -> dict[str, np.ndarray]:
        """Explicitly download independent copies of all accepted particle state."""
        return {name: self._accepted[name].numpy().copy() for name in _FIELDS}

    def checkpoint(self) -> dict[str, Any]:
        """Copy complete accepted state on device for an interval transaction."""
        return {
            "owner": self,
            "count": self._count,
            "state": {name: wp.clone(self._accepted[name]) for name in _FIELDS},
        }

    def restore(self, checkpoint: dict[str, Any]) -> None:
        """Restore device copies, including state preceding appended births.

        :param checkpoint: Opaque same-backend checkpoint.
        """
        if checkpoint.get("owner") is not self:
            raise ValueError(
                "Random-walk checkpoint belongs to a different device backend."
            )
        state = checkpoint["state"]
        count = int(checkpoint["count"])
        if count != self._count or not self._accepted:
            self._graph = None
            self._count = count
            self._accepted = {name: wp.empty_like(state[name]) for name in _FIELDS}
            self._trial = {name: wp.empty_like(state[name]) for name in _FIELDS}
            self._resize_statistics()
        for name in _FIELDS:
            wp.copy(self._accepted[name], state[name])
        self._last_statistics = None

    def statistics(self) -> dict[str, Any]:
        """Return deterministic FP64 inventories and exact integer diagnostics."""
        if self._last_statistics is not None:
            return dict(self._last_statistics)
        state = self._accepted
        if self._count:
            wp.launch(
                _mass_partials,
                dim=(self._blocks, _MASS_COLUMNS),
                inputs=[
                    state["status"],
                    state["masses"],
                    state["extracted_mass"],
                    self._count,
                    self._mass_partials_a,
                ],
                device=self.device,
            )
            wp.launch(
                _integer_partials,
                dim=(self._blocks, _COUNT_COLUMNS),
                inputs=[
                    state["status"],
                    state["crossing_counts"],
                    state["diffusion_attempts"],
                    state["diffusion_rejections"],
                    self._count,
                    self._integer_partials_a,
                ],
                device=self.device,
            )
            for source, destination, columns, kernel, summary in (
                (
                    self._mass_partials_a,
                    self._mass_partials_b,
                    _MASS_COLUMNS,
                    _reduce_masses,
                    self._mass_statistics,
                ),
                (
                    self._integer_partials_a,
                    self._integer_partials_b,
                    _COUNT_COLUMNS,
                    _reduce_integers,
                    self._integer_statistics,
                ),
            ):
                count = self._blocks
                while count > 1:
                    next_count = (count + _CHUNK - 1) // _CHUNK
                    wp.launch(
                        kernel,
                        dim=(next_count, columns),
                        inputs=[source, count, destination],
                        device=self.device,
                    )
                    source, destination = destination, source
                    count = next_count
                wp.launch(
                    _copy_summary,
                    dim=columns,
                    inputs=[source, summary],
                    device=self.device,
                )
            mass = self._mass_statistics.numpy()
            counts = self._integer_statistics.numpy()
        else:
            mass = np.zeros(_MASS_COLUMNS)
            counts = np.zeros(_COUNT_COLUMNS, dtype=np.int64)
        result = {}
        for index, name in enumerate(
            ("mobile_mass", "retained_mass", "exited_mass", "extracted_mass")
        ):
            result[name] = float(mass[index])
        for index, name in enumerate(
            (
                "mobile",
                "retained",
                "exited",
                "crossings",
                "diffusion_attempts",
                "diffusion_rejections",
            )
        ):
            result[name] = int(counts[index])
        self._last_statistics = result
        return dict(result)

    def _prepare(self, packet: Any) -> None:
        if packet is self._prepared_packet:
            return
        data = {}
        for name in (
            "cell_lower",
            "cell_width",
            "neighbours",
            "active",
            "face_rates",
            "water_start",
            "water_end",
            "water_rate",
        ):
            data[name] = getattr(packet.hydraulics, name)
        for name in (
            "cell_volumes",
            "physical_lower",
            "physical_width",
            "extraction_rate",
            "factor",
            "inverse",
            "logdet",
            "rank",
            "boundary_modes",
        ):
            data[name] = getattr(packet, name)
        for name, values in data.items():
            integer = name in ("neighbours", "active", "rank", "boundary_modes")
            host = np.ascontiguousarray(
                values, dtype=np.int32 if integer else np.float64
            )
            current = self._packet.get(name)
            if current is None or tuple(current.shape) != host.shape:
                self._graph = None
                self._packet[name] = wp.array(
                    host,
                    dtype=wp.int32 if integer else wp.float64,
                    device=self.device,
                )
            else:
                current.assign(host)
        self._prepared_packet = packet

    def _launch_advection(self, first_half: int) -> None:
        packet, state = self._packet, self._trial
        wp.launch(
            _advect,
            dim=self._count,
            inputs=[
                packet["cell_lower"],
                packet["cell_width"],
                packet["neighbours"],
                packet["active"],
                packet["face_rates"],
                packet["water_start"],
                packet["water_end"],
                packet["water_rate"],
                packet["extraction_rate"],
                self._parameters,
                self._integer_parameters,
                first_half,
                state["logical_positions"],
                state["cells"],
                state["status"],
                state["masses"],
                state["extracted_mass"],
                state["times"],
                state["activation_times"],
                state["crossing_counts"],
                self._accepted["crossing_counts"],
                state["exit_faces"],
                self._failure,
            ],
            device=self.device,
        )

    def _launch(self) -> None:
        self._failure.zero_()
        for name in _FIELDS:
            wp.copy(self._trial[name], self._accepted[name])
        packet, state = self._packet, self._trial
        wp.launch(
            _remobilise,
            dim=self._count,
            inputs=[
                packet["water_start"],
                packet["water_end"],
                self._parameters,
                state["cells"],
                state["status"],
                state["activation_times"],
                state["times"],
            ],
            device=self.device,
        )
        self._launch_advection(1)
        wp.launch(
            _diffuse,
            dim=self._count,
            inputs=[
                packet["cell_lower"],
                packet["cell_width"],
                packet["neighbours"],
                packet["active"],
                packet["water_start"],
                packet["water_end"],
                packet["cell_volumes"],
                packet["factor"],
                packet["inverse"],
                packet["logdet"],
                packet["rank"],
                packet["boundary_modes"],
                self._parameters,
                self._integer_parameters,
                self._seed,
                state["logical_positions"],
                state["cells"],
                state["status"],
                state["times"],
                state["activation_times"],
                state["particle_ids"],
                state["crossing_counts"],
                self._accepted["crossing_counts"],
                state["diffusion_attempts"],
                state["diffusion_rejections"],
                state["exit_faces"],
                self._failure,
            ],
            device=self.device,
        )
        self._launch_advection(0)
        wp.launch(
            _physical_positions,
            dim=self._count,
            inputs=[
                packet["cell_lower"],
                packet["cell_width"],
                packet["physical_lower"],
                packet["physical_width"],
                self._integer_parameters,
                self._accepted["status"],
                state["cells"],
                state["logical_positions"],
                state["positions"],
                self._failure,
            ],
            device=self.device,
        )

    def advance(
        self,
        packet: Any,
        start: float,
        end: float,
        seed: int,
        step_index: int,
        max_crossings: int,
    ) -> None:
        """Advance a stochastic trial and commit only after all particles succeed.

        :param packet: Validated hydraulic, dispersion and boundary fields.
        :param start: Stochastic substep starting time, seconds.
        :param end: Strictly later substep ending time, seconds.
        :param seed: Unsigned 64-bit simulation seed.
        :param step_index: Persistent counter-based stochastic step index.
        :param max_crossings: Shared per-particle crossing limit for this substep.
        """
        if self._count == 0:
            return
        self._prepare(packet)
        self._parameters.assign(
            np.array(
                [
                    start,
                    end,
                    0.5 * (start + end),
                    packet.hydraulics.start_time,
                    packet.hydraulics.end_time,
                ],
                dtype=np.float64,
            )
        )
        self._integer_parameters.assign(
            np.array(
                [
                    step_index,
                    max_crossings,
                    packet.hydraulics.layer_following,
                    packet.logical_map,
                ],
                dtype=np.int64,
            )
        )
        self._seed.assign(np.array([seed], dtype=np.uint64))
        if not self.graphs_enabled or self._graph is False:
            self._launch()
        else:
            if self._graph is None:
                self._launch()
                wp.synchronize_device(self.device)
                try:
                    with wp.ScopedCapture(device=self.device) as capture:
                        self._launch()
                    self._graph = capture.graph
                except RuntimeError:
                    self._graph = False
            if self._graph is False:
                self._launch()
            else:
                wp.capture_launch(self._graph)
        failure = int(self._failure.numpy()[0])
        if failure:
            descriptions = {
                1: "Random-walk cell-crossing limit exceeded; accepted state is unchanged.",
                2: "Random-walk path violated cell ownership; accepted state is unchanged.",
                3: "Random-walk event time became invalid; accepted state is unchanged.",
                4: "Random-walk mass or displacement became invalid; accepted state is unchanged.",
            }
            raise RuntimeError(descriptions[failure])
        for name in _FIELDS:
            wp.copy(self._accepted[name], self._trial[name])
        self._last_statistics = None
