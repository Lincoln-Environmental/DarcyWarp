"""FP64 Warp kernels for advective paths through affine-water flow intervals.

Each particle uses the same analytical cell clock as the NumPy reference.
Accepted and trial arrays retain their device addresses. CUDA graph replay is
optional and enabled by default; graph parameters are stored in device arrays.
The formulation follows Pollock's cellwise linear velocity reconstruction,
extended here by integrating the supplied affine physical water inventory.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import warp as wp
except ImportError as error:
    raise ImportError(
        "The Warp particle backend requires the optional 'gpu' dependency."
    ) from error


@wp.func
def _expm1(value: wp.float64) -> wp.float64:
    if wp.abs(value) < wp.float64(0.125):
        polynomial = wp.float64(2.755731922398589e-07)
        polynomial = wp.float64(2.7557319223985893e-06) + value * polynomial
        polynomial = wp.float64(2.48015873015873e-05) + value * polynomial
        polynomial = wp.float64(0.0001984126984126984) + value * polynomial
        polynomial = wp.float64(0.001388888888888889) + value * polynomial
        polynomial = wp.float64(0.008333333333333333) + value * polynomial
        polynomial = wp.float64(0.041666666666666664) + value * polynomial
        polynomial = wp.float64(0.16666666666666666) + value * polynomial
        polynomial = wp.float64(0.5) + value * polynomial
        return value * (wp.float64(1.0) + value * polynomial)
    return wp.exp(value) - wp.float64(1.0)


@wp.func
def _log1p(value: wp.float64) -> wp.float64:
    if wp.abs(value) < wp.float64(0.125):
        ratio = value / (wp.float64(2.0) + value)
        square = ratio * ratio
        polynomial = wp.float64(0.058823529411764705)
        polynomial = wp.float64(0.06666666666666667) + square * polynomial
        polynomial = wp.float64(0.07692307692307693) + square * polynomial
        polynomial = wp.float64(0.09090909090909091) + square * polynomial
        polynomial = wp.float64(0.1111111111111111) + square * polynomial
        polynomial = wp.float64(0.14285714285714285) + square * polynomial
        polynomial = wp.float64(0.2) + square * polynomial
        polynomial = wp.float64(0.3333333333333333) + square * polynomial
        return wp.float64(2.0) * ratio * (wp.float64(1.0) + square * polynomial)
    return wp.log(wp.float64(1.0) + value)


@wp.func
def _water_at(
    time: wp.float64,
    start_time: wp.float64,
    end_time: wp.float64,
    initial: wp.float64,
    final: wp.float64,
) -> wp.float64:
    if time == start_time:
        return initial
    if time == end_time:
        return final
    fraction = (time - start_time) / (end_time - start_time)
    return (wp.float64(1.0) - fraction) * initial + fraction * final


@wp.func
def _clock_budget(
    water: wp.float64,
    final_water: wp.float64,
    rate: wp.float64,
    duration: wp.float64,
) -> wp.float64:
    if final_water <= wp.float64(0.0):
        return wp.float64(1.7976931348623157e308)
    if rate == wp.float64(0.0):
        return duration / water
    relative = rate * duration / water
    if wp.abs(relative) < wp.float64(0.125):
        correction = wp.float64(1.0)
        if relative != wp.float64(0.0):
            correction = _log1p(relative) / relative
        return duration / water * correction
    return (wp.log(final_water) - wp.log(water)) / rate


@wp.func
def _exit_clock(
    fraction: wp.float64, lower_rate: wp.float64, upper_rate: wp.float64
) -> wp.float64:
    gradient = upper_rate - lower_rate
    velocity = (wp.float64(1.0) - fraction) * lower_rate + fraction * upper_rate
    infinite = wp.float64(1.7976931348623157e308)
    if velocity == wp.float64(0.0):
        return infinite
    destination = wp.float64(0.0)
    boundary_rate = lower_rate
    if velocity > wp.float64(0.0):
        destination = wp.float64(1.0)
        boundary_rate = upper_rate
    distance = destination - fraction
    if distance == wp.float64(0.0):
        return wp.float64(0.0)
    if velocity > wp.float64(0.0) and boundary_rate <= wp.float64(0.0):
        return infinite
    if velocity < wp.float64(0.0) and boundary_rate >= wp.float64(0.0):
        return infinite
    if gradient == wp.float64(0.0):
        return distance / velocity
    base_clock = distance / velocity
    relative = gradient * base_clock
    if wp.abs(relative) < wp.float64(0.125):
        correction = wp.float64(1.0)
        if relative != wp.float64(0.0):
            correction = _log1p(relative) / relative
        return base_clock * correction
    return (wp.log(wp.abs(boundary_rate)) - wp.log(wp.abs(velocity))) / gradient


@wp.func
def _advance_fraction(
    fraction: wp.float64,
    lower_rate: wp.float64,
    upper_rate: wp.float64,
    clock: wp.float64,
) -> wp.float64:
    gradient = upper_rate - lower_rate
    velocity = (wp.float64(1.0) - fraction) * lower_rate + fraction * upper_rate
    if velocity == wp.float64(0.0):
        return fraction
    if clock == wp.float64(1.7976931348623157e308):
        if gradient < wp.float64(0.0):
            return -lower_rate / gradient
        return fraction
    if gradient == wp.float64(0.0):
        return fraction + velocity * clock
    argument = gradient * clock
    correction = wp.float64(1.0)
    if argument != wp.float64(0.0):
        correction = _expm1(argument) / argument
    return fraction + velocity * clock * correction


@wp.func
def _physical_duration(
    water: wp.float64, rate: wp.float64, clock: wp.float64
) -> wp.float64:
    if rate == wp.float64(0.0):
        return water * clock
    argument = rate * clock
    correction = wp.float64(1.0)
    if argument != wp.float64(0.0):
        correction = _expm1(argument) / argument
    return water * clock * correction


@wp.kernel
def _count_particles(
    status: wp.array(dtype=wp.int32),
    crossings: wp.array(dtype=wp.int64),
    statistics: wp.array(dtype=wp.int64),
):
    particle = wp.tid()
    # Integer additions are exact and independent of accumulation order.
    wp.atomic_add(statistics, status[particle], wp.int64(1))
    wp.atomic_add(statistics, 5, crossings[particle])


@wp.kernel
def _remap_particle_geometry(
    old_lower: wp.array2d(dtype=wp.float64),
    old_width: wp.array2d(dtype=wp.float64),
    new_lower: wp.array2d(dtype=wp.float64),
    new_width: wp.array2d(dtype=wp.float64),
    dry_cells: wp.array(dtype=wp.int32),
    time: wp.float64,
    positions: wp.array2d(dtype=wp.float64),
    cells: wp.array(dtype=wp.int32),
    status: wp.array(dtype=wp.int32),
    times: wp.array(dtype=wp.float64),
    result_positions: wp.array2d(dtype=wp.float64),
    result_status: wp.array(dtype=wp.int32),
    result_times: wp.array(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
):
    particle = wp.tid()
    cell = cells[particle]
    condition = status[particle]
    particle_time = times[particle]
    position = wp.vec3d(
        positions[particle, 0], positions[particle, 1], positions[particle, 2]
    )
    tolerance = wp.float64(32.0 * 2.220446049250313e-16)
    if condition == 0:
        if dry_cells[cell] != 0:
            condition = 2
            particle_time = time
            position[2] = new_lower[cell, 2]
        elif old_width[cell, 2] <= wp.float64(0.0):
            condition = 2
            particle_time = time
            position[2] = old_lower[cell, 2]
        else:
            for axis in range(3):
                fraction = (position[axis] - old_lower[cell, axis]) / old_width[
                    cell, axis
                ]
                if (
                    not wp.isfinite(fraction)
                    or fraction < -tolerance
                    or fraction > wp.float64(1.0) + tolerance
                ):
                    wp.atomic_max(failure, 0, 2)
                fraction = wp.min(wp.max(fraction, wp.float64(0.0)), wp.float64(1.0))
                position[axis] = (
                    new_lower[cell, axis] + fraction * new_width[cell, axis]
                )
            if new_width[cell, 2] <= wp.float64(0.0):
                condition = 2
                particle_time = time
    for axis in range(3):
        if not wp.isfinite(position[axis]):
            wp.atomic_max(failure, 0, 2)
        result_positions[particle, axis] = position[axis]
    result_status[particle] = condition
    result_times[particle] = particle_time


@wp.kernel
def _advance_particles(
    lower: wp.array2d(dtype=wp.float64),
    width: wp.array2d(dtype=wp.float64),
    neighbours: wp.array2d(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    flows: wp.array2d(dtype=wp.float64),
    water_start: wp.array(dtype=wp.float64),
    water_end: wp.array(dtype=wp.float64),
    water_rate: wp.array(dtype=wp.float64),
    injection: wp.array(dtype=wp.int32),
    extraction: wp.array(dtype=wp.int32),
    parameters: wp.array(dtype=wp.float64),
    integer_parameters: wp.array(dtype=wp.int32),
    positions: wp.array2d(dtype=wp.float64),
    cells: wp.array(dtype=wp.int32),
    status: wp.array(dtype=wp.int32),
    times: wp.array(dtype=wp.float64),
    crossings: wp.array(dtype=wp.int64),
    exit_faces: wp.array(dtype=wp.int32),
    result_positions: wp.array2d(dtype=wp.float64),
    result_cells: wp.array(dtype=wp.int32),
    result_status: wp.array(dtype=wp.int32),
    result_times: wp.array(dtype=wp.float64),
    result_crossings: wp.array(dtype=wp.int64),
    result_exit_faces: wp.array(dtype=wp.int32),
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
    target = parameters[1]
    direction = parameters[2]
    interval_start = parameters[3]
    interval_end = parameters[4]
    max_crossings = integer_parameters[0]
    stop_at_sinks = integer_parameters[1]
    layer_following = integer_parameters[2]
    traversed = int(0)
    running = condition == 0
    if running:
        time = parameters[0]
    coordinate_tolerance = wp.float64(32.0 * 2.220446049250313e-16)
    infinite = wp.float64(1.7976931348623157e308)
    while running:
        water = _water_at(
            time, interval_start, interval_end, water_start[cell], water_end[cell]
        )
        if water <= wp.float64(0.0):
            condition = 2
            break
        remaining = direction * (target - time)
        if remaining <= wp.float64(0.0):
            break
        local = wp.vec3d(wp.float64(0.0))
        lower_flow = wp.vec3d(wp.float64(0.0))
        upper_flow = wp.vec3d(wp.float64(0.0))
        exit_clocks = wp.vec3d(infinite)
        exit_sides = wp.vec3i(-1)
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
            lower_flow[axis] = direction * flows[cell, 2 * axis]
            upper_flow[axis] = direction * flows[cell, 2 * axis + 1]
            candidate = _exit_clock(fraction, lower_flow[axis], upper_flow[axis])
            exit_clocks[axis] = candidate
            velocity = (wp.float64(1.0) - fraction) * lower_flow[
                axis
            ] + fraction * upper_flow[axis]
            exit_sides[axis] = 0
            if velocity > wp.float64(0.0):
                exit_sides[axis] = 1
            if candidate < selected_clock:
                selected_clock = candidate
                selected_axis = axis
        # Simultaneous edge/corner events use the first axis in physical
        # x/y/z order even when roundoff changes the smallest raw clock.
        if selected_axis >= 0:
            selected_axis = -1
            for axis in range(3):
                tolerance = wp.float64(64.0 * 2.220446049250313e-16) * wp.max(
                    wp.abs(exit_clocks[axis]), wp.abs(selected_clock)
                )
                if (
                    selected_axis < 0
                    and exit_clocks[axis] < infinite
                    and wp.abs(exit_clocks[axis] - selected_clock) <= tolerance
                ):
                    selected_axis = axis
                    selected_side = 2 * axis + exit_sides[axis]
        if not running:
            break
        if selected_clock != wp.float64(0.0) and stop_at_sinks != 0:
            if direction > wp.float64(0.0) and extraction[cell] != 0:
                condition = 3
                break
            if direction < wp.float64(0.0) and injection[cell] != 0:
                condition = 4
                break
        final_water = _water_at(
            target, interval_start, interval_end, water_start[cell], water_end[cell]
        )
        rate = direction * water_rate[cell]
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
            time_tolerance = wp.float64(64.0 * 2.220446049250313e-16) * wp.max(
                remaining, wp.abs(elapsed)
            )
            if elapsed >= remaining or remaining - elapsed <= time_tolerance:
                elapsed = remaining
        for axis in range(3):
            fraction = _advance_fraction(
                local[axis], lower_flow[axis], upper_flow[axis], used_clock
            )
            if crossing:
                tolerance = wp.float64(64.0 * 2.220446049250313e-16) * wp.max(
                    wp.abs(exit_clocks[axis]), wp.abs(selected_clock)
                )
                if (
                    exit_clocks[axis] < infinite
                    and wp.abs(exit_clocks[axis] - selected_clock) <= tolerance
                ):
                    fraction = wp.float64(exit_sides[axis])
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
        next_time = time + direction * elapsed
        if elapsed == remaining:
            next_time = target
        time = next_time
        if not crossing:
            if final_water <= wp.float64(0.0):
                condition = 2
            break
        face_fraction = wp.float64(selected_side % 2)
        position[selected_axis] = (
            lower[cell, selected_axis] + width[cell, selected_axis] * face_fraction
        )
        neighbour = neighbours[cell, selected_side]
        # A face reached at the end of a packet is not crossed into the
        # exterior until the next interval establishes its flow direction.
        if neighbour < 0 and time == target:
            if final_water <= wp.float64(0.0):
                condition = 2
            break
        if traversed >= max_crossings:
            wp.atomic_max(failure, 0, 1)
            break
        traversed += 1
        total_crossings += wp.int64(1)
        if neighbour < 0:
            condition = 1
            exit_face = selected_side
            break
        if active[neighbour] == 0:
            wp.atomic_max(failure, 0, 2)
            break
        if layer_following != 0:
            # DIS cells use the same local vertical coordinate on lateral
            # crossings. A direct vertical link enters the opposite face,
            # including links across excluded pass-through cells.
            fractions = local
            fractions[selected_axis] = wp.float64(1.0) - face_fraction
            for axis in range(3):
                position[axis] = (
                    lower[neighbour, axis] + width[neighbour, axis] * fractions[axis]
                )
        cell = neighbour
    for axis in range(3):
        if not wp.isfinite(position[axis]):
            wp.atomic_max(failure, 0, 2)
        result_positions[particle, axis] = position[axis]
    result_cells[particle] = cell
    result_status[particle] = condition
    result_times[particle] = time
    result_crossings[particle] = total_crossings
    result_exit_faces[particle] = exit_face


class WarpParticleBackend:
    """Persistent device states and exact cell traversal for particle tracking.

    :param grid: Physical orthogonal grid used by the tracker.
    :param device: Warp execution device, including ``cpu`` for reference checks.
    :param use_cuda_graphs: Capture reusable traversal launches when using CUDA.
    """

    _state_names = (
        "positions",
        "cells",
        "status",
        "times",
        "crossing_counts",
        "exit_faces",
    )
    _integer_names = ("cells", "status", "exit_faces")
    _segment_names = (
        "cell_lower",
        "cell_width",
        "neighbours",
        "active",
        "face_rates",
        "water_start",
        "water_end",
        "water_rate",
        "injection",
        "extraction",
    )

    def __init__(
        self, grid: Any, device: str = "cpu", use_cuda_graphs: bool = True
    ) -> None:
        self.grid = grid
        wp.init()
        self.device = wp.get_device(device)
        self.graphs_enabled = bool(use_cuda_graphs and self.device.is_cuda)
        self._accepted: dict[str, Any] = {}
        self._trial: dict[str, Any] = {}
        self._segment: dict[str, Any] = {}
        self._uploaded_geometry: dict[str, np.ndarray] = {}
        self._geometry_remap: dict[str, Any] = {}
        self._metadata: dict[str, np.ndarray] = {}
        self._count = 0
        self._graph: Any = None
        self._prepared_segment: Any = None
        self._parameters = wp.zeros(5, dtype=wp.float64, device=self.device)
        self._integer_parameters = wp.zeros(3, dtype=wp.int32, device=self.device)
        self._failure = wp.zeros(1, dtype=wp.int32, device=self.device)
        self._statistics = wp.zeros(6, dtype=wp.int64, device=self.device)

    def reset(self, state: dict[str, np.ndarray]) -> None:
        """Replace accepted particle state, preserving buffers when shapes match.

        :param state: Validated host particle state and immutable metadata.
        """
        count = int(len(state["cells"]))
        if count != self._count or not self._accepted:
            self._graph = None
            self._accepted = {}
            self._trial = {}
            self._count = count
            for name in self._state_names:
                dtype = wp.float64
                if name in self._integer_names:
                    dtype = wp.int32
                if name == "crossing_counts":
                    dtype = wp.int64
                self._accepted[name] = wp.array(
                    state[name], dtype=dtype, device=self.device
                )
                self._trial[name] = wp.empty_like(self._accepted[name])
        else:
            for name in self._state_names:
                self._accepted[name].assign(np.ascontiguousarray(state[name]))
        self._metadata = {}
        for name, values in state.items():
            if name not in self._state_names:
                self._metadata[name] = np.asarray(values).copy()

    def snapshot(self) -> dict[str, np.ndarray]:
        """Return independent host copies of accepted arrays and metadata."""
        result = {}
        for name in self._state_names:
            result[name] = self._accepted[name].numpy().copy()
        for name, values in self._metadata.items():
            result[name] = values.copy()
        return result

    def checkpoint(self) -> dict[str, Any]:
        """Return independent device copies without downloading particle arrays."""
        state = {}
        for name in self._state_names:
            state[name] = wp.clone(self._accepted[name])
        metadata = {}
        for name, values in self._metadata.items():
            metadata[name] = values.copy()
        return {
            "owner": self,
            "count": self._count,
            "state": state,
            "metadata": metadata,
        }

    def restore(self, checkpoint: dict[str, Any]) -> None:
        """Restore device copies, retaining accepted pointers when shapes match.

        :param checkpoint: Opaque checkpoint produced by this backend instance.
        """
        if checkpoint.get("owner") is not self:
            raise ValueError(
                "A particle device checkpoint belongs to its originating backend."
            )
        count = int(checkpoint["count"])
        state = checkpoint["state"]
        if count != self._count or not self._accepted:
            self._graph = None
            self._accepted = {}
            self._trial = {}
            self._count = count
            for name in self._state_names:
                self._accepted[name] = wp.empty_like(state[name])
                self._trial[name] = wp.empty_like(state[name])
        for name in self._state_names:
            wp.copy(self._accepted[name], state[name])
        self._metadata = {}
        for name, values in checkpoint["metadata"].items():
            self._metadata[name] = values.copy()

    def statistics(self) -> np.ndarray:
        """Return five status counts and total crossings as six exact integers."""
        self._statistics.zero_()
        if self._count:
            wp.launch(
                _count_particles,
                dim=self._count,
                inputs=[
                    self._accepted["status"],
                    self._accepted["crossing_counts"],
                    self._statistics,
                ],
                device=self.device,
            )
        return self._statistics.numpy().copy()

    def remap_geometry(
        self,
        old_lower: np.ndarray,
        old_width: np.ndarray,
        new_lower: np.ndarray,
        new_width: np.ndarray,
        time: float,
        dry_cells: np.ndarray | None = None,
    ) -> None:
        """Move active markers between accepted saturated cell geometries.

        Local coordinates are retained. A zero-thickness target strands the
        marker at its physical bottom; no artificial mobile volume is added.
        Only a successful complete remap replaces the accepted device arrays.

        :param old_lower: Initial cell lower coordinates, metres.
        :param old_width: Initial cell widths, metres.
        :param new_lower: Final cell lower coordinates, metres.
        :param new_width: Final cell widths, metres.
        :param time: Physical time assigned to a newly dry marker, seconds.
        :param dry_cells: Optional physical dry-cell flags independent of plotting geometry.
        """
        if self._count == 0:
            return
        for name, values in (
            ("old_lower", old_lower),
            ("old_width", old_width),
            ("new_lower", new_lower),
            ("new_width", new_width),
        ):
            contiguous = np.ascontiguousarray(values, dtype=np.float64)
            current = self._geometry_remap.get(name)
            if current is None or current.shape != contiguous.shape:
                self._geometry_remap[name] = wp.array(
                    contiguous, dtype=wp.float64, device=self.device
                )
            else:
                current.assign(contiguous)
        dry = np.zeros(len(old_lower), dtype=np.int32)
        if dry_cells is not None:
            dry = np.ascontiguousarray(dry_cells, dtype=np.int32).reshape(-1)
        current_dry = self._geometry_remap.get("dry_cells")
        if current_dry is None or current_dry.shape != dry.shape:
            self._geometry_remap["dry_cells"] = wp.array(
                dry, dtype=wp.int32, device=self.device
            )
        else:
            current_dry.assign(dry)
        self._failure.zero_()
        wp.launch(
            _remap_particle_geometry,
            dim=self._count,
            inputs=[
                self._geometry_remap["old_lower"],
                self._geometry_remap["old_width"],
                self._geometry_remap["new_lower"],
                self._geometry_remap["new_width"],
                self._geometry_remap["dry_cells"],
                wp.float64(time),
                self._accepted["positions"],
                self._accepted["cells"],
                self._accepted["status"],
                self._accepted["times"],
                self._trial["positions"],
                self._trial["status"],
                self._trial["times"],
                self._failure,
            ],
            device=self.device,
        )
        if int(self._failure.numpy()[0]):
            raise RuntimeError(
                "Particle geometry remap violated physical cell ownership; accepted state is unchanged."
            )
        for name in ("positions", "status", "times"):
            wp.copy(self._accepted[name], self._trial[name])

    def _prepare(self, segment: Any) -> None:
        if segment is self._prepared_segment:
            return
        integer_names = ("neighbours", "active", "injection", "extraction")
        geometry_names = ("cell_lower", "cell_width", "neighbours", "active")
        for name in self._segment_names:
            current = self._segment.get(name)
            source = getattr(segment, name)
            if current is not None and name in geometry_names:
                uploaded = self._uploaded_geometry.get(name)
                if uploaded is source or np.array_equal(uploaded, source):
                    continue
            dtype = np.int32 if name in integer_names else np.float64
            values = np.ascontiguousarray(source, dtype=dtype)
            if current is None or current.shape != values.shape:
                self._graph = None
                warp_dtype = wp.int32 if name in integer_names else wp.float64
                self._segment[name] = wp.array(
                    values, dtype=warp_dtype, device=self.device
                )
            else:
                current.assign(values)
            if name in geometry_names:
                self._uploaded_geometry[name] = source
        self._prepared_segment = segment

    def _launch(self) -> None:
        segment = self._segment
        accepted = self._accepted
        trial = self._trial
        wp.launch(
            _advance_particles,
            dim=self._count,
            inputs=[
                segment["cell_lower"],
                segment["cell_width"],
                segment["neighbours"],
                segment["active"],
                segment["face_rates"],
                segment["water_start"],
                segment["water_end"],
                segment["water_rate"],
                segment["injection"],
                segment["extraction"],
                self._parameters,
                self._integer_parameters,
                accepted["positions"],
                accepted["cells"],
                accepted["status"],
                accepted["times"],
                accepted["crossing_counts"],
                accepted["exit_faces"],
                trial["positions"],
                trial["cells"],
                trial["status"],
                trial["times"],
                trial["crossing_counts"],
                trial["exit_faces"],
                self._failure,
            ],
            device=self.device,
        )

    def advance(
        self,
        segment: Any,
        start_time: float,
        end_time: float,
        direction: int,
        sink_policy: str,
        max_crossings: int,
    ) -> None:
        """Advance trial paths and commit only if every traversal succeeds.

        :param segment: Validated original hydraulic interval and physical geometry.
        :param start_time: Accepted tracker time inside the interval.
        :param end_time: Requested time in the chosen tracking direction.
        :param direction: Positive one for forward and negative one for backward.
        :param sink_policy: ``stop`` at distributed capture cells, or ``pass``.
        :param max_crossings: Maximum cell-face crossings per particle in this call.
        """
        if self._count == 0:
            return
        self._prepare(segment)
        self._parameters.assign(
            np.array(
                [start_time, end_time, direction, segment.start_time, segment.end_time],
                dtype=np.float64,
            )
        )
        self._integer_parameters.assign(
            np.array(
                [
                    max_crossings,
                    int(sink_policy == "stop"),
                    int(segment.layer_following),
                ],
                dtype=np.int32,
            )
        )
        self._failure.zero_()
        if not self.graphs_enabled or self._graph is False:
            self._launch()
        else:
            if self._graph is None:
                # Warm-up compiles the kernel into trial buffers only.
                self._launch()
                wp.synchronize_device(self.device)
                self._failure.zero_()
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
                1: "Particle traversal exceeded max_crossings; accepted state is unchanged.",
                2: "Particle traversal violated physical cell ownership; accepted state is unchanged.",
                3: "Particle traversal produced an invalid event time; accepted state is unchanged.",
            }
            raise RuntimeError(descriptions[failure])
        for name in self._state_names:
            wp.copy(self._accepted[name], self._trial[name])
