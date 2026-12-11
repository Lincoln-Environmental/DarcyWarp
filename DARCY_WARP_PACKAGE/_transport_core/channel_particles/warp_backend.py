"""Persistent FP64 channel markers with exact reach motion on Warp devices."""

from __future__ import annotations

import numpy as np

from ..particles.warp_backend import _advance_fraction, _exit_clock, wp
from .model import PreparedChannelInterval

_MUTABLE = (
    "reach_indices",
    "distances",
    "times",
    "status",
    "crossing_counts",
    "last_edges",
    "termination",
)
_DEVICE = _MUTABLE + ("particle_ids",)
_LONG = ("crossing_counts", "particle_ids")
_FLOAT = ("distances", "times")


@wp.func
def _uniform(seed: wp.uint64, particle_id: wp.int64, event: wp.int64) -> wp.float64:
    # The same counter hash as random_walk.rng, with draw index fixed to zero.
    key = (
        seed
        ^ (wp.uint64(particle_id + wp.int64(1)) * wp.uint64(0x9E3779B97F4A7C15))
        ^ (wp.uint64(event + wp.int64(1)) * wp.uint64(0xD1B54A32D192ED03))
        ^ wp.uint64(0x94D049BB133111EB)
    )
    value = key + wp.uint64(0x9E3779B97F4A7C15)
    value = (value ^ (value >> wp.uint64(30))) * wp.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> wp.uint64(27))) * wp.uint64(0x94D049BB133111EB)
    value = value ^ (value >> wp.uint64(31))
    return (wp.float64(value >> wp.uint64(12)) + wp.float64(0.5)) * wp.float64(
        2.220446049250313e-16
    )


@wp.kernel
def _advance(
    lengths: wp.array(dtype=wp.float64),
    area: wp.array(dtype=wp.float64),
    upstream: wp.array(dtype=wp.float64),
    downstream: wp.array(dtype=wp.float64),
    edge_rate: wp.array(dtype=wp.float64),
    outlet: wp.array(dtype=wp.float64),
    external: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    injection: wp.array(dtype=wp.int32),
    extraction: wp.array(dtype=wp.int32),
    edge_from: wp.array(dtype=wp.int32),
    edge_to: wp.array(dtype=wp.int32),
    out_offsets: wp.array(dtype=wp.int32),
    out_edges: wp.array(dtype=wp.int32),
    in_offsets: wp.array(dtype=wp.int32),
    in_edges: wp.array(dtype=wp.int32),
    parameters: wp.array(dtype=wp.float64),
    controls: wp.array(dtype=wp.int32),
    seed: wp.array(dtype=wp.uint64),
    original_crossings: wp.array(dtype=wp.int64),
    particle_ids: wp.array(dtype=wp.int64),
    old_reach: wp.array(dtype=wp.int32),
    old_distance: wp.array(dtype=wp.float64),
    old_time: wp.array(dtype=wp.float64),
    old_status: wp.array(dtype=wp.int32),
    old_crossings: wp.array(dtype=wp.int64),
    old_edges: wp.array(dtype=wp.int32),
    old_termination: wp.array(dtype=wp.int32),
    new_reach: wp.array(dtype=wp.int32),
    new_distance: wp.array(dtype=wp.float64),
    new_time: wp.array(dtype=wp.float64),
    new_status: wp.array(dtype=wp.int32),
    new_crossings: wp.array(dtype=wp.int64),
    new_edges: wp.array(dtype=wp.int32),
    new_termination: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
):
    particle = wp.tid()
    reach = old_reach[particle]
    distance = old_distance[particle]
    time = old_time[particle]
    condition = old_status[particle]
    crossed = old_crossings[particle]
    last_edge = old_edges[particle]
    terminal = old_termination[particle]
    target = parameters[1]
    direction = parameters[2]
    infinite = wp.float64(1.7976931348623157e308)
    epsilon = wp.float64(2.220446049250313e-16)
    if condition == 0:
        time = parameters[0]
    running = condition == 0
    while running and direction * (target - time) > wp.float64(0.0):
        if active[reach] == 0 or area[reach] == wp.float64(0.0):
            condition = 2
            terminal = 4
            break
        length = lengths[reach]
        capacity = area[reach] * length
        if not wp.isfinite(capacity) or capacity <= wp.float64(0.0):
            wp.atomic_max(failure, 0, 2)
            break
        fraction = distance / length
        if (
            not wp.isfinite(fraction)
            or fraction < -wp.float64(32.0) * epsilon
            or fraction > wp.float64(1.0) + wp.float64(32.0) * epsilon
        ):
            wp.atomic_max(failure, 0, 2)
            break
        fraction = wp.min(wp.max(fraction, wp.float64(0.0)), wp.float64(1.0))
        left = direction * upstream[reach]
        right = direction * downstream[reach]
        clock = _exit_clock(fraction, left, right)
        if clock != wp.float64(0.0) and controls[1] != 0:
            if direction > wp.float64(0.0) and extraction[reach] != 0:
                condition = 3
                terminal = 3
                break
            if direction < wp.float64(0.0) and injection[reach] != 0:
                condition = 4
                terminal = 3
                break
        duration = direction * (target - time)
        available = duration / capacity
        crossing = False
        if clock < infinite:
            tolerance = (
                wp.float64(64.0) * epsilon * wp.max(wp.abs(clock), wp.abs(available))
            )
            crossing = clock <= available + tolerance
        if not crossing:
            fraction = _advance_fraction(fraction, left, right, available)
            if (
                not wp.isfinite(fraction)
                or fraction < -wp.float64(32.0) * epsilon
                or fraction > wp.float64(1.0) + wp.float64(32.0) * epsilon
            ):
                wp.atomic_max(failure, 0, 2)
                break
            fraction = wp.min(wp.max(fraction, wp.float64(0.0)), wp.float64(1.0))
            distance = fraction * length
            time = target
            break
        elapsed = capacity * wp.min(clock, available)
        if not wp.isfinite(elapsed) or elapsed < wp.float64(0.0):
            wp.atomic_max(failure, 0, 3)
            break
        tolerance = wp.float64(64.0) * epsilon * wp.max(duration, wp.abs(elapsed))
        if elapsed >= duration or duration - elapsed <= tolerance:
            time = target
        else:
            time = time + direction * elapsed
        distance = wp.float64(0.0)
        if direction > wp.float64(0.0):
            distance = length
        if crossed - original_crossings[particle] >= wp.int64(controls[0]):
            wp.atomic_max(failure, 0, 1)
            break
        first = in_offsets[reach]
        last = in_offsets[reach + 1]
        boundary = external[reach]
        if direction > wp.float64(0.0):
            first = out_offsets[reach]
            last = out_offsets[reach + 1]
            boundary = outlet[reach]
        total = boundary
        for offset in range(first, last):
            edge = in_edges[offset]
            if direction > wp.float64(0.0):
                edge = out_edges[offset]
            total = total + edge_rate[edge]
        if not wp.isfinite(total) or total <= wp.float64(0.0):
            wp.atomic_max(failure, 0, 4)
            break
        threshold = _uniform(seed[0], particle_ids[particle], crossed) * total
        cumulative = wp.float64(0.0)
        selected = int(-1)
        last_positive = int(-1)
        for offset in range(first, last):
            edge = in_edges[offset]
            if direction > wp.float64(0.0):
                edge = out_edges[offset]
            rate = edge_rate[edge]
            if rate > wp.float64(0.0):
                last_positive = edge
                cumulative = cumulative + rate
                if selected < 0 and threshold < cumulative:
                    selected = edge
        if selected < 0 and boundary == wp.float64(0.0):
            selected = last_positive
        crossed = crossed + wp.int64(1)
        last_edge = selected
        if selected < 0:
            if direction > wp.float64(0.0):
                condition = 1
                terminal = 1
            else:
                condition = 4
                terminal = 2
            break
        reach = edge_from[selected]
        if direction > wp.float64(0.0):
            reach = edge_to[selected]
        distance = lengths[reach]
        if direction > wp.float64(0.0):
            distance = wp.float64(0.0)
        if active[reach] == 0 or area[reach] == wp.float64(0.0):
            condition = 2
            terminal = 4
            break
    new_reach[particle] = reach
    new_distance[particle] = distance
    new_time[particle] = time
    new_status[particle] = condition
    new_crossings[particle] = crossed
    new_edges[particle] = last_edge
    new_termination[particle] = terminal


@wp.kernel
def _statistics(
    status: wp.array(dtype=wp.int32),
    crossings: wp.array(dtype=wp.int64),
    counts: wp.array(dtype=wp.int64),
):
    particle = wp.tid()
    wp.atomic_add(counts, status[particle], wp.int64(1))
    wp.atomic_add(counts, 5, crossings[particle])


class WarpChannelBackend:
    """Device-owned accepted/trial marker buffers and default CUDA graph replay."""

    def __init__(self, *, device="cpu", use_cuda_graphs=True) -> None:
        self.device = wp.get_device(device)
        self.graphs_enabled = bool(use_cuda_graphs) and self.device.is_cuda
        self._accepted = {}
        self._trial = {}
        self._metadata = {}
        self._packet = {}
        self._prepared = None
        self._graph = None
        self._count = 0
        self._origin = wp.empty(0, dtype=wp.int64, device=self.device)
        self._parameters = wp.zeros(3, dtype=wp.float64, device=self.device)
        self._controls = wp.zeros(2, dtype=wp.int32, device=self.device)
        self._seed = wp.zeros(1, dtype=wp.uint64, device=self.device)
        self._failure = wp.zeros(1, dtype=wp.int32, device=self.device)
        self._statistics = wp.zeros(6, dtype=wp.int64, device=self.device)

    def reset(self, state) -> None:
        self._graph = None
        self._count = len(state["status"])
        self._accepted = {}
        self._trial = {}
        self._origin = wp.empty(self._count, dtype=wp.int64, device=self.device)
        for name in _DEVICE:
            dtype = (
                wp.float64
                if name in _FLOAT
                else wp.int64
                if name in _LONG
                else wp.int32
            )
            self._accepted[name] = wp.array(
                state[name], dtype=dtype, device=self.device
            )
            if name in _MUTABLE:
                self._trial[name] = wp.empty_like(self._accepted[name])
        self._metadata = {
            name: values.copy() for name, values in state.items() if name not in _DEVICE
        }

    def begin_interval(self) -> None:
        wp.copy(self._origin, self._accepted["crossing_counts"])

    def _prepare(self, packet: PreparedChannelInterval) -> None:
        if packet is self._prepared:
            return
        fields = (
            "area",
            "upstream_rate",
            "downstream_rate",
            "edge_rate",
            "outlet_rate",
            "external_inflow_rate",
            "active",
            "injection",
            "extraction",
            "out_offsets",
            "out_edges",
            "in_offsets",
            "in_edges",
        )
        values = {name: getattr(packet, name) for name in fields}
        values["lengths"] = packet.network.lengths
        values["edge_from"] = packet.network.edge_from
        values["edge_to"] = packet.network.edge_to
        integer = (
            "active",
            "injection",
            "extraction",
            "out_offsets",
            "out_edges",
            "in_offsets",
            "in_edges",
            "edge_from",
            "edge_to",
        )
        for name, source in values.items():
            array = np.ascontiguousarray(
                source, dtype=np.int32 if name in integer else np.float64
            )
            existing = self._packet.get(name)
            if existing is None or existing.shape != array.shape:
                self._packet[name] = wp.array(
                    array,
                    dtype=wp.int32 if name in integer else wp.float64,
                    device=self.device,
                )
                self._graph = None
            else:
                existing.assign(array)
        self._prepared = packet

    def _launch(self) -> None:
        packet = self._packet
        inputs = [
            packet[name]
            for name in (
                "lengths",
                "area",
                "upstream_rate",
                "downstream_rate",
                "edge_rate",
                "outlet_rate",
                "external_inflow_rate",
                "active",
                "injection",
                "extraction",
                "edge_from",
                "edge_to",
                "out_offsets",
                "out_edges",
                "in_offsets",
                "in_edges",
            )
        ]
        inputs.extend(
            (
                self._parameters,
                self._controls,
                self._seed,
                self._origin,
                self._accepted["particle_ids"],
            )
        )
        inputs.extend(self._accepted[name] for name in _MUTABLE)
        inputs.extend(self._trial[name] for name in _MUTABLE)
        inputs.append(self._failure)
        wp.launch(_advance, dim=self._count, inputs=inputs, device=self.device)

    def advance(self, packet, start, target, direction, stop, maximum, seed) -> None:
        if not self._count:
            return
        self._prepare(packet)
        self._parameters.assign(np.array([start, target, direction], dtype=np.float64))
        self._controls.assign(np.array([maximum, int(stop)], dtype=np.int32))
        self._seed.assign(np.array([seed], dtype=np.uint64))
        self._failure.zero_()
        if not self.graphs_enabled or self._graph is False:
            self._launch()
        else:
            if self._graph is None:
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
                1: "Channel traversal exceeded max_crossings; accepted state is unchanged.",
                2: "Channel traversal violated its physical reach coordinate or capacity.",
                3: "Channel traversal produced an invalid event time.",
                4: "A moving channel marker reached an endpoint with no routed flow.",
            }
            raise RuntimeError(descriptions[failure])
        for name in _MUTABLE:
            wp.copy(self._accepted[name], self._trial[name])

    def snapshot(self) -> dict:
        state = {name: values.numpy().copy() for name, values in self._accepted.items()}
        state.update({name: values.copy() for name, values in self._metadata.items()})
        return state

    def checkpoint(self) -> dict:
        return {
            "owner": self,
            "count": self._count,
            "state": {
                name: wp.clone(values) for name, values in self._accepted.items()
            },
            "metadata": {
                name: values.copy() for name, values in self._metadata.items()
            },
        }

    def restore(self, checkpoint) -> None:
        if checkpoint.get("owner") is not self:
            raise ValueError("The channel checkpoint belongs to another backend.")
        if self._count != checkpoint["count"] or not self._accepted:
            self._graph = None
            self._count = checkpoint["count"]
            self._accepted = {
                name: wp.empty_like(value)
                for name, value in checkpoint["state"].items()
            }
            self._trial = {
                name: wp.empty_like(self._accepted[name]) for name in _MUTABLE
            }
            self._origin = wp.empty(self._count, dtype=wp.int64, device=self.device)
        for name, value in checkpoint["state"].items():
            wp.copy(self._accepted[name], value)
        self._metadata = {
            name: value.copy() for name, value in checkpoint["metadata"].items()
        }

    def statistics(self) -> np.ndarray:
        self._statistics.zero_()
        if self._count:
            wp.launch(
                _statistics,
                dim=self._count,
                inputs=[
                    self._accepted["status"],
                    self._accepted["crossing_counts"],
                    self._statistics,
                ],
                device=self.device,
            )
        return self._statistics.numpy().copy()
