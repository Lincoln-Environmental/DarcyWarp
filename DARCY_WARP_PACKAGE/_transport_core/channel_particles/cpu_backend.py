"""Exact one-dimensional reach motion and seeded, flow-weighted junction routing."""

from __future__ import annotations

import math

import numpy as np

from ..particles.cpu_backend import _advance_fraction, _bounded_fraction, _exit_clock
from ..random_walk.rng import uniform
from .model import ChannelParticleStatus, ChannelTermination, PreparedChannelInterval

_EPS = np.finfo(np.float64).eps


def _route(
    packet: PreparedChannelInterval, reach: int, direction: int, variate: float
) -> int:
    if direction == 1:
        offsets, edges = packet.out_offsets, packet.out_edges
        boundary = float(packet.outlet_rate[reach])
    else:
        offsets, edges = packet.in_offsets, packet.in_edges
        boundary = float(packet.external_inflow_rate[reach])
    selected = edges[offsets[reach] : offsets[reach + 1]]
    total = boundary
    for edge in selected:
        total += float(packet.edge_rate[edge])
    if not math.isfinite(total) or total <= 0:
        raise RuntimeError(
            "A moving channel marker reached an endpoint with no routed flow."
        )
    threshold = variate * total
    cumulative = 0.0
    last = -1
    for edge in selected:
        rate = float(packet.edge_rate[edge])
        if rate > 0:
            last = int(edge)
            cumulative += rate
            if threshold < cumulative:
                return int(edge)
    # A zero-flow boundary never acquires a marker through summation roundoff.
    return -1 if boundary > 0 else last


def _particle(
    state: dict[str, np.ndarray],
    particle: int,
    packet: PreparedChannelInterval,
    start: float,
    target: float,
    direction: int,
    stop: bool,
    maximum: int,
    origin_crossings: int,
    seed: int,
) -> None:
    if state["status"][particle] != ChannelParticleStatus.ACTIVE:
        return
    reach = int(state["reach_indices"][particle])
    distance = float(state["distances"][particle])
    time = start
    crossed = int(state["crossing_counts"][particle])
    particle_id = int(state["particle_ids"][particle])
    status = ChannelParticleStatus.ACTIVE
    termination = ChannelTermination.NONE
    last_edge = int(state["last_edges"][particle])
    while direction * (target - time) > 0:
        area = float(packet.area[reach])
        if not packet.active[reach] or area == 0:
            status = ChannelParticleStatus.DRY
            termination = ChannelTermination.DRY
            break
        length = float(packet.network.lengths[reach])
        capacity = area * length
        if not math.isfinite(capacity) or capacity <= 0:
            raise RuntimeError("Channel reach capacity overflowed or underflowed.")
        fraction = _bounded_fraction(distance / length)
        clock, side, velocity, gradient = _exit_clock(
            fraction,
            float(packet.upstream_rate[reach]),
            float(packet.downstream_rate[reach]),
            direction,
        )
        if clock != 0 and stop:
            if direction == 1 and packet.extraction[reach]:
                status = ChannelParticleStatus.SINK
                termination = ChannelTermination.DISTRIBUTED_EXCHANGE
                break
            if direction == -1 and packet.injection[reach]:
                status = ChannelParticleStatus.SOURCE
                termination = ChannelTermination.DISTRIBUTED_EXCHANGE
                break
        duration = direction * (target - time)
        available = duration / capacity
        crossing = False
        if math.isfinite(clock):
            tolerance = 64 * _EPS * max(abs(clock), abs(available))
            crossing = clock <= available + tolerance
        if not crossing:
            fraction = _bounded_fraction(
                _advance_fraction(fraction, velocity, gradient, available)
            )
            distance = fraction * length
            time = target
            break
        elapsed = capacity * min(clock, available)
        if not math.isfinite(elapsed) or elapsed < 0:
            raise RuntimeError("Channel marker produced an invalid crossing time.")
        tolerance = 64 * _EPS * max(duration, abs(elapsed))
        if elapsed >= duration or duration - elapsed <= tolerance:
            time = target
        else:
            time += direction * elapsed
        distance = length if side == 1 else 0.0
        if crossed - origin_crossings >= maximum:
            raise RuntimeError(
                "Channel traversal exceeded max_crossings; accepted state is unchanged."
            )
        edge = _route(packet, reach, direction, uniform(seed, particle_id, crossed, 0))
        crossed += 1
        last_edge = edge
        if edge < 0:
            if direction == 1:
                status = ChannelParticleStatus.EXITED
                termination = ChannelTermination.OUTLET
            else:
                status = ChannelParticleStatus.SOURCE
                termination = ChannelTermination.UPSTREAM_INFLOW
            break
        reach = int(
            packet.network.edge_to[edge]
            if direction == 1
            else packet.network.edge_from[edge]
        )
        distance = 0.0 if direction == 1 else float(packet.network.lengths[reach])
        if not packet.active[reach] or packet.area[reach] == 0:
            status = ChannelParticleStatus.DRY
            termination = ChannelTermination.DRY
            break
    state["reach_indices"][particle] = reach
    state["distances"][particle] = distance
    state["times"][particle] = time
    state["crossing_counts"][particle] = crossed
    state["last_edges"][particle] = last_edge
    state["status"][particle] = int(status)
    state["termination"][particle] = int(termination)


class NumpyChannelBackend:
    """Reference backend with whole-batch trial state and explicit checkpoints."""

    device = "cpu"

    def __init__(self) -> None:
        self.state: dict[str, np.ndarray] = {}
        self.origin = np.empty(0, dtype=np.int64)

    def reset(self, state: dict[str, np.ndarray]) -> None:
        self.state = {name: values.copy() for name, values in state.items()}

    def begin_interval(self) -> None:
        self.origin = self.state["crossing_counts"].copy()

    def advance(
        self,
        packet: PreparedChannelInterval,
        start: float,
        target: float,
        direction: int,
        stop: bool,
        maximum: int,
        seed: int,
    ) -> None:
        trial = {name: values.copy() for name, values in self.state.items()}
        for particle in range(len(trial["status"])):
            _particle(
                trial,
                particle,
                packet,
                start,
                target,
                direction,
                stop,
                maximum,
                int(self.origin[particle]),
                seed,
            )
        self.state = trial

    def snapshot(self) -> dict[str, np.ndarray]:
        return {name: values.copy() for name, values in self.state.items()}

    def checkpoint(self) -> dict:
        return {"owner": self, "state": self.snapshot()}

    def restore(self, checkpoint: dict) -> None:
        if checkpoint.get("owner") is not self:
            raise ValueError("The channel checkpoint belongs to another backend.")
        self.reset(checkpoint["state"])

    def statistics(self) -> np.ndarray:
        counts = np.zeros(6, dtype=np.int64)
        for status in ChannelParticleStatus:
            counts[int(status)] = np.count_nonzero(self.state["status"] == int(status))
        counts[5] = np.sum(self.state["crossing_counts"], dtype=np.int64)
        return counts
