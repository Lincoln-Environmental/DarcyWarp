"""Owned reach geometry, accepted channel flows and ordinary marker output."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np


class ChannelParticleStatus(IntEnum):
    """Ordinary marker status; a stationary wet marker remains active."""

    ACTIVE = 0
    EXITED = 1
    DRY = 2
    SINK = 3
    SOURCE = 4


class ChannelTermination(IntEnum):
    """Terminal event identity, independent of the last routed network edge."""

    NONE = 0
    OUTLET = 1
    UPSTREAM_INFLOW = 2
    DISTRIBUTED_EXCHANGE = 3
    DRY = 4


STATE_FIELDS = (
    "reach_indices",
    "distances",
    "times",
    "release_times",
    "status",
    "particle_ids",
    "source_ids",
    "weights",
    "crossing_counts",
    "last_edges",
    "termination",
)


def readonly(values: Any, dtype=None) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


def freeze(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return readonly(value)
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(name): freeze(item) for name, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


def vector(
    values: Any, count: int, name: str, *, positive=False, signed=False
) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim == 0:
        result = np.full(count, float(result))
    if result.shape != (count,) or np.any(~np.isfinite(result)):
        raise ValueError(f"{name} must be finite and scalar or have shape ({count},).")
    if positive and np.any(result <= 0):
        raise ValueError(f"{name} must be strictly positive.")
    if not signed and np.any(result < 0):
        raise ValueError(f"{name} must be nonnegative.")
    return readonly(result)


def integer_vector(values: Any, name: str) -> np.ndarray:
    result = np.asarray(values)
    if result.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional integer array.")
    if result.size and (
        not np.issubdtype(result.dtype, np.integer)
        or np.any(result > np.iinfo(np.int64).max)
    ):
        raise ValueError(f"{name} must contain int64-compatible integers.")
    return readonly(result, np.int64)


@dataclass(frozen=True, eq=False)
class ChannelNetwork:
    """A directed acyclic reach network with stable reach and edge identifiers.

    Distances increase from each reach's upstream end to its downstream end.
    No physical xyz coordinates or reach polylines are inferred. Edge order is
    retained for seeded routing; use the same network ordering across a history.

    :param reach_ids: Unique stable reach names in native tracking order.
    :param lengths: Positive scalar or per-reach lengths in metres.
    :param edge_from: Upstream reach index for each directed connection.
    :param edge_to: Downstream reach index for each directed connection.
    :param edge_ids: Optional unique stable connection names.
    :param edge_kinds: Optional labels distinguishing ordinary and diversion edges.
    """

    reach_ids: tuple[str, ...]
    lengths: Any
    edge_from: Any = ()
    edge_to: Any = ()
    edge_ids: tuple[str, ...] | None = None
    edge_kinds: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        identifiers = tuple(self.reach_ids)
        if not identifiers or any(
            not isinstance(item, str) or not item for item in identifiers
        ):
            raise ValueError("reach_ids must contain nonempty strings.")
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("reach_ids must be unique.")
        count = len(identifiers)
        lengths = vector(self.lengths, count, "lengths", positive=True)
        origin = integer_vector(self.edge_from, "edge_from")
        target = integer_vector(self.edge_to, "edge_to")
        if origin.shape != target.shape or np.any(
            (origin < 0)
            | (origin >= count)
            | (target < 0)
            | (target >= count)
            | (origin == target)
        ):
            raise ValueError(
                "Channel edges must connect two distinct existing reaches."
            )
        if len(set(zip(origin.tolist(), target.tolist()))) != len(origin):
            raise ValueError("Duplicate channel connections are ambiguous.")
        edge_ids = (
            tuple(f"edge:{index}" for index in range(len(origin)))
            if self.edge_ids is None
            else tuple(self.edge_ids)
        )
        if (
            len(edge_ids) != len(origin)
            or len(set(edge_ids)) != len(edge_ids)
            or any(not isinstance(item, str) or not item for item in edge_ids)
        ):
            raise ValueError("edge_ids must be unique nonempty strings, one per edge.")
        kinds = (
            tuple("ordinary" for _index in range(len(origin)))
            if self.edge_kinds is None
            else tuple(self.edge_kinds)
        )
        if len(kinds) != len(origin) or any(
            not isinstance(item, str) for item in kinds
        ):
            raise ValueError("edge_kinds must contain one string per connection.")
        incoming = np.bincount(target, minlength=count)
        ready = list(np.flatnonzero(incoming == 0))
        visited = 0
        while ready:
            node = ready.pop()
            visited += 1
            for destination in target[origin == node]:
                incoming[destination] -= 1
                if incoming[destination] == 0:
                    ready.append(int(destination))
        if visited != count:
            raise ValueError("ChannelNetwork requires a directed acyclic reach graph.")
        for name, value in (
            ("reach_ids", identifiers),
            ("lengths", lengths),
            ("edge_from", origin),
            ("edge_to", target),
            ("edge_ids", edge_ids),
            ("edge_kinds", kinds),
        ):
            object.__setattr__(self, name, value)

    @property
    def reach_count(self) -> int:
        return len(self.reach_ids)

    def copy(self) -> ChannelNetwork:
        return ChannelNetwork(
            self.reach_ids,
            self.lengths,
            self.edge_from,
            self.edge_to,
            self.edge_ids,
            self.edge_kinds,
        )


@dataclass(frozen=True, eq=False)
class ChannelExchange:
    """One labelled distributed exchange, with rate positive into the channel.

    Rates use m3/s. A groundwater cell identifies an eligible domain handoff,
    not a resolved contact location. Evaporation is water-only by default and
    therefore does not capture passive path markers (``captures_markers=False``).
    """

    reach: int
    identifier: str
    kind: str
    rate: float
    groundwater_cell: int | None = None
    captures_markers: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            isinstance(self.reach, (bool, np.bool_))
            or int(self.reach) != self.reach
            or self.reach < 0
        ):
            raise ValueError("An exchange reach must be a nonnegative integer.")
        if not isinstance(self.identifier, str) or not self.identifier:
            raise ValueError("An exchange identifier must be a nonempty string.")
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError("An exchange kind must be a nonempty string.")
        if not np.isfinite(self.rate):
            raise ValueError("An exchange rate must be finite.")
        if self.groundwater_cell is not None and (
            isinstance(self.groundwater_cell, (bool, np.bool_))
            or int(self.groundwater_cell) != self.groundwater_cell
            or self.groundwater_cell < 0
        ):
            raise ValueError("groundwater_cell must be None or a nonnegative integer.")
        if not isinstance(self.captures_markers, (bool, np.bool_)):
            raise ValueError("captures_markers must be Boolean.")
        object.__setattr__(self, "reach", int(self.reach))
        object.__setattr__(self, "rate", float(self.rate))
        object.__setattr__(self, "metadata", freeze(self.metadata))


def _adjacency(nodes: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    indices = np.argsort(nodes, kind="stable").astype(np.int32)
    offsets = np.zeros(count + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(np.bincount(nodes, minlength=count))
    return readonly(offsets), readonly(indices)


@dataclass(frozen=True, eq=False)
class PreparedChannelInterval:
    network: ChannelNetwork
    start_time: float
    end_time: float
    area: np.ndarray
    upstream_rate: np.ndarray
    downstream_rate: np.ndarray
    edge_rate: np.ndarray
    outlet_rate: np.ndarray
    external_inflow_rate: np.ndarray
    active: np.ndarray
    injection: np.ndarray
    extraction: np.ndarray
    out_offsets: np.ndarray
    out_edges: np.ndarray
    in_offsets: np.ndarray
    in_edges: np.ndarray
    exchanges: tuple[ChannelExchange, ...]


@dataclass(frozen=True, eq=False)
class ChannelFlowInterval:
    """Accepted endpoint channel hydraulics held over a physical time interval.

    Area is the physical wetted cross section in m2, held constant per reach.
    All rates are m3/s. The tracker integrates a linear interpolation of Qin
    and Qout along reach distance. Network allocation is independently checked:
    Qin equals upstream external inflow plus incoming connections; Qout equals
    outgoing connections plus the outlet. A reach's numerical channel storage
    law need not equal physical endpoint volume change under native kinematic
    routing. This marker API does not assert a solute mass transport equation.

    :param start_time: Beginning of the accepted physical interval, seconds.
    :param end_time: End of the accepted physical interval, seconds.
    :param area: Nonnegative physical wetted section area in m2 per reach.
    :param upstream_rate: Accepted upstream endpoint discharges in m3/s.
    :param downstream_rate: Accepted downstream endpoint discharges in m3/s.
    :param edge_rate: Actual nonnegative connection allocations in network edge order.
    :param outlet_rate: Actual nonnegative discharge leaving the network per reach.
    :param external_inflow_rate: External discharge entering each upstream endpoint.
    :param exchanges: Separate labelled distributed channel gains and losses.
    :param active: Boolean reach activity; inactive markers terminate as dry.
    :param metadata: Independently owned source and interpretation metadata.
    """

    start_time: float
    end_time: float
    area: Any
    upstream_rate: Any
    downstream_rate: Any
    edge_rate: Any = 0.0
    outlet_rate: Any = 0.0
    external_inflow_rate: Any = 0.0
    exchanges: tuple[ChannelExchange, ...] = ()
    active: Any = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        start, end = float(self.start_time), float(self.end_time)
        if not np.isfinite(start) or not np.isfinite(end) or end <= start:
            raise ValueError(
                "Channel intervals require finite times with end_time > start_time."
            )
        object.__setattr__(self, "start_time", start)
        object.__setattr__(self, "end_time", end)
        for name in (
            "area",
            "upstream_rate",
            "downstream_rate",
            "edge_rate",
            "outlet_rate",
            "external_inflow_rate",
            "active",
        ):
            object.__setattr__(self, name, readonly(getattr(self, name)))
        exchanges = tuple(self.exchanges)
        if any(not isinstance(item, ChannelExchange) for item in exchanges):
            raise TypeError("exchanges must contain ChannelExchange records.")
        if len(set(item.identifier for item in exchanges)) != len(exchanges):
            raise ValueError(
                "Channel exchange identifiers must be unique in an interval."
            )
        object.__setattr__(self, "exchanges", exchanges)
        object.__setattr__(self, "metadata", freeze(self.metadata))

    def prepare(
        self,
        network: ChannelNetwork,
        *,
        balance_atol: float = 1e-12,
        balance_rtol: float = 1e-10,
    ) -> PreparedChannelInterval:
        """Validate endpoint allocations and build immutable routing adjacency.

        :param network: The static reach geometry and edge ordering.
        :param balance_atol: Nonnegative absolute allocation tolerance in m3/s.
        :param balance_rtol: Nonnegative relative allocation tolerance.
        """
        if not isinstance(network, ChannelNetwork):
            raise TypeError("Channel preparation requires ChannelNetwork geometry.")
        for tolerance in (balance_atol, balance_rtol):
            if not np.isfinite(tolerance) or tolerance < 0:
                raise ValueError(
                    "Flow balance tolerances must be finite and nonnegative."
                )
        n = network.reach_count
        values = {}
        for name in (
            "area",
            "upstream_rate",
            "downstream_rate",
            "outlet_rate",
            "external_inflow_rate",
        ):
            values[name] = vector(getattr(self, name), n, name)
        rates = vector(self.edge_rate, len(network.edge_from), "edge_rate")
        active = np.asarray(self.active)
        if active.ndim == 0:
            active = np.full(n, active)
        if active.shape != (n,) or np.any((active != 0) & (active != 1)):
            raise ValueError(
                "active must be Boolean and scalar or one value per reach."
            )
        incoming = np.bincount(network.edge_to, weights=rates, minlength=n)
        outgoing = np.bincount(network.edge_from, weights=rates, minlength=n)
        if np.any(~np.isfinite(incoming)) or np.any(~np.isfinite(outgoing)):
            raise ValueError("Summed channel network allocations must remain finite.")
        with np.errstate(over="ignore", invalid="ignore"):
            expected_incoming = incoming + values["external_inflow_rate"]
            expected_outgoing = outgoing + values["outlet_rate"]
        for name, expected in (
            ("upstream_rate", expected_incoming),
            ("downstream_rate", expected_outgoing),
        ):
            if np.any(~np.isfinite(expected)):
                raise ValueError(
                    "Summed channel endpoint allocations must remain finite."
                )
            actual = values[name]
            with np.errstate(over="ignore", invalid="ignore"):
                tolerance = balance_atol + balance_rtol * np.maximum(
                    np.abs(expected), np.abs(actual)
                )
            if np.any(~np.isfinite(tolerance)):
                raise ValueError(
                    "Channel allocation tolerances overflowed their finite range."
                )
            if np.any(np.abs(actual - expected) > tolerance):
                raise ValueError(
                    f"Channel {name} does not balance its actual network allocations."
                )
        injection = np.zeros(n, dtype=np.int32)
        extraction = np.zeros(n, dtype=np.int32)
        for exchange in self.exchanges:
            if exchange.reach >= n:
                raise ValueError(
                    "A channel exchange refers to a reach outside the network."
                )
            if exchange.captures_markers:
                injection[exchange.reach] |= int(exchange.rate > 0)
                extraction[exchange.reach] |= int(exchange.rate < 0)
        out_offsets, out_edges = _adjacency(network.edge_from, n)
        in_offsets, in_edges = _adjacency(network.edge_to, n)
        return PreparedChannelInterval(
            network,
            self.start_time,
            self.end_time,
            **values,
            edge_rate=rates,
            active=readonly(active, np.int32),
            injection=readonly(injection),
            extraction=readonly(extraction),
            out_offsets=out_offsets,
            out_edges=out_edges,
            in_offsets=in_offsets,
            in_edges=in_edges,
            exchanges=self.exchanges,
        )


def channel_exchange_candidates(
    interval: ChannelFlowInterval, reach_indices: Any, *, direction: str = "forward"
) -> tuple[tuple[ChannelExchange, ...], ...]:
    """List eligible labelled captures without selecting an unresolved contact.

    Forward selects losses from the channel; backward selects gains. The
    caller must supply a release position to continue in another domain.

    :param interval: The accepted interval in which capture was reported.
    :param reach_indices: Explicit nonnegative reach indices of the stopped markers.
    :param direction: Forward sink attribution or backward source attribution.
    """
    if direction not in ("forward", "backward"):
        raise ValueError("direction must be forward or backward.")
    reaches = integer_vector(reach_indices, "reach_indices")
    if np.any(reaches < 0):
        raise ValueError("reach_indices must be nonnegative.")
    by_reach: dict[int, list[ChannelExchange]] = {}
    for exchange in interval.exchanges:
        eligible = exchange.rate < 0 if direction == "forward" else exchange.rate > 0
        if exchange.captures_markers and eligible:
            by_reach.setdefault(exchange.reach, []).append(exchange)
    return tuple(tuple(by_reach.get(int(reach), ())) for reach in reaches)


@dataclass(frozen=True, eq=False)
class ChannelParticleSnapshot:
    time: float
    reach_ids: tuple[str, ...]
    reach_indices: np.ndarray
    distances: np.ndarray
    times: np.ndarray
    release_times: np.ndarray
    status: np.ndarray
    particle_ids: np.ndarray
    source_ids: np.ndarray
    weights: np.ndarray
    crossing_counts: np.ndarray
    last_edges: np.ndarray
    termination: np.ndarray

    @property
    def travel_times(self) -> np.ndarray:
        return readonly(np.abs(self.times - self.release_times))


@dataclass(frozen=True)
class ChannelAdvanceReport:
    start_time: float
    end_time: float
    active: int
    exited: int
    dry: int
    sinks: int
    sources: int
    total_crossings: int


@dataclass(frozen=True)
class ChannelParticleResult:
    snapshots: tuple[ChannelParticleSnapshot, ...]
    network: ChannelNetwork
    backend: str
    device: str
    direction: str
    sink_policy: str
    seed: int
    accepted_steps: int

    @property
    def final_snapshot(self) -> ChannelParticleSnapshot:
        return self.snapshots[-1]

    @property
    def times(self) -> np.ndarray:
        return readonly([item.time for item in self.snapshots], np.float64)

    def write(self, directory: str | Path) -> tuple[Path, Path]:
        """Write reach-distance histories and explicit marker semantics."""
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        archive = destination / "channel_particles.npz"
        summary = destination / "channel_particle_summary.json"
        arrays = {"snapshot_times": self.times}
        for name in STATE_FIELDS:
            arrays[name] = np.stack([getattr(item, name) for item in self.snapshots])
        np.savez_compressed(archive, **arrays)
        payload = {
            "kind": "ordinary_channel_path_markers",
            "backend": self.backend,
            "device": self.device,
            "direction": self.direction,
            "sink_policy": self.sink_policy,
            "seed": self.seed,
            "accepted_steps": self.accepted_steps,
            "reach_ids": self.network.reach_ids,
            "edge_ids": self.network.edge_ids,
            "edge_kinds": self.network.edge_kinds,
            "distance_units": "m",
            "time_units": "s",
            "weights": "statistical metadata; not conserved solute mass",
            "reconstruction": "linear Qin-to-Qout discharge; constant accepted physical section area",
            "routing": "actual allocation weights; independently sampled backward confluences",
            "coordinates": "reach identifier and distance; no inferred xyz or exchange contact",
        }
        summary.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        return archive, summary
