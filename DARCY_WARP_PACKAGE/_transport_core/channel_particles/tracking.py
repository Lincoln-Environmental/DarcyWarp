"""Chronological, atomic tracking of ordinary markers through reach networks."""

from __future__ import annotations

from typing import Any

import numpy as np

from .cpu_backend import NumpyChannelBackend
from .model import (
    ChannelAdvanceReport,
    ChannelFlowInterval,
    ChannelNetwork,
    ChannelParticleResult,
    ChannelParticleSnapshot,
    integer_vector,
    readonly,
    vector,
)


def _interval_start(interval: ChannelFlowInterval) -> float:
    return interval.start_time


class ChannelParticleTracker:
    """Depth-averaged ordinary path markers with exact affine reach discharge.

    Physical time is in seconds and distance is in metres. Accepted endpoint
    cross-sectional area is held constant within each packet. Forward choices
    at splits and backward choices at merges use actual allocation rates and
    a counter RNG keyed by stable particle ID and junction count. Backward
    branch sampling is a conditional flow choice, not reversal of a previously
    sampled individual branch trajectory. Weights are statistical metadata.

    ``stop`` ends a marker on entry to a reach with a distributed sink forward
    or source backward. ``pass`` ignores those exchanges. Both policies follow
    actual upstream/outlet allocations at endpoints. Dry markers terminate;
    later rewetting requires an explicit new release. No xyz path or subcell
    groundwater contact is inferred from reach distance.

    :param network: Static reach geometry and directed connectivity, copied on construction.
    :param backend: NumPy reference or Warp device implementation.
    :param device: Warp device; NumPy accepts cpu only.
    :param direction: Forward or backward physical-time tracking.
    :param sink_policy: Stop at eligible distributed exchanges, or pass through them.
    :param seed: Unsigned 64-bit seed for stable per-marker junction draws.
    :param max_crossings: Maximum endpoint events per marker and supplied interval.
    :param use_cuda_graphs: Enable persistent CUDA graph replay where supported.
    :param flow_balance_atol: Absolute endpoint allocation tolerance in m3/s.
    :param flow_balance_rtol: Relative endpoint allocation tolerance.
    """

    def __init__(
        self,
        network: ChannelNetwork,
        *,
        backend: str = "numpy",
        device: str = "cpu",
        direction: str = "forward",
        sink_policy: str = "stop",
        seed: int = 0,
        max_crossings: int = 10000,
        use_cuda_graphs: bool = True,
        flow_balance_atol: float = 1e-12,
        flow_balance_rtol: float = 1e-10,
    ) -> None:
        if not isinstance(network, ChannelNetwork):
            raise TypeError("ChannelParticleTracker requires ChannelNetwork geometry.")
        if backend not in ("numpy", "warp"):
            raise ValueError("backend must be numpy or warp.")
        if direction not in ("forward", "backward"):
            raise ValueError("direction must be forward or backward.")
        if sink_policy not in ("stop", "pass"):
            raise ValueError("sink_policy must be stop or pass.")
        if (
            isinstance(seed, (bool, np.bool_))
            or int(seed) != seed
            or not 0 <= seed < 2**64
        ):
            raise ValueError("seed must be a uint64-compatible nonnegative integer.")
        if (
            isinstance(max_crossings, (bool, np.bool_))
            or int(max_crossings) != max_crossings
            or not 0 < max_crossings <= np.iinfo(np.int32).max
        ):
            raise ValueError(
                "max_crossings must be a positive int32-compatible integer."
            )
        for tolerance in (flow_balance_atol, flow_balance_rtol):
            if not np.isfinite(tolerance) or tolerance < 0:
                raise ValueError(
                    "Flow balance tolerances must be finite and nonnegative."
                )
        self.network = network.copy()
        self.backend = backend
        self.direction = direction
        self.sink_policy = sink_policy
        self.seed = int(seed)
        self.max_crossings = int(max_crossings)
        self.flow_balance_atol = float(flow_balance_atol)
        self.flow_balance_rtol = float(flow_balance_rtol)
        self.use_cuda_graphs = bool(use_cuda_graphs)
        self._sign = 1 if direction == "forward" else -1
        if backend == "numpy":
            if str(device) != "cpu":
                raise ValueError("The NumPy channel backend requires device='cpu'.")
            self._backend = NumpyChannelBackend()
        else:
            from .warp_backend import WarpChannelBackend

            self._backend = WarpChannelBackend(
                device=device, use_cuda_graphs=use_cuda_graphs
            )
        self.device = str(self._backend.device)
        self.time: float | None = None
        self.accepted_steps = 0
        self.last_report: ChannelAdvanceReport | None = None
        self._identity = object()

    def reset(
        self,
        reach_indices: Any,
        distances: Any,
        start_time: float,
        *,
        particle_ids: Any | None = None,
        source_ids: Any | None = None,
        weights: Any = 1.0,
    ) -> None:
        """Release markers with explicit reach ownership and along-reach distance.

        :param reach_indices: Integer reach index for each marker.
        :param distances: Scalar or per-marker upstream distance in metres.
        :param start_time: Common physical release time in seconds.
        :param particle_ids: Optional unique stable nonnegative IDs used by junction RNG.
        :param source_ids: Optional integer provenance labels.
        :param weights: Positive statistical weights; these are not solute masses.
        """
        reaches = integer_vector(reach_indices, "reach_indices")
        if np.any((reaches < 0) | (reaches >= self.network.reach_count)):
            raise ValueError("A release reach is outside the channel network.")
        count = len(reaches)
        distance = vector(distances, count, "distances")
        if np.any(distance > self.network.lengths[reaches]):
            raise ValueError(
                "Release distances must lie within their explicit reaches."
            )
        clock = float(start_time)
        if not np.isfinite(clock):
            raise ValueError("start_time must be finite.")
        ids = (
            np.arange(count, dtype=np.int64)
            if particle_ids is None
            else integer_vector(particle_ids, "particle_ids")
        )
        if ids.shape != (count,) or np.any(ids < 0) or len(np.unique(ids)) != count:
            raise ValueError(
                "particle_ids must be unique nonnegative integers, one per marker."
            )
        sources = (
            np.zeros(count, dtype=np.int64)
            if source_ids is None
            else integer_vector(source_ids, "source_ids")
        )
        if sources.shape != (count,):
            raise ValueError(
                "source_ids must contain one provenance integer per marker."
            )
        statistical_weights = vector(weights, count, "weights", positive=True)
        state = {
            "reach_indices": reaches.astype(np.int32),
            "distances": distance,
            "times": np.full(count, clock),
            "release_times": np.full(count, clock),
            "status": np.zeros(count, dtype=np.int32),
            "particle_ids": ids,
            "source_ids": sources,
            "weights": statistical_weights,
            "crossing_counts": np.zeros(count, dtype=np.int64),
            "last_edges": np.full(count, -1, dtype=np.int32),
            "termination": np.zeros(count, dtype=np.int32),
        }
        previous = self.checkpoint() if self.time is not None else None
        try:
            self._backend.reset(state)
        except BaseException:
            if previous is not None:
                self.restore(previous)
            raise
        self.time = clock
        self.accepted_steps = 0
        self.last_report = None

    def snapshot(self) -> ChannelParticleSnapshot:
        if self.time is None:
            raise RuntimeError("Reset channel markers before requesting their state.")
        state = self._backend.snapshot()
        values = {name: readonly(value) for name, value in state.items()}
        identifiers = tuple(
            self.network.reach_ids[int(reach)] for reach in state["reach_indices"]
        )
        return ChannelParticleSnapshot(self.time, identifiers, **values)

    def checkpoint(self) -> dict:
        if self.time is None:
            raise RuntimeError("Reset channel markers before checkpointing.")
        return {
            "owner": self._identity,
            "time": self.time,
            "accepted_steps": self.accepted_steps,
            "last_report": self.last_report,
            "backend": self._backend.checkpoint(),
        }

    def restore(self, checkpoint: dict) -> None:
        if checkpoint.get("owner") is not self._identity:
            raise ValueError("A channel checkpoint belongs to its originating tracker.")
        self._backend.restore(checkpoint["backend"])
        self.time = checkpoint["time"]
        self.accepted_steps = checkpoint["accepted_steps"]
        self.last_report = checkpoint["last_report"]

    def _prepare(self, interval: ChannelFlowInterval):
        if self.time is None:
            raise RuntimeError("Reset channel markers before advancing.")
        if not isinstance(interval, ChannelFlowInterval):
            raise TypeError("Channel tracking requires ChannelFlowInterval packets.")
        if not interval.start_time <= self.time <= interval.end_time:
            raise ValueError(
                "Channel history is discontinuous at the accepted tracker time."
            )
        return interval.prepare(
            self.network,
            balance_atol=self.flow_balance_atol,
            balance_rtol=self.flow_balance_rtol,
        )

    def _apply(self, packet, target: float) -> None:
        self._backend.advance(
            packet,
            self.time,
            target,
            self._sign,
            self.sink_policy == "stop",
            self.max_crossings,
            self.seed,
        )
        self.time = target

    def _report(self, start: float) -> ChannelAdvanceReport:
        counts = self._backend.statistics()
        report = ChannelAdvanceReport(
            start, self.time, *(int(value) for value in counts)
        )
        self.last_report = report
        return report

    def advance(
        self, interval: ChannelFlowInterval, *, end_time: float | None = None
    ) -> ChannelAdvanceReport:
        """Advance within one packet, committing only after every marker succeeds.

        :param interval: One accepted channel hydraulic interval.
        :param end_time: Optional selected time inside the supplied interval.
        """
        packet = self._prepare(interval)
        target = (
            (interval.end_time if self._sign == 1 else interval.start_time)
            if end_time is None
            else float(end_time)
        )
        if (
            not np.isfinite(target)
            or not interval.start_time <= target <= interval.end_time
            or self._sign * (target - self.time) <= 0
        ):
            raise ValueError(
                "end_time must advance inside the interval in the tracking direction."
            )
        checkpoint = self.checkpoint()
        start = self.time
        try:
            self._backend.begin_interval()
            self._apply(packet, target)
            self.accepted_steps += 1
            return self._report(start)
        except BaseException:
            self.restore(checkpoint)
            raise

    def run(
        self, intervals: Any, *, output_times: Any | None = None
    ) -> ChannelParticleResult:
        """Trace an accepted history; a failed supplied packet rolls back all its windows.

        Output subdivision neither redraws a junction choice nor resets the
        crossing cap within a supplied packet. Already accepted prior packets
        remain committed if a later packet fails.

        :param intervals: Contiguous accepted channel packets in chronological order.
        :param output_times: Optional physical observation times in seconds.
        """
        if self.time is None:
            raise RuntimeError("Reset channel markers before running a history.")
        history = list(intervals)
        if any(not isinstance(item, ChannelFlowInterval) for item in history):
            raise TypeError(
                "Channel histories must contain ChannelFlowInterval packets."
            )
        history.sort(key=_interval_start)
        for previous, following in zip(history, history[1:]):
            if previous.end_time != following.start_time:
                raise ValueError(
                    "Accepted channel intervals must be contiguous and nonoverlapping."
                )
        if self._sign == -1:
            history.reverse()
        relevant = []
        for interval in history:
            target = interval.end_time if self._sign == 1 else interval.start_time
            if self._sign * (target - self.time) > 0:
                relevant.append(interval)
        if not relevant:
            raise ValueError(
                "The channel history has no interval after the tracker time."
            )
        if not relevant[0].start_time <= self.time <= relevant[0].end_time:
            raise ValueError(
                "The channel history does not contain the tracker start time."
            )
        final_time = (
            relevant[-1].end_time if self._sign == 1 else relevant[-1].start_time
        )
        if output_times is None:
            outputs = [
                item.end_time if self._sign == 1 else item.start_time
                for item in relevant
            ]
        else:
            supplied = np.asarray(output_times, dtype=np.float64)
            if supplied.ndim != 1 or np.any(~np.isfinite(supplied)):
                raise ValueError(
                    "output_times must be a finite one-dimensional sequence."
                )
            if np.any(self._sign * (supplied - self.time) < 0) or np.any(
                self._sign * (final_time - supplied) < 0
            ):
                raise ValueError(
                    "output_times must lie within the requested tracking history."
                )
            outputs = [float(value) for value in supplied if value != self.time]
            outputs.append(final_time)
        outputs = sorted(set(outputs), reverse=self._sign == -1)
        snapshots = [self.snapshot()]
        output_index = 0
        for interval in relevant:
            packet = self._prepare(interval)
            destination = interval.end_time if self._sign == 1 else interval.start_time
            targets = []
            while (
                output_index < len(outputs)
                and self._sign * (outputs[output_index] - destination) <= 0
            ):
                targets.append((outputs[output_index], True))
                output_index += 1
            if not targets or targets[-1][0] != destination:
                targets.append((destination, False))
            checkpoint = self.checkpoint()
            start = self.time
            provisional = []
            try:
                self._backend.begin_interval()
                for target, save in targets:
                    self._apply(packet, target)
                    if save:
                        provisional.append(self.snapshot())
                self.accepted_steps += 1
                self._report(start)
            except BaseException:
                self.restore(checkpoint)
                raise
            snapshots.extend(provisional)
        return ChannelParticleResult(
            tuple(snapshots),
            self.network.copy(),
            self.backend,
            self.device,
            self.direction,
            self.sink_policy,
            self.seed,
            self.accepted_steps,
        )
