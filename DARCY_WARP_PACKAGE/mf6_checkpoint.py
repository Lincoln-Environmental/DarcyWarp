# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recover accepted states of a workspace run from its output journal."""

import json
import math
import os
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from DARCY_WARP_PACKAGE.physics.sfr import ChannelState


HEAD_HEADER = struct.Struct("<iidd16siii")
_SINGLE_HEAD_HEADER = struct.Struct("<iiff16siii")


class HeadRecords:
    """Index regular structured MF6 binary heads in single or double precision."""

    def __init__(self, *, stream, shape):
        self.stream = stream
        self.shape = shape
        self.offsets = {}
        self.times = {}
        nz, ny, nx = shape
        end = stream.seek(0, os.SEEK_END)
        stream.seek(0)
        first = stream.read(HEAD_HEADER.size)
        for header, dtype in ((HEAD_HEADER, '<f8'), (_SINGLE_HEAD_HEADER, '<f4')):
            if len(first) >= header.size:
                record = header.unpack_from(first)
                if record[4].strip() == b'HEAD' and record[5:] == (nx, ny, 1):
                    break
        else:
            raise ValueError('Reference or output head file does not match the structured MF6 grid')
        self.dtype = np.dtype(dtype)
        self.layer_bytes = nx * ny * self.dtype.itemsize
        stream.seek(0)
        while stream.tell() < end:
            layers = []
            for expected_layer in range(1, nz + 1):
                data = stream.read(header.size)
                if len(data) != header.size:
                    raise ValueError('Incomplete MF6 binary head record')
                step, period, _, totim, label, columns, rows, layer = header.unpack(data)
                if label.strip() != b'HEAD' or (columns, rows, layer) != (nx, ny, expected_layer):
                    raise ValueError('Invalid or incomplete MF6 binary head grid')
                if expected_layer == 1:
                    key, time = (step - 1, period - 1), totim
                elif (step - 1, period - 1) != key or totim != time:
                    raise ValueError('Inconsistent time or step across MF6 binary head layers')
                layers.append(stream.tell())
                if stream.seek(self.layer_bytes, os.SEEK_CUR) > end:
                    raise ValueError('Incomplete MF6 binary head array')
            if key in self.offsets:
                raise ValueError('Duplicate MF6 binary head timestep')
            self.offsets[key], self.times[key] = layers, time

    def read(self, *, step):
        """Read the head array for one indexed timestep.

        :param step: Zero-based timestep and period indices.
        :return: Structured head array in the file's precision.
        """
        result = np.empty(self.shape, dtype=self.dtype)
        for destination, offset in zip(result, self.offsets[step], strict=True):
            self.stream.seek(offset)
            destination.flat = np.frombuffer(self.stream.read(self.layer_bytes), dtype=self.dtype)
        return result


def read_accepted_head(*, stream, model, kstp, kper, pertim, totim):
    """Read and validate the next complete DarcyWarp binary head record.

    :param stream: Stream positioned at the start of a timestep.
    :param model: Imported model used to verify the geometry and active mask.
    :param kstp: One-based timestep.
    :param kper: One-based period.
    :param pertim: Elapsed period time.
    :param totim: Elapsed simulation time.
    :return: Active heads and original inactive values, or None at end of file.
    """
    nz, ny, nx = model.shape
    head = np.zeros(model.shape, dtype=np.float64)
    size = nx * ny * head.dtype.itemsize
    for layer in range(nz):
        header = stream.read(HEAD_HEADER.size)
        if len(header) != HEAD_HEADER.size:
            return None
        step, period, period_time, total_time, label, columns, rows, index = HEAD_HEADER.unpack(header)
        if ((step, period, columns, rows, index) != (kstp, kper, nx, ny, layer + 1)
                or label.strip() != b"HEAD"
                or not math.isclose(period_time, pertim, rel_tol=1e-12)
                or not math.isclose(total_time, totim, rel_tol=1e-12)):
            raise ValueError(f"Head history does not match model at period {kper}, step {kstp}")
        data = stream.read(size)
        if len(data) != size:
            return None
        head[layer] = np.frombuffer(data, dtype="<f8").reshape(ny, nx)
    if (not np.all(np.isfinite(head[model.active]) & (np.abs(head[model.active]) < 1e20))
            or not np.all(head[~model.active] == 1e30)):
        raise ValueError(f"Invalid DarcyWarp head history at period {kper}, step {kstp}")
    # The serialized inactive sentinel is not a physical solver head.
    head[~model.active] = model.initial[~model.active]
    return head


class RunCheckpoint:
    """Store the latest accepted state and offsets into the two output files.

    An interruption between writes leaves the previous checkpoint valid.
    Resuming truncates uncommitted tails before appending new timesteps.
    """

    def __init__(self, *, output, model, source, setup_id=None):
        self.path = output / "darcywarp_checkpoint.npz"
        self.journal = output / "darcywarp_steps.jsonl"
        self.identity = dict(workspace=str(source), model=model.name, shape=list(model.shape))
        if setup_id is not None:
            self.identity.pop("workspace")
            self.identity["setup_id"] = setup_id

    def save(self, *, stream, journal, record, head, channel_states):
        """Commit one accepted timestep after both output streams are durable.

        :param stream: Binary head-history stream.
        :param journal: Open JSON-lines step-report stream.
        :param record: JSON-compatible accepted timestep diagnostics.
        :param head: Complete accepted groundwater head and storage input.
        :param channel_states: Accepted channel states in package order.
        :return: None.
        """
        self.save_batch(stream=stream, journal=journal, records=(record,),
                        head=head, channel_states=channel_states)

    def save_batch(self, *, stream, journal, records, head, channel_states):
        """Commit consecutive records together using the last accepted state.

        :param stream: Binary head-history stream flushed through the batch.
        :param journal: Open JSON-lines step-report stream.
        :param records: JSON-compatible step records since the last checkpoint.
        :param head: Complete accepted groundwater head of the last step.
        :param channel_states: Corresponding accepted channel states.
        :return: None.
        """
        for record in records:
            journal.write((json.dumps(record, allow_nan=False) + "\n").encode("utf-8"))
        for handle in (stream, journal):
            handle.flush()
            os.fsync(handle.fileno())
        metadata = dict(version=1, identity=self.identity, head_end=stream.tell(),
                        journal_end=journal.tell(),
                        channels=[state.network_id if state is not None else None
                                  for state in channel_states])
        payload = dict(metadata=json.dumps(metadata), head=head)
        for index, state in enumerate(channel_states):
            if state is not None:
                payload[f"upstream_{index}"] = state.upstream
                payload[f"downstream_{index}"] = state.downstream
        staging = NamedTemporaryFile(dir=self.path.parent, delete=False)
        temporary = Path(staging.name)
        try:
            with staging:
                np.savez(staging, **payload)
                staging.flush()
                os.fsync(staging.fileno())
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)
        if os.name == "posix":
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)

    def load(self, *, stream, journal):
        """Load accepted states and position the output streams for continuation.

        :param stream: Existing binary head history opened for update.
        :param journal: Existing JSON-lines step report opened for update.
        :return: Accepted reports, groundwater head, and ordered channel states.
        """
        with np.load(self.path, allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].item())
            if metadata["version"] != 1 or metadata["identity"] != self.identity:
                raise ValueError("Checkpoint does not match this MF6 workspace or DarcyWarp setup")
            head = data["head"]
            states = tuple(
                None if network is None else ChannelState(
                    upstream=data[f"upstream_{index}"], downstream=data[f"downstream_{index}"],
                    network_id=network)
                for index, network in enumerate(metadata["channels"]))
        if list(head.shape) != self.identity["shape"] or not np.all(np.isfinite(head)):
            raise ValueError("Invalid checkpoint head grid")
        head_end = metadata["head_end"]
        journal_end = metadata["journal_end"]
        if stream.seek(0, os.SEEK_END) < head_end or journal.seek(0, os.SEEK_END) < journal_end:
            raise ValueError("Checkpoint references missing head or journal data")
        journal.seek(0)
        records = [json.loads(line) for line in journal.read(journal_end).splitlines()]
        if not records:
            raise ValueError("Checkpoint references an empty timestep journal")
        stream.seek(head_end)
        journal.seek(journal_end)
        stream.truncate()
        journal.truncate()
        return records, head, states
