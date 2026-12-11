"""Native accepted SFR allocations converted to SI reach tracking intervals.

No routing or groundwater solve is repeated. Receipts use the additive channel
metadata version 1 within the existing DarcyWarp water-receipt API version 2.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..particles.native_darcywarp import (
    _native_cell_ids,
    _validate_receipt,
    darcywarp_capture_candidates,
)
from .model import ChannelExchange, ChannelFlowInterval, ChannelNetwork


def _records(receipt: Any, row_order: str):
    _validate_receipt(receipt, row_order)
    entries = getattr(receipt, "package_entries", {}).get("sfr")
    if entries is None or not len(entries.identifiers):
        raise ValueError("The DarcyWarp receipt has no accepted SFR reach records.")
    identifiers = tuple(entries.identifiers)
    records = tuple(entries.metadata)
    if len(records) != len(identifiers):
        raise ValueError("Native SFR metadata must identify every reach.")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Native SFR reach identifiers must be unique.")
    for record in records:
        if (
            not isinstance(record, Mapping)
            or record.get("channel_tracking_metadata_version") != 1
        ):
            raise ValueError(
                "Along-channel tracking requires native accepted SFR channel metadata version 1."
            )
    cells = np.asarray(entries.cells)
    rates = np.asarray(entries.rates, dtype=np.float64)
    if (
        cells.shape != (len(records),)
        or rates.shape != cells.shape
        or not np.issubdtype(cells.dtype, np.integer)
        or np.any(~np.isfinite(rates))
        or np.any(cells < -1)
    ):
        raise ValueError(
            "Native SFR exchange cells and rates do not match their reaches."
        )
    mapped = np.full(len(records), -1, dtype=np.int64)
    connected = cells >= 0
    mapped[connected] = _native_cell_ids(
        cells[connected], receipt, row_order, "sfr_cells"
    )
    if np.any(rates[~connected] != 0):
        raise ValueError("An unconnected native SFR reach cannot exchange groundwater.")
    return identifiers, records, mapped, rates


def _reach_key(record: Mapping) -> tuple[int, str, int]:
    return (
        int(record["package_index"]),
        str(record["network_id"]),
        int(record["reach_index"]),
    )


def darcywarp_channel_network(receipt: Any) -> ChannelNetwork:
    """Build channel connectivity from actual SFR reach and edge identities.

    :param receipt: Accepted DarcyWarp API2 receipt with channel metadata version 1.
    """
    identifiers, records, unused_cells, unused_rates = _records(receipt, "increasing_y")
    lookup = {_reach_key(record): index for index, record in enumerate(records)}
    if len(lookup) != len(records):
        raise ValueError("Native SFR reach identities are not unique.")
    origins, targets, edge_ids, kinds = [], [], [], []
    for index, record in enumerate(records):
        destinations = tuple(record["downstream_reaches"])
        connections = tuple(record["connection_indices"])
        connection_rates = tuple(record["connection_rates"])
        connection_kinds = tuple(record["connection_kinds"])
        if (
            len(
                {
                    len(destinations),
                    len(connections),
                    len(connection_rates),
                    len(connection_kinds),
                }
            )
            != 1
        ):
            raise ValueError("Native SFR outgoing edge metadata is inconsistent.")
        package, network, unused_reach = _reach_key(record)
        for destination, edge, kind in zip(
            destinations, connections, connection_kinds, strict=True
        ):
            key = (package, network, int(destination))
            if key not in lookup:
                raise ValueError("A native SFR edge targets an absent reach.")
            origins.append(index)
            targets.append(lookup[key])
            edge_ids.append(f"sfr:{package}:{network}:connection:{int(edge)}")
            kinds.append(str(kind))
    return ChannelNetwork(
        identifiers,
        [record["length"] for record in records],
        origins,
        targets,
        tuple(edge_ids),
        tuple(kinds),
    )


def _same_network(actual: ChannelNetwork, expected: ChannelNetwork) -> bool:
    return (
        actual.reach_ids == expected.reach_ids
        and actual.edge_ids == expected.edge_ids
        and actual.edge_kinds == expected.edge_kinds
        and np.array_equal(actual.lengths, expected.lengths)
        and np.array_equal(actual.edge_from, expected.edge_from)
        and np.array_equal(actual.edge_to, expected.edge_to)
    )


def darcywarp_channel_interval(
    network: ChannelNetwork,
    receipt: Any,
    *,
    start_time: float,
    time_unit_seconds: float,
    steady_duration: float | None = None,
    row_order: str = "increasing_y",
) -> ChannelFlowInterval:
    """Convert one accepted SFR endpoint to a chronological channel interval.

    Native lengths must be metres. ``time_unit_seconds`` explicitly converts
    native rates and transient dt; ``steady_duration`` is already in seconds.
    The physical wetted section area is independent of native numerical channel
    storage volume. Raw native metadata is retained separately for review.

    :param network: ChannelNetwork made from the same stable native reach topology.
    :param receipt: Accepted native water receipt, including actual SFR allocations.
    :param start_time: Physical interval start in seconds.
    :param time_unit_seconds: Positive seconds per native model time unit.
    :param steady_duration: Explicit held duration in seconds for a steady receipt.
    :param row_order: Physical row orientation used by groundwater cell identifiers.
    """
    identifiers, records, cells, native_rates = _records(receipt, row_order)
    candidate = darcywarp_channel_network(receipt)
    if not _same_network(network, candidate):
        raise ValueError(
            "The accepted SFR receipt has a different channel network or ordering."
        )
    unit = float(time_unit_seconds)
    start = float(start_time)
    if not np.isfinite(unit) or unit <= 0 or not np.isfinite(start):
        raise ValueError("time_unit_seconds must be positive and start_time finite.")
    if receipt.dt is None:
        if steady_duration is None:
            raise ValueError(
                "A steady SFR receipt requires steady_duration in seconds."
            )
        duration = float(steady_duration)
    else:
        if steady_duration is not None:
            raise ValueError(
                "steady_duration must be omitted for an accepted transient SFR receipt."
            )
        duration = float(receipt.dt) * unit
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError(
            "The SFR tracking interval duration must be finite and positive."
        )
    rates = {}
    for name in (
        "upstream_rate",
        "downstream_rate",
        "outlet_rate",
        "external_inflow_rate",
    ):
        rates[name] = (
            np.asarray([record[name] for record in records], dtype=np.float64) / unit
        )
    edge_rates = []
    exchanges = []
    for reach, (identifier, record) in enumerate(
        zip(identifiers, records, strict=True)
    ):
        edge_rates.extend(float(value) / unit for value in record["connection_rates"])
        if cells[reach] >= 0:
            exchanges.append(
                ChannelExchange(
                    reach,
                    identifier,
                    "groundwater",
                    -float(native_rates[reach]) / unit,
                    groundwater_cell=int(cells[reach]),
                    metadata=record,
                )
            )
        for key, kind, sign, captures in (
            ("rainfall_rate", "rainfall", 1.0, True),
            ("runoff_rate", "runoff", 1.0, True),
            ("evaporation_rate", "evaporation", -1.0, False),
        ):
            rate = float(record[key]) * sign / unit
            exchanges.append(
                ChannelExchange(
                    reach,
                    f"{identifier}:{kind}",
                    kind,
                    rate,
                    captures_markers=captures,
                )
            )
    packet = ChannelFlowInterval(
        start,
        start + duration,
        area=[record["wetted_area"] for record in records],
        **rates,
        edge_rate=edge_rates,
        exchanges=tuple(exchanges),
        active=[record["reach_status"] != 0 for record in records],
        metadata={
            "source": "DarcyWarp accepted SFR channel metadata version 1",
            "native_time_unit_seconds": unit,
            "native_reach_metadata": records,
            "outlet_identifiers": tuple(
                f"{identifier}:outlet" for identifier in identifiers
            ),
            "upstream_inflow_identifiers": tuple(
                f"{identifier}:upstream_inflow" for identifier in identifiers
            ),
            "area_definition": "physical wetted cross section at accepted midpoint depth",
            "temporal_reconstruction": "accepted endpoint depth and discharges held over the interval",
        },
    )
    # Validate the actual branch/diversion allocations at conversion, before a
    # tracker can mutate accepted marker state.
    packet.prepare(network)
    return packet


def darcywarp_channel_handoff_candidates(
    receipt: Any,
    groundwater_cell_indices: Any,
    *,
    time_unit_seconds: float,
    direction: str = "forward",
    row_order: str = "increasing_y",
) -> tuple[tuple[ChannelExchange, ...], ...]:
    """Label groundwater-to-channel continuations without choosing a contact.

    Use cells where ordinary groundwater markers stopped. Forward requires
    groundwater discharge into a reach; backward requires channel leakage
    into groundwater. Every eligible SFR reach is returned independently, with
    the same stable identifier used by the channel network. The user supplies
    an along-reach release distance and, in the reverse handoff, a physical
    groundwater release coordinate; the native mapping cannot determine either.

    :param receipt: Accepted native receipt during groundwater capture.
    :param groundwater_cell_indices: Flat groundwater tracker cell IDs.
    :param time_unit_seconds: Positive seconds per native model time unit.
    :param direction: Forward or backward groundwater tracking direction.
    :param row_order: Physical row orientation of the groundwater tracker.
    """
    identifiers, unused_records, unused_cells, unused_rates = _records(
        receipt, row_order
    )
    lookup = {identifier: index for index, identifier in enumerate(identifiers)}
    candidates = darcywarp_capture_candidates(
        receipt,
        groundwater_cell_indices,
        time_unit_seconds=time_unit_seconds,
        direction=direction,
        row_order=row_order,
    )
    result = []
    for entries in candidates:
        selected = []
        for entry in entries:
            if entry.package == "sfr":
                selected.append(
                    ChannelExchange(
                        lookup[entry.identifier],
                        entry.identifier,
                        "groundwater",
                        -entry.rate,
                        groundwater_cell=entry.cell,
                        metadata=entry.metadata,
                    )
                )
        result.append(tuple(selected))
    return tuple(result)
