"""Versioned in-memory transport exchange between independently installed packages.

Only explicit version-1 payloads are accepted. Their fields are reconstructed
through this package's own validated constructors; Python class identity is not
shared between DarcyWarp, FloodWarp and RichardsWarp installations.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

_SCHEMA = "hydraulic_transport"
_VERSION = 1
_FIELDS = {
    "structured_grid3d": (
        "nx",
        "ny",
        "nz",
        "x_faces",
        "y_faces",
        "z_faces",
        "active",
    ),
    "flow_interval": (
        "start_time",
        "end_time",
        "water_volume_start",
        "water_volume_end",
        "qx_volume",
        "qy_volume",
        "qz_volume",
        "dispersion",
        "inflow_concentrations",
        "dispersion_boundaries",
        "injection_volume",
        "injection_concentration",
        "extraction_volume",
        "evaporation_volume",
        "mass_loading",
        "absolute_face_volumes",
        "label",
    ),
    "exchange_links": (
        "first_domain",
        "first_cells",
        "second_domain",
        "second_cells",
        "volumes",
        "absolute_volumes",
        "label",
    ),
}


def _owned(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, Mapping):
        return {name: _owned(item) for name, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_owned(item) for item in value)
    if isinstance(value, list):
        return [_owned(item) for item in value]
    return value


def export_transport_payload(value: Any, kind: str) -> dict[str, Any]:
    """Return independent array data for one declared transport object.

    :param value: Object implementing the declared field set.
    :param kind: Explicit supported geometry, interval or exchange kind.
    """
    if kind not in _FIELDS:
        raise ValueError("Unknown transport payload kind.")
    return {
        "schema": _SCHEMA,
        "version": _VERSION,
        "kind": kind,
        "fields": {name: _owned(getattr(value, name)) for name in _FIELDS[kind]},
    }


def _read(value: Any, kind: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        payload = value
    else:
        exporter = getattr(value, "transport_payload", None)
        if not callable(exporter):
            raise TypeError(
                "Expected a native transport object or an explicit transport payload."
            )
        payload = exporter()
    if not isinstance(payload, Mapping) or set(payload) != {
        "schema",
        "version",
        "kind",
        "fields",
    }:
        raise ValueError("Malformed transport interchange envelope.")
    if (
        payload["schema"] != _SCHEMA
        or type(payload["version"]) is not int
        or payload["version"] != _VERSION
    ):
        raise ValueError(
            "Transport interchange requires hydraulic_transport schema version 1."
        )
    if payload["kind"] != kind:
        raise ValueError(f"Expected transport payload kind {kind}.")
    fields = payload["fields"]
    if not isinstance(fields, Mapping) or set(fields) != set(_FIELDS[kind]):
        raise ValueError("Transport payload fields do not match the declared schema.")
    return {name: _owned(fields[name]) for name in _FIELDS[kind]}


def import_transport_grid(value: Any) -> Any:
    """Read native physical grid data without depending on its producer package.

    :param value: Local grid, compatible native grid, or explicit versioned payload.
    """
    from .mesh.structured3d import StructuredGrid3D

    if isinstance(value, StructuredGrid3D):
        return value
    return StructuredGrid3D(**_read(value, "structured_grid3d"))


def import_flow_interval(value: Any) -> Any:
    """Reconstruct accepted water and solute forcing in the local package.

    Water balance and tensor/geometry checks remain the solver's normal
    preparation gates. Interchange neither modifies transfers nor creates sources.

    :param value: Local interval, compatible native interval, or versioned payload.
    """
    from .transport.flow import FlowInterval

    if isinstance(value, FlowInterval):
        return value
    return FlowInterval(**_read(value, "flow_interval"))


def import_exchange_links(value: Any) -> Any:
    """Reconstruct a shared exchange receipt in the local coupled solver.

    :param value: Local links, compatible native links, or versioned payload.
    """
    from .transport.coupled import ExchangeLinks

    if isinstance(value, ExchangeLinks):
        return value
    return ExchangeLinks(**_read(value, "exchange_links"))
