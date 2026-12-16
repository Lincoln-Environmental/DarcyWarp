# SPDX-License-Identifier: AGPL-3.0-or-later
"""Owned, opt-in accepted water transfers for particle and transport coupling.

Receipts contain the accepted finite-volume equation, not velocities inferred
from plotted heads. Rates use the model's length and time units. A confined
storage coefficient is deliberately not presented as effective porosity.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType
from uuid import uuid4

import numpy as np

from DARCY_WARP_PACKAGE.solvers.accepted_npf_state import RetainedStateIdentifier

SOURCE_REVISION = "84114daa18ab2c2bb8509b715c4d49e29f5fa913"


@dataclass(frozen=True, eq=False)
class WaterSourceRates:
    """Separate nonnegative incoming and outgoing volumetric cell rates."""

    injection_rate: np.ndarray
    extraction_rate: np.ndarray


@dataclass(frozen=True, eq=False)
class WaterPackageEntries:
    """Applied package exchanges, preserving each entry and its source identity.

    Cells are flat native indices; -1 denotes an unconnected SFR reach. Rates
    are signed into groundwater. Metadata describes accepted exchange and
    channel geometry; it does not invent along-channel particle paths.
    """

    cells: np.ndarray
    rates: np.ndarray
    identifiers: tuple
    metadata: tuple = ()


@dataclass(frozen=True, eq=False)
class AcceptedWaterReceipt:
    """One accepted equation in native cell and face ordering.

    ``qx_rate``, ``qy_rate`` and ``qz_rate`` are positive toward increasing
    array indices. Three-dimensional layers are top first, so positive qz is
    downward. Face arrays include zero exterior slots; CHD and head-dependent
    boundaries are explicit cell exchanges. In two dimensions qz and vertical
    interfaces are None. Confined 2D requires consumer-supplied thickness;
    unconfined 2D supplies its physical saturated thickness directly.

    ``storage_uptake_rate`` is positive into hydraulic storage. This is a
    distinct term from both external extraction and mobile pore-water volume.
    ``cell_residual_rate = injection - extraction - divergence - storage``.
    For steady receipts dt is None and head_start equals head_end. For backward
    Euler, endpoint rates multiplied by dt are the accepted discrete transfers.
    Returned arrays are read-only copies, independent of subsequent solves.
    """

    api_version: int
    source_revision: str
    dimension: int
    shape: tuple
    dx: float | np.ndarray
    dy: float | np.ndarray
    z_interfaces: np.ndarray | None
    active: np.ndarray
    prescribed: np.ndarray
    head_start: np.ndarray
    head_end: np.ndarray
    dt: float | None
    qx_rate: np.ndarray
    qy_rate: np.ndarray
    qz_rate: np.ndarray | None
    injection_rate: np.ndarray
    extraction_rate: np.ndarray
    storage_uptake_rate: np.ndarray
    cell_residual_rate: np.ndarray
    source_components: object
    cell_type: np.ndarray
    cell_bottom: np.ndarray | None
    cell_top: np.ndarray | None
    saturated_thickness_start: np.ndarray | None
    saturated_thickness_end: np.ndarray | None
    hydraulic_thickness_start: np.ndarray | None
    hydraulic_thickness_end: np.ndarray | None
    pass_through: np.ndarray
    link_from_cell: np.ndarray
    link_to_cell: np.ndarray
    link_rate: np.ndarray
    package_entries: object


def _readonly(value):
    result = np.array(value, copy=True, order="C")
    result.setflags(write=False)
    return result


def _freeze_metadata(value):
    if isinstance(value, np.ndarray):
        return _readonly(value)
    if isinstance(value, Mapping):
        return MappingProxyType(
            {name: _freeze_metadata(item) for name, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_metadata(item) for item in value)
    return value


def _copy_package_entries(entries):
    return WaterPackageEntries(
        cells=_readonly(entries.cells),
        rates=_readonly(entries.rates),
        identifiers=tuple(entries.identifiers),
        metadata=_freeze_metadata(entries.metadata),
    )


def _copy_receipt(receipt):
    values = {}
    for item in fields(receipt):
        value = getattr(receipt, item.name)
        if isinstance(value, np.ndarray):
            value = _readonly(value)
        elif item.name == "source_components":
            value = MappingProxyType(
                {
                    name: WaterSourceRates(
                        _readonly(component.injection_rate),
                        _readonly(component.extraction_rate),
                    )
                    for name, component in value.items()
                }
            )
        elif item.name == "package_entries":
            value = MappingProxyType(
                {
                    name: _copy_package_entries(entries)
                    for name, entries in value.items()
                }
            )
        values[item.name] = value
    return AcceptedWaterReceipt(**values)


def enable_water_receipts(*, model, enabled=True):
    """Enable accepted-equation recording without changing a solver backend."""
    if not isinstance(enabled, (bool, np.bool_)):
        raise TypeError("enabled must be Boolean")
    model._record_water_receipts = bool(enabled)
    if not hasattr(model, "_accepted_water_receipts"):
        model._accepted_water_receipts = {}


def accepted_water_receipt(*, model, head, info):
    """Verify ownership and accepted heads before returning an independent copy."""
    if not isinstance(info, dict) or not info.get("converged", False):
        raise RuntimeError("Water receipts require an accepted, converged solve")
    identifier = info.get("water_receipt_id")
    receipt = getattr(model, "_accepted_water_receipts", {}).get(identifier)
    if receipt is None:
        raise RuntimeError("No accepted water receipt belongs to this model and solve")
    if not np.array_equal(np.asarray(head), receipt.head_end):
        raise ValueError("head does not match the accepted water receipt")
    if receipt.dt is not None and info.get("dt", receipt.dt) != receipt.dt:
        raise ValueError("dt does not match the accepted water receipt")
    return _copy_receipt(receipt)


def _signed_component(rate):
    value = np.asarray(rate, dtype=np.float64)
    return WaterSourceRates(np.maximum(value, 0.0), np.maximum(-value, 0.0))


def _well_component(*, entries, shape, factor=1.0):
    incoming = np.zeros(shape, dtype=np.float64)
    outgoing = np.zeros(shape, dtype=np.float64)
    if entries is not None:
        values = np.asarray(entries.rates, dtype=np.float64) * factor
        indices = tuple(np.asarray(entries.cells).T)
        np.add.at(incoming, indices, np.maximum(values, 0.0))
        np.add.at(outgoing, indices, np.maximum(-values, 0.0))
    return WaterSourceRates(incoming, outgoing)


def entry_source_rates(*, entries, shape):
    """Accumulate entry signs independently, including opposing same-cell flows."""
    incoming = np.zeros(shape, dtype=np.float64)
    outgoing = np.zeros(shape, dtype=np.float64)
    selected = np.asarray(entries.cells) >= 0
    cells = np.asarray(entries.cells)[selected]
    rates = np.asarray(entries.rates)[selected]
    np.add.at(incoming.ravel(), cells, np.maximum(rates, 0.0))
    np.add.at(outgoing.ravel(), cells, np.maximum(-rates, 0.0))
    return WaterSourceRates(incoming, outgoing)


def _dense_entries(*, name, rate, selected=None):
    values = np.asarray(rate, dtype=np.float64)
    cells = np.flatnonzero(values if selected is None else selected)
    return WaterPackageEntries(
        cells=cells,
        rates=values.ravel()[cells].copy(),
        identifiers=tuple(f"{name}:cell:{int(cell)}" for cell in cells),
    )


def sfr_package_entries(*, packages, results, active, prescribed, timestep=None):
    """Freeze actual per-reach groundwater exchange and accepted channel metadata."""
    from DARCY_WARP_PACKAGE.physics.sfr import _tabular_geometry

    cells = []
    rates = []
    identifiers = []
    metadata = []
    for package_index, (package, result) in enumerate(
        zip(packages, results, strict=True)
    ):
        network = package.network
        mapped = network.groundwater_mapping(active=active, fixed=prescribed)
        exchange = np.asarray(result.exchange, dtype=np.float64)
        if exchange.shape != mapped.shape:
            raise ValueError("Accepted SFR exchange does not match its reach network")
        connection_rates = np.asarray(result.connection_flows, dtype=np.float64)
        if connection_rates.shape != network.connection_sources.shape:
            raise ValueError("Accepted SFR allocations do not match their network")
        for reach_index, base_reach in enumerate(network.reaches):
            reach = package.hydraulic_reach(index=reach_index)
            cell = int(mapped[reach_index])
            cells.append(cell)
            rates.append(-float(exchange[reach_index]) if cell >= 0 else 0.0)
            identifiers.append(
                f"sfr:{package_index}:{network.fingerprint}:reach:{reach_index}"
            )
            outgoing = np.flatnonzero(network.connection_sources == reach_index)
            downstream = network.connection_targets[outgoing]
            depth = float(result.depth[reach_index])
            wetted_area = float(reach.width) * max(depth, 0.0)
            if reach.cross_section:
                _unused_width, section_areas, _unused_perimeter = _tabular_geometry(
                    depth=max(depth, 0.0), table=reach.cross_section
                )
                wetted_area = float(np.sum(section_areas, dtype=np.float64))
            connection_kinds = []
            for edge in outgoing:
                kind = "ordinary"
                if not network.ordinary_edges[edge]:
                    target = int(network.connection_targets[edge])
                    for source, destination, priority in network.diversions:
                        if source == reach_index and destination == target:
                            kind = f"diversion:{priority.lower()}"
                            break
                connection_kinds.append(kind)
            metadata.append(
                {
                    "package_index": package_index,
                    "network_id": network.fingerprint,
                    "reach_index": reach_index,
                    "groundwater_cell": base_reach.cell,
                    "length": float(reach.length),
                    "width": float(reach.width),
                    "bed_top": float(reach.bed_top),
                    "bed_thickness": float(reach.bed_thickness),
                    "bed_k": float(reach.bed_k),
                    "slope": float(reach.slope),
                    "manning_n": float(reach.manning_n),
                    "cross_section": reach.cross_section,
                    "downstream_reaches": tuple(int(value) for value in downstream),
                    "channel_tracking_metadata_version": 1,
                    "connection_indices": tuple(int(value) for value in outgoing),
                    "connection_rates": tuple(
                        float(connection_rates[value]) for value in outgoing
                    ),
                    "connection_kinds": tuple(connection_kinds),
                    "reach_status": int(package.reach_status[reach_index]),
                    "wetted_area": wetted_area,
                    "stage": float(result.stage[reach_index]),
                    "depth": depth,
                    "upstream_rate": float(result.upstream[reach_index]),
                    "downstream_rate": float(result.outflow[reach_index]),
                    "outlet_rate": float(result.outlet[reach_index]),
                    "external_inflow_rate": (
                        float(package.inflow[reach_index])
                        if package.reach_status[reach_index] != 0
                        else 0.0
                    ),
                    "rainfall_rate": float(result.rainfall[reach_index]),
                    "runoff_rate": float(result.runoff[reach_index]),
                    "evaporation_rate": float(result.evaporation[reach_index]),
                    "storage_volume": float(result.storage_volume[reach_index]),
                    "channel_storage_rate": float(result.storage[reach_index]),
                    "channel_balance_residual_rate": float(
                        result.kinematic_residual[reach_index]
                    ),
                    "courant": float(result.courant[reach_index]),
                    "routing_timestep": (
                        timestep if package.storage_weight is not None else None
                    ),
                    "routing_storage_weight": package.storage_weight,
                }
            )
    return WaterPackageEntries(
        cells=np.asarray(cells, dtype=np.int64),
        rates=np.asarray(rates, dtype=np.float64),
        identifiers=tuple(identifiers),
        metadata=tuple(metadata),
    )


def _well_entries_3d(*, model, history_sources=None, index=None):
    entries = model._wel_entries
    factor = 1.0
    if history_sources is not None:
        if history_sources.wells is None:
            entries = history_sources.built_well_entries
            factor = float(history_sources.factors[index])
        else:
            entries = history_sources.wells_at(index)
    if entries is None:
        return {}
    cells = np.ravel_multi_index(tuple(entries.cells.T), model.shape)
    return {
        "wel": WaterPackageEntries(
            cells=cells,
            rates=np.asarray(entries.rates) * factor,
            identifiers=tuple(f"wel:{item}" for item in range(len(cells))),
        )
    }


def _source_components_3d(
    *, model, active, prescribed, history_sources=None, index=None
):
    shape = active.shape
    raw = model._volumetric_source
    recharge = model._recharge_rate
    entries = model._wel_entries
    factor = recharge_factor = well_factor = 1.0
    if history_sources is not None:
        factor = float(history_sources.factors[index])
        raw = history_sources.volumetric
        if history_sources.rates is None:
            recharge = history_sources.built_recharge
            recharge_factor = factor
        else:
            recharge = history_sources.rate_at(index)
        if history_sources.wells is None:
            entries = history_sources.built_well_entries
            well_factor = factor
        else:
            entries = history_sources.wells_at(index)
    volumetric = np.zeros(shape, dtype=np.float64)
    if raw is not None:
        volumetric[active] = np.asarray(raw, dtype=np.float64)[active] * factor
    recharge_volume = model._assemble_source(
        rhs=None,
        R_field=None if recharge is None else np.asarray(recharge) * recharge_factor,
        entries=None,
        active=active,
        fixed=prescribed,
        dtype=np.float64,
    )
    return {
        "volumetric": _signed_component(volumetric),
        "recharge": _signed_component(recharge_volume),
        "wel": _well_component(entries=entries, shape=shape, factor=well_factor),
    }


def _geometry_3d(*, model, options):
    if model._session is None:
        raise RuntimeError(
            "Build the groundwater model before recording water receipts"
        )
    session = model._session
    if session.z_interfaces is not None:
        return _readonly(session.z_interfaces)
    if model.formulation != "mf6_6_6_2_npf" and options.get("unconfined", False):
        bottom = np.asarray(options.get("zbot_field"), dtype=np.float64)
        if bottom.shape != model.shape:
            raise ValueError(
                "Legacy unconfined receipts require the model's zbot_field"
            )
        supplied_top = options.get("ztop_field")
        top = (
            bottom + model.dz
            if supplied_top is None
            else np.asarray(supplied_top, dtype=np.float64)
        )
        if top.shape != model.shape:
            raise ValueError("ztop_field must match the native groundwater grid")
        return _readonly(np.concatenate((top[:1], bottom), axis=0))
    top_option = options.get("top_elevation")
    top = 0.0 if top_option is None else float(top_option)
    interfaces = top - np.arange(model.nz + 1, dtype=np.float64) * model.dz
    return _readonly(
        np.broadcast_to(interfaces[:, None, None], (model.nz + 1, model.ny, model.nx))
    )


def prepare_water_receipt_3d(*, model, options, history_sources=None, index=None):
    """Freeze model inputs; nonlinear transfers come from native accepted buffers."""
    if not getattr(model, "_record_water_receipts", False):
        return None
    z = _geometry_3d(model=model, options=options)
    session = model._session
    active = np.asarray(session.active) != 0
    prescribed = active & (np.asarray(session.bc_mask) != 0)
    unconfined = bool(options.get("unconfined", False))
    types = options.get("npf_cell_type")
    if types is None or model.formulation != "mf6_6_6_2_npf":
        types = int(unconfined)
    cell_type = np.broadcast_to(np.asarray(types, dtype=np.int32), model.shape).copy()
    transient = bool(options.get("transient", False))
    previous = None
    storage = np.zeros(model.shape, dtype=np.float64)
    dt = None
    if transient:
        dt = float(options.get("dt", np.nan))
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("Transient water receipts require a positive dt")
        value = options.get("head_prev")
        if value is None:
            value = options.get("initial_head", session.initial_head)
        if value is not None:
            previous = np.array(value, dtype=np.float64, copy=True)
            if previous.shape != model.shape:
                raise ValueError("Previous heads must match the groundwater grid")
            previous[~active] = 0.0
    physical_previous = None if previous is None else previous.copy()
    if model.formulation != "mf6_6_6_2_npf" and not unconfined:
        from DARCY_WARP_PACKAGE.solvers_3d import _prepare_7point_transient_terms

        _unused, storage, previous, _unused_dt = _prepare_7point_transient_terms(
            rhs=np.zeros(model.shape),
            storage_diag=options.get("storage_diag"),
            active=active,
            bc_mask=prescribed,
            bc_values=session.bc_values,
            transient=transient,
            storage_coeff=options.get("storage_coeff"),
            dt=dt,
            head_prev=options.get("head_prev"),
            initial_head=options.get("initial_head", session.initial_head),
            dx=model.dx,
            dy=model.dy,
            dz=model.dz,
            dtype=session.face_dtype,
        )
    packages = {}
    for name in ("drn", "riv", "reducing_wel", "evt"):
        entries = getattr(session, name + "_entries", None)
        dense = getattr(session, name + "_conductance", None)
        if entries is not None:
            cells = entries.cells if name == "evt" else entries.flat_cells
            packages[name] = np.array(cells, dtype=np.int64, copy=True)
        elif dense is not None:
            packages[name] = None
    links = session.vertical_links
    link_from = (
        np.empty(0, dtype=np.int64)
        if links is None
        else np.array(links[0], dtype=np.int64, copy=True)
    )
    link_to = (
        np.empty(0, dtype=np.int64)
        if links is None
        else np.array(links[1], dtype=np.int64, copy=True)
    )
    pass_through = (
        np.zeros(model.shape, dtype=bool)
        if session.pass_through is None
        else np.array(session.pass_through, dtype=bool, copy=True)
    )
    return {
        "dimension": 3,
        "shape": model.shape,
        "dx": model.dx,
        "dy": model.dy,
        "z_interfaces": z,
        "cell_bottom": np.array(z[1:], copy=True),
        "cell_top": np.array(z[:-1], copy=True),
        "cell_type": cell_type,
        "active": active.copy(),
        "prescribed": prescribed.copy(),
        "head_start": previous if physical_previous is None else physical_previous,
        "equation_head_start": previous,
        "dt": dt,
        "faces": tuple(
            np.array(value, dtype=np.float64, copy=True) for value in session.faces
        ),
        "storage_diag": np.asarray(storage, dtype=np.float64),
        "extra_storage_diag": options.get("storage_diag"),
        "components": _source_components_3d(
            model=model,
            active=active,
            prescribed=prescribed,
            history_sources=history_sources,
            index=index,
        ),
        "package_entries": _well_entries_3d(
            model=model, history_sources=history_sources, index=index
        ),
        "ghb_conductance": None
        if session.ghb_conductance is None
        else np.array(session.ghb_conductance, copy=True),
        "ghb_head": None
        if session.ghb_head is None
        else np.array(session.ghb_head, copy=True),
        "packages": packages,
        "sfr_packages": tuple(session.sfr_packages),
        "pass_through": pass_through,
        "link_from_cell": link_from,
        "link_to_cell": link_to,
        "formulation": model.formulation,
        "unconfined": unconfined,
    }


def prepare_water_receipt_2d(*, model, options):
    """Delegate 2D steady, nonlinear and chronological-history preparation."""
    from DARCY_WARP_PACKAGE.transport_receipts_2d import prepare_2d_receipt

    return prepare_2d_receipt(model=model, options=options)


def _face_rates(*, context, head):
    shape = context["shape"]
    if context["dimension"] == 2:
        from DARCY_WARP_PACKAGE.physics.budgets_2d import confined_face_fields

        _unused_x, _unused_y, interior_x, interior_y = confined_face_fields(
            T_field=context["transmissivity"], head=head, active=context["active"]
        )
        qx = np.zeros((shape[0], shape[1] + 1), dtype=np.float64)
        qy = np.zeros((shape[0] + 1, shape[1]), dtype=np.float64)
        qx[:, 1:-1] = interior_x
        qy[1:-1] = interior_y
        return qx, qy, None
    qx = np.zeros((shape[0], shape[1], shape[2] + 1), dtype=np.float64)
    qy = np.zeros((shape[0], shape[1] + 1, shape[2]), dtype=np.float64)
    qz = np.zeros((shape[0] + 1, shape[1], shape[2]), dtype=np.float64)
    for axis, conductance, target in (
        (2, context["faces"][0], qx),
        (1, context["faces"][2], qy),
        (0, context["faces"][4], qz),
    ):
        left = [slice(None)] * 3
        right = [slice(None)] * 3
        interior = [slice(None)] * 3
        left[axis], right[axis], interior[axis] = (
            slice(None, -1),
            slice(1, None),
            slice(1, -1),
        )
        left, right, interior = tuple(left), tuple(right), tuple(interior)
        coefficient = conductance[left]
        difference = np.zeros_like(coefficient)
        np.subtract(head[left], head[right], out=difference, where=coefficient > 0.0)
        target[interior] = coefficient * difference
    return qx, qy, qz


def _npf_accepted_physics(*, model, context, head, info):
    from DARCY_WARP_PACKAGE.solvers.accepted_npf_state import retained_state_identifier

    token = info.get("accepted_state", {})
    identifier = retained_state_identifier(token=token)
    state = getattr(model._session, "_accepted_equations", {}).get(identifier)
    if state is None or "q" not in state.fields:
        return None
    if not np.array_equal(np.asarray(head), state.head.numpy().reshape(state.shape)):
        raise ValueError("Heads do not match the owned accepted NPF transfers")
    if state.dt != context["dt"]:
        raise ValueError("Duration does not match the owned accepted NPF transfers")
    shape = context["shape"]
    qx = np.zeros((shape[0], shape[1], shape[2] + 1), dtype=np.float64)
    qy = np.zeros((shape[0], shape[1] + 1, shape[2]), dtype=np.float64)
    qz = np.zeros((shape[0] + 1, shape[1], shape[2]), dtype=np.float64)
    right = state.fields["right"].numpy()
    flux = state.fields["q"].numpy()
    link_from = []
    link_to = []
    link_rates = []
    for axis, stride, target in (
        (0, 1, qx),
        (1, shape[2], qy),
        (2, shape[1] * shape[2], qz),
    ):
        owners = np.flatnonzero(right[:, axis] >= 0)
        neighbours = right[owners, axis]
        local = neighbours == owners + stride
        selected = owners[local]
        coordinates = list(np.unravel_index(selected, shape))
        coordinates[2 - axis] = coordinates[2 - axis] + 1
        target[tuple(coordinates)] = flux[selected, axis]
        if np.any(~local):
            if axis != 2:
                raise RuntimeError(
                    "Native NPF returned an unexpected nonlocal horizontal connection"
                )
            link_from.extend(owners[~local])
            link_to.extend(neighbours[~local])
            link_rates.extend(flux[owners[~local], axis])
    previous = (
        np.array(head, copy=True)
        if state.dt is None
        else state.fields["storage_previous"].numpy().reshape(shape).copy()
    )
    bottom = state.fields["bottom"].numpy().reshape(shape)
    thickness = state.fields["thickness"].numpy().reshape(shape)
    types = state.fields["types"].numpy().reshape(shape).copy()
    physical_start = (
        state.fields["physical_thickness_start"].numpy().reshape(shape).copy()
    )
    hydraulic_start = (
        state.fields["hydraulic_thickness_start"].numpy().reshape(shape).copy()
    )
    if state.dt is not None and context["head_start"] is not None:
        # Native STO overwrites prescribed previous heads with the new CHD
        # values. Physical moving geometry retains their true accepted start.
        fixed = context["prescribed"]
        previous[fixed] = context["head_start"][fixed]
        physical_start[fixed] = np.where(
            types[fixed] == 0,
            thickness[fixed],
            np.clip(previous[fixed] - bottom[fixed], 0.0, thickness[fixed]),
        )
        from DARCY_WARP_PACKAGE.validation.npf662_reference import (
            quadratic_saturation_derivative,
        )

        saturation, _derivative = quadratic_saturation_derivative(
            head=previous, bottom=bottom, thickness=thickness, cell_type=types
        )
        hydraulic_start[fixed] = thickness[fixed] * saturation[fixed]
    return {
        "qx_rate": qx,
        "qy_rate": qy,
        "qz_rate": qz,
        "storage_rate": state.fields["storage_rate"].numpy().reshape(shape).copy(),
        "head_start": previous,
        "cell_bottom": bottom.copy(),
        "cell_top": bottom + thickness,
        "cell_type": types,
        "saturated_thickness_start": physical_start,
        "saturated_thickness_end": state.fields["physical_thickness_end"]
        .numpy()
        .reshape(shape)
        .copy(),
        "hydraulic_thickness_start": hydraulic_start,
        "hydraulic_thickness_end": state.fields["hydraulic_thickness_end"]
        .numpy()
        .reshape(shape)
        .copy(),
        "link_from_cell": np.asarray(link_from, dtype=np.int64),
        "link_to_cell": np.asarray(link_to, dtype=np.int64),
        "link_rate": np.asarray(link_rates, dtype=np.float64),
    }


def _legacy_accepted_physics(*, context, head):
    """Use the actual final Picard acceptance faces and its storage diagonal."""
    accepted = np.asarray(head, dtype=np.float64)
    active = context["active"]
    captured = context.get("accepted_physics") or {}
    if context["unconfined"] and not captured:
        raise RuntimeError(
            "Accepted unconfined backend did not retain its physical equation"
        )
    storage_previous = captured.get("head_start")
    if storage_previous is None:
        storage_previous = context.get("equation_head_start", context["head_start"])
    previous = context["head_start"]
    if previous is None:
        previous = accepted.copy() if storage_previous is None else storage_previous
    bottom = np.array(captured.get("cell_bottom", context["cell_bottom"]), copy=True)
    top = np.array(captured.get("cell_top", context["cell_top"]), copy=True)
    full = np.maximum(top - bottom, 0.0)
    cell_type = context["cell_type"]
    if context["unconfined"]:
        floor = captured["minimum_hydraulic_thickness"]
        physical_start = np.clip(previous - bottom, 0.0, full)
        physical_end = np.array(captured["saturated_thickness_end"], copy=True)
        hydraulic_start = np.clip(previous - bottom, floor, np.maximum(full, floor))
        hydraulic_end = np.array(captured["hydraulic_thickness_end"], copy=True)
    else:
        physical_start = full.copy()
        physical_end = full.copy()
        hydraulic_start = full.copy()
        hydraulic_end = full.copy()
    for value in (physical_start, physical_end, hydraulic_start, hydraulic_end):
        value[~active] = 0.0
    diagonal = captured.get("storage_diag", context["storage_diag"])
    storage = np.zeros_like(accepted)
    if diagonal is not None:
        storage = np.asarray(diagonal) * (
            accepted if storage_previous is None else accepted - storage_previous
        )
        extra = context.get("extra_storage_diag")
        if extra is not None and storage_previous is not None:
            storage += np.where(
                active & ~context["prescribed"],
                np.asarray(extra) * storage_previous,
                0.0,
            )
    qx, qy, qz = _face_rates(context=context, head=accepted)
    return {
        "qx_rate": qx,
        "qy_rate": qy,
        "qz_rate": qz,
        "storage_rate": storage,
        "head_start": np.array(previous, copy=True),
        "cell_bottom": bottom,
        "cell_top": top,
        "cell_type": cell_type.copy(),
        "saturated_thickness_start": physical_start,
        "saturated_thickness_end": physical_end,
        "hydraulic_thickness_start": hydraulic_start,
        "hydraulic_thickness_end": hydraulic_end,
        "link_from_cell": np.empty(0, dtype=np.int64),
        "link_to_cell": np.empty(0, dtype=np.int64),
        "link_rate": np.empty(0, dtype=np.float64),
    }


def _accepted_3d_physics(*, model, context, head, info):
    physics = None
    if context["formulation"] == "mf6_6_6_2_npf":
        physics = _npf_accepted_physics(
            model=model, context=context, head=head, info=info
        )
        if physics is None and (
            context["unconfined"]
            or context["link_from_cell"].size
            or context["dt"] is not None
        ):
            raise RuntimeError(
                "The accepted NPF equation did not retain its authoritative water transfers"
            )
    if physics is None:
        physics = _legacy_accepted_physics(context=context, head=head)
    components = dict(context["components"])
    entries = dict(context["package_entries"])
    shape = context["shape"]
    for name in ("volumetric", "recharge"):
        component = components[name]
        entries[name] = _dense_entries(
            name=name, rate=component.injection_rate - component.extraction_rate
        )
    ghb_c = context["ghb_conductance"]
    if ghb_c is not None:
        rate = ghb_c * (context["ghb_head"] - np.asarray(head))
        components["ghb"] = _signed_component(rate)
        entries["ghb"] = _dense_entries(name="ghb", rate=rate, selected=ghb_c > 0.0)
    for name, indices in context["packages"].items():
        if indices is None:
            rates = -model._verify_accepted_state(head=head, info=info, package=name)
            components[name] = _signed_component(rates)
            entries[name] = _dense_entries(name=name, rate=rates)
        else:
            rates = -model.accepted_boundary_entry_rates(
                package=name, head=head, info=info
            )
            entries[name] = WaterPackageEntries(
                cells=indices.copy(),
                rates=rates.copy(),
                identifiers=tuple(f"{name}:{item}" for item in range(len(indices))),
            )
            components[name] = entry_source_rates(entries=entries[name], shape=shape)
    if context["sfr_packages"]:
        results = info.get("sfr_results")
        if results is None:
            raise RuntimeError(
                "Accepted SFR reach output is required for water receipts"
            )
        entries["sfr"] = sfr_package_entries(
            packages=context["sfr_packages"],
            results=results,
            active=context["active"],
            prescribed=context["prescribed"],
            timestep=context["dt"],
        )
        components["sfr"] = entry_source_rates(entries=entries["sfr"], shape=shape)
    physics["source_components"] = components
    physics["package_entries"] = entries
    return physics


def attach_water_receipt(*, model, context, head, info):
    """Retain accepted production transfers before current model inputs change."""
    if context is None or not info.get("converged", False):
        return
    accepted = np.array(head, dtype=np.float64, copy=True)
    active, prescribed = context["active"], context["prescribed"]
    if accepted.shape != context["shape"] or np.any(~np.isfinite(accepted[active])):
        raise ValueError("Accepted heads must be finite on active cells")
    accepted[~active] = 0.0
    if context["dimension"] == 2:
        from DARCY_WARP_PACKAGE.transport_receipts_2d import accepted_2d_physics

        physics = accepted_2d_physics(
            model=model, context=context, head=head, info=info
        )
    else:
        physics = _accepted_3d_physics(
            model=model, context=context, head=head, info=info
        )
    qx, qy, qz = physics["qx_rate"], physics["qy_rate"], physics["qz_rate"]
    link_from = physics.get("link_from_cell", np.empty(0, dtype=np.int64))
    link_to = physics.get("link_to_cell", np.empty(0, dtype=np.int64))
    link_rate = physics.get("link_rate", np.empty(0, dtype=np.float64))
    divergence = np.diff(qx, axis=-1) + np.diff(qy, axis=-2)
    if qz is not None:
        divergence += np.diff(qz, axis=0)
    np.add.at(divergence.ravel(), link_from, link_rate)
    np.add.at(divergence.ravel(), link_to, -link_rate)
    storage = physics["storage_rate"]
    components = dict(physics["source_components"])
    entries = dict(physics["package_entries"])
    incoming = np.zeros_like(accepted)
    outgoing = np.zeros_like(accepted)
    for component in components.values():
        incoming += component.injection_rate
        outgoing += component.extraction_rate
    chd = np.where(prescribed, divergence + storage - incoming + outgoing, 0.0)
    components["chd"] = _signed_component(chd)
    entries["chd"] = _dense_entries(name="chd", rate=chd, selected=prescribed)
    incoming += components["chd"].injection_rate
    outgoing += components["chd"].extraction_rate
    residual = incoming - outgoing - divergence - storage
    arrays = (qx, qy, incoming, outgoing, storage, residual, link_rate)
    if qz is not None:
        arrays += (qz,)
    if any(np.any(~np.isfinite(value)) for value in arrays):
        raise ValueError("Accepted water receipt contains nonfinite transfers")
    receipt = AcceptedWaterReceipt(
        api_version=2,
        source_revision=SOURCE_REVISION,
        dimension=context["dimension"],
        shape=context["shape"],
        dx=context["dx"],
        dy=context["dy"],
        z_interfaces=context["z_interfaces"],
        active=active,
        prescribed=prescribed,
        head_start=physics["head_start"],
        head_end=np.array(head, copy=True),
        dt=context["dt"],
        qx_rate=qx,
        qy_rate=qy,
        qz_rate=qz,
        injection_rate=incoming,
        extraction_rate=outgoing,
        storage_uptake_rate=storage,
        cell_residual_rate=residual,
        source_components=components,
        cell_type=physics["cell_type"],
        cell_bottom=physics["cell_bottom"],
        cell_top=physics["cell_top"],
        saturated_thickness_start=physics["saturated_thickness_start"],
        saturated_thickness_end=physics["saturated_thickness_end"],
        hydraulic_thickness_start=physics["hydraulic_thickness_start"],
        hydraulic_thickness_end=physics["hydraulic_thickness_end"],
        pass_through=context.get(
            "pass_through", np.zeros(context["shape"], dtype=bool)
        ),
        link_from_cell=link_from,
        link_to_cell=link_to,
        link_rate=link_rate,
        package_entries=entries,
    )
    identifier = uuid4().hex
    model._accepted_water_receipts[identifier] = _copy_receipt(receipt)
    info["water_receipt_id"] = RetainedStateIdentifier(
        identifier, owner=model, attribute="_accepted_water_receipts"
    )


def attach_history_water_receipts(
    *, model, context, sources, times, initial, heads, periods, ss, stream_steps=None
):
    """Freeze only accepted history periods before built forcing is restored."""
    if context is None:
        return
    for index, info in enumerate(periods):
        if not info.get("converged", False):
            break
        step = dict(context)
        step["dt"] = float(times[index])
        first = initial if context["head_start"] is None else context["head_start"]
        step["head_start"] = np.array(
            first if index == 0 else heads[index - 1], dtype=np.float64, copy=True
        )
        step["head_start"][~context["active"]] = 0.0
        step["components"] = _source_components_3d(
            model=model,
            active=context["active"],
            prescribed=context["prescribed"],
            history_sources=sources,
            index=index,
        )
        step["package_entries"] = _well_entries_3d(
            model=model, history_sources=sources, index=index
        )
        if stream_steps is not None:
            step["sfr_packages"] = stream_steps[index]
        attach_water_receipt(model=model, context=step, head=heads[index], info=info)
