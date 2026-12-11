# SPDX-License-Identifier: AGPL-3.0-or-later
"""Owned, opt-in water transfers for confined particle and transport coupling.

Receipts contain the accepted finite-volume equation, not velocities inferred
from plotted heads. Rates use the model's length and time units. A confined
storage coefficient is deliberately not presented as effective porosity.
"""

from dataclasses import dataclass, fields
from types import MappingProxyType
from uuid import uuid4

import numpy as np

from DARCY_WARP_PACKAGE.solvers.accepted_npf_state import RetainedStateIdentifier

SOURCE_REVISION = "9e7b6286a89c31ca140fb7ccb716d1df13c6ee71"


@dataclass(frozen=True, eq=False)
class WaterSourceRates:
    """Separate nonnegative incoming and outgoing volumetric cell rates."""

    injection_rate: np.ndarray
    extraction_rate: np.ndarray


@dataclass(frozen=True, eq=False)
class AcceptedWaterReceipt:
    """One accepted confined equation in native cell and face ordering.

    ``qx_rate``, ``qy_rate`` and ``qz_rate`` are positive toward increasing
    array indices. Three-dimensional layers are top first, so positive qz is
    downward. Face arrays include zero exterior slots; CHD and head-dependent
    boundaries are explicit cell exchanges. In two dimensions qz and vertical
    interfaces are None, and the consumer must supply saturated thickness.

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
    dx: float
    dy: float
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


def _readonly(value):
    result = np.array(value, copy=True, order="C")
    result.setflags(write=False)
    return result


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
    if session.pass_through is not None and np.any(session.pass_through):
        raise ValueError("Water receipts do not support pass-through cells")
    if session.vertical_links is not None and session.vertical_links[0].size:
        raise ValueError(
            "Water receipts require nearest-neighbour vertical connections"
        )
    if session.z_interfaces is None:
        top_option = options.get("top_elevation")
        top = 0.0 if top_option is None else float(top_option)
        interfaces = top - np.arange(model.nz + 1, dtype=np.float64) * model.dz
        z = np.broadcast_to(
            interfaces[:, None, None], (model.nz + 1, model.ny, model.nx)
        )
    else:
        z = np.asarray(session.z_interfaces, dtype=np.float64)
        if not np.array_equal(z, np.broadcast_to(z[:, :1, :1], z.shape)):
            raise ValueError(
                "Water receipts require horizontal orthogonal layer interfaces"
            )
    return _readonly(z)


def prepare_water_receipt_3d(*, model, options, history_sources=None, index=None):
    """Freeze equation inputs before a solve; unsupported models fail early."""
    if not getattr(model, "_record_water_receipts", False):
        return None
    if bool(options.get("unconfined", False)) or np.any(
        options.get("npf_cell_type", 0)
    ):
        raise ValueError(
            "Water receipts currently require confined, fully saturated cells"
        )
    if options.get("storage_diag") is not None:
        raise ValueError(
            "Water receipts require physical storage_coeff or Ss, not storage_diag"
        )
    z = _geometry_3d(model=model, options=options)
    session = model._session
    if session.sfr_packages:
        raise ValueError("Confined water receipts do not yet support SFR exchanges")
    if session.reducing_wel_entries is not None:
        raise ValueError(
            "Confined water receipts require ordinary WEL entries, not convertible reducing wells"
        )
    active = np.asarray(session.active) != 0
    prescribed = active & (np.asarray(session.bc_mask) != 0)
    transient = bool(options.get("transient", False))
    previous = None
    storage = np.zeros(model.shape, dtype=np.float64)
    dt = None
    if transient:
        dt = float(options.get("dt", np.nan))
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("Transient water receipts require a positive dt")
        if model.formulation == "mf6_6_6_2_npf":
            if options.get("ss") is None or options.get("head_prev") is None:
                raise ValueError("NPF transient receipts require Ss and previous heads")
            previous = np.array(options["head_prev"], dtype=np.float64, copy=True)
            storage = (
                np.broadcast_to(
                    np.asarray(options["ss"], dtype=np.float64), model.shape
                )
                * (z[:-1] - z[1:])
                * (model.dx * model.dy / dt)
            )
        else:
            from DARCY_WARP_PACKAGE.solvers_3d import _prepare_7point_transient_terms

            _unused, storage, previous, dt = _prepare_7point_transient_terms(
                rhs=np.zeros(model.shape),
                storage_diag=None,
                active=active,
                bc_mask=prescribed,
                bc_values=session.bc_values,
                transient=True,
                storage_coeff=options.get("storage_coeff"),
                dt=dt,
                head_prev=options.get("head_prev"),
                initial_head=options.get("initial_head", session.initial_head),
                dx=model.dx,
                dy=model.dy,
                dz=model.dz,
                dtype=session.face_dtype,
            )
        if previous.shape != model.shape:
            raise ValueError("Previous heads must match the groundwater grid")
        previous[prescribed] = session.bc_values[prescribed]
        previous[~active] = 0.0
        storage[~(active & ~prescribed)] = 0.0
        if (
            np.any(~np.isfinite(previous))
            or np.any(~np.isfinite(storage))
            or np.any(storage < 0.0)
        ):
            raise ValueError("Water receipts require finite previous heads and storage")
    packages = {}
    for name in ("drn", "riv", "evt"):
        entries = getattr(session, name + "_entries", None)
        dense = getattr(session, name + "_conductance", None)
        if entries is not None:
            packages[name] = np.array(entries.flat_cells, dtype=np.int64, copy=True)
        elif dense is not None:
            packages[name] = None
    return {
        "dimension": 3,
        "shape": model.shape,
        "dx": float(model.dx),
        "dy": float(model.dy),
        "z_interfaces": z,
        "active": active.copy(),
        "prescribed": prescribed.copy(),
        "head_start": previous,
        "dt": dt,
        "faces": tuple(
            np.array(value, dtype=np.float64, copy=True) for value in session.faces
        ),
        "storage_diag": np.asarray(storage, dtype=np.float64),
        "components": _source_components_3d(
            model=model,
            active=active,
            prescribed=prescribed,
            history_sources=history_sources,
            index=index,
        ),
        "ghb_conductance": None
        if session.ghb_conductance is None
        else np.array(session.ghb_conductance, copy=True),
        "ghb_head": None
        if session.ghb_head is None
        else np.array(session.ghb_head, copy=True),
        "packages": packages,
    }


def prepare_water_receipt_2d(*, model, options):
    """Freeze the fixed-transmissivity 2D equation and backward-Euler storage."""
    if not getattr(model, "_record_water_receipts", False):
        return None
    if str(options.get("formulation", "confined")).lower() != "confined":
        raise ValueError(
            "Water receipts currently require confined, fully saturated cells"
        )
    if options.get("storage_diag") is not None:
        raise ValueError(
            "Water receipts require physical storage_coeff, not storage_diag"
        )
    if model.T_field_host is None:
        raise RuntimeError(
            "Build the groundwater model before recording water receipts"
        )
    if model.use_drn or model.use_riv or model.sfr_packages:
        raise ValueError(
            "2D confined water receipts support CHD, GHB, recharge and WEL"
        )
    active = np.asarray(model.active_host) != 0
    prescribed = active & (np.asarray(model.bc_mask_host) != 0)
    shape = (model.ny, model.nx)
    storage = np.zeros(shape, dtype=np.float64)
    previous = None
    dt = None
    if options.get("transient", False):
        from DARCY_WARP_PACKAGE.warped_darcy import _prepare_5point_transient_terms

        _unused, storage, previous, dt, _unused_info = _prepare_5point_transient_terms(
            rhs=np.zeros(shape),
            storage_diag=None,
            active=active,
            bc_mask=prescribed,
            bc_values=model.bc_values_host,
            transient=True,
            storage_coeff=options.get("storage_coeff"),
            dt=options.get("dt"),
            head_prev=options.get("head_prev"),
            initial_head=options.get("initial_head"),
            dx=model.dx,
        )
    recharge = np.where(
        active & ~prescribed, np.asarray(model._recharge_input_host) * model.dx**2, 0.0
    )
    components = {
        "recharge": _signed_component(recharge),
        "wel": _well_component(entries=model.wel_entries, shape=shape),
    }
    ghb_c = ghb_h = None
    if model.use_ghb:
        mask = (np.asarray(model.gh_mask_host) != 0) & active & ~prescribed
        ghb_c = np.where(mask, model.T_field_host * model.ghb_factor_host, 0.0)
        ghb_h = np.asarray(model.gh_head_host).copy()
    return {
        "dimension": 2,
        "shape": shape,
        "dx": float(model.dx),
        "dy": float(model.dx),
        "z_interfaces": None,
        "active": active.copy(),
        "prescribed": prescribed.copy(),
        "head_start": previous,
        "dt": dt,
        "transmissivity": np.array(model.T_field_host, dtype=np.float64, copy=True),
        "storage_diag": np.asarray(storage, dtype=np.float64),
        "components": components,
        "ghb_conductance": ghb_c,
        "ghb_head": ghb_h,
        "packages": {},
    }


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


def attach_water_receipt(*, model, context, head, info):
    """Retain accepted rates before current forcing or heads can be changed."""
    if context is None or not info.get("converged", False):
        return
    accepted = np.array(head, dtype=np.float64, copy=True)
    active, prescribed = context["active"], context["prescribed"]
    if accepted.shape != context["shape"] or np.any(~np.isfinite(accepted[active])):
        raise ValueError("Accepted heads must be finite on active cells")
    accepted[~active] = 0.0
    qx, qy, qz = _face_rates(context=context, head=accepted)
    divergence = np.diff(qx, axis=-1) + np.diff(qy, axis=-2)
    if qz is not None:
        divergence += np.diff(qz, axis=0)
    previous = context["head_start"]
    storage = np.zeros_like(accepted)
    if previous is not None:
        storage = context["storage_diag"] * (accepted - previous)
    else:
        previous = accepted.copy()
    components = dict(context["components"])
    ghb_c = context["ghb_conductance"]
    if ghb_c is not None:
        components["ghb"] = _signed_component(ghb_c * (context["ghb_head"] - accepted))
    for name, indices in context["packages"].items():
        if indices is None:
            rates = model._verify_accepted_state(head=head, info=info, package=name)
            components[name] = _signed_component(-rates)
        else:
            rates = model.accepted_boundary_entry_rates(
                package=name, head=head, info=info
            )
            incoming = np.zeros_like(accepted)
            outgoing = np.zeros_like(accepted)
            np.add.at(incoming.ravel(), indices, np.maximum(-rates, 0.0))
            np.add.at(outgoing.ravel(), indices, np.maximum(rates, 0.0))
            components[name] = WaterSourceRates(incoming, outgoing)
    incoming = np.zeros_like(accepted)
    outgoing = np.zeros_like(accepted)
    for component in components.values():
        incoming += component.injection_rate
        outgoing += component.extraction_rate
    chd = np.where(prescribed, divergence + storage - incoming + outgoing, 0.0)
    components["chd"] = _signed_component(chd)
    incoming += components["chd"].injection_rate
    outgoing += components["chd"].extraction_rate
    residual = incoming - outgoing - divergence - storage
    arrays = (qx, qy, incoming, outgoing, storage, residual)
    if qz is not None:
        arrays += (qz,)
    if any(np.any(~np.isfinite(value)) for value in arrays):
        raise ValueError("Accepted water receipt contains nonfinite transfers")
    receipt = AcceptedWaterReceipt(
        api_version=1,
        source_revision=SOURCE_REVISION,
        dimension=context["dimension"],
        shape=context["shape"],
        dx=context["dx"],
        dy=context["dy"],
        z_interfaces=context["z_interfaces"],
        active=active,
        prescribed=prescribed,
        head_start=previous,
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
    )
    identifier = uuid4().hex
    model._accepted_water_receipts[identifier] = _copy_receipt(receipt)
    info["water_receipt_id"] = RetainedStateIdentifier(
        identifier, owner=model, attribute="_accepted_water_receipts"
    )


def attach_history_water_receipts(
    *, model, context, sources, times, initial, heads, periods, ss
):
    """Freeze only accepted history periods before the built forcing is restored."""
    if context is None:
        return
    thickness = context["z_interfaces"][:-1] - context["z_interfaces"][1:]
    free = context["active"] & ~context["prescribed"]
    for index, info in enumerate(periods):
        if not info.get("converged", False):
            break
        step = dict(context)
        step["dt"] = float(times[index])
        previous = np.array(
            initial if index == 0 else heads[index - 1], dtype=np.float64, copy=True
        )
        previous[~context["active"]] = 0.0
        step["head_start"] = previous
        step["storage_diag"] = np.where(
            free,
            np.broadcast_to(np.asarray(ss, dtype=np.float64), context["shape"])
            * thickness
            * (context["dx"] * context["dy"] / step["dt"]),
            0.0,
        )
        step["components"] = _source_components_3d(
            model=model,
            active=context["active"],
            prescribed=context["prescribed"],
            history_sources=sources,
            index=index,
        )
        attach_water_receipt(model=model, context=step, head=heads[index], info=info)
