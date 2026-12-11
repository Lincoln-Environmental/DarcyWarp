# SPDX-License-Identifier: AGPL-3.0-or-later
"""Accepted 2D groundwater equations, including physical unconfined geometry.

The recording path never advances a flow model or reroutes a stream. Hydraulic
regularisation thickness is retained separately from physical mobile thickness.
"""

import numpy as np


def _owned_field(value, shape, name):
    array = np.array(
        np.broadcast_to(np.asarray(value, dtype=np.float64), shape), copy=True
    )
    if np.any(~np.isfinite(array)):
        raise ValueError(f"Water receipt {name} must be finite")
    return array


def prepare_2d_receipt(*, model, options):
    """Freeze geometry, physical sources and boundary inputs before one solve."""
    if not getattr(model, "_record_water_receipts", False):
        return None
    if model.T_field_host is None:
        raise RuntimeError(
            "Build the groundwater model before recording water receipts"
        )
    if options.get("storage_diag") is not None:
        raise ValueError(
            "Water receipts require physical storage parameters, not storage_diag"
        )
    from DARCY_WARP_PACKAGE.transport_receipts import _signed_component, _well_component

    shape = (model.ny, model.nx)
    active = np.asarray(model.active_host) != 0
    prescribed = active & (np.asarray(model.bc_mask_host) != 0)
    unconfined = str(options.get("formulation", "confined")).lower() == "unconfined"
    previous = None
    dt = None
    storage_diag = np.zeros(shape)
    if options.get("transient", False):
        dt = float(options.get("dt", np.nan))
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Transient water receipts require positive finite dt")
        if unconfined:
            supplied = options.get("head_prev")
            if supplied is None:
                supplied = options.get("initial_head")
            if supplied is None:
                raise ValueError(
                    "Unconfined transient water receipts require previous heads"
                )
            previous = _owned_field(supplied, shape, "previous heads")
            previous[~active] = 0.0
        else:
            from DARCY_WARP_PACKAGE.warped_darcy import _prepare_5point_transient_terms

            _unused, storage_diag, previous, dt, _unused_info = (
                _prepare_5point_transient_terms(
                    rhs=np.zeros(shape),
                    storage_diag=None,
                    active=active,
                    bc_mask=prescribed,
                    bc_values=model.bc_values_host,
                    transient=True,
                    storage_coeff=options.get("storage_coeff"),
                    dt=dt,
                    head_prev=options.get("head_prev"),
                    initial_head=options.get("initial_head"),
                    dx=model.dx,
                )
            )
            physical_previous = options.get("head_prev")
            if physical_previous is None:
                physical_previous = options.get("initial_head")
            if physical_previous is not None:
                # Native storage is zero on CHD cells and normalises their
                # previous equation heads. Preserve the actual physical start.
                owned_previous = _owned_field(
                    physical_previous, shape, "previous heads"
                )
                previous[prescribed] = owned_previous[prescribed]
    bottom = top = conductivity = None
    if unconfined:
        if options.get("K_field") is None or options.get("zbot_field") is None:
            raise ValueError("Unconfined water receipts require K_field and zbot_field")
        conductivity = _owned_field(options["K_field"], shape, "conductivity")
        bottom = _owned_field(options["zbot_field"], shape, "bottom")
        if options.get("ztop_field") is not None:
            top = _owned_field(options["ztop_field"], shape, "top")
            if np.any(top[active] < bottom[active]):
                raise ValueError("Water receipt top cannot lie below bottom")
    floor = options.get("unconfined_min_sat")
    if floor is None:
        floor = options.get("min_saturated_thickness")
    floor = 0.1 if floor is None else float(floor)
    recharge = np.where(
        active & ~prescribed, np.asarray(model._recharge_input_host) * model.dx**2, 0.0
    )
    components = {
        "recharge": _signed_component(recharge),
        "wel": _well_component(entries=model.wel_entries, shape=shape),
    }
    boundaries = {}
    if model.use_ghb:
        selected = (model.gh_mask_host != 0) & active & ~prescribed
        boundaries["ghb_factor"] = np.where(selected, model.ghb_factor_host, 0.0)
        boundaries["ghb_head"] = np.array(model.gh_head_host, copy=True)
    if model.use_drn:
        for key in ("mask", "elev", "cond"):
            boundaries["drn_" + key] = np.array(
                getattr(model, "drn_" + key + "_host"), copy=True
            )
    if model.use_riv:
        for key in ("mask", "stage", "rbot", "cond"):
            boundaries["riv_" + key] = np.array(
                getattr(model, "riv_" + key + "_host"), copy=True
            )
    wells = None
    if model.wel_entries is not None:
        wells = (
            np.array(model.wel_entries.cells, copy=True),
            np.array(model.wel_entries.rates, dtype=np.float64, copy=True),
        )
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
        "storage_diag": np.array(storage_diag, dtype=np.float64, copy=True),
        "components": components,
        "unconfined": unconfined,
        "bottom": bottom,
        "top": top,
        "conductivity": conductivity,
        "min_sat": floor,
        "boundaries": boundaries,
        "wells": wells,
        "sfr_packages": tuple(model.sfr_packages),
    }


def _dense_entries(name, rates, active):
    from DARCY_WARP_PACKAGE.transport_receipts import WaterPackageEntries

    cells = np.flatnonzero(active & (np.asarray(rates) != 0.0))
    return WaterPackageEntries(
        cells=cells,
        rates=np.asarray(rates).ravel()[cells],
        identifiers=tuple(f"{name}:{int(cell)}" for cell in cells),
    )


def accepted_2d_physics(*, model, context, head, info):
    """Read the accepted equation and preserve separate gross package entries."""
    from DARCY_WARP_PACKAGE.physics.budgets_2d import confined_face_fields
    from DARCY_WARP_PACKAGE.transport_receipts import (
        WaterPackageEntries,
        _signed_component,
        entry_source_rates,
        sfr_package_entries,
    )

    active, prescribed = context["active"], context["prescribed"]
    shape = context["shape"]
    accepted = np.asarray(head, dtype=np.float64)
    previous = context["head_start"]
    if previous is None:
        previous = accepted.copy()
    captured = info.get("_water_receipt_physics", {})
    if context["unconfined"]:
        transmissivity = captured.get(
            "transmissivity", info.get("transmissivity_array")
        )
        if transmissivity is None:
            raise RuntimeError(
                "Accepted unconfined backend did not retain physical transmissivity"
            )
        transmissivity = _owned_field(transmissivity, shape, "accepted transmissivity")
        bottom, top = context["bottom"], context["top"]
        cap = None if top is None else np.maximum(top - bottom, 0.0)
        physical_start = np.where(active, np.clip(previous - bottom, 0.0, cap), 0.0)
        physical_end = np.where(active, np.clip(accepted - bottom, 0.0, cap), 0.0)
        flow_cap = None if top is None else np.maximum(top - bottom, context["min_sat"])
        hydraulic_start = np.where(
            active, np.clip(previous - bottom, context["min_sat"], flow_cap), 0.0
        )
        hydraulic_end = np.where(
            active, np.clip(accepted - bottom, context["min_sat"], flow_cap), 0.0
        )
        storage = captured.get("storage_rate", info.get("storage_total_array"))
        if context["dt"] is None:
            storage = np.zeros(shape)
        elif storage is None:
            raise RuntimeError(
                "Accepted unconfined backend did not retain physical storage"
            )
    else:
        transmissivity = context["transmissivity"]
        bottom = top = physical_start = physical_end = hydraulic_start = (
            hydraulic_end
        ) = None
        storage = context["storage_diag"] * (accepted - previous)
    _unused_x, _unused_y, interior_x, interior_y = confined_face_fields(
        T_field=transmissivity, head=accepted, active=active
    )
    qx = np.zeros((shape[0], shape[1] + 1))
    qy = np.zeros((shape[0] + 1, shape[1]))
    qx[:, 1:-1], qy[1:-1] = interior_x, interior_y
    components = dict(context["components"])
    entries = {
        "recharge": _dense_entries(
            "recharge",
            components["recharge"].injection_rate
            - components["recharge"].extraction_rate,
            active,
        )
    }
    if context["wells"] is not None:
        cells, rates = context["wells"]
        entries["wel"] = WaterPackageEntries(
            cells=np.ravel_multi_index(tuple(cells.T), shape),
            rates=rates.copy(),
            identifiers=tuple(f"wel:{index}" for index in range(len(rates))),
        )
    boundary = context["boundaries"]
    if "ghb_factor" in boundary:
        rate = (
            transmissivity * boundary["ghb_factor"] * (boundary["ghb_head"] - accepted)
        )
        components["ghb"] = _signed_component(rate)
        entries["ghb"] = _dense_entries("ghb", rate, active)
    for name in ("drn", "riv"):
        if name + "_mask" not in boundary:
            continue
        rate = info.get(name + "_discharge_rate_array")
        if rate is None:
            raise RuntimeError(
                f"Accepted unconfined backend did not retain {name.upper()} rates"
            )
        rate = -_owned_field(rate, shape, name + " exchange")
        components[name] = _signed_component(rate)
        entries[name] = _dense_entries(name, rate, active)
    if context["sfr_packages"]:
        if "sfr_results" not in info:
            raise RuntimeError(
                "Accepted stream results are required to record SFR exchange"
            )
        entries["sfr"] = sfr_package_entries(
            packages=context["sfr_packages"],
            results=info["sfr_results"],
            active=active[None],
            prescribed=prescribed[None],
            timestep=context["dt"],
        )
        components["sfr"] = entry_source_rates(entries=entries["sfr"], shape=shape)
    return {
        "qx_rate": qx,
        "qy_rate": qy,
        "qz_rate": None,
        "storage_rate": np.array(storage, copy=True),
        "head_start": previous.copy(),
        "cell_bottom": bottom,
        "cell_top": top,
        "cell_type": np.where(active, int(context["unconfined"]), 0),
        "saturated_thickness_start": physical_start,
        "saturated_thickness_end": physical_end,
        "hydraulic_thickness_start": hydraulic_start,
        "hydraulic_thickness_end": hydraulic_end,
        "source_components": components,
        "package_entries": entries,
    }


def record_2d_history_step(
    *, model, previous, head, conductivity, bottom, top, sy, ss, dt, min_sat, start_time
):
    """Own one accepted fast-driver BE equation before its device buffers change."""
    from DARCY_WARP_PACKAGE.physics.storage_2d import exact_unconfined_storage_terms
    from DARCY_WARP_PACKAGE.transport_receipts import attach_water_receipt

    options = {
        "formulation": "unconfined",
        "transient": True,
        "head_prev": previous,
        "K_field": conductivity,
        "zbot_field": bottom,
        "ztop_field": top,
        "dt": dt,
        "unconfined_min_sat": min_sat,
    }
    context = prepare_2d_receipt(model=model, options=options)
    accepted = np.array(head, dtype=np.float64, copy=True)
    old = context["head_start"]
    saturation = np.clip(accepted - bottom, min_sat, np.maximum(top - bottom, min_sat))
    storage, _unused_sy, _unused_ss = exact_unconfined_storage_terms(
        head_new=accepted,
        head_old=old,
        bottom=bottom,
        top=top,
        specific_yield=sy,
        specific_storage=ss,
        dt=dt,
    )
    free = context["active"] & ~context["prescribed"]
    info = {
        "converged": True,
        "dt": float(dt),
        "head": accepted,
        "start_time": float(start_time),
        "end_time": float(start_time + dt),
        "transmissivity_array": np.where(
            context["active"], conductivity * saturation, 0.0
        ),
        "storage_total_array": np.where(free, storage * model.dx**2, 0.0),
    }
    attach_water_receipt(model=model, context=context, head=accepted, info=info)
    info.pop("transmissivity_array")
    info.pop("storage_total_array")
    return info
