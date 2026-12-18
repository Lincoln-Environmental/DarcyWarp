# SPDX-License-Identifier: AGPL-3.0-or-later
"""2D discrete operator budget evaluator."""

from __future__ import annotations

import numpy as np
import pandas as pd


def modflow_percent_discrepancy(*, inflow, outflow):
    """Signed percent imbalance relative to the mean of gross flow rates."""
    mean_flow = 0.5 * (inflow + outflow)
    return 0.0 if mean_flow == 0.0 else 100.0 * (inflow - outflow) / mean_flow


def _free_components(free, east, south):
    """Label free cells joined by positive face conductance, excluding CHD cells."""
    from scipy.ndimage import label

    neighbours_e = free[:, :-1] & free[:, 1:]
    neighbours_s = free[:-1, :] & free[1:, :]
    if not (np.any(neighbours_e & (east == 0.0)) or np.any(neighbours_s & (south == 0.0))):
        return label(free)
    # Insert face slots so a zero conductance can split adjacent active cells.
    ny, nx = free.shape
    grid = np.zeros((2 * ny - 1, 2 * nx - 1), dtype=bool)
    grid[::2, ::2] = free
    grid[::2, 1::2] = neighbours_e & (east > 0.0)
    grid[1::2, ::2] = neighbours_s & (south > 0.0)
    labels, count = label(grid)
    return labels[::2, ::2], count


def _component_sum(labels, values):
    return np.bincount(labels.ravel(), weights=values.ravel())[1:]


def confined_face_fields(*, T_field, head, active):
    """Evaluate the native harmonic conductances and signed internal face rates.

    The returned fields are east conductance, south conductance, eastward flow
    and southward flow. South means increasing native row index. Rates are
    volumetric: square-cell transmissivity already includes the area/distance
    ratio. This routine is shared by physical budgets and accepted receipts.
    """
    T = np.asarray(T_field, dtype=np.float64)
    h = np.asarray(head, dtype=np.float64)
    act = np.asarray(active) != 0
    conductances = []
    rates = []
    for axis in (1, 0):
        first = [slice(None)] * 2
        second = [slice(None)] * 2
        first[axis], second[axis] = slice(None, -1), slice(1, None)
        first, second = tuple(first), tuple(second)
        left, right = T[first], T[second]
        valid = act[first] & act[second] & (left > 0.0) & (right > 0.0)
        coefficient = np.zeros_like(left)
        smaller = np.minimum(left[valid], right[valid])
        coefficient[valid] = smaller * (2.0 / (1.0 + smaller / np.maximum(left[valid], right[valid])))
        difference = np.zeros_like(coefficient)
        np.subtract(h[first], h[second], out=difference, where=valid)
        conductances.append(coefficient)
        rates.append(coefficient * difference)
    return conductances[0], conductances[1], rates[0], rates[1]


def compute_mass_balance_budget(
    T_field: np.ndarray,
    R_field: np.ndarray,
    head: np.ndarray,
    active: np.ndarray,
    bc_mask: np.ndarray,
    bc_values: np.ndarray,
    dx: float,
    gh_mask: np.ndarray | None = None,
    gh_head: np.ndarray | None = None,
    gh_width: np.ndarray | None = None,
    ghb_factor: np.ndarray | None = None,
    gh_alpha: float = 1.0,
    aq_thickness: float = 1.0,
    case: str | None = None,
    *,
    drn_mask: np.ndarray | None = None,
    drn_elev: np.ndarray | None = None,
    drn_cond: np.ndarray | None = None,
    riv_mask: np.ndarray | None = None,
    riv_stage: np.ndarray | None = None,
    riv_rbot: np.ndarray | None = None,
    riv_cond: np.ndarray | None = None,
    return_cells: bool = False,
    component_budgets: bool = False,
    local_flow_scale: bool = False,
    wel_entries=None,
    recharge_field=None,
    sfr_rates=None,
) -> pd.DataFrame | tuple[dict, np.ndarray, np.ndarray, float]:
    """Compute the MF6-like discrete recharge, CHD, and GHB budget.

    Optional cell diagnostics include DRN and RIV exchange and their active
    derivatives. ``R_field`` is the assembled numerical depth source.
    Supply both validated ``wel_entries`` and owned pure ``recharge_field``
    to retain independent gross source throughput and CHD compensation.

    :param wel_entries: Optional validated volumetric WEL entries.
    :param recharge_field: Pure areal recharge when WEL is present.
    :param sfr_rates: Optional 2D fields of outward exchange, tangent, gross inflow
        and gross outflow in volumetric units.
    :return: Package budget and optional physical cell diagnostics.

    With return_cells, component_budgets also groups external
    exchange by hydraulically connected free cells for transient acceptance.
    """
    T = np.asarray(T_field, dtype=np.float64)
    R = np.asarray(R_field, dtype=np.float64)
    h = np.asarray(head, dtype=np.float64)
    act = np.asarray(active, dtype=np.int32) != 0
    bc = act & (np.asarray(bc_mask, dtype=np.int32) != 0)
    bc_v = np.asarray(bc_values, dtype=np.float64)
    ny, nx = T.shape
    if h.shape != (ny, nx):
        raise ValueError("head shape mismatch")
    if R.shape != (ny, nx):
        raise ValueError("R_field shape mismatch")

    dx_f = float(dx)
    h_use = np.array(h, copy=True)
    h_use[~act] = 0.0
    h_use[bc] = bc_v[bc]
    cell_is_interior = act & (~bc)

    r_cell = np.zeros((ny, nx), dtype=np.float64)
    r_cell[cell_is_interior] = R[cell_is_interior] * dx_f * dx_f
    rcha_in = float(np.sum(np.maximum(r_cell, 0.0)))
    rcha_out = float(np.sum(np.maximum(-r_cell, 0.0)))

    assembled_in, assembled_out = rcha_in, rcha_out
    wel_in = wel_out = free_wel_in = free_wel_out = 0.
    source_gross = None
    well_cells = well_net = None
    if wel_entries is not None:
        from DARCY_WARP_PACKAGE.physics.wel import signed_rate_budget, sparse_well_cell_rates
        if recharge_field is None:
            raise ValueError('WEL physical accounting requires owned pure recharge')
        pure_recharge = np.broadcast_to(np.asarray(recharge_field, dtype=np.float64), h.shape)
        recharge_volume = np.where(cell_is_interior, pure_recharge * (dx_f * dx_f), 0.)
        rcha_in = float(np.sum(np.maximum(recharge_volume, 0.)))
        rcha_out = float(np.sum(np.maximum(-recharge_volume, 0.)))
        source_gross = np.abs(recharge_volume)
        well_cells, well_net, well_gross = sparse_well_cell_rates(entries=wel_entries, shape=h.shape)
        free_well_cells = cell_is_interior.ravel()[well_cells]
        source_gross.ravel()[well_cells[free_well_cells]] += well_gross[free_well_cells]
        all_wells = signed_rate_budget(rates=wel_entries.rates)
        selected_wells = cell_is_interior[tuple(wel_entries.cells.T)]
        free_wells = signed_rate_budget(rates=wel_entries.rates[selected_wells])
        wel_in, wel_out = all_wells['inflow'], all_wells['outflow']
        free_wel_in, free_wel_out = free_wells['inflow'], free_wells['outflow']

    act_l = act[:, :-1]
    act_r = act[:, 1:]
    conn_e = act_l & act_r
    cond_e, cond_s, q_l_to_r, q_t_to_b = confined_face_fields(
        T_field=T, head=h_use, active=act)
    bc_l = bc[:, :-1]
    bc_r = bc[:, 1:]
    q_int_to_bc_l = np.where(conn_e & (~bc_l) & bc_r, q_l_to_r, 0.0)
    q_int_to_bc_r = np.where(conn_e & bc_l & (~bc_r), -q_l_to_r, 0.0)
    free_chd_out = float(np.sum(np.maximum(q_int_to_bc_l, 0.0))) + float(np.sum(np.maximum(q_int_to_bc_r, 0.0)))
    free_chd_in = float(np.sum(np.maximum(-q_int_to_bc_l, 0.0))) + float(np.sum(np.maximum(-q_int_to_bc_r, 0.0)))

    act_t = act[:-1, :]
    act_b = act[1:, :]
    conn_s = act_t & act_b
    bc_t = bc[:-1, :]
    bc_b = bc[1:, :]
    q_int_to_bc_t = np.where(conn_s & (~bc_t) & bc_b, q_t_to_b, 0.0)
    q_int_to_bc_b = np.where(conn_s & bc_t & (~bc_b), -q_t_to_b, 0.0)
    free_chd_out += float(np.sum(np.maximum(q_int_to_bc_t, 0.0))) + float(np.sum(np.maximum(q_int_to_bc_b, 0.0)))
    free_chd_in += float(np.sum(np.maximum(-q_int_to_bc_t, 0.0))) + float(np.sum(np.maximum(-q_int_to_bc_b, 0.0)))
    # MF6 writes one signed rate per prescribed-head cell, including flows
    # between adjacent prescribed heads. Split signs after summing its faces.
    face_divergence = np.zeros_like(h_use)
    face_divergence[:, :-1] += q_l_to_r
    face_divergence[:, 1:] -= q_l_to_r
    face_divergence[:-1, :] += q_t_to_b
    face_divergence[1:, :] -= q_t_to_b
    chd_rate = face_divergence[bc]
    if well_cells is not None:
        on_fixed = bc.ravel()[well_cells]
        if np.any(on_fixed):
            fixed_positions = np.searchsorted(np.flatnonzero(bc), well_cells[on_fixed])
            chd_rate[fixed_positions] -= well_net[on_fixed]
    chd_in = float(np.sum(np.maximum(chd_rate, 0.0)))
    chd_out = float(np.sum(np.maximum(-chd_rate, 0.0)))
    chd_net_out_positive = chd_out - chd_in

    q_gh = np.zeros_like(h_use)
    c_gh = np.zeros_like(h_use)
    gh_stage = np.zeros_like(h_use)
    ghb_in = 0.0
    ghb_out = 0.0
    ghb_net_out_positive = 0.0
    if (gh_mask is not None) and (gh_head is not None) and ((gh_width is not None) or (ghb_factor is not None)):
        ghm = np.asarray(gh_mask, dtype=np.int32) != 0
        ghe = np.asarray(gh_head, dtype=np.float64)
        if ghe.shape != (ny, nx):
            raise ValueError("gh_head shape mismatch")
        if ghb_factor is not None:
            ghbf = np.asarray(ghb_factor, dtype=np.float64)
            if ghbf.shape != (ny, nx):
                raise ValueError("ghb_factor shape mismatch")
            c_gh = (T * ghbf).astype(np.float64, copy=False)
            gh_ok = np.isfinite(ghbf) & (ghbf > 0.0)
        else:
            ghw = np.asarray(gh_width, dtype=np.float64)
            if ghw.shape != (ny, nx):
                raise ValueError("gh_width shape mismatch")
            if float(aq_thickness) <= 0.0:
                raise ValueError("aq_thickness must be positive")
            c_gh = (float(gh_alpha) * T / float(aq_thickness) * ghw * dx_f).astype(np.float64)
            gh_ok = np.isfinite(ghw) & (ghw > 0.0)
        mask_gh = ghm & cell_is_interior & gh_ok & np.isfinite(ghe) & np.isfinite(h_use)
        c_gh[~mask_gh] = 0.0
        gh_stage[mask_gh] = ghe[mask_gh]
        q_gh[mask_gh] = c_gh[mask_gh] * (h_use[mask_gh] - ghe[mask_gh])
        ghb_out = float(np.sum(np.maximum(q_gh, 0.0)))
        ghb_in = float(np.sum(np.maximum(-q_gh, 0.0)))
        ghb_net_out_positive = ghb_out - ghb_in

    q_drn = None
    drn_in = 0.0
    drn_out = 0.0
    drn_net_out_positive = 0.0
    if (drn_mask is not None) and (drn_elev is not None) and (drn_cond is not None):
        dm = np.asarray(drn_mask, dtype=np.int32) != 0
        de = np.asarray(drn_elev, dtype=np.float64)
        dc = np.asarray(drn_cond, dtype=np.float64)
        for name, arr in (("drn_elev", de), ("drn_cond", dc)):
            if arr.shape != (ny, nx):
                raise ValueError(f"{name} shape mismatch")
        mask_drn = dm & cell_is_interior & np.isfinite(dc) & (dc > 0.0) & np.isfinite(de)
        q_drn = np.zeros((ny, nx), dtype=np.float64)
        q_drn[mask_drn] = dc[mask_drn] * np.maximum(h_use[mask_drn] - de[mask_drn], 0.0)
        # DRN is outflow-only by construction.
        drn_out = float(np.sum(q_drn))
        drn_net_out_positive = drn_out

    q_riv = None
    riv_in = 0.0
    riv_out = 0.0
    riv_net_out_positive = 0.0
    if (
        (riv_mask is not None) and (riv_stage is not None)
        and (riv_rbot is not None) and (riv_cond is not None)
    ):
        rm = np.asarray(riv_mask, dtype=np.int32) != 0
        rs = np.asarray(riv_stage, dtype=np.float64)
        rb = np.asarray(riv_rbot, dtype=np.float64)
        rc = np.asarray(riv_cond, dtype=np.float64)
        for name, arr in (("riv_stage", rs), ("riv_rbot", rb), ("riv_cond", rc)):
            if arr.shape != (ny, nx):
                raise ValueError(f"{name} shape mismatch")
        mask_riv = rm & cell_is_interior & np.isfinite(rc) & (rc > 0.0) & np.isfinite(rs) & np.isfinite(rb)
        q_riv = np.zeros((ny, nx), dtype=np.float64)
        q_riv[mask_riv] = rc[mask_riv] * (np.maximum(h_use[mask_riv], rb[mask_riv]) - rs[mask_riv])
        riv_out = float(np.sum(np.maximum(q_riv, 0.0)))
        riv_in = float(np.sum(np.maximum(-q_riv, 0.0)))
        riv_net_out_positive = riv_out - riv_in

    sfr_in = sfr_out = 0.
    if sfr_rates is not None:
        sfr_in = float(np.sum(sfr_rates[2], where=cell_is_interior))
        sfr_out = float(np.sum(sfr_rates[3], where=cell_is_interior))
    boundary_in = ghb_in + drn_in + riv_in + sfr_in
    boundary_out = ghb_out + drn_out + riv_out + sfr_out
    other_in = rcha_in + boundary_in + wel_in
    other_out = rcha_out + boundary_out + wel_out
    free_other_in = rcha_in + boundary_in + free_wel_in
    free_other_out = rcha_out + boundary_out + free_wel_out
    acceptance_in = assembled_in + boundary_in + free_chd_in
    acceptance_out = assembled_out + boundary_out + free_chd_out
    total_in = other_in + chd_in
    total_out = other_out + chd_out
    in_minus_out = total_in - total_out
    free_balance = acceptance_in - acceptance_out
    if wel_entries is not None or sfr_rates is not None:
        from math import fsum
        # Gross package sums may cancel beyond representable head increments.
        # Keep signed conservation independent of that reporting scale.
        free_balance = fsum((float(np.sum(r_cell)), -float(np.sum(q_gh)),
            -float(np.sum(q_drn)) if q_drn is not None else 0.,
            -float(np.sum(q_riv)) if q_riv is not None else 0.,
            -float(np.sum(q_int_to_bc_l)), -float(np.sum(q_int_to_bc_r)),
            -float(np.sum(q_int_to_bc_t)), -float(np.sum(q_int_to_bc_b)),
            -float(np.sum(sfr_rates[0])) if sfr_rates is not None else 0.))
        in_minus_out = free_balance
    throughflow = 0.5 * (total_in + total_out)
    imbalance_fraction = 0.0 if throughflow == 0.0 else in_minus_out / throughflow
    row = {
        "case": "" if case is None else str(case),
        "rcha_in": rcha_in, "rcha_out": rcha_out,
        "chd_in": chd_in, "chd_out": chd_out,
        "free_chd_in": free_chd_in, "free_chd_out": free_chd_out,
        "free_total_in": free_other_in + free_chd_in, "free_total_out": free_other_out + free_chd_out,
        "free_acceptance_in": acceptance_in, "free_acceptance_out": acceptance_out,
        "free_signed_balance": free_balance,
        "wel_in": wel_in, "wel_out": wel_out,
        "ghb_in": ghb_in, "ghb_out": ghb_out,
        "drn_in": drn_in, "drn_out": drn_out, "riv_in": riv_in, "riv_out": riv_out,
        "total_in": total_in, "total_out": total_out,
        "in_minus_out": in_minus_out,
        "percent_discrepancy": 0. if throughflow == 0. else 100. * in_minus_out / throughflow,
        "throughflow": throughflow, "imbalance_fraction": imbalance_fraction,
        "chd_net_out_positive": chd_net_out_positive,
        "ghb_net_out_positive": ghb_net_out_positive,
        "drn_net_out_positive": drn_net_out_positive, "riv_net_out_positive": riv_net_out_positive,
    }
    if sfr_rates is not None:
        row.update(sfr_in=sfr_in, sfr_out=sfr_out)
    if not return_cells:
        return pd.DataFrame([row])

    residual = r_cell - q_gh
    diagonal = c_gh.copy()
    boundary_operand = c_gh * (np.abs(h_use) + np.abs(gh_stage))
    if q_drn is not None:
        residual -= q_drn
        flowing = mask_drn & (h_use > de)
        diagonal[flowing] += dc[flowing]
        boundary_operand[flowing] += dc[flowing] * (np.abs(h_use[flowing]) + np.abs(de[flowing]))
    if q_riv is not None:
        residual -= q_riv
        connected = mask_riv & (h_use > rb)
        diagonal[connected] += rc[connected]
        boundary_operand[mask_riv] += rc[mask_riv] * (
            np.abs(np.maximum(h_use[mask_riv], rb[mask_riv])) + np.abs(rs[mask_riv])
        )
    if sfr_rates is not None:
        residual -= sfr_rates[0]
        diagonal += sfr_rates[1]

    if component_budgets:
        labels, count = _free_components(cell_is_interior, cond_e, cond_s)
        row["component_count"] = int(count)
        if local_flow_scale:
            # External conductance before adding the internal face diagonals.
            grounded = diagonal > 0.
            grounded[:, :-1] |= (cond_e > 0.) & bc[:, 1:]
            grounded[:, 1:] |= (cond_e > 0.) & bc[:, :-1]
            grounded[:-1, :] |= (cond_s > 0.) & bc[1:, :]
            grounded[1:, :] |= (cond_s > 0.) & bc[:-1, :]
            row["grounded"] = grounded
        if count > 1:
            # Sum each boundary separately. Opposing flows in the same cell
            # still both contribute to its gross external exchange.
            external_net = residual.copy()
            external_gross = (np.abs(r_cell) if source_gross is None else source_gross) + np.abs(q_gh)
            acceptance_gross = external_gross if source_gross is None else np.abs(r_cell) + np.abs(q_gh)
            if q_drn is not None:
                external_gross += np.abs(q_drn)
                if source_gross is not None:
                    acceptance_gross += np.abs(q_drn)
            if q_riv is not None:
                external_gross += np.abs(q_riv)
                if source_gross is not None:
                    acceptance_gross += np.abs(q_riv)
            if sfr_rates is not None:
                stream_gross = sfr_rates[2] + sfr_rates[3]
                external_gross += stream_gross
                if source_gross is not None:
                    acceptance_gross += stream_gross
            component_operand = boundary_operand.copy()
            for first, second, conductance, out_first, out_second in (
                (np.s_[:, :-1], np.s_[:, 1:], cond_e, q_int_to_bc_l, q_int_to_bc_r),
                (np.s_[:-1, :], np.s_[1:, :], cond_s, q_int_to_bc_t, q_int_to_bc_b),
            ):
                external_net[first] -= out_first
                external_net[second] -= out_second
                external_gross[first] += np.abs(out_first)
                external_gross[second] += np.abs(out_second)
                if source_gross is not None:
                    acceptance_gross[first] += np.abs(out_first)
                    acceptance_gross[second] += np.abs(out_second)
                operand = conductance * (np.abs(h_use[first]) + np.abs(h_use[second]))
                component_operand[first] += np.where(bc[second], operand, 0.0)
                component_operand[second] += np.where(bc[first], operand, 0.0)
            row["component_labels"] = labels
            row["component_net"] = _component_sum(labels, external_net)
            row["component_gross"] = _component_sum(labels, external_gross)
            row["component_acceptance_flow"] = _component_sum(labels, acceptance_gross)
            row["component_operand"] = _component_sum(labels, component_operand)

    residual -= face_divergence
    diagonal[:, :-1] += cond_e
    diagonal[:, 1:] += cond_e
    diagonal[:-1, :] += cond_s
    diagonal[1:, :] += cond_s
    # Only exchanges with external boundaries contribute to domain roundoff.
    boundary_scale = np.sum(boundary_operand, dtype=np.float64)
    for conductance, first, second in (
        (cond_e, (slice(None), slice(None, -1)), (slice(None), slice(1, None))),
        (cond_s, (slice(None, -1), slice(None)), (slice(1, None), slice(None))),
    ):
        boundary_scale += np.sum(
            conductance * (bc[first] ^ bc[second]) * (np.abs(h_use[first]) + np.abs(h_use[second])),
            dtype=np.float64,
        )
    if local_flow_scale:
        # Rates entering and leaving this cell set its physical budget scale.
        # Throughflow elsewhere must not absorb an unresolved local source.
        gross = (np.abs(r_cell) if source_gross is None else source_gross) + np.abs(q_gh)
        acceptance_flow = gross if source_gross is None else np.abs(r_cell) + np.abs(q_gh)
        if q_drn is not None:
            gross += np.abs(q_drn)
            if source_gross is not None:
                acceptance_flow += np.abs(q_drn)
        if q_riv is not None:
            gross += np.abs(q_riv)
            if source_gross is not None:
                acceptance_flow += np.abs(q_riv)
        if sfr_rates is not None:
            stream_gross = sfr_rates[2] + sfr_rates[3]
            gross += stream_gross
            if source_gross is not None:
                acceptance_flow += stream_gross
        operand = boundary_operand.copy()
        for first, second, transfer, conductance in (
            (np.s_[:, :-1], np.s_[:, 1:], q_l_to_r, cond_e),
            (np.s_[:-1, :], np.s_[1:, :], q_t_to_b, cond_s),
        ):
            magnitude = np.abs(transfer)
            gross[first] += magnitude
            gross[second] += magnitude
            if source_gross is not None:
                acceptance_flow[first] += magnitude
                acceptance_flow[second] += magnitude
            head_operand = conductance * (np.abs(h_use[first]) + np.abs(h_use[second]))
            operand[first] += head_operand
            operand[second] += head_operand
        row["local_gross_flow"] = gross
        row["local_acceptance_flow"] = acceptance_flow
        if source_gross is not None:
            row["local_source_gross"] = source_gross
        row["local_head_operand"] = operand
        row["local_east"] = cond_e
        row["local_south"] = cond_s
    residual[~cell_is_interior] = 0.0
    return row, residual, diagonal, boundary_scale


def _rounded_cell_balances_close(*, residual, free, head, budget, local_limit, roundoff, epsilon):
    """Cancel unresolvable internal faces before accepting rounded local equations."""
    if np.any(np.abs(residual[free]) > (local_limit + roundoff)[free]):
        return False
    needs_roundoff = free & (np.abs(residual) > local_limit)
    if not np.any(needs_roundoff):
        return True
    # If the heads on both ends of a stiff face round together, the individual
    # equations can have unrepresentable fluxes. The sum of the adjacent
    # equations has no such face. Count only roundoff from the group exterior.
    east = budget["local_east"]
    south = budget["local_south"]
    labels, _ = _free_components(needs_roundoff, east, south)
    grouped_roundoff = roundoff.copy()
    for first, second, conductance in (
        (np.s_[:, :-1], np.s_[:, 1:], east),
        (np.s_[:-1, :], np.s_[1:, :], south),
    ):
        internal = needs_roundoff[first] & needs_roundoff[second]
        operand = 4.0 * epsilon * conductance * (np.abs(head[first]) + np.abs(head[second]))
        transfer_error = np.where(internal, operand, 0.0)
        grouped_roundoff[first] -= transfer_error
        grouped_roundoff[second] -= transfer_error
    group_residual = _component_sum(labels, residual)
    group_limit = _component_sum(labels, local_limit + np.maximum(grouped_roundoff, 0.0))
    return bool(np.all(np.abs(group_residual) <= group_limit))


def evaluate_picard_transient_balance(
    *, model, head, previous, conductivity, bottom, top, min_sat, dt, sy, ss,
    storage_coeff, head_tolerance, relative_tolerance=1e-3, local_head_tolerance=None,
    sfr_rates=None, absolute_tolerance=0., require_datum=False,
):
    """Evaluate recharge, faces and storage at the returned heads.

    A missing previous state denotes steady flow. The absolute tolerance is
    a volumetric rate, applied independently per cell, component and model.
    """
    from DARCY_WARP_PACKAGE.validation.head_checks import invalid_head_values
    from DARCY_WARP_PACKAGE.physics.storage_2d import exact_unconfined_storage_terms

    h = np.asarray(head, dtype=np.float64)
    old = h if previous is None else np.asarray(previous, dtype=np.float64)
    free = (model.active_host != 0) & (model.bc_mask_host == 0)
    valid_heads = not np.any(invalid_head_values(head=h[model.active_host != 0]))
    cap = np.maximum(top - bottom, min_sat) if top is not None else None
    saturation = np.clip(h - bottom, min_sat, cap)
    if previous is None:
        # Steady equations have no storage contribution to scale or residual.
        storage = np.zeros_like(h)
        storage_scale = 0.0
        dt = 1.0
    elif storage_coeff is None:
        storage, _, _ = exact_unconfined_storage_terms(
            head_new=h, head_old=old, bottom=bottom, top=top,
            specific_yield=sy, specific_storage=ss, dt=dt,
        )
        storage_scale = sy + ss * np.maximum(top - bottom, 0.0)
    else:
        storage = np.asarray(storage_coeff, dtype=np.float64) * (h - old) / dt
        storage_scale = storage_coeff
    area = float(model.dx) ** 2
    storage_volume = np.where(free, storage * area, 0.0)
    budget, residual, diagonal, boundary_scale = compute_mass_balance_budget(
        T_field=conductivity * saturation, R_field=model.R_field_host, head=h,
        active=model.active_host, bc_mask=model.bc_mask_host, bc_values=model.bc_values_host,
        dx=model.dx, wel_entries=model.wel_entries,
        recharge_field=model._recharge_input_host if model.wel_entries is not None else None,
        ghb_factor=model.ghb_factor_host, return_cells=True, component_budgets=True, local_flow_scale=require_datum or local_head_tolerance is not None,
        sfr_rates=sfr_rates,
        **model._head_dependent_boundary_fields(),
    )
    residual -= storage_volume
    # Use a positive storage sensitivity for the head-equivalent residual.
    storage_diagonal = np.zeros_like(h)
    np.divide(storage_volume, h - old, out=storage_diagonal, where=h != old)
    storage_diagonal[h == old] = np.broadcast_to(storage_scale, h.shape)[h == old] * area / dt
    diagonal += storage_diagonal
    equivalent = np.divide(residual, diagonal, out=np.zeros_like(residual), where=diagonal > 0.0)
    equivalent[(diagonal <= 0.0) & (residual != 0.0)] = np.inf
    head_rms = float(np.sqrt(np.mean(equivalent[free] ** 2))) if np.any(free) else 0.0
    flow_rms = float(np.sqrt(np.mean(residual[free] ** 2))) if np.any(free) else 0.0
    storage_in = float(np.sum(np.maximum(-storage_volume, 0.0)))
    storage_out = float(np.sum(np.maximum(storage_volume, 0.0)))
    total_in = budget["free_total_in"] + storage_in
    total_out = budget["free_total_out"] + storage_out
    throughflow = 0.5 * (total_in + total_out)
    acceptance_throughflow = 0.5 * (budget['free_acceptance_in'] + storage_in + budget['free_acceptance_out'] + storage_out)
    imbalance = budget['free_signed_balance'] - float(np.sum(storage_volume))
    storage_operand = np.where(free, storage_scale * (np.abs(h) + np.abs(old)) * (area / dt), 0.0)
    eps = np.finfo(np.asarray(head).dtype).eps
    floor = float(32.0 * eps * (acceptance_throughflow + boundary_scale + np.sum(storage_operand)))
    discrepancy = 0. if throughflow == 0. else 100. * imbalance / throughflow
    worst_component_pct = abs(discrepancy)
    components_ok = True
    component_balances = []
    if budget["component_count"] > 1:
        labels = budget["component_labels"]
        storage_net = _component_sum(labels, storage_volume)
        net = budget["component_net"] - storage_net
        component_throughflow = 0.5 * (budget["component_gross"] + _component_sum(labels, np.abs(storage_volume)))
        component_acceptance_flow = 0.5 * (budget['component_acceptance_flow'] + _component_sum(labels, np.abs(storage_volume)))
        component_floor = 32.0 * eps * (
            component_acceptance_flow + budget["component_operand"] + _component_sum(labels, storage_operand)
        )
        limits = np.maximum(component_floor, absolute_tolerance + relative_tolerance * component_acceptance_flow)
        components_ok = np.all(np.abs(net) <= limits)
        component_balances = [
            dict(external_net=float(external), storage_uptake=float(uptake),
                 imbalance=float(imbalance), tolerance=float(limit), throughflow=float(flow))
            for external, uptake, imbalance, limit, flow in zip(budget["component_net"], storage_net, net, limits, component_throughflow, strict=True)
        ]
        ratios = np.divide(np.abs(net), component_throughflow, out=np.zeros_like(net), where=component_throughflow > 0)
        worst_component_pct = float(100.0 * np.max(ratios))
    datum_ok = True
    if require_datum and budget["component_count"]:
        # At an exact contact of a Sy-only layer the storage potential
        # has a flat side. A zero defect alone cannot select a unique head.
        datum = budget["grounded"]
        if previous is not None:
            if storage_coeff is None:
                datum |= (h > bottom) & ((ss > 0.) | ((sy > 0.) & (h < top)))
            else:
                datum |= storage_diagonal > 0.
        if budget["component_count"] > 1:
            datum_ok = bool(np.all(_component_sum(budget["component_labels"], datum) > 0))
        else:
            datum_ok = bool(np.any(datum & free))
    local_ok = True
    if local_head_tolerance is not None:
        # A cell-centred balance is evaluated with physical face differences.
        # Permit rounding of the represented heads on top of the flux tolerance.
        local_scale = 0.5 * (budget["local_acceptance_flow"] + np.abs(storage_volume))
        field_epsilon = np.finfo(model.T_field_host.dtype).eps
        local_roundoff = 4.0 * field_epsilon * (budget["local_head_operand"] + storage_operand)
        local_limit = absolute_tolerance + relative_tolerance * local_scale
        if previous is not None:
            # At a pumped or recharged cell, unresolved water over the step
            # can become a head error even when neighbouring cells are highly
            # conductive. Bound that additional storage change by hclose.
            if 'local_source_gross' in budget:
                source_cells = (budget['local_source_gross'] > 0.) & (storage_diagonal > 0.)
            else:
                source_cells = (model.R_field_host != 0.0) & (storage_diagonal > 0.0)
            if sfr_rates is not None:
                source_cells |= ((sfr_rates[2] + sfr_rates[3]) > 0.) & (storage_diagonal > 0.)
            local_limit[source_cells] = np.minimum(local_limit[source_cells],
                                                    storage_diagonal[source_cells] * local_head_tolerance)
        elif np.isfinite(local_head_tolerance):
            # In a source-free one-face dead end the exact steady solution is
            # the adjacent head. The flux vanishes at the solution, so a
            # relative flux check would demand exact equality. Here residual
            # divided by the face conductance is the actual local head error.
            east = budget["local_east"] > 0
            south = budget["local_south"] > 0
            degree = np.zeros(h.shape, dtype=np.uint8)
            degree[:, :-1] += east
            degree[:, 1:] += east
            degree[:-1, :] += south
            degree[1:, :] += south
            dead_end = (degree == 1) & (model.R_field_host == 0.0)
            if sfr_rates is not None:
                dead_end &= (sfr_rates[2] + sfr_rates[3]) == 0.
            for enabled, mask in ((model.use_ghb, model.gh_mask_host), (model.use_drn, model.drn_mask_host),
                                  (model.use_riv, model.riv_mask_host)):
                if enabled and mask is not None:
                    dead_end &= mask == 0
            local_limit[dead_end] = np.maximum(local_limit[dead_end], diagonal[dead_end] * local_head_tolerance)
        local_ok = _rounded_cell_balances_close(
            residual=residual, free=free, head=h, budget=budget,
            local_limit=local_limit, roundoff=local_roundoff, epsilon=field_epsilon,
        )
    balance_accepted = bool(valid_heads and datum_ok and local_ok and components_ok
                            and np.isfinite([imbalance, floor]).all()
                            and abs(imbalance) <= max(floor, absolute_tolerance + relative_tolerance * acceptance_throughflow))
    return dict(accepted=bool(balance_accepted and np.isfinite([head_rms, flow_rms]).all()
                              and head_rms <= head_tolerance),
        balance_accepted=balance_accepted, local_balance_accepted=local_ok,
        head_residual_rms=head_rms, flow_residual_rms=flow_rms, total_in=total_in, total_out=total_out,
        storage_in=storage_in, storage_out=storage_out, in_minus_out=imbalance,
        physical_throughflow=throughflow, acceptance_throughflow=acceptance_throughflow,
        percent_discrepancy=discrepancy, component_count=budget["component_count"],
        worst_component_percent_discrepancy=worst_component_pct, component_balances=component_balances,
        flow_roundoff_floor=floor, relative_tolerance=relative_tolerance, absolute_tolerance=absolute_tolerance,
        component_balance_accepted=bool(components_ok), datum_valid=datum_ok, active_heads_valid=valid_heads,
    )


def evaluate_alternate_transient_balance(*, model, head, previous, conductivity, bottom, top,
                                         min_sat, dt, sy, ss, budget_percent, head_tolerance=np.inf, sfr_rates=None):
    """Check the nonlinear physical balance using the free-cell exchange rates."""
    return evaluate_picard_transient_balance(
        model=model, head=head, previous=previous, conductivity=conductivity, bottom=bottom, top=top,
        min_sat=min_sat, dt=dt, sy=sy, ss=ss, storage_coeff=None, head_tolerance=np.inf,
        relative_tolerance=budget_percent / 100.0, local_head_tolerance=head_tolerance, sfr_rates=sfr_rates,
    )


def check_nonlinear_fallback(head, info, balance_check):
    """Apply the requesting backend's physical tolerance to a fallback result."""
    if not info.get("converged", False):
        return info
    # The fallback owns its nonlinear head tolerance (the requesting solver
    # may deliberately have a much tighter tolerance to trigger recovery).
    balance = balance_check(candidate=head, head_tolerance=info.get("picard_head_tol", np.inf))
    result = dict(info, physical_period_balance=balance, converged=balance["accepted"])
    if not balance["accepted"]:
        result["production_acceptance_passed"] = False
        result["failure_reason"] = "local_water_balance"
    return result


def correct_closed_component_storage(*, model, head, previous, conductivity, bottom, top, dt, sy, ss):
    """Resolve the constant-head mode of a closed component from exact storage."""
    from scipy.optimize import brentq
    from DARCY_WARP_PACKAGE.physics.storage_2d import exact_unconfined_storage_terms

    active = model.active_host != 0
    fixed = active & (model.bc_mask_host != 0)
    positive = active & (conductivity > 0.0)
    east = positive[:, :-1] & positive[:, 1:]
    south = positive[:-1, :] & positive[1:, :]
    labels, count = _free_components(active & ~fixed, east, south)
    anchored = np.zeros(active.shape, dtype=bool)
    anchored[:, :-1] |= east & fixed[:, 1:]
    anchored[:, 1:] |= east & fixed[:, :-1]
    anchored[:-1, :] |= south & fixed[1:, :]
    anchored[1:, :] |= south & fixed[:-1, :]
    for enabled, mask in ((model.use_ghb, model.gh_mask_host),
                          (model.use_drn, model.drn_mask_host), (model.use_riv, model.riv_mask_host)):
        if enabled and mask is not None:
            anchored |= mask != 0
    closed = np.setdiff1d(np.arange(1, count + 1), np.unique(labels[anchored]))
    adjusted = np.array(head, dtype=np.float64, copy=True)
    for label in closed:
        selected = labels == label
        current = adjusted[selected]
        old, lower, upper = previous[selected], bottom[selected], top[selected]
        source = np.sum(model.R_field_host[selected], dtype=np.float64)
        def defect(offset):
            terms, _, _ = exact_unconfined_storage_terms(
                head_new=current + offset, head_old=old, bottom=lower, top=upper,
                specific_yield=sy, specific_storage=ss, dt=dt,
            )
            return float(np.sum(terms) - source)

        at_zero = defect(0.0)
        if at_zero == 0.0:
            continue
        # Beyond the bottom and top, the storage law has reached its end
        # segments. Expand only if confined specific storage can add capacity.
        span = max(1.0, float(np.max(np.maximum(np.abs(lower - current), np.abs(upper - current)))))
        direction = -np.sign(at_zero)
        endpoint = direction * span
        for _ in range(32 if ss > 0.0 else 1):
            if direction * defect(endpoint) >= 0.0:
                left, right = sorted((0.0, endpoint))
                adjusted[selected] += brentq(f=defect, a=left, b=right, xtol=np.finfo(float).eps)
                break
            endpoint *= 2.0
    return adjusted


def add_exact_storage_to_budget(
    budget: pd.DataFrame,
    storage_flux: np.ndarray,
) -> pd.DataFrame:
    """Add exact nonlinear storage uptake/release to a steady package budget.

    Positive Stage-1 storage flux is water retained in the aquifer (an outflow
    from the flow balance); negative storage flux is release (an inflow).
    """
    if len(budget) != 1:
        raise ValueError("budget must contain exactly one aggregate row.")
    storage = np.asarray(storage_flux, dtype=np.float64)
    storage_out = float(np.sum(np.maximum(storage, 0.0)))
    storage_in = float(np.sum(np.maximum(-storage, 0.0)))
    result = budget.copy()
    result.loc[result.index[0], "storage_in"] = storage_in
    result.loc[result.index[0], "storage_out"] = storage_out
    total_in = float(result.iloc[0]["total_in"]) + storage_in
    total_out = float(result.iloc[0]["total_out"]) + storage_out
    imbalance = total_in - total_out
    denominator = 0.5 * (total_in + total_out)
    for key, storage_rate in (("free_total_in", storage_in), ("free_total_out", storage_out)):
        if key in result:
            result.loc[result.index[0], key] += storage_rate
    result.loc[result.index[0], "total_in"] = total_in
    result.loc[result.index[0], "total_out"] = total_out
    result.loc[result.index[0], "in_minus_out"] = imbalance
    result.loc[result.index[0], "percent_discrepancy"] = (
        modflow_percent_discrepancy(inflow=total_in, outflow=total_out)
    )
    result.loc[result.index[0], "throughflow"] = 0.5 * (total_in + total_out)
    result.loc[result.index[0], "imbalance_fraction"] = (
        0.0 if (total_in + total_out) == 0.0 else imbalance / (0.5 * (total_in + total_out))
    )
    return result
