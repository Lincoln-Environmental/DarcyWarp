# SPDX-License-Identifier: AGPL-3.0-or-later
"""Linear Picard correction for strips too thin to coarsen in both axes."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded

from DARCY_WARP_PACKAGE.physics.budgets_2d import compute_mass_balance_budget


def solve_strip(*, model, head, previous, storage, dt):
    """Solve for a head increment, preserving small fluxes on a large head datum.

    Order along the short axis first. Fixed and inactive cells get identity
    rows and zero increments. Their connections to free rows contribute only
    to the diagonal and the physical residual. Check the returned nonlinear
    solution independently, as for a multigrid step.
    """
    h = np.asarray(head, dtype=np.float64)
    free = (model.active_host != 0) & (model.bc_mask_host == 0)
    budget, rhs, diag, _ = compute_mass_balance_budget(
        T_field=model.T_field_host, R_field=model.R_field_host, head=h,
        active=model.active_host, bc_mask=model.bc_mask_host, bc_values=model.bc_values_host,
        dx=model.dx, ghb_factor=model.ghb_factor_host, return_cells=True,
        component_budgets=True, local_flow_scale=True,
        **model._head_dependent_boundary_fields(),
    )
    if previous is not None:
        factor = np.asarray(storage, dtype=np.float64) * (float(model.dx)**2 / dt)
        diag += factor
        rhs -= factor * (h - previous)
    east, south = budget['local_east'], budget['local_south']
    if h.shape[0] < h.shape[1]:
        free, diag, rhs, east, south = free.T, diag.T, rhs.T, south.T, east.T
    width = free.shape[1]
    band = np.zeros((width + 1, h.size), dtype=np.float64)
    band[0] = np.where(free, diag, 1.).ravel()
    band[1].reshape(free.shape)[:, :-1] = -np.where(free[:, :-1] & free[:, 1:], east, 0.)
    band[width].reshape(free.shape)[:-1] = -np.where(free[:-1] & free[1:], south, 0.)
    rhs[~free] = 0.
    try:
        if h.size == 1:
            # LAPACK's tridiagonal wrapper requires a nonempty off-diagonal.
            pivot = band[0, 0]
            if not np.isfinite(pivot) or pivot <= 0.:
                raise np.linalg.LinAlgError("Invalid scalar Picard diagonal")
            delta = rhs.ravel() / pivot
        else:
            delta = solveh_banded(band, rhs.ravel(), lower=True, overwrite_ab=True)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Ungrounded or singular Picard strip. Check prescribed heads and storage.") from exc
    delta = delta.reshape(free.shape)
    if h.shape[0] < h.shape[1]:
        delta = delta.T
    return h + delta
