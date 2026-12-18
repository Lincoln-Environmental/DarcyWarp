# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure host-side unconfined storage relations shared by 2D solvers."""

from __future__ import annotations

import numpy as np


def specific_storage_potential(
    *,
    head: np.ndarray,
    bottom: np.ndarray,
    top: np.ndarray,
    specific_storage: float,
) -> np.ndarray:
    """Specific-storage potential per unit plan area for a convertible layer."""
    head_arr = np.asarray(head, dtype=np.float64)
    bottom_arr = np.asarray(bottom, dtype=np.float64)
    top_arr = np.asarray(top, dtype=np.float64)
    thickness = np.maximum(top_arr - bottom_arr, 0.0)
    rel = head_arr - bottom_arr
    ss = float(specific_storage)
    phi = np.zeros(np.broadcast_shapes(head_arr.shape, bottom_arr.shape, top_arr.shape), dtype=np.float64)
    rel_b = np.broadcast_to(rel, phi.shape)
    thickness_b = np.broadcast_to(thickness, phi.shape)
    partial = (rel_b > 0.0) & (rel_b < thickness_b)
    full = rel_b >= thickness_b
    phi[partial] = 0.5 * ss * rel_b[partial] * rel_b[partial]
    phi[full] = (
        0.5 * ss * thickness_b[full] * thickness_b[full]
        + ss * thickness_b[full] * (rel_b[full] - thickness_b[full])
    )
    return phi


def secant_specific_yield_coeff(
    *,
    head_ref: np.ndarray,
    head_old: np.ndarray,
    bottom: np.ndarray,
    top: np.ndarray,
    specific_yield: float,
    secant_eps: float = 1.0e-12,
) -> np.ndarray:
    """Return the MF6-compatible secant specific-yield coefficient."""
    head_ref_arr = np.asarray(head_ref, dtype=np.float64)
    head_old_arr = np.asarray(head_old, dtype=np.float64)
    bottom_arr = np.asarray(bottom, dtype=np.float64)
    top_arr = np.asarray(top, dtype=np.float64)
    upper = np.maximum(top_arr, bottom_arr)
    # Subtract clipped heads before shifting the datum. A thick aquifer
    # otherwise hides small changes even when the heads are representable.
    step = np.clip(head_ref_arr, bottom_arr, upper) - np.clip(head_old_arr, bottom_arr, upper)
    dh = np.broadcast_to(head_ref_arr - head_old_arr, step.shape)
    coeff = np.zeros_like(step, dtype=np.float64)
    moving = np.abs(dh) > float(secant_eps)
    np.divide(step, dh, out=coeff, where=moving)
    coeff *= float(specific_yield)
    fallback = (~moving) & (head_ref_arr > bottom_arr) & (head_ref_arr < top_arr)
    coeff[fallback] = float(specific_yield)
    return np.clip(coeff, 0.0, float(specific_yield))


def _storage_integrals(head_new, head_old, bottom, top):
    """Change in saturated thickness and its integral between the heads.

    Subtracting the two full potentials loses small head changes when
    a thick saturated layer is nearly stationary.
    """
    upper = np.maximum(top, bottom)
    low = np.clip(head_old, bottom, upper)
    high = np.clip(head_new, bottom, upper)
    step = high - low
    partial = .5 * ((high - bottom) + (low - bottom)) * step
    full = (upper - bottom) * (np.maximum(head_new, upper) - np.maximum(head_old, upper))
    return step, partial + full


def secant_specific_storage_coeff(
    *,
    head_ref: np.ndarray,
    head_old: np.ndarray,
    bottom: np.ndarray,
    top: np.ndarray,
    specific_storage: float,
    secant_eps: float = 1.0e-12,
) -> np.ndarray:
    """Return the MF6-compatible secant specific-storage coefficient."""
    head_ref_arr = np.asarray(head_ref, dtype=np.float64)
    head_old_arr = np.asarray(head_old, dtype=np.float64)
    bottom_arr = np.asarray(bottom, dtype=np.float64)
    top_arr = np.asarray(top, dtype=np.float64)
    thickness = np.maximum(top_arr - bottom_arr, 0.0)
    dh = head_ref_arr - head_old_arr
    _, integral = _storage_integrals(head_ref_arr, head_old_arr, bottom_arr, top_arr)
    dh = np.broadcast_to(dh, integral.shape)
    change = float(specific_storage) * integral
    coeff = np.zeros_like(change, dtype=np.float64)
    moving = np.abs(dh) > float(secant_eps)
    coeff[moving] = change[moving] / dh[moving]
    fallback = ~moving
    if np.any(fallback):
        saturated_thickness = np.broadcast_to(np.clip(head_ref_arr - bottom_arr, 0.0, thickness), dh.shape)
        coeff[fallback] = float(specific_storage) * saturated_thickness[fallback]
    return np.maximum(coeff, 0.0)


def exact_unconfined_storage_terms(
    *,
    head_new: np.ndarray,
    head_old: np.ndarray,
    bottom: np.ndarray,
    top: np.ndarray,
    specific_yield: float,
    specific_storage: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return total, Sy, and Ss storage terms per unit plan area and time."""
    head_new_arr = np.asarray(head_new, dtype=np.float64)
    head_old_arr = np.asarray(head_old, dtype=np.float64)
    bottom_arr = np.asarray(bottom, dtype=np.float64)
    top_arr = np.asarray(top, dtype=np.float64)
    step, integral = _storage_integrals(head_new_arr, head_old_arr, bottom_arr, top_arr)
    sy_term = float(specific_yield) * step / float(dt)
    ss_term = float(specific_storage) * integral / float(dt)
    return sy_term + ss_term, sy_term, ss_term
