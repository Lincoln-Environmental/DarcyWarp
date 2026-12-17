# SPDX-License-Identifier: AGPL-3.0-only
from dataclasses import dataclass

import numpy as np


def _require_finite(name: str, values: np.ndarray) -> None:
    """Raise unless every entry of ``values`` is finite.

    :param name: field name for the error message.
    :param values: array to check.
    :raises ValueError: on NaN or +/-infinity.
    """
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite (no NaN or infinity)")


def _validate_parameter_values(
    *,
    paw_mm: np.ndarray,
    raw_mm: np.ndarray,
    kc: np.ndarray,
    mask: np.ndarray | None = None,
) -> None:
    """Validate Rushton parameter values (finite + physical ranges).

    :param paw_mm: plant available water [mm]; must be > 0.
    :param raw_mm: readily available water [mm]; must satisfy
        ``0 < raw <= paw``.
    :param kc: crop factor [-]; must be >= 0.
    :param mask: optional boolean mask restricting the checks (e.g. active
        cells); values outside the mask are ignored.
    :raises ValueError: on any violation, including NaN/inf.
    """
    sel = slice(None) if mask is None else mask
    for name, values in (
        ("paw_mm", paw_mm),
        ("raw_mm", raw_mm),
        ("kc", kc),
    ):
        _require_finite(name, values[sel])
    if np.any(paw_mm[sel] <= 0.0):
        raise ValueError("paw_mm must be greater than zero")
    if np.any(raw_mm[sel] <= 0.0) or np.any(raw_mm[sel] > paw_mm[sel]):
        raise ValueError("raw_mm must be greater than zero and no larger than paw_mm")
    if np.any(kc[sel] < 0.0):
        raise ValueError("kc must be non-negative")


@dataclass(frozen=True)
class GriddedRushtonParameters:
    """Gridded Rushton parameters on a ``(y, x)`` mesh with an active mask.

    Missing (NaN) or invalid values on **active** cells always fail; values
    outside the active mask are ignored.  No defaults are ever substituted
    for explicit spatial fields — defaults are only ever applied by a caller
    that constructs a constant array because no spatial field exists.

    :param paw_mm: plant available water [mm], ``(y, x)``.
    :param raw_mm: readily available water [mm], ``(y, x)``.
    :param kc: crop factor [-], ``(y, x)``.
    :param active_mask: boolean active-cell mask, ``(y, x)``.
    """

    paw_mm: np.ndarray
    raw_mm: np.ndarray
    kc: np.ndarray
    active_mask: np.ndarray

    def __post_init__(self) -> None:
        mask = np.array(self.active_mask, dtype=bool, copy=True)
        if mask.ndim != 2:
            raise ValueError(f"active_mask must be 2D (y, x), got shape {mask.shape}")
        object.__setattr__(self, "active_mask", mask)
        arrays = {}
        for name in ("paw_mm", "raw_mm", "kc"):
            arr = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if arr.shape != mask.shape:
                raise ValueError(
                    f"{name} shape {arr.shape} incompatible with active_mask shape {mask.shape}"
                )
            object.__setattr__(self, name, arr)
            arrays[name] = arr
        if not np.any(mask):
            raise ValueError("active_mask marks no active cells")
        _validate_parameter_values(mask=mask, **arrays)

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape ``(y, x)``."""
        return (int(self.active_mask.shape[0]), int(self.active_mask.shape[1]))
