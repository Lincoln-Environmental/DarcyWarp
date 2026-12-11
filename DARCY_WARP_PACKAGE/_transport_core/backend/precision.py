"""Explicit precision policies used by reference and GPU implementations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def resolve_dtype(dtype: str | Any) -> np.dtype:
    """Resolve a user precision name to a NumPy dtype.

    :param dtype: ``"float32"``, ``"float64"``, or a NumPy floating dtype.
    :raises ValueError: if the requested type is not a supported real precision.
    """
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(
            "Only float32 and float64 are supported by the initial release."
        )
    return resolved


@dataclass(frozen=True, slots=True)
class PrecisionPolicy:
    """Controls storage and reduction precision explicitly.

    :param storage_dtype: FP32 or FP64 dtype used for full field vectors.
    :param reduction_dtype: FP32 or FP64 dtype used for scalar dot products
        and norms. It must be at least as precise as ``storage_dtype``.
    """

    storage_dtype: np.dtype = np.dtype(np.float64)
    reduction_dtype: np.dtype = np.dtype(np.float64)

    def __post_init__(self) -> None:
        object.__setattr__(self, "storage_dtype", resolve_dtype(self.storage_dtype))
        object.__setattr__(self, "reduction_dtype", resolve_dtype(self.reduction_dtype))
        if self.reduction_dtype.itemsize < self.storage_dtype.itemsize:
            raise ValueError(
                "reduction_dtype must be at least as precise as storage_dtype."
            )

    @classmethod
    def from_name(cls, name: str) -> "PrecisionPolicy":
        """Create a uniform FP32 or FP64 policy.

        :param name: Supported floating-point precision name.
        """
        dtype = resolve_dtype(name)
        return cls(storage_dtype=dtype, reduction_dtype=dtype)
