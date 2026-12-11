"""Optional NVIDIA Warp vector primitives.

This module is deliberately lazy: importing the CPU package does not require
CUDA or Warp. The numerical operator contracts are shared with the CPU path;
these helpers provide the first backend seam for future matrix-free kernels.
"""

from __future__ import annotations

from typing import Any


def require_warp() -> Any:
    """Import Warp or raise an actionable installation error."""
    try:
        import warp as wp
    except ImportError as error:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "The Warp backend requires the optional 'warp-lang' dependency."
        ) from error
    return wp


def device_array(values: Any, *, device: str = "cuda:0", dtype: Any = None) -> Any:
    """Upload an array to Warp without importing Warp on CPU-only systems.

    :param values: Host values accepted by ``warp.array``.
    :param device: Destination Warp device identifier.
    :param dtype: Optional explicit Warp dtype.
    """
    wp = require_warp()
    kwargs = {"device": device}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return wp.array(values, **kwargs)


def synchronize(device: str = "cuda:0") -> None:
    """Make an explicit backend synchronization point.

    :param device: Warp device identifier to synchronize.
    """
    wp = require_warp()
    wp.synchronize_device(device)
