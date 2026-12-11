"""Precision and optional device support for native transport."""

from .precision import PrecisionPolicy, resolve_dtype

__all__ = ["PrecisionPolicy", "resolve_dtype"]
