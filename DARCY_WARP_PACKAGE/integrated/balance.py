# SPDX-License-Identifier: AGPL-3.0-only
"""Independent water audits. Volumes are in cubic metres throughout."""

from dataclasses import dataclass
from math import fsum

import numpy as np


class BalanceError(RuntimeError):
    """An accepted transfer or local balance failed verification."""


@dataclass(frozen=True, order=True)
class Residual:
    """Largest absolute local error, with the component, array index and sign."""

    magnitude: float = 0.0
    component: str = ""
    index: tuple = ()
    signed: float = 0.0


def check(name, residual, throughput, *, exact=False):
    """Use an absolute allowance near zero and gross throughput elsewhere."""
    a, b = np.broadcast_arrays(np.asarray(residual, float), np.asarray(throughput, float))
    tol = 1e-10 + 1e-12 * b if exact else 1e-8 + 1e-8 * b
    bad = ~np.isfinite(a) | ~np.isfinite(b) | (b < 0) | (abs(a) > tol)
    if bad.any():
        idx = np.unravel_index(np.argmax(bad), a.shape)
        raise BalanceError(f"{name} at {idx}: {a[idx]:.12g} m³ (limit {tol[idx]:.4g})")
    if not a.size or exact:
        return Residual()
    idx = np.unravel_index(np.argmax(abs(a)), a.shape)
    return Residual(abs(float(a[idx])), name, tuple(map(int, idx)), float(a[idx]))


def paired(name, sent, received):
    a, b = np.asarray(sent), np.asarray(received)
    if a.shape != b.shape:
        raise BalanceError(f"{name} shape mismatch")
    return check(name, a - b, abs(a) + abs(b), exact=True)


@dataclass(frozen=True)
class Budget:
    """External transfers and actual accumulation, each positive in its named direction."""

    precipitation: float
    upstream: float
    boundary_in: float
    direct_et: float
    root_et: float
    application_loss: float
    export: float
    boundary_out: float
    surface_change: float
    soil_change: float
    aquifer_change: float
    channel_change: float

    @property
    def residual(self):
        return fsum(
            (
                self.precipitation,
                self.upstream,
                self.boundary_in,
                -self.direct_et,
                -self.root_et,
                -self.application_loss,
                -self.export,
                -self.boundary_out,
                -self.surface_change,
                -self.soil_change,
                -self.aquifer_change,
                -self.channel_change,
            )
        )

    def verify(self):
        check("catchment", self.residual, fsum(abs(x) for x in vars(self).values()))

    @classmethod
    def total(cls, budgets):
        rows = tuple(budgets)
        result = cls(
            **{name: fsum(getattr(b, name) for b in rows) for name in cls.__dataclass_fields__}
        )
        result.verify()
        return result
