# SPDX-License-Identifier: AGPL-3.0-only
"""Conservative projection between aligned-axis grids in one metric coordinate system."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, kron

from .balance import paired


@dataclass(frozen=True)
class Grid:
    """Increasing edges in array column/row directions, in metres. No reprojection."""

    x: np.ndarray
    y: np.ndarray

    def __post_init__(self):
        for name in ("x", "y"):
            edge = np.array(getattr(self, name), dtype=float, copy=True)
            if (
                edge.ndim != 1
                or len(edge) < 2
                or not np.isfinite(edge).all()
                or np.any(np.diff(edge) <= 0)
            ):
                raise ValueError("grid edges must be finite, increasing vectors")
            edge.setflags(write=False)
            object.__setattr__(self, name, edge)

    @property
    def area(self):
        return np.outer(np.diff(self.y), np.diff(self.x))

    @property
    def shape(self):
        return len(self.y) - 1, len(self.x) - 1


def _overlap(source, target):
    row, col, data = [], [], []
    for j, (a, b) in enumerate(zip(source[:-1], source[1:])):
        start = max(0, np.searchsorted(target, a, side="right") - 1)
        stop = min(len(target) - 1, np.searchsorted(target, b))
        for i in range(start, stop):
            width = min(target[i + 1], b) - max(target[i], a)
            if width > 0:
                row.append(i)
                col.append(j)
                data.append(width / (b - a))
    return csr_matrix((data, (row, col)), shape=(len(target) - 1, len(source) - 1))


class RechargeMap:
    def __init__(self, source, target, active, receivers):
        self.source = source
        self.target = target
        self.active = np.array(active, bool, copy=True)
        self.receivers = np.array(receivers, bool, copy=True)
        if self.active.shape != source.shape or self.receivers.shape != target.shape:
            raise ValueError("mask shape does not match grid")
        self.weights = kron(
            _overlap(source.y, target.y), _overlap(source.x, target.x), format="csr"
        )
        coverage = np.asarray(self.weights.sum(axis=0)).reshape(source.shape)
        if np.any(abs(coverage[self.active] - 1) > 1e-12):
            raise ValueError("groundwater footprint must cover every active soil cell")

    def volumes(self, recharge_m3):
        v = np.asarray(recharge_m3, float)
        if (
            v.shape != self.source.shape
            or not np.isfinite(v).all()
            or np.any(v < 0)
            or np.any(v[~self.active] != 0)
        ):
            raise ValueError("invalid soil recharge volume")
        mapped = (self.weights @ v.ravel()).reshape(self.target.shape)
        if np.any(mapped[~self.receivers] != 0):
            raise ValueError("recharge delivered to inactive or prescribed-head receiver")
        paired("recharge projection", v.sum(), mapped.sum())
        return mapped
