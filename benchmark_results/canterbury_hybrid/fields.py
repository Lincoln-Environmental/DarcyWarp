"""Transmissivity maps, Jacobians and paired prior draws in log10 units."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .hydraulics import study


def split(c):
    i, j, y, w = study._prepare_obs_arrays(c)
    cells = (c.active.ravel().cumsum() - 1).reshape(c.active.shape)[i, j]
    xy = np.column_stack([i, j])
    _, block, counts = np.unique(
        xy // 50, axis=0, return_inverse=True, return_counts=True
    )
    rng = np.random.default_rng(530)
    order = rng.permutation(len(counts))
    for _ in range(100):
        if np.min(abs(np.cumsum(counts[order]) - len(i) / 5)) < 1:
            break
        order = rng.permutation(len(counts))
    n = 1 + np.argmin(abs(np.cumsum(counts[order]) - len(i) / 5))
    test = np.isin(block, order[:n])
    return cells, xy, y, w, test


def knots(shape, grid):
    r, c = grid
    return np.indices(grid).reshape(2, -1).T * (
        (np.array(shape) - 1.0) / [r - 1, c - 1]
    )


def local_map(points, grid, shape, mask):
    """Bilinear basis. Fold any missing corner into its nearest live pilot."""
    y, x = (points * ((np.array(grid) - 1.0) / (np.array(shape) - 1.0))).T
    i = np.minimum(y.astype(int), grid[0] - 2)
    j = np.minimum(x.astype(int), grid[1] - 2)
    dy, dx = y - i, x - j
    nearest = cKDTree(np.argwhere(mask)).query(np.indices(grid).reshape(2, -1).T)[1]
    indices = (i * grid[1] + j)[:, None] + [0, 1, grid[1], grid[1] + 1]
    weights = np.column_stack(
        [(1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx]
    )
    return csr_matrix(
        (weights.ravel(), nearest[indices].ravel(), np.arange(0, 4 * len(x) + 1, 4)),
        shape=(len(x), mask.sum()),
    )


class Pilots:
    def __init__(self, c, kind):
        if kind not in ("original", "fine"):
            raise ValueError(kind)
        shape = c.active.shape
        points = np.argwhere(c.active)
        grid = (10, 15) if kind == "original" else (34, 51)
        mask = study._compute_pilot_active_mask(
            active=c.active, nx_p=grid[1], ny_p=grid[0]
        )
        self.mask, self.n = mask, int(mask.sum())
        self.positions = knots(shape, grid)[mask.ravel()]
        self.bounds = (2.0, 4.0)
        self.scale = 0.2
        if kind == "original":
            # Same multiquadric, with double precision and neutral inactive knots.
            xy = knots(shape, grid)
            inv = np.linalg.inv(np.hypot(1.0, cdist(xy, xy) / 30.0))
            self.matrix = np.empty((len(points), self.n))
            self.offset = np.empty(len(points))
            for k in range(0, len(points), 4096):
                chunk = slice(k, k + 4096)
                b = np.hypot(1.0, cdist(points[chunk], xy) / 30.0) @ inv
                self.matrix[chunk] = b[:, mask.ravel()]
                self.offset[chunk] = 3.0 * b[:, ~mask.ravel()].sum(axis=1)
        else:
            self.matrix = local_map(points, grid, shape, mask)
            self.offset = 0.0
        ids = np.full(grid, -1)
        ids[mask] = np.arange(self.n)
        i = np.r_[ids[:-1].ravel(), ids[:, :-1].ravel()]
        j = np.r_[ids[1:].ravel(), ids[:, 1:].ravel()]
        live = (i >= 0) & (j >= 0)
        self.i, self.j = i[live], j[live]
        self.prior = None

    def field(self, x):
        z = self.offset + self.matrix @ x
        t = 10.0 ** np.clip(z, 2.0, 4.0)
        self.slope = np.log(10.0) * t * ((z > 2.0) & (z < 4.0))
        return t

    def jvp(self, v):
        return self.slope * (self.matrix @ v)

    def vjp(self, g):
        return self.matrix.T @ (self.slope * g)

    def penalty(self, x):
        d = (x[self.i] - x[self.j]) / self.scale
        g = np.bincount(self.i, d, self.n) - np.bincount(self.j, d, self.n)
        return d @ d, 2.0 * g / self.scale

    def start(self, name):
        if name == "flat":
            return np.full(self.n, 3.0)
        return 3.0 + 0.65 * np.cos(np.pi * self.positions[:, 1] / 907)

    def root(self):
        # Complete the intrinsic graph prior for simulation only. The constant
        # mode has a 0.25 dex SD. No mean penalty is added to the archived MAP.
        if self.prior is None:
            d = np.eye(self.n)[self.i] - np.eye(self.n)[self.j]
            precision = (d.T @ d) / self.scale**2 + 1.0 / (0.25 * self.n) ** 2
            self.prior = np.linalg.cholesky(np.linalg.inv(precision))
        return self.prior


class Cells:
    """Independent white controls mapped through a masked Gaussian square root."""

    def __init__(self, c):
        self.a = c.active.astype(bool)
        self.positions = np.argwhere(self.a)
        self.n = len(self.positions)
        self.bounds = (-6.0, 6.0)
        self.sd = 12.0
        var = gaussian_filter(
            self.a.astype(float), self.sd / np.sqrt(2), mode="constant"
        )
        self.norm = 0.30 * np.sqrt(4 * np.pi * self.sd**2 / var[self.a])

    def root(self):
        from scipy.sparse import eye

        return eye(self.n, format="csr")

    def smooth(self, x):
        a = np.zeros(self.a.shape)
        a[self.a] = x
        return gaussian_filter(a, self.sd, mode="constant")[self.a]

    def field(self, x):
        z = 3.0 + self.norm * self.smooth(x)
        t = 10.0 ** np.clip(z, 2.0, 4.0)
        self.slope = np.log(10.0) * t * ((z > 2.0) & (z < 4.0)) * self.norm
        return t

    def jvp(self, v):
        return self.slope * self.smooth(v)

    def vjp(self, g):
        return self.smooth(self.slope * g)

    def penalty(self, x):
        return x @ x, 2.0 * x

    def start(self, name):
        if name == "flat":
            return np.zeros(self.n)
        return 0.65 * np.cos(np.pi * self.positions[:, 1] / 907) / self.norm
