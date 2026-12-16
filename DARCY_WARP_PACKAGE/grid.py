# SPDX-License-Identifier: AGPL-3.0-or-later
"""Horizontal DIS geometry. No Warp, GIS or solver dependencies."""

import itertools

import numpy as np


def spacing(value, count, name):
    """Own an axis, retaining the scalar fast path for constant spacing."""
    a = np.asarray(value, dtype=np.float64)
    if a.shape not in ((), (count,)) or not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError(f"{name} must be finite and > 0, scalar or length {count}")
    if a.ndim == 0 or np.all(a == a[0]):
        return float(a.flat[0])
    return np.frombuffer(a.tobytes(), dtype=np.float64)


def cell_area(dx, dy, shape, dtype=np.float64):
    """Scalar or (ny,nx) plan area, including grids with only one refined axis."""
    if np.ndim(dx) == np.ndim(dy) == 0:
        return dtype(dx) * dtype(dy)
    return np.broadcast_to(
        np.asarray(dy, dtype=dtype).reshape(-1, 1) * np.asarray(dx, dtype=dtype), shape[-2:]
    )


def areas_at(dx, dy, row, col):
    """Gather without forming an area raster for sparse or list boundaries."""
    return (dx if np.ndim(dx) == 0 else np.asarray(dx)[col]) * (
        dy if np.ndim(dy) == 0 else np.asarray(dy)[row]
    )


def face_metrics(dx, dy, axis, shape, left, right, mask):
    """Return owner and neighbour widths and shared face span (area for z).

    Broadcast 1-D spacing as views. Materialise only the connected faces
    on this axis at assembly time. Constant axes stay scalar.
    """
    if not axis:
        area = cell_area(dx, dy, shape, np.longdouble)
        if np.ndim(area):
            area = np.broadcast_to(area, shape)[left][mask]
        return None, None, area

    def metric(value, direction, side):
        if np.ndim(value) == 0:
            return np.longdouble(value)
        a = np.asarray(value, dtype=np.longdouble)
        return np.broadcast_to(a if direction == 2 else a[:, None], shape)[side][mask]

    distance, span = (dx, dy) if axis == 2 else (dy, dx)
    return metric(distance, axis, left), metric(distance, axis, right), metric(span, 3 - axis, left)


def _axis(widths, name):
    a = np.asarray(widths, dtype=float)
    if a.ndim != 1 or not a.size or not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError(f"{name} must contain positive finite widths")
    return np.frombuffer(a.tobytes(), dtype=np.float64)


def _row_overlap(old, new):
    """Sparse overlap lengths, ordered from low to high coordinate."""
    from scipy.sparse import csr_matrix

    if not np.allclose(old[[0, -1]], new[[0, -1]], atol=1e-8, rtol=0):
        raise ValueError("Remapping requires the same extent")
    cuts = np.union1d(old, new)
    mid = cuts[:-1] + np.diff(cuts) / 2
    indices = tuple(np.searchsorted(a[1:-1], mid) for a in (new, old))
    return csr_matrix((np.diff(cuts), indices), shape=(len(new) - 1, len(old) - 1))


def _remap_rectangles(values, source, target, extensive):
    """Conservative overlap with a local mesh on at least one side."""
    import shapely as sh
    from scipy.sparse import csr_matrix

    if not np.allclose(source.extent, target.extent, atol=1.0e-8, rtol=0.0):
        raise ValueError("Remapping requires the same extent")
    old, new = source.cell_areas, target.cell_areas
    a = np.asarray(values, dtype=float)
    if a.shape[-old.ndim :] != old.shape or not np.isfinite(a).all():
        raise ValueError("Expected finite source-grid fields")
    # Reuse the local spatial index in either direction. Intersect
    # axis-aligned boxes numerically, including partial edge cells.
    if isinstance(source, RectilinearGrid):
        tree, other = target._spatial_index(), source
    else:
        tree, other = source._spatial_index(), target
    if isinstance(other, RectilinearGrid):
        x, y = other.x_edges, other.y_edges
        boxes = sh.box(x[:-1], y[1:, None], x[1:], y[:-1, None]).ravel()
    else:
        boxes = other._spatial_index().geometries
    a_index, b_index = tree.query(boxes)
    u, v = sh.bounds(boxes)[a_index], sh.bounds(tree.geometries)[b_index]
    lengths = np.minimum(u[:, 2:], v[:, 2:]) - np.maximum(u[:, :2], v[:, :2])
    keep = np.all(lengths > 0.0, axis=1)
    rows, cols = (b_index, a_index) if other is source else (a_index, b_index)
    overlap = csr_matrix(
        (lengths[keep].prod(axis=1), (rows[keep], cols[keep])), shape=(new.size, old.size)
    )
    if extensive:
        a = a / old
    result = (overlap @ a.reshape(-1, old.size).T).T.reshape((*a.shape[: -old.ndim], *new.shape))
    return result if extensive else result / new


class _FeatureMapping:
    """Map point and linear stresses to structured cells or local leaves."""

    def well_entries(self, wells):
        """Map (x,y,layer,volumetric_rate) records, retaining duplicate wells."""
        entries = []
        for x, y, layer, q in wells:
            cell = tuple(map(int, np.atleast_1d(self.world_to_cell(x, y))))
            if not isinstance(layer, (int, np.integer)) or layer < 0 or not np.isfinite(q):
                raise ValueError("Expected a nonnegative layer and a finite rate")
            entries.append(((int(layer), *cell), float(q)))
        return entries

    def line_entries(self, line, *, layer, conductance_per_length, levels):
        """Integrate boundary conductance and sample levels at each midpoint.

        levels(chainage) returns (elevation,) for DRN, (stage, bottom) for
        RIV or (external_head,) for a linear GHB. Sum coincident linear
        boundary conductances and their head-weighted rates when rasterising.
        """
        if not np.isfinite(conductance_per_length) or conductance_per_length < 0:
            raise ValueError("Expected finite nonnegative conductance per length")
        return [
            ((layer, *cell), (b - a) * conductance_per_length, *levels(0.5 * (a + b)))
            for *cell, a, b in self.intersect_line(line)
        ]

    def stream_network(
        self, line, *, layer, upstream_bed, slope, width, bed_k, bed_thickness, manning_n
    ):
        """Rebuild a contiguous, unbranched SFR channel in downstream order."""
        from .physics.sfr import Reach, SFRNetwork

        reaches = []
        previous = None
        for *cell, a, b in self.intersect_line(line):
            if previous is not None and not np.isclose(a, previous, rtol=1e-14, atol=1e-12):
                raise ValueError(
                    "Stream leaves and re-enters the grid. Supply external routing explicitly."
                )
            reaches.append(
                Reach(
                    length=b - a,
                    width=width,
                    bed_top=upstream_bed - slope * 0.5 * (a + b),
                    bed_thickness=bed_thickness,
                    bed_k=bed_k,
                    slope=slope,
                    manning_n=manning_n,
                    cell=(layer, *cell),
                )
            )
            previous = b
        if not reaches:
            raise ValueError("Stream does not cross the grid")
        return SFRNetwork(
            reaches=reaches, connections=[(i, i + 1, 1.0) for i in range(len(reaches) - 1)]
        )


class RectilinearGrid(_FeatureMapping):
    """Axis-aligned MODFLOW grid in projected units, row zero at the north.

    x_origin and y_origin are the lower-left coordinates. DELR runs west
    to east and DELC runs north to south. Interior ties belong to the
    eastern/southern cell. Outer edges are included.
    """

    def __init__(self, *, delr, delc, x_origin=0.0, y_origin=0.0):
        self.delr = _axis(delr, "delr")
        self.delc = _axis(delc, "delc")
        self.nx, self.ny = len(self.delr), len(self.delc)
        self.x_edges = float(x_origin) + np.r_[0.0, np.cumsum(self.delr)]
        self.y_edges = (float(y_origin) + np.r_[0.0, np.cumsum(self.delc[::-1])])[::-1]
        for edges in (self.x_edges, self.y_edges[::-1]):
            if not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0):
                raise ValueError("Unrepresentable grid coordinates")
            edges.setflags(write=False)
        self.y_edges.setflags(write=False)

    @classmethod
    def uniform(cls, *, nx, ny, dx, dy=None, **origin):
        return cls(delr=np.full(nx, dx), delc=np.full(ny, dx if dy is None else dy), **origin)

    @property
    def x_centres(self):
        return self.x_edges[:-1] + self.delr / 2

    @property
    def y_centres(self):
        return self.y_edges[:-1] - self.delc / 2

    @property
    def cell_areas(self):
        return np.outer(self.delc, self.delr)

    @property
    def extent(self):
        return self.x_edges[0], self.y_edges[-1], self.x_edges[-1], self.y_edges[0]

    @property
    def solver_kwargs(self):
        """Horizontal arguments for WarpDarcySolver3D."""
        return {"nx": self.nx, "ny": self.ny, "dx": self.delr, "dy": self.delc}

    def world_to_cell(self, x, y):
        x, y = np.broadcast_arrays(x, y)
        west, south, east, north = self.extent
        if not np.all((west <= x) & (x <= east) & (south <= y) & (y <= north)):
            raise ValueError("Point outside grid extent")
        return (
            self.ny - 1 - np.searchsorted(self.y_edges[-2:0:-1], y, side="left"),
            np.searchsorted(self.x_edges[1:-1], x, side="right"),
        )

    def cell_to_world(self, row, col):
        row, col = np.broadcast_arrays(row, col)
        if not np.all((row >= 0) & (row < self.ny) & (col >= 0) & (col < self.nx)):
            raise ValueError("Cell outside grid extent")
        return self.x_centres[col], self.y_centres[row]

    def intersect_line(self, line):
        """Ordered (row, column, start distance, end distance) along one polyline.

        Clipping retains chainage measured from the original upstream end.
        Merge consecutive pieces only. A return visit is a separate reach.
        """
        xy = np.asarray(getattr(line, "coords", line), dtype=float)
        if xy.ndim != 2 or len(xy) < 2 or xy.shape[1] < 2 or not np.isfinite(xy).all():
            raise ValueError("Expected finite polyline coordinates")
        xy = xy[:, :2]
        pieces = []
        offset = 0.0
        x0, y0, x1, y1 = self.extent
        for a, b in itertools.pairwise(xy):
            delta = b - a
            length = np.hypot(*delta)
            if not length:
                continue
            cuts = [[0.0, 1.0]]
            for k, edges in enumerate((self.x_edges, self.y_edges[::-1])):
                if delta[k]:
                    lo, hi = sorted((a[k], b[k]))
                    crossing = edges[edges.searchsorted(lo, "right") : edges.searchsorted(hi)]
                    cuts.append((crossing - a[k]) / delta[k])
            t = np.unique(np.concatenate(cuts))
            mid = a + (0.5 * (t[:-1] + t[1:]))[:, None] * delta
            inside = (
                (mid[:, 0] >= x0)
                & (mid[:, 0] <= x1)
                & (mid[:, 1] >= y0)
                & (mid[:, 1] <= y1)
                & (np.diff(t) > 1e-14)
            )
            rows, cols = self.world_to_cell(*mid[inside].T)
            for row, col, lo, hi in zip(rows, cols, t[:-1][inside], t[1:][inside], strict=True):
                start, end = offset + lo * length, offset + hi * length
                if (
                    pieces
                    and pieces[-1][:2] == (row, col)
                    and np.isclose(pieces[-1][3], start, rtol=1e-14, atol=1e-12)
                ):
                    start = pieces.pop()[2]
                pieces.append((int(row), int(col), float(start), float(end)))
            offset += length
        return pieces

    def intersect_polygon(self, polygon):
        """Return rows, columns and intersection areas for positive-area cells."""
        import shapely as sh

        west, south, east, north = polygon.bounds
        j = np.flatnonzero((self.y_edges[1:] < north) & (self.y_edges[:-1] > south))
        i = np.flatnonzero((self.x_edges[1:] > west) & (self.x_edges[:-1] < east))
        rows, cols = (a.ravel() for a in np.meshgrid(j, i, indexing="ij"))
        cells = sh.box(
            self.x_edges[cols], self.y_edges[rows + 1], self.x_edges[cols + 1], self.y_edges[rows]
        )
        areas = sh.area(sh.intersection(cells, polygon))
        keep = areas > 0
        return rows[keep], cols[keep], areas[keep]

    def remap(self, values, *, source, extensive=False):
        """Conservative horizontal overlap map for finite grid-aligned fields.

        Average intensive values such as recharge depth. Distribute extensive
        cell totals by overlap fraction. Re-locate point/line stresses instead.
        """
        if not isinstance(source, RectilinearGrid):
            return _remap_rectangles(values, source, self, extensive)
        a = np.asarray(values, dtype=float)
        if a.shape[-2:] != (source.ny, source.nx) or not np.all(np.isfinite(a)):
            raise ValueError("Expected finite source-grid fields")
        x = _row_overlap(source.x_edges, self.x_edges)
        y = _row_overlap(-source.y_edges, -self.y_edges)
        if extensive:
            a = a / source.cell_areas
        result = np.stack([(x @ (y @ layer).T).T for layer in a.reshape(-1, source.ny, source.nx)])
        result = result.reshape((*a.shape[:-2], self.ny, self.nx))
        return result if extensive else result / self.cell_areas

    def summary(self, *, layers=1, bytes_per_cell=None):
        """Count physical cells. Optional byte estimate uses a caller's measured cost."""
        if not isinstance(layers, (int, np.integer)) or layers <= 0:
            raise ValueError("Expected a positive layer count")
        n = layers * self.nx * self.ny
        result = {
            "nx": self.nx,
            "ny": self.ny,
            "cells": n,
            "max_aspect_ratio": float(
                max(self.delr.max() / self.delc.min(), self.delc.max() / self.delr.min())
            ),
        }
        if bytes_per_cell is not None:
            if not np.isfinite(bytes_per_cell) or bytes_per_cell <= 0:
                raise ValueError("Expected positive bytes per cell")
            result["estimated_bytes"] = int(np.ceil(n * bytes_per_cell))
        return result
