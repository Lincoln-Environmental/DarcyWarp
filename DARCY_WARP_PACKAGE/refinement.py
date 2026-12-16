# SPDX-License-Identifier: AGPL-3.0-or-later
"""Projected feature refinement, independent of the numerical backend."""

import heapq
import warnings

import numpy as np

from .grid import RectilinearGrid


def _envelope(length, base, intervals, slope):
    """Piecewise-linear largest slope-limited width below all target intervals."""
    events = [(0.0, length, base)]
    for a, b, h in intervals:
        # One extra target width on each side bounds every cell touching the feature.
        events.append((max(0.0, a - h), min(length, b + h), h))
    events.sort(reverse=True)
    x = np.unique([v for a, b, _ in events for v in (a, b)])
    active = []
    limits = []
    for start in x[:-1]:
        while events and events[-1][0] <= start:
            a, b, h = events.pop()
            heapq.heappush(active, (h, b))
        while active[0][1] <= start:
            heapq.heappop(active)
        limits.append(active[0][0])

    heights = np.minimum([base, *limits], [*limits, base])
    for j, dx in enumerate(np.diff(x)):
        heights[j + 1] = min(heights[j + 1], heights[j] + slope * dx)
    for j in reversed(range(len(limits))):
        heights[j] = min(heights[j], heights[j + 1] + slope * (x[j + 1] - x[j]))

    # Between knots, two expanding cones meet each other or the local cap.
    points = [(0.0, heights[0])]
    for a, b, left, right, cap in zip(x[:-1], x[1:], heights[:-1], heights[1:], limits, strict=True):
        peak = min(cap, 0.5 * (left + right + slope * (b - a)))
        for pos in (a + (peak - left) / slope, b - (peak - right) / slope):
            if points[-1][0] + length * 1e-14 < pos < b - length * 1e-14:
                points.append((pos, peak))
        points.append((b, right))
    return np.asarray(points).T


def _axis_edges(start, stop, base, requests, growth, anchor, max_cells):
    """Equidistribute the integral of 1/target_width analytically.

    In the new coordinate u, d(log(width))/du is the physical slope.
    Bounding that slope by log(growth) bounds adjacent equal-step cells.
    """
    length = stop - start
    intervals = [(a - start, b - start, h) for a, b, h in requests]
    if growth == 1:
        base = min([base] + [h for _, _, h in intervals])
        intervals = []
    if max_cells is not None and length / base > max_cells:
        raise ValueError(f"Base axis exceeds cell limit {max_cells}")
    if not intervals:
        return np.linspace(start, stop, int(np.ceil(length / base)) + 1)

    x, h = _envelope(length, base, intervals, np.log(growth))
    slope = np.diff(h) / np.diff(x)

    def integral(dx, idx):
        result = np.asarray(dx / h[:-1][idx]).copy()
        return np.divide(np.log1p(slope[idx] * result), slope[idx], out=result, where=slope[idx] != 0)

    u = np.r_[0.0, np.cumsum(integral(np.diff(x), slice(None)))]

    if max_cells is not None and u[-1] > max_cells:
        raise ValueError(f"Refined axis exceeds cell limit {max_cells}")

    def widths(nodes):
        k = np.clip(u.searchsorted(nodes, side="right") - 1, 0, len(x) - 2)
        du = nodes - u[k]
        s = slope[k]
        coords = x[k] + h[k] * np.divide(np.expm1(s * du), s, out=du.copy(), where=s != 0)
        coords[[0, -1]] = [0.0, length]
        return coords + start

    if anchor is not None:
        # Prefer an exactly centred finest well when both end strips fit.
        p = anchor - start
        k = min(x.searchsorted(p, side="right") - 1, len(x) - 2)
        centre = u[k] + integral(p - x[k], k)
        left, right = centre - 0.5, centre + 0.5
        if left > 0 and right < u[-1]:
            trial = widths(
                np.r_[
                    np.linspace(0, left, int(np.ceil(left)) + 1),
                    np.linspace(right, u[-1], int(np.ceil(u[-1] - right)) + 1),
                ]
            )
            d = np.diff(trial)
            if np.all(np.maximum(d[1:], d[:-1]) <= growth * np.minimum(d[1:], d[:-1]) * (1 + 1e-10)):
                return trial
    return widths(np.linspace(0.0, u[-1], int(np.ceil(u[-1])) + 1))


class GridBuilder:
    """Refine projected point, line or polygon features within (xmin,ymin,xmax,ymax)."""

    def __init__(self, *, extent, base_size):
        self.extent = tuple(map(float, extent))
        west, south, east, north = self.extent
        if not np.isfinite(self.extent).all() or west >= east or south >= north:
            raise ValueError("Expected ordered finite extent")
        self.base_size = float(base_size)
        if not np.isfinite(self.base_size) or self.base_size <= 0:
            raise ValueError("Expected positive base_size")
        self.features = []
        self._anchor = None

    def _add(self, geometry, size, buffer):
        from shapely import box

        if not (
            np.isfinite(size) and 0 < size <= self.base_size and np.isfinite(buffer) and buffer >= 0
        ):
            raise ValueError("Expected 0 < cell_size <= base_size and nonnegative finite buffer")
        if geometry.is_empty or not geometry.is_valid:
            raise ValueError("Invalid or empty refinement geometry")
        target = geometry.buffer(buffer) if buffer else geometry
        target = target.intersection(box(*self.extent))
        if not target.is_empty:
            for part in getattr(target, "geoms", [target]):
                self.features.append((part, float(size)))
        return self

    def refine_points(self, points, *, cell_size, radius=0.0):
        """Well coordinates as (x,y) pairs or Shapely points."""
        from shapely import Point

        west, south, east, north = self.extent
        for p in points:
            p = p if isinstance(p, Point) else Point(p)
            self._add(p, cell_size, radius)
            if west <= p.x <= east and south <= p.y <= north:
                key = (cell_size, p.x, p.y)
                if self._anchor is None or key < self._anchor:
                    self._anchor = key
        return self

    def refine_lines(self, lines, *, cell_size, buffer=0.0):
        """Polylines as coordinate sequences or Shapely line geometries."""
        from shapely import LineString

        for line in lines:
            self._add(line if hasattr(line, "geom_type") else LineString(line), cell_size, buffer)
        return self

    def refine_polygons(self, polygons, *, cell_size):
        """Polygons as coordinate rings or Shapely geometries, including holes."""
        from shapely import Polygon

        for polygon in polygons:
            self._add(polygon if hasattr(polygon, "geom_type") else Polygon(polygon), cell_size, 0.0)
        return self

    def build(self, *, method="rectilinear", max_growth_ratio=1.5, max_cells=None, block_size=4):
        """Generate a rectilinear, block or quadtree mesh.

        max_growth_ratio controls DIS grading. Locally refined grids always
        use 2:1 balance. block_size is the tile width in base cells for blocks.
        """
        if method != "rectilinear":
            return self.build_local(
                method=method,
                block_size=block_size,
                max_cells=1_000_000 if max_cells is None else max_cells,
            )
        if not np.isfinite(max_growth_ratio) or max_growth_ratio < 1:
            raise ValueError("max_growth_ratio must be at least one")
        axes = []
        for k in (0, 1):
            requests = [(g.bounds[k], g.bounds[k + 2], size) for g, size in self.features]
            axes.append(
                _axis_edges(
                    self.extent[k],
                    self.extent[k + 2],
                    self.base_size,
                    requests,
                    max_growth_ratio,
                    None if self._anchor is None else self._anchor[k + 1],
                    max_cells if k == 0 or max_cells is None else max_cells // (len(axes[0]) - 1),
                )
            )
        x, y = axes
        grid = RectilinearGrid(delr=np.diff(x), delc=np.diff(y)[::-1], x_origin=x[0], y_origin=y[0])
        cells = grid.nx * grid.ny
        if max_cells is not None and cells > max_cells:
            raise ValueError(f"Refinement would produce {cells} cells per layer (limit {max_cells})")
        coarse = int(np.ceil(np.ptp(x) / self.base_size) * np.ceil(np.ptp(y) / self.base_size))
        if cells > 4 * coarse:
            warnings.warn(
                f"Full rows and columns expand {coarse} to {cells} cells per layer",
                UserWarning,
                stacklevel=2,
            )
        return grid

    def build_local(self, *, method="quadtree", block_size=4, max_cells=1_000_000):
        """Build a 2:1 balanced local grid. Cells have a shared footprint in all layers."""
        from .local_refinement import build_local_grid

        return build_local_grid(self, method=method, block_size=block_size, max_cells=max_cells)
