# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local DISV refinement and single-layer convenience interface.

Grid construction is on the host. The free-cell matrix and Jacobi
preconditioner are resident on the selected Warp device across solves.
"""

import itertools
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .grid import _FeatureMapping, _remap_rectangles


def _interfaces(leaves):
    """Match intervals on shared grid lines, using exact integer coordinates."""
    for axis in (0, 1):
        lines = defaultdict(lambda: ([], []))
        for i, cell in enumerate(leaves):
            u, v, w = cell[axis], cell[1 - axis], cell[2]
            lines[u][1].append((v, v + w, i))
            lines[u + w][0].append((v, v + w, i))
        for coord, (a, b) in lines.items():
            if not a or not b:
                continue
            a.sort()
            b.sort()
            i = j = 0
            while i < len(a) and j < len(b):
                lo, hi, left = a[i]
                start, stop, right = b[j]
                u, v = max(lo, start), min(hi, stop)
                if v > u:
                    yield left, right, axis, coord, u, v
                i += int(hi <= stop)
                j += int(stop <= hi)


def _split(leaves, selected, max_cells):
    if len(leaves) + 3 * len(selected) > max_cells:
        raise ValueError("Local refinement exceeds max_cells")
    result = []
    for i, (x, y, w) in enumerate(leaves):
        if i in selected:
            d = w // 2
            result.extend((x + u, y + v, d) for v in (0, d) for u in (0, d))
        else:
            result.append((x, y, w))
    return result


def build_local_grid(builder, *, method, block_size, max_cells):
    """Refine intersected cells or uniform rectangular tiles, then balance faces."""
    import shapely as sh

    if method not in ("quadtree", "blocks"):
        raise ValueError("Expected quadtree or blocks")
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError("Expected positive integer block_size")
    west, south, east, north = builder.extent
    nx, ny = (int(np.ceil(v / builder.base_size)) for v in (east - west, north - south))
    if nx * ny > max_cells:
        raise ValueError("Base grid exceeds max_cells")
    dx, dy = (east - west) / nx, (north - south) / ny
    size = max(dx, dy)
    target = min([size] + [h for _, h in builder.features])
    depth = int(np.ceil(np.log2(size / target)))
    if depth > 40:
        raise ValueError("Target resolution exceeds grid coordinate precision")
    scale = 1 << depth
    unit = np.array([dx, dy]) / scale
    origin = np.array([west, south])
    leaves = [(i * scale, j * scale, scale) for j in range(ny) for i in range(nx)]
    if builder.features:
        tree = sh.STRtree([g for g, _ in builder.features])
        widths = np.array([h for _, h in builder.features])
        for level in range(depth):
            data = np.asarray(leaves)
            ids = np.flatnonzero(data[:, 2] == scale >> level)
            a = origin + data[ids, :2] * unit
            b = a + data[ids, 2:] * unit
            cells, features = tree.query(sh.box(*a.T, *b.T), predicate="intersects")
            selected = set(ids[cells[widths[features] < size / (1 << level)]])
            if not selected:
                break
            if method == "blocks":
                # Subdivide an entire base tile at once, including edge tiles.
                tile = scale * block_size
                tiles = {(leaves[i][0] // tile, leaves[i][1] // tile) for i in selected}
                selected = {i for i in ids if (leaves[i][0] // tile, leaves[i][1] // tile) in tiles}
            leaves = _split(leaves, selected, max_cells)
        while True:
            selected = set()
            for left, right, *_ in _interfaces(leaves):
                if leaves[left][2] > 2 * leaves[right][2]:
                    selected.add(left)
                if leaves[right][2] > 2 * leaves[left][2]:
                    selected.add(right)
            if not selected:
                break
            if method == "blocks":
                tiles = {(leaves[i][0] // tile, leaves[i][1] // tile) for i in selected}
                selected = {i for i, (x, y, _) in enumerate(leaves) if (x // tile, y // tile) in tiles}
            leaves = _split(leaves, selected, max_cells)
    return LocalGrid(leaves, origin, unit, scale, method)


class LocalGrid(_FeatureMapping):
    """Leaf cells in contiguous parent order. Face normals point east or north."""

    def __init__(self, leaves, origin, unit, scale, method):
        self.method = method
        self.n = len(leaves)
        self._leaves = leaves
        self._unit = unit
        self._origin = origin
        data = np.asarray(leaves)
        self._extent = (*origin, *(origin + unit * (data[:, :2] + data[:, 2:]).max(axis=0)))
        self.level = np.log2(scale / data[:, 2]).astype(int)
        self.widths = data[:, 2:] * unit
        self.centres = origin + (data[:, :2] + 0.5 * data[:, 2:]) * unit
        self.areas = self.widths.prod(axis=1)
        self._edges = np.asarray(list(_interfaces(leaves)), dtype=np.int64).reshape(-1, 6)
        self.left, self.right, self.axis, _, u, v = self._edges.T
        self.span = (v - u) * unit[1 - self.axis]
        self._tree = None

    @property
    def cell_areas(self):
        return self.areas

    @property
    def extent(self):
        return self._extent

    def summary(self, *, layers=1, bytes_per_cell=None):
        """Report model size and optional measured memory estimate."""
        if not isinstance(layers, (int, np.integer)) or layers <= 0:
            raise ValueError("Expected a positive layer count")
        counts = {
            "cells": layers * self.n,
            "levels": int(self.level.max()) + 1,
            "horizontal_faces": layers * len(self.left),
            "max_aspect_ratio": float(np.max(self.widths.max(axis=1) / self.widths.min(axis=1))),
        }
        if bytes_per_cell is not None:
            if not np.isfinite(bytes_per_cell) or bytes_per_cell <= 0:
                raise ValueError("Expected positive bytes per cell")
            counts["estimated_bytes"] = int(np.ceil(counts["cells"] * bytes_per_cell))
        return counts

    def cell_to_world(self, cell):
        """Return the centre coordinates of a leaf or an array of leaves."""
        ids = np.asarray(cell)
        if ids.dtype.kind not in "iu" or np.any((ids < 0) | (ids >= self.n)):
            raise ValueError("Invalid leaf ID")
        return self.centres[ids, 0], self.centres[ids, 1]

    def intersect_polygon(self, polygon):
        """Return leaf IDs and positive overlap areas."""
        import shapely as sh

        tree = self._spatial_index()
        ids = np.sort(tree.query(polygon))
        areas = sh.area(sh.intersection(tree.geometries[ids], polygon))
        keep = areas > 0
        return ids[keep], areas[keep]

    def remap(self, values, *, source, extensive=False):
        """Area-average a field or redistribute cell totals by overlap."""
        return _remap_rectangles(values, source, self, extensive)

    def _spatial_index(self):
        if self._tree is None:
            import shapely as sh

            data = np.asarray(self._leaves)
            lo = self._origin + data[:, :2] * self._unit
            hi = self._origin + (data[:, :2] + data[:, 2:]) * self._unit
            self._tree = sh.STRtree(sh.box(*lo.T, *hi.T))
        return self._tree

    def world_to_cell(self, x, y):
        """Locate a point with the same east/south tie rule as structured DIS."""
        from shapely import Point

        ids = self._spatial_index().query(Point(x, y), predicate="intersects")
        if not len(ids):
            raise ValueError("Point outside grid extent")
        if len(ids) == 1:
            return int(ids[0])

        # At a hanging node, comparing cell centres or sizes can select
        # the wrong side. Test each candidate's actual half-open bounds.
        def priority(i):
            _, south, east, _ = self._tree.geometries[i].bounds
            return x < east, y > south

        return int(max(ids, key=priority))

    def intersect_line(self, line):
        """Ordered (leaf, start, end) chainages, counting shared edges once."""
        from shapely import LineString

        tree = self._spatial_index()
        coords = np.asarray(getattr(line, "coords", line), dtype=float)
        if coords.ndim != 2 or len(coords) < 2 or coords.shape[1] < 2 or not np.isfinite(coords).all():
            raise ValueError("Invalid polyline")
        result = []
        offset = 0.0
        for a, b in itertools.pairwise(coords):
            segment = LineString([a[:2], b[:2]])
            cuts = set()
            for i in tree.query(segment, predicate="intersects"):
                part = segment.intersection(tree.geometries[i])
                if part.length > 0:
                    cuts.update(segment.project(p) for p in part.boundary.geoms)
            cuts = sorted(cuts)
            for start, end in itertools.pairwise(cuts):
                if end - start <= segment.length * 1e-14:
                    continue
                point = segment.interpolate(0.5 * (start + end))
                i = self.world_to_cell(point.x, point.y)
                lo, hi = offset + start, offset + end
                if (
                    result
                    and result[-1][0] == i
                    and np.isclose(result[-1][2], lo, rtol=1e-14, atol=1e-12)
                ):
                    lo = result.pop()[1]
                result.append((i, lo, hi))
            offset += segment.length
        return result

    def disv(self):
        """Return FloPy DISV keyword data with all hanging vertices included."""
        points = [{(x, y), (x + w, y), (x + w, y + w), (x, y + w)} for x, y, w in self._leaves]
        for left, right, axis, c, u, v in self._edges:
            shared = {(c, u), (c, v)} if axis == 0 else {(u, c), (v, c)}
            points[left].update(shared)
            points[right].update(shared)
        vertices = {}
        cells = []
        for i, ring in enumerate(points):
            x, y, w = self._leaves[i]
            ordered = sorted(ring, key=lambda p: -np.arctan2(p[1] - y - w / 2, p[0] - x - w / 2))
            indices = [vertices.setdefault(p, len(vertices)) for p in ordered]
            cells.append((i, *self.centres[i], len(indices), *indices))
        return {
            "ncpl": self.n,
            "nvert": len(vertices),
            "cell2d": cells,
            "vertices": [(i, *(self._origin + self._unit * p)) for p, i in vertices.items()],
        }


@dataclass
class LocalResult:
    head: np.ndarray
    face_flow: np.ndarray
    residual: np.ndarray
    iterations: int
    water_receipt: object | None = None


class LocalConfinedSolver:
    """One confined layer, static T [L²/T], CHDs, optional linear head exchange.

    source [L³/T] includes wells, recharge times cell area and any other
    prescribed rates. Linear boundary is conductance*(stage-head).
    Use thickness_m for the physical solute and heat inventories. The
    historical flow-only convention uses one metre when omitted.
    """

    def __init__(
        self, grid, *, transmissivity, fixed, conductance=0.0, device="cpu", thickness_m=1.0
    ):
        from .local_flow import LocalFlowSolver

        self.grid = grid
        self.device = device
        thickness = float(thickness_m)
        if not np.isfinite(thickness) or thickness <= 0:
            raise ValueError("Require positive physical thickness_m")
        self.model = LocalFlowSolver(
            grid, z_interfaces=[thickness, 0.0], kx=np.asarray(transmissivity) / thickness,
            fixed=fixed, device=device,
        )
        self.free = self.model.free
        self.conductance = np.broadcast_to(np.asarray(conductance, dtype=float), (grid.n,)).copy()
        if not np.all(np.isfinite(self.conductance) & (self.conductance >= 0)):
            raise ValueError("Invalid boundary conductance")
        if np.any(self.conductance[~self.free]):
            raise ValueError("Do not place linear stresses on prescribed cells")
        if self.free.all() and not self.conductance.any():
            raise ValueError("Require a prescribed or linear boundary")

    def enable_water_receipts(self, enabled=True):
        """Include a single-layer water receipt in each accepted result."""
        self.model.enable_water_receipts(enabled)

    def solve(self, *, prescribed, source=0.0, stage=0.0, rtol=1e-12, atol=1e-11, maxiter=5000):
        """Use the layered XT3D solver, keeping the original flat-vector API."""
        if not (np.isfinite(atol) and np.isfinite(rtol) and atol > 0 and rtol >= 0):
            raise ValueError("Invalid local solver controls")
        stage = np.broadcast_to(stage, (self.grid.n,))
        head = np.where(self.free, 0.0, prescribed)
        faces = self.model.faces
        # Original relative stopping tolerance is scaled by the reduced RHS.
        forcing = np.broadcast_to(source, (self.grid.n,)) + self.conductance * stage
        flux = faces.weights @ (faces.incidence @ head)
        scale = np.linalg.norm((forcing - faces.incidence.T @ flux)[self.free])
        ghb = [((0, i), self.conductance[i], stage[i]) for i in np.flatnonzero(self.conductance)]
        result = self.model.solve(
            prescribed=prescribed,
            initial_head=0.0,
            source=source,
            ghb_entries=ghb,
            atol=max(atol, rtol * scale),
            maxiter=maxiter,
        )
        residual = result.residual - result.budget["CHD"]
        return LocalResult(
            result.head[0], result.face_flow, residual[0], result.iterations, result.water_receipt
        )
