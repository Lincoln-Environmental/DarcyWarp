# SPDX-License-Identifier: AGPL-3.0-or-later
"""Experimental local DISV-style refinement and confined exchange operator.

Grid construction is on the host. The free-cell matrix and Jacobi
preconditioner are resident on the selected Warp device across solves.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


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
                lo, hi, l = a[i]
                start, stop, r = b[j]
                u, v = max(lo, start), min(hi, stop)
                if v > u:
                    yield l, r, axis, coord, u, v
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
            for l, r, *_ in _interfaces(leaves):
                if leaves[l][2] > 2 * leaves[r][2]:
                    selected.add(l)
                if leaves[r][2] > 2 * leaves[l][2]:
                    selected.add(r)
            if not selected:
                break
            if method == "blocks":
                tiles = {(leaves[i][0] // tile, leaves[i][1] // tile) for i in selected}
                selected = {i for i, (x, y, _) in enumerate(leaves) if (x // tile, y // tile) in tiles}
            leaves = _split(leaves, selected, max_cells)
    return LocalGrid(leaves, origin, unit, scale, method)


class LocalGrid:
    """Leaf cells in contiguous parent order. Face normals point east or north."""

    def __init__(self, leaves, origin, unit, scale, method):
        self.method = method
        self.n = len(leaves)
        self._leaves = leaves
        self._unit = unit
        self._origin = origin
        data = np.asarray(leaves)
        self.level = np.log2(scale / data[:, 2]).astype(int)
        self.widths = data[:, 2:] * unit
        self.centres = origin + (data[:, :2] + 0.5 * data[:, 2:]) * unit
        self.areas = self.widths.prod(axis=1)
        self._edges = np.asarray(list(_interfaces(leaves)), dtype=np.int64).reshape(-1, 6)
        self.left, self.right, self.axis, _, u, v = self._edges.T
        self.span = (v - u) * unit[1 - self.axis]
        self._tree = None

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
        for a, b in zip(coords[:-1], coords[1:]):
            segment = LineString([a[:2], b[:2]])
            cuts = set()
            for i in tree.query(segment, predicate="intersects"):
                part = segment.intersection(tree.geometries[i])
                if part.length > 0:
                    cuts.update(segment.project(p) for p in part.boundary.geoms)
            cuts = sorted(cuts)
            for start, end in zip(cuts[:-1], cuts[1:]):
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
        points = [set(((x, y), (x + w, y), (x + w, y + w), (x, y + w))) for x, y, w in self._leaves]
        for l, r, axis, c, u, v in self._edges:
            shared = {(c, u), (c, v)} if axis == 0 else {(u, c), (v, c)}
            points[l].update(shared)
            points[r].update(shared)
        vertices = {}
        cells = []
        for i, ring in enumerate(points):
            x, y, w = self._leaves[i]
            ordered = sorted(ring, key=lambda p: -np.arctan2(p[1] - y - w / 2, p[0] - x - w / 2))
            indices = [vertices.setdefault(p, len(vertices)) for p in ordered]
            cells.append((i, *self.centres[i], len(indices), *indices))
        return dict(
            ncpl=self.n,
            nvert=len(vertices),
            cell2d=cells,
            vertices=[(i, *(self._origin + self._unit * p)) for p, i in vertices.items()],
        )


def _flux_operator(grid, transmissivity):
    """Oriented subface flows from a symmetric coarse-face mean.

    For a split face take the conductance-weighted mean of the two
    fine heads before computing the normal gradient. This cancels a
    tangential linear slope in a homogeneous medium. Each resulting
    exchange appears with opposite signs in its two owner balances.
    """
    from scipy import sparse

    l, r, axis = grid.left, grid.right, grid.axis
    widths = grid.widths
    c = 2 * grid.span / (widths[l, axis] / transmissivity[l] + widths[r, axis] / transmissivity[r])
    ids = np.arange(len(l))
    incidence = sparse.csr_matrix(
        (np.r_[np.ones(len(l)), -np.ones(len(l))], (np.tile(ids, 2), np.r_[l, r])), shape=(len(l), grid.n)
    )
    # Each conforming face has its own group. Split faces share a group
    # indexed by coarse owner, axis and side. P maps differences to means.
    group = ids.copy()
    first = {}
    for k in np.flatnonzero(grid.level[l] != grid.level[r]):
        left_coarse = grid.level[l[k]] < grid.level[r[k]]
        key = (l[k] if left_coarse else r[k], axis[k], left_coarse)
        group[k] = first.setdefault(key, k)
    gather = sparse.csr_matrix((c, (group, ids)), shape=(len(l), len(l)))
    total = np.bincount(group, weights=c, minlength=len(l))
    inverse = np.divide(1.0, total, out=np.zeros_like(total), where=total > 0)
    flux = gather.T @ sparse.diags(inverse) @ gather @ incidence
    return incidence.T @ flux, flux


@dataclass
class LocalResult:
    head: np.ndarray
    face_flow: np.ndarray
    residual: np.ndarray
    iterations: int


class LocalConfinedSolver:
    """One confined layer, static T [L²/T], CHDs, optional linear head exchange.

    source [L³/T] includes wells, recharge times cell area and any other
    prescribed rates. Linear boundary is conductance*(stage-head).
    """

    def __init__(self, grid, *, transmissivity, fixed, conductance=0.0, device="cpu"):
        import warp as wp
        from warp import sparse as ws
        from warp.optim import linear
        from scipy import sparse

        self.grid = grid
        self.device = device
        self.free = ~np.broadcast_to(np.asarray(fixed, dtype=bool), (grid.n,))
        self.conductance = np.broadcast_to(np.asarray(conductance, dtype=float), (grid.n,)).copy()
        t = np.broadcast_to(np.asarray(transmissivity, dtype=float), (grid.n,))
        if not np.all(np.isfinite(t) & (t > 0)) or not np.all(
            np.isfinite(self.conductance) & (self.conductance >= 0)
        ):
            raise ValueError("Invalid transmissivity or boundary conductance")
        if np.any(self.conductance[~self.free]):
            raise ValueError("Do not place linear stresses on prescribed cells")
        if not self.free.any() or (self.free.all() and not self.conductance.any()):
            raise ValueError("Require free cells and a prescribed or linear boundary")
        a, self.flux = _flux_operator(grid, t)
        self.matrix = (a + sparse.diags(self.conductance)).tocsr()
        reduced = self.matrix[self.free][:, self.free].tocoo()

        def array(values, dtype):
            return wp.array(values, dtype=dtype, device=device)

        self.operator = ws.bsr_from_triplets(
            *reduced.shape,
            array(reduced.row, wp.int32),
            array(reduced.col, wp.int32),
            array(reduced.data, wp.float64),
        )
        self.preconditioner = linear.preconditioner(self.operator)
        self.rhs = wp.empty(reduced.shape[0], dtype=wp.float64, device=device)
        self.solution = wp.empty_like(self.rhs)

    def solve(self, *, prescribed, source=0.0, stage=0.0, rtol=1e-12, atol=1e-11, maxiter=5000):
        """Solve on Warp, then read back once for the physical exchange audit."""
        from warp.optim import linear

        n = self.grid.n
        if not (np.isfinite(atol) and np.isfinite(rtol) and atol > 0 and rtol >= 0 and maxiter > 0):
            raise ValueError("Invalid local solver controls")
        head = np.where(self.free, 0.0, np.broadcast_to(prescribed, (n,))).astype(float)
        forcing = np.broadcast_to(source, (n,)) + self.conductance * np.broadcast_to(stage, (n,))
        if not np.isfinite(head).all() or not np.isfinite(forcing).all():
            raise ValueError("Nonfinite prescribed heads or forcing")
        if np.any(forcing[~self.free] != 0):
            raise ValueError("Do not place stresses on prescribed cells")
        b = (forcing - self.matrix @ head)[self.free]
        self.rhs.assign(b)
        self.solution.zero_()
        count, error, threshold = linear.cg(
            self.operator,
            self.rhs,
            self.solution,
            M=self.preconditioner,
            tol=rtol,
            atol=atol,
            maxiter=maxiter,
            use_cuda_graph=True,
        )
        head[self.free] = self.solution.numpy()
        q = self.flux @ head
        residual = forcing - self.conductance * head
        np.add.at(residual, self.grid.left, -q)
        np.add.at(residual, self.grid.right, q)
        norm = np.linalg.norm(residual[self.free])
        if not np.isfinite(norm) or error > threshold or norm > max(atol, rtol * np.linalg.norm(b)) * 2:
            raise RuntimeError(f"Local solve failed after {count} iterations, physical residual {norm}")
        return LocalResult(head, q, residual, count)
