# SPDX-License-Identifier: AGPL-3.0-or-later
"""Free-cell Galerkin hierarchy for the native NPF Newton and derivative actions.

Only corrections live on the reduced grid. Physical state, CHD fluxes, boundary
packages, storage, observations and independent acceptance retain DIS indexing.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import warp as wp

from .npf662_fgmres import gather_vector, scatter_vector


I = wp.array(dtype=wp.int32)
F = wp.array(dtype=wp.float64)
Links = wp.array2d(dtype=wp.int32)
Weights = wp.array2d(dtype=wp.float64)


@wp.kernel(enable_backward=False)
def _fine(rows: I, slots: I, left: Links, right: Links, c: Weights, restraint: F,
          adj: Links, weights: Weights, anchor: F):
    """Move CHD couplings to the diagonal of the homogeneous correction."""
    p = wp.tid()
    i = rows[p]
    value = restraint[i]
    axes = weights.shape[1] // 2
    for a in range(axes):
        j = right[i, a]
        if j >= 0:
            if slots[j] >= 0:
                weights[p, a] = c[i, a]
            else:
                value += c[i, a]
        k = left[i, a]
        if k >= 0 and slots[k] < 0:
            value += c[k, a]
    anchor[p] = value


@wp.kernel(enable_backward=False)
def _aggregate(parent: I, adj: Links, weights: Weights, anchor: F,
               coarse_weights: Weights, coarse_anchor: F):
    """Sum each positive face once. Internal fluxes cancel in P^T A P."""
    i = wp.tid()
    p = parent[i]
    wp.atomic_add(coarse_anchor, p, anchor[i])
    for a in range(weights.shape[1] // 2):
        q = parent[adj[i, a]]
        if p != q:
            wp.atomic_add(coarse_weights, p, a, weights[i, a])


@wp.kernel(enable_backward=False)
def _finish_coefficients(adj: Links, weights: Weights, anchor: F, diag: F, inv: F, invalid: I):
    i = wp.tid()
    axes = weights.shape[1] // 2
    value = anchor[i]
    for a in range(axes):
        j = adj[i, a + axes]
        incoming = wp.float64(0.)
        if j != i:
            incoming = weights[j, a]
        weights[i, a + axes] = incoming
        value += weights[i, a] + incoming
    diag[i] = value
    if value <= wp.float64(0.) or not wp.isfinite(value):
        wp.atomic_add(invalid, 0, 1)
    else:
        inv[i] = wp.float64(1.) / value


@wp.func
def _neighbours(i: int, x: F, adj: Links, w: Weights):
    value = (w[i, 0]*x[adj[i, 0]] + w[i, 1]*x[adj[i, 1]]
             + w[i, 2]*x[adj[i, 2]] + w[i, 3]*x[adj[i, 3]])
    if w.shape[1] == 6:
        value += w[i, 4]*x[adj[i, 4]] + w[i, 5]*x[adj[i, 5]]
    return value


@wp.kernel(enable_backward=False)
def _start(x: F, inv: F, b: F, ids: I):
    i = ids[wp.tid()]
    x[i] = b[i]*inv[i]


@wp.kernel(enable_backward=False)
def _relax(x: F, adj: Links, w: Weights, inv: F, b: F, ids: I):
    i = ids[wp.tid()]
    x[i] = (b[i] + _neighbours(i, x, adj, w))*inv[i]


@wp.kernel(enable_backward=False)
def _restrict(x: F, adj: Links, w: Weights, diag: F, b: F, ids: I, parent: I, out: F):
    # The most recently relaxed colour has zero residual in exact arithmetic.
    i = ids[wp.tid()]
    wp.atomic_add(out, parent[i], b[i] + _neighbours(i, x, adj, w) - diag[i]*x[i])


@wp.kernel(enable_backward=False)
def _prolong(x: F, parent: I, correction: F):
    i = wp.tid()
    x[i] += correction[parent[i]]


@wp.kernel(enable_backward=False)
def _unscale(vector: F, rows: I, diagonal: F, b: F):
    i = wp.tid()
    b[i] = vector[i]*diagonal[rows[i]]


@dataclass
class Level:
    shape: tuple
    adj: wp.array
    red: wp.array
    black: wp.array
    weights: wp.array
    anchor: wp.array
    diag: wp.array
    inv: wp.array
    x: wp.array
    b: wp.array
    parent: wp.array | None = None

    @property
    def n(self):
        return self.x.size


def _indices(values, device):
    return wp.array(np.ascontiguousarray(values, dtype=np.int32), dtype=wp.int32, device=device)


def _level(shape, rows, slots, device):
    """Row-major, four or six neighbours. A missing face points at its own row.

    A common zero index would read another thread's update during relaxation,
    even with zero weight. Self links also never cross an aggregate boundary.
    """
    axes = 2 if shape[0] == 1 else 3
    n = rows.size
    local = np.arange(n, dtype=np.int32)
    adj = np.broadcast_to(local[:, None], (n, 2*axes)).copy()
    coords = np.unravel_index(rows, shape)
    stride = 1
    for a in range(axes):
        inside = coords[2-a] + 1 < shape[2-a]
        i = local[inside]
        j = slots[rows[inside] + stride]
        valid = j >= 0
        adj[i[valid], a] = j[valid]
        adj[j[valid], axes+a] = i[valid]
        stride *= shape[2-a]
    even = ((coords[0] + coords[1] + coords[2]) & 1) == 0
    x = wp.zeros(n, dtype=wp.float64, device=device)
    return Level(shape, _indices(adj, device), _indices(np.flatnonzero(even), device),
                 _indices(np.flatnonzero(~even), device), wp.zeros(adj.shape, dtype=wp.float64, device=device),
                 wp.empty_like(x), wp.empty_like(x), wp.empty_like(x), x, wp.empty_like(x))


class PackedHierarchy:
    """Symmetric red/black V-cycle. Reuse topology across changes of coefficients."""

    compact_input = True
    packed = True
    device_seconds = 0.

    def __init__(self, w, controls):
        started = perf_counter()
        self.device = w.device
        self.controls = controls
        self.closed = False
        self.levels = []
        self.value_refresh_count = self.applications = self.cycles = 0
        self.graph_replays = 0
        self.invalid = wp.zeros(1, dtype=wp.int32, device=w.device)
        shape = w.shape
        rows = np.flatnonzero((w.active_snapshot != 0) & (w.fixed_snapshot == 0)).astype(np.int32)
        for depth in range(controls.levels):
            slots = np.full(np.prod(shape), -1, dtype=np.int32)
            slots[rows] = np.arange(rows.size, dtype=np.int32)
            if not depth:
                self.rows = _indices(rows, w.device)
                self.slots = _indices(slots, w.device)
            level = _level(shape, rows, slots, w.device)
            self.levels.append(level)
            if rows.size < 128 or depth + 1 == controls.levels:
                break
            coordinates = np.unravel_index(rows, shape)
            shape = tuple((n + 1)//2 for n in shape)
            labels = np.ravel_multi_index(tuple(axis//2 for axis in coordinates), shape)
            rows, parent = np.unique(labels, return_inverse=True)
            rows = rows.astype(np.int32)
            level.parent = _indices(parent, w.device)
        self.refresh(w)
        self.construction_seconds = perf_counter() - started
        self.cg = None

    def refresh(self, w, restraint=None):
        """Recompute only numerical factors. No CPU transfer of face values."""
        self.invalid.zero_()
        if restraint is None:
            restraint = w.previous_operator_tangent
        for depth, level in enumerate(self.levels):
            level.weights.zero_()
            if not depth:
                wp.launch(_fine, dim=level.n, device=self.device,
                          inputs=[self.rows, self.slots, w.left, w.right, w.c0, restraint,
                                  level.adj, level.weights, level.anchor])
            else:
                level.anchor.zero_()
                child = self.levels[depth-1]
                wp.launch(_aggregate, dim=child.n, device=self.device,
                          inputs=[child.parent, child.adj, child.weights, child.anchor,
                                  level.weights, level.anchor])
            wp.launch(_finish_coefficients, dim=level.n, device=self.device,
                      inputs=[level.adj, level.weights, level.anchor, level.diag, level.inv, self.invalid])
        self.invalid_count = int(self.invalid.numpy()[0])
        self.value_refresh_count += 1

    def _smooth(self, level, ids):
        if ids.size:
            wp.launch(_relax, dim=ids.size, device=self.device, record_tape=False,
                      inputs=[level.x, level.adj, level.weights, level.inv, level.b, ids])

    def _cycle(self, depth):
        level = self.levels[depth]
        if level.red.size:
            wp.launch(_start, dim=level.red.size, device=self.device, record_tape=False,
                      inputs=[level.x, level.inv, level.b, level.red])
        self._smooth(level, level.black)
        if level.parent is not None:
            coarse = self.levels[depth+1]
            coarse.b.zero_()
            if level.red.size:
                wp.launch(_restrict, dim=level.red.size, device=self.device, record_tape=False,
                          inputs=[level.x, level.adj, level.weights, level.diag, level.b,
                                  level.red, level.parent, coarse.b])
            self._cycle(depth+1)
            wp.launch(_prolong, dim=level.n, device=self.device, record_tape=False,
                      inputs=[level.x, level.parent, coarse.x])
            self._smooth(level, level.black)
        else:
            # Palindromic R,B,...,B,R also on the coarsest level.
            for _ in range(6):
                self._smooth(level, level.red)
                self._smooth(level, level.black)
        self._smooth(level, level.red)

    def enqueue_apply(self, *, vector, out, diagonal, free, rows, slots):
        level = self.levels[0]
        wp.launch(_unscale, dim=level.n, device=self.device, record_tape=False,
                  inputs=[vector, self.rows, diagonal, level.b])
        self._cycle(0)
        wp.copy(dest=out, src=level.x)

    def apply(self, **kwargs):
        self.enqueue_apply(**kwargs)
        self.record_applications(count=1)

    def record_applications(self, *, count):
        self.applications += count
        self.cycles += count * len(self.levels)

    def collect_timing(self):
        # FGMRES owns the complete restart graph and its timing.
        pass

    def allocated_bytes(self):
        buffers = [self.rows, self.slots, self.invalid]
        for level in self.levels:
            buffers.extend(vars(level).values())
        return sum(x.capacity for x in buffers if isinstance(x, wp.array))

    def close(self):
        self.levels.clear()
        self.rows = self.slots = self.invalid = self.cg = None
        self.closed = True
