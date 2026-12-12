# SPDX-License-Identifier: AGPL-3.0-or-later
"""Free-cell Galerkin hierarchy for the native NPF Newton and derivative actions.

Only corrections live on the reduced grid. Physical state, CHD fluxes, boundary
packages, storage, observations and independent acceptance retain DIS indexing.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import warp as wp

from .npf662_fgmres import scatter_vector


I = wp.array(dtype=wp.int32)
F = wp.array(dtype=wp.float64)
Links = wp.array2d(dtype=wp.int32)
Weights = wp.array2d(dtype=wp.float64)


@wp.kernel(enable_backward=False)
def _fine(rows: I, slots: I, left: Links, right: Links, c: Weights, restraint: F,
          adj: Links, weights: Weights, anchor: F):
    """Retain CHD terms and both ends of long vertical links on the diagonal.

    Pass-through edges can join equal colours. Drop only their off-diagonal
    part from the smoother. The physical forward and transpose actions retain
    the full long edge and use FGMRES on such grids.
    """
    p = wp.tid()
    i = rows[p]
    value = restraint[i]
    axes = weights.shape[1] // 2
    for a in range(axes):
        j = right[i, a]
        if j >= 0:
            if slots[j] == adj[p, a]:
                weights[p, a] = c[i, a]
            else:
                value += c[i, a]
        k = left[i, a]
        if k >= 0 and slots[k] != adj[p, a + axes]:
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
def _prolong(x: F, parent: I, correction: F, gain: wp.float64):
    i = wp.tid()
    x[i] += gain*correction[parent[i]]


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


def _level(shape, rows, slots, device, direction_major):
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
    if direction_major:
        # Retain [cell, direction] semantics, with adjacent lanes reading
        # adjacent cells for each direction. Warp views carry their strides.
        indices = _indices(adj.T, device).transpose()
        weights = wp.zeros(adj.T.shape, dtype=wp.float64, device=device).transpose()
    else:
        indices = _indices(adj, device)
        weights = wp.zeros(adj.shape, dtype=wp.float64, device=device)
    return Level(shape, indices, _indices(np.flatnonzero(even), device),
                 _indices(np.flatnonzero(~even), device), weights,
                 wp.empty_like(x), wp.empty_like(x), wp.empty_like(x), x, wp.empty_like(x))


class PackedHierarchy:
    """Symmetric red/black V-cycle. Reuse topology across changes of coefficients."""

    compact_input = True
    packed = True
    device_seconds = 0.

    def __init__(self, w, controls, *, direction_major=None):
        started = perf_counter()
        self.device = w.device
        self.controls = controls
        if direction_major is None:
            direction_major = wp.get_device(w.device).is_cuda
        self.direction_major = direction_major
        self.closed = False
        self.levels = []
        self.value_refresh_count = self.applications = self.cycles = 0
        self.graph_replays = 0
        # Piecewise-constant aggregation under-corrects long wavelengths.
        # A fixed positive gain preserves symmetry and positivity of the
        # coarse term S P (gain B_c) P^T S^T, with S the post-smoother.
        self.coarse_gain = 1.7
        self.invalid = wp.zeros(1, dtype=wp.int32, device=w.device)
        shape = w.shape
        rows = np.flatnonzero((w.active_snapshot != 0) & (w.fixed_snapshot == 0)).astype(np.int32)
        for depth in range(controls.levels):
            slots = np.full(np.prod(shape), -1, dtype=np.int32)
            slots[rows] = np.arange(rows.size, dtype=np.int32)
            if not depth:
                self.rows = _indices(rows, w.device)
                self.slots = _indices(slots, w.device)
            level = _level(shape, rows, slots, w.device, direction_major)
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
        self.restraint = restraint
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
                      inputs=[level.x, level.parent, coarse.x, self.coarse_gain])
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
        # A transposed view's capacity can be its first-axis span only.
        return sum(x.size*(4 if x.dtype == wp.int32 else 8)
                   for x in buffers if isinstance(x, wp.array))

    def close(self):
        self.levels.clear()
        self.rows = self.slots = self.invalid = self.cg = self.restraint = None
        self.closed = True


@wp.kernel(enable_backward=False)
def _direction(p: F, z: F, beta: wp.float64):
    i = wp.tid()
    p[i] = z[i] + beta*p[i]


@wp.kernel(enable_backward=False)
def _product(p: F, adj: Links, weights: Weights, diag: F, out: F):
    i = wp.tid()
    out[i] = diag[i]*p[i] - _neighbours(i, p, adj, weights)


@wp.kernel(enable_backward=False)
def _advance(x: F, p: F, r: F, ap: F, inverse_scale: F, alpha: wp.float64, scaled: F):
    i = wp.tid()
    x[i] += alpha*p[i]
    r[i] -= alpha*ap[i]
    scaled[i] = r[i]*inverse_scale[i]


@wp.kernel(enable_backward=False)
def _residual(rhs: F, rows: I, scale: F, action: F, r: F, scaled: F, inverse_scale: F):
    i = wp.tid()
    j = rows[i]
    value = rhs[j] - action[i]
    scaled[i] = value
    r[i] = value*scale[j]
    inverse_scale[i] = wp.float64(1.)/scale[j]


class PackedCG:
    """CPU PCG on A, never on nonsymmetric D^-1 A.

    Reuse the V-cycle's b and x as residual and preconditioned residual.
    Check the caller's *scaled* tolerance against the native Jacobian action
    at each estimated stop. Restart from that residual on recurrence drift.
    """

    def __init__(self, mg):
        self.mg = mg
        fine = mg.levels[0]
        self.x, self.p, self.ap, self.scaled, self.inverse_scale = (
            wp.empty_like(fine.b) for _ in range(5))
        self.scalar = wp.empty(1, dtype=wp.float64, device=mg.device)
        self.host_scalar = self.scalar.numpy()  # persistent CPU view, no transfer

    def dot(self, x, y):
        wp.utils.array_inner(x, y, out=self.scalar)
        return float(self.host_scalar[0])

    def solve(self, krylov, max_iterations, absolute_tolerance, progress_callback=None):
        mg, owner = self.mg, krylov.owner
        level = mg.levels[0]
        r, z = level.b, level.x
        n = level.n
        device = mg.device
        self.x.zero_()
        self.ap.zero_()
        self.p.zero_()
        used = blocks = 0
        history = []
        initial = None
        reason = "budget"
        pc_seconds = 0.
        while True:
            if used or reason == "nonpositive_curvature":
                owner.compact_matvec(vector=self.x, out=self.ap, rows=mg.rows, slots=mg.slots)
            wp.launch(_residual, dim=n, device=device, inputs=[owner.rhs, mg.rows, owner.scale,
                      self.ap, r, self.scaled, self.inverse_scale])
            error = np.sqrt(self.dot(self.scaled, self.scaled))
            history.append(dict(iterations=used, true_residual=error))
            if initial is None:
                initial = error
            if progress_callback is not None:
                progress_callback("Packed PCG true residual", iterations=used, residual=error,
                                  target=absolute_tolerance)
            if (not np.isfinite(error) or error <= absolute_tolerance or used >= max_iterations
                    or reason == "nonpositive_curvature"):
                break
            blocks += 1
            previous = None
            while used < max_iterations:
                start = perf_counter()
                mg._cycle(0)
                pc_seconds += perf_counter() - start
                mg.record_applications(count=1)
                rho = self.dot(r, z)
                if not np.isfinite(rho) or rho <= 0.:
                    reason = "nonpositive_curvature"
                    break
                beta = 0. if previous is None else rho/previous
                wp.launch(_direction, dim=n, device=device, inputs=[self.p, z, beta])
                wp.launch(_product, dim=n, device=device,
                          inputs=[self.p, level.adj, level.weights, level.diag, self.ap])
                curvature = self.dot(self.p, self.ap)
                if not np.isfinite(curvature) or curvature <= 0.:
                    reason = "nonpositive_curvature"
                    break
                wp.launch(_advance, dim=n, device=device, inputs=[self.x, self.p, r, self.ap,
                          self.inverse_scale, rho/curvature, self.scaled])
                used += 1
                previous = rho
                estimate = self.dot(self.scaled, self.scaled)
                if not np.isfinite(estimate) or estimate <= absolute_tolerance**2:
                    break
        owner.delta.zero_()
        wp.launch(scatter_vector, dim=n, device=device, inputs=[self.x, owner.delta, mg.rows])
        krylov.preconditioner_seconds = pc_seconds
        krylov._finish(used=used, beta=error, absolute_tolerance=absolute_tolerance,
                       blocks=blocks, reason=reason, history=history, initial_residual=initial,
                       mg_device_seconds=0., device_restart=False)
        krylov.last_info.update(method="PCG", compact_krylov=True, device_arnoldi=False)
        return used, error, absolute_tolerance


def layout_reason(w, layout, preconditioner, controls):
    """Return a documented reason for retaining the established solver."""
    if layout == "dense":
        return "dense selected"
    if preconditioner != "kcycle":
        return "explicit diagonal preconditioner"
    if not w.free_count:
        return "no free cells"
    if controls is not None:
        from .npf662_kcycle import NPF662KCycleControls
        if not isinstance(controls, NPF662KCycleControls):
            raise ValueError("npf_kcycle_controls must be NPF662KCycleControls")
        controls.validate()
        if controls != NPF662KCycleControls(levels=controls.levels, use_cuda_graph=controls.use_cuda_graph):
            return "explicit line, mixed precision or cycle tuning"
    if layout == "auto":
        if not w.cpu or not w.confined or w.shape[0] != 1 or w.has_head_dependent_boundary:
            return "outside measured single-layer confined CPU regime"
        # Full rectangles also benefit from CG and the cheaper hierarchy.
        # Avoid launch-dominated short solves. Estimate storage for the
        # compact five-vector PCG and geometry of every occupied level
        # against the dense FP64 Arnoldi basis plus line hierarchy.
        if w.free_count < 4096:
            return "small grid"
        # Even isolated cells may occupy a whole parent by themselves.
        ny, nx = w.shape[1:]
        cells = 0
        for _ in range(controls.levels if controls is not None else 9):
            cells += min(w.free_count, ny*nx)
            if ny*nx < 128:
                break
            ny, nx = (ny+1)//2, (nx+1)//2
        compact_bytes = 4*w.n + 44*w.free_count + 96*cells
        dense_bytes = w.n*(200 + 8*(2*w.restart+4))
        if compact_bytes >= dense_bytes:
            return "no estimated memory saving"
    return None


def prepare_hierarchy(w, controls, method):
    from .npf662_kcycle import NPF662KCycleControls

    if controls is None:
        controls = NPF662KCycleControls(levels=9)
    mg = w.multigrid
    reused = isinstance(mg, PackedHierarchy) and not mg.closed and mg.controls == controls
    if reused:
        mg.refresh(w)
    else:
        if mg is not None:
            w.flexible.invalidate_graphs()
            mg.close()
        mg = w.multigrid = PackedHierarchy(w, controls)
    w.device_arnoldi = True
    w.fgmres_graphs = not w.cpu and controls.use_cuda_graph
    # FGMRES remains the CUDA method until a device PCG wins a hardware trial.
    # Only select PCG on the grounded symmetric physical equation.
    mg.use_cg = (method is None and w.cpu and w._component_layout_static and not w.has_vertical_links
                 and not w.has_head_dependent_boundary and w.linear_diagonal is None)
    return mg, reused
