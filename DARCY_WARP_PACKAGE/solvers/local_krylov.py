# SPDX-License-Identifier: AGPL-3.0-or-later
"""Graph-replayable FP64 BiCGSTAB for the nonsymmetric local XT3D operator.

The right Jacobi preconditioner is folded into the vector updates. Each
matvec also accumulates its dot products. A block writes one partial per
dot, then one block finishes the reduction and advances the recurrence.
"""

import numpy as np
import warp as wp


@wp.struct
class SparseRows:
    """Column-major ELL prefix followed by a CSR tail. Width zero is pure CSR."""

    width: int
    pitch: int
    offsets: wp.array(dtype=wp.int32)
    columns: wp.array(dtype=wp.int32)
    values: wp.array(dtype=wp.float64)


@wp.struct
class _Work:
    b: wp.array(dtype=wp.float64)
    inverse: wp.array(dtype=wp.float64)
    x: wp.array(dtype=wp.float64)
    r: wp.array(dtype=wp.float64)
    y: wp.array(dtype=wp.float64)
    z: wp.array(dtype=wp.float64)
    v: wp.array(dtype=wp.float64)
    t: wp.array(dtype=wp.float64)
    partial: wp.array2d(dtype=wp.float64)
    stats: wp.array(dtype=wp.float64)
    pending: wp.array(dtype=wp.int32)


_COUNT = wp.constant(0)
_NORM2 = wp.constant(1)
_TARGET2 = wp.constant(2)
_RHO = wp.constant(3)
_ALPHA = wp.constant(4)
_OMEGA = wp.constant(5)
_BETA = wp.constant(6)
_LIMIT = wp.constant(7)
_BLOCK = wp.constant(256)


@wp.func
def _partial(w: _Work, k: int, value: wp.float64, lanes: int, thread: int):
    block = thread // lanes
    if lanes == 1:
        w.partial[k, block] = value
    else:
        wp.tile_store(w.partial[k], wp.tile_sum(wp.tile(value)), offset=block)


@wp.func
def _total(w: _Work, k: int, lanes: int, thread: int):
    value = wp.float64(0.0)
    for i in range(thread, w.partial.shape[1], lanes):
        value += w.partial[k, i]
    if lanes > 1:
        reduced = wp.tile_sum(wp.tile(value))
        value = reduced[0]
    return value


@wp.func
def _row(a: SparseRows, i: int, vector: wp.array(dtype=wp.float64)):
    value = wp.float64(0.0)
    for k in range(a.width):
        j = i + k * a.pitch
        col = a.columns[j]
        if col >= 0:
            value += a.values[j] * vector[col]
    for j in range(a.offsets[i], a.offsets[i + 1]):
        value += a.values[j] * vector[a.columns[j]]
    return value


@wp.kernel(enable_backward=False)
def _start(w: _Work):
    i = wp.tid()
    w.x[i] = wp.float64(0.0)
    w.r[i] = w.b[i]
    w.y[i] = w.inverse[i] * w.b[i]
    if i == 0:
        w.pending[0] = int(w.stats[_NORM2] > w.stats[_TARGET2])


@wp.kernel(enable_backward=False)
def _first_product(a: SparseRows, w: _Work, lanes: int):
    if w.pending[0] == 0:
        return
    thread = wp.tid()
    first = (thread // lanes) * _BLOCK
    rv = wp.float64(0.0)
    for i in range(first + thread % lanes, wp.min(first + _BLOCK, w.b.shape[0]), lanes):
        v = _row(a, i, w.y)
        w.v[i] = v
        rv += w.b[i] * v
    _partial(w, 0, rv, lanes, wp.tid())


@wp.kernel(enable_backward=False)
def _alpha(w: _Work, lanes: int):
    if w.pending[0] == 0:
        return
    dot = _total(w, 0, lanes, wp.tid())
    if wp.tid() == 0:
        alpha = wp.float64(wp.nan)
        if dot != wp.float64(0.0):
            alpha = w.stats[_RHO] / dot
        w.stats[_ALPHA] = alpha


@wp.kernel(enable_backward=False)
def _intermediate(w: _Work):
    if w.pending[0] == 0:
        return
    i = wp.tid()
    s = w.r[i] - w.stats[_ALPHA] * w.v[i]
    w.r[i] = s
    w.z[i] = w.inverse[i] * s


@wp.kernel(enable_backward=False)
def _second_product(a: SparseRows, w: _Work, lanes: int):
    if w.pending[0] == 0:
        return
    thread = wp.tid()
    first = (thread // lanes) * _BLOCK
    ts = wp.float64(0.0)
    tt = wp.float64(0.0)
    ss = wp.float64(0.0)
    for i in range(first + thread % lanes, wp.min(first + _BLOCK, w.b.shape[0]), lanes):
        t = _row(a, i, w.z)
        s = w.r[i]
        w.t[i] = t
        ts += t * s
        tt += t * t
        ss += s * s
    _partial(w, 0, ts, lanes, wp.tid())
    _partial(w, 1, tt, lanes, wp.tid())
    _partial(w, 2, ss, lanes, wp.tid())


@wp.kernel(enable_backward=False)
def _omega(w: _Work, lanes: int):
    if w.pending[0] == 0:
        return
    ts = _total(w, 0, lanes, wp.tid())
    tt = _total(w, 1, lanes, wp.tid())
    ss = _total(w, 2, lanes, wp.tid())
    if wp.tid() == 0:
        # Exact half-step convergence includes the single-row case.
        omega = wp.float64(0.0)
        if ss > w.stats[_TARGET2] and tt > wp.float64(0.0):
            omega = ts / tt
        w.stats[_OMEGA] = omega


@wp.kernel(enable_backward=False)
def _solution(w: _Work, lanes: int):
    if w.pending[0] == 0:
        return
    thread = wp.tid()
    first = (thread // lanes) * _BLOCK
    rho = wp.float64(0.0)
    rr = wp.float64(0.0)
    for i in range(first + thread % lanes, wp.min(first + _BLOCK, w.b.shape[0]), lanes):
        w.x[i] += w.stats[_ALPHA] * w.y[i] + w.stats[_OMEGA] * w.z[i]
        r = w.r[i] - w.stats[_OMEGA] * w.t[i]
        w.r[i] = r
        rho += w.b[i] * r
        rr += r * r
    _partial(w, 0, rho, lanes, wp.tid())
    _partial(w, 1, rr, lanes, wp.tid())


@wp.kernel(enable_backward=False)
def _finish(w: _Work, lanes: int):
    if w.pending[0] == 0:
        return
    rho = _total(w, 0, lanes, wp.tid())
    rr = _total(w, 1, lanes, wp.tid())
    if wp.tid() == 0:
        w.stats[_COUNT] += wp.float64(1.0)
        w.stats[_NORM2] = rr
        more = wp.isfinite(rr) and rr > w.stats[_TARGET2] and w.stats[_COUNT] < w.stats[_LIMIT]
        if more and rho != wp.float64(0.0) and w.stats[_OMEGA] != wp.float64(0.0):
            w.stats[_BETA] = (rho / w.stats[_RHO]) * (w.stats[_ALPHA] / w.stats[_OMEGA])
            w.stats[_RHO] = rho
        else:
            w.pending[0] = 0


@wp.kernel(enable_backward=False)
def _direction(w: _Work):
    if w.pending[0] == 0:
        return
    i = wp.tid()
    # y = M^-1 p. Carry y directly and avoid a separate p and two Jacobi launches.
    w.y[i] = w.inverse[i] * w.r[i] + w.stats[_BETA] * (w.y[i] - w.stats[_OMEGA] * w.inverse[i] * w.v[i])


class LocalKrylov:
    """One graph per mesh. Iteration limits and tolerances are device data."""

    def __init__(self, matrix, rhs, x, inverse):
        self.device = rhs.device
        self.lanes = 256 if self.device.is_cuda else 1
        self.groups = (rhs.size + 255) // 256
        self.matrix = matrix
        w = _Work()
        w.b, w.x, w.inverse = rhs, x, inverse
        w.r, w.y, w.z, w.v, w.t = (wp.empty_like(rhs) for _ in range(5))
        w.partial = wp.empty((3, self.groups), dtype=wp.float64, device=self.device)
        w.pending = wp.empty(1, dtype=wp.int32, device=self.device)
        w.stats = wp.empty(8, dtype=wp.float64, device=self.device)
        self.work = w
        self.graph = None
        self.conditional = self.device.is_cpu or wp.is_conditional_graph_supported()

    def _iteration(self):
        w, lanes = self.work, self.lanes
        products = [self.matrix, w, lanes]
        vectors = self.groups * lanes
        for kernel, dim, args in (
            (_first_product, vectors, products),
            (_alpha, lanes, [w, lanes]),
            (_intermediate, w.b.size, [w]),
            (_second_product, vectors, products),
            (_omega, lanes, [w, lanes]),
            (_solution, vectors, [w, lanes]),
            (_finish, lanes, [w, lanes]),
            (_direction, w.b.size, [w]),
        ):
            wp.launch(kernel, dim=dim, block_dim=256, inputs=args, device=self.device)

    def _capture(self):
        wp.load_module(module=__name__, device=self.device, block_dim=self.lanes)
        with wp.ScopedCapture(device=self.device) as capture:
            if self.conditional:
                wp.capture_while(condition=self.work.pending, while_body=self._iteration)
            else:
                # Pre-12.4 drivers can still replay bounded chunks. All kernels
                # check pending, preserving the exact requested iteration limit.
                for _ in range(8):
                    self._iteration()
        self.graph = capture.graph

    def solve(self, norm, atol, maxiter):
        if self.graph is None:
            self._capture()
        w = self.work
        target = max(atol, 1.0e-12 * norm)
        w.stats.assign(np.array([0.0, norm**2, target**2, norm**2, 0.0, 0.0, 0.0, maxiter]))
        wp.launch(_start, dim=w.b.size, inputs=[w], device=self.device)
        while True:
            wp.capture_launch(self.graph)
            if self.conditional or not w.pending.numpy()[0]:
                break
        count, rr = w.stats.numpy()[:2]
        if not np.isfinite(rr) or rr > target**2:
            raise RuntimeError(
                f"Local BiCGSTAB failed after {int(count)} iterations, residual {np.sqrt(rr)}"
            )
        return int(count)
