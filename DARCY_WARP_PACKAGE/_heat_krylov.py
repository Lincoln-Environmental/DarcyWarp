# SPDX-License-Identifier: AGPL-3.0-or-later
"""FP64 right-preconditioned GMRES specialised for implicit heat increments.

Both heat preconditioners are fixed linear maps within one Newton solve.
Apply M^-1 once to V y at restart instead of keeping a second basis M^-1 V.
This optimisation is invalid for a flexible or nonlinear preconditioner.
Inactive rows start at zero and both operators preserve that subspace.
"""

import numpy as np
import warp as wp

from ._transport_core.backend.warp_vector import WarpVectorOps
from ._transport_core.transport.warp_krylov import WarpKrylovResult


@wp.struct
class _State:
    # report = iterations, true residual, tolerance, iteration limit
    report: wp.array(dtype=wp.float64)
    pending: wp.array(dtype=wp.int32)
    more: wp.array(dtype=wp.int32)
    used: wp.array(dtype=wp.int32)
    h: wp.array2d(dtype=wp.float64)
    rotation: wp.array(dtype=wp.vec2d)
    y: wp.array(dtype=wp.float64)
    length: wp.array(dtype=wp.float64)


@wp.kernel(enable_backward=False)
def _start(
    s: _State,
    dots: wp.array(dtype=wp.float64),
    known_norm: wp.float64,
    relative: wp.float64,
    absolute: wp.float64,
    limit: int,
):
    norm = known_norm
    if norm < wp.float64(0.0):
        norm = wp.sqrt(dots[0])
    tolerance = wp.max(absolute, relative * norm)
    s.report[0] = wp.float64(0.0)
    s.report[1] = norm
    s.report[2] = tolerance
    s.report[3] = wp.float64(limit)
    s.more[0] = int(wp.isfinite(norm) and norm > tolerance and limit > 0)


@wp.kernel(enable_backward=False)
def _normalise(
    s: _State,
    source: wp.array(dtype=wp.float64),
    column: int,
    v: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    if column == 0:
        v[i] = source[i] / s.report[1]
        if i == 0:
            s.y[0] = s.report[1]
    else:
        v[i] = source[i] / s.length[0]


@wp.func
def _block_sum(
    value: wp.float64, output: wp.array(dtype=wp.float64), index: int, lanes: int
):
    if lanes == 1:
        output[index] = value
    else:
        wp.tile_store(output, wp.tile_sum(wp.tile(value)), offset=index)


@wp.kernel(enable_backward=False)
def _dots(
    v: wp.array2d(dtype=wp.float64),
    x: wp.array(dtype=wp.float64),
    rows: int,
    blocks: int,
    span: int,
    lanes: int,
    partial: wp.array(dtype=wp.float64),
):
    # One group of blocks per basis vector. Optional final row is x dot x.
    tid = wp.tid()
    block = tid // lanes
    row = block // blocks
    first = (block % blocks) * span
    last = wp.min(first + span, x.shape[0])
    value = wp.float64(0.0)
    for i in range(first + tid % lanes, last, lanes):
        a = x[i]
        if row < rows:
            a = v[row, i]
        value += a * x[i]
    _block_sum(value, partial, block, lanes)


@wp.kernel(enable_backward=False)
def _reduce(
    partial: wp.array(dtype=wp.float64),
    blocks: int,
    lanes: int,
    result: wp.array(dtype=wp.float64),
):
    tid = wp.tid()
    row = tid // lanes
    value = wp.float64(0.0)
    for b in range(tid % lanes, blocks, lanes):
        value += partial[row * blocks + b]
    _block_sum(value, result, row, lanes)


@wp.kernel(enable_backward=False)
def _project(
    v: wp.array2d(dtype=wp.float64),
    x: wp.array(dtype=wp.float64),
    dots: wp.array(dtype=wp.float64),
    s: _State,
    column: int,
    second: bool,
    span: int,
    lanes: int,
    partial: wp.array(dtype=wp.float64),
):
    # Accumulate the new squared norm while the second projection is in
    # registers. The same block layout as _dots covers non-multiple tails.
    tid = wp.tid()
    block = tid // lanes
    first = block * span
    last = wp.min(first + span, x.shape[0])
    squared = wp.float64(0.0)
    for i in range(first + tid % lanes, last, lanes):
        change = wp.float64(0.0)
        for row in range(column + 1):
            change += v[row, i] * dots[row]
        value = x[i] - change
        x[i] = value
        if second:
            squared += value * value
        if i <= column:
            if second:
                s.h[i, column] = s.h[i, column] + dots[i]
            else:
                s.h[i, column] = dots[i]
    if second:
        _block_sum(squared, partial, block, lanes)


@wp.kernel(enable_backward=False)
def _rotate(s: _State, column: int, dots: wp.array(dtype=wp.float64)):
    # The original squared norm in dots[column+1] survives the second pass.
    s.pending[0] = 0
    s.used[0] = column
    tail = wp.sqrt(dots[0])
    original = wp.sqrt(dots[column + 1])
    s.length[0] = tail
    for j in range(column):
        a = s.h[j, column]
        b = s.h[j + 1, column]
        cs = s.rotation[j]
        s.h[j, column] = cs[0] * a + cs[1] * b
        s.h[j + 1, column] = cs[0] * b - cs[1] * a
    diag = s.h[column, column]
    scale = wp.max(wp.abs(diag), tail)
    if scale == wp.float64(0.0) or not wp.isfinite(scale) or not wp.isfinite(original):
        s.more[0] = 0
        return
    a = diag / scale
    b = tail / scale
    length = scale * wp.sqrt(a * a + b * b)
    if not wp.isfinite(length):
        s.more[0] = 0
        return
    cs = wp.vec2d(diag / length, tail / length)
    s.rotation[column] = cs
    s.h[column, column] = length
    s.y[column + 1] = -cs[1] * s.y[column]
    s.y[column] = s.y[column] * cs[0]
    s.used[0] = column + 1
    s.report[0] = s.report[0] + wp.float64(1.0)
    if (
        tail <= wp.float64(2.220446049250313e-16) * original
        or s.report[0] >= s.report[3]
    ):
        s.more[0] = 0
    elif wp.abs(s.y[column + 1]) > s.report[2]:
        s.pending[0] = 1


@wp.kernel(enable_backward=False)
def _backsolve(s: _State):
    n = s.used[0]
    for k in range(n):
        i = n - 1 - k
        value = s.y[i]
        for j in range(i + 1, n):
            value -= s.h[i, j] * s.y[j]
        s.y[i] = value / s.h[i, i]


@wp.kernel(enable_backward=False)
def _combine(
    s: _State, v: wp.array2d(dtype=wp.float64), out: wp.array(dtype=wp.float64)
):
    i = wp.tid()
    value = wp.float64(0.0)
    for j in range(s.used[0]):
        value += s.y[j] * v[j, i]
    out[i] = value


@wp.kernel(enable_backward=False)
def _finish(s: _State, dots: wp.array(dtype=wp.float64)):
    norm = wp.sqrt(dots[0])
    s.report[1] = norm
    if not wp.isfinite(norm) or norm <= s.report[2]:
        s.more[0] = 0


class HeatGMRES:
    """One persistent workspace and one optional conditional graph per heat model."""

    def __init__(self, *, size, device, restart, use_graph):
        if restart < 1:
            raise ValueError("restart must be positive")
        self.size, self.device, self.restart = size, device, restart
        self.lanes = 256 if device.is_cuda else 1
        self.span = 1024
        self.blocks = (size + self.span - 1) // self.span

        def allocate(shape, dtype=wp.float64):
            return wp.empty(shape, dtype=dtype, device=device)

        self.vectors = WarpVectorOps(device=device, dtype=np.float64, size=size)
        self.solution = allocate(size)
        self.residual = allocate(size)
        self.work = allocate(size)
        self.z = allocate(size)
        self.basis = allocate((restart, size))
        self.rows = [self.basis[i] for i in range(restart)]
        self.partial = allocate((restart + 1) * self.blocks)
        self.dots = allocate(restart + 1)
        self.squared_norm = self.dots[:1]
        self.state = s = _State()
        s.report = allocate(4)
        s.pending = allocate(1, wp.int32)
        s.more = allocate(1, wp.int32)
        s.used = allocate(1, wp.int32)
        s.h = allocate((restart, restart))
        s.rotation = allocate(restart, wp.vec2d)
        s.y = allocate(restart + 1)
        s.length = allocate(1)
        self.graph = None
        self.graph_status = "pending" if use_graph else "disabled"
        if use_graph and device.is_cuda and not wp.is_conditional_graph_supported():
            self.graph_status = "unsupported conditional graphs"

    def _launch(self, kernel, dim, *inputs):
        wp.launch(kernel, dim, inputs=list(inputs), device=self.device, block_dim=256)

    def _products(self, x, rows, norm):
        count = rows + int(norm)
        self._launch(
            _dots,
            count * self.blocks * self.lanes,
            self.basis,
            x,
            rows,
            self.blocks,
            self.span,
            self.lanes,
            self.partial,
        )
        self._launch(
            _reduce,
            count * self.lanes,
            self.partial,
            self.blocks,
            self.lanes,
            self.dots,
        )

    def _norm(self, x):
        self._products(x, 0, True)
        return float(np.sqrt(self.squared_norm.numpy()[0]))

    def _column(self, column, operator, precondition):
        source = self.residual if column == 0 else self.work
        v = self.rows[column]
        self._launch(_normalise, self.size, self.state, source, column, v)
        precondition(v, self.z)
        operator(self.z, self.work)
        # CGS2 batches all inner products and all updates in each pass.
        for second in (False, True):
            self._products(self.work, column + 1, not second)
            self._launch(
                _project,
                self.blocks * self.lanes,
                self.basis,
                self.work,
                self.dots,
                self.state,
                column,
                second,
                self.span,
                self.lanes,
                self.partial,
            )
        self._launch(
            _reduce, self.lanes, self.partial, self.blocks, self.lanes, self.dots
        )
        self._launch(_rotate, 1, self.state, column, self.dots)

    def _restart(self, rhs, operator, precondition, capturing):
        self._column(0, operator, precondition)
        for column in range(1, self.restart):
            if capturing:
                wp.capture_if(
                    condition=self.state.pending,
                    on_true=self._column,
                    column=column,
                    operator=operator,
                    precondition=precondition,
                )
            elif self.state.pending.numpy()[0]:
                self._column(column, operator, precondition)
            else:
                break
        self._launch(_backsolve, 1, self.state)
        self._launch(_combine, self.size, self.state, self.basis, self.work)
        precondition(self.work, self.z)
        self.vectors.axpy(self.z, 1.0, self.solution)
        operator(self.solution, self.work)
        self.vectors.linear_combination(rhs, 1.0, self.work, -1.0, self.residual)
        self._products(self.residual, 0, True)
        self._launch(_finish, 1, self.state, self.dots)

    def _capture(self, rhs, operator, precondition):
        # All addresses in a replay are persistent, including the RHS. The
        # hydraulic bindings and Newton coefficients are refreshed in place.
        # Upwind can reach here before the vector module's first launch.
        wp.load_module(
            module=WarpVectorOps.__module__, device=self.device, block_dim=256
        )
        try:
            with wp.ScopedCapture(device=self.device) as capture:
                wp.capture_while(
                    condition=self.state.more,
                    while_body=self._restart,
                    rhs=rhs,
                    operator=operator,
                    precondition=precondition,
                    capturing=True,
                )
            if capture.graph is None:
                raise RuntimeError("empty capture")
        except RuntimeError as exc:
            self.graph_status = f"eager fallback: {exc}"
            return
        self.graph = capture.graph
        self.graph_status = "captured"

    def solve_zero(
        self, rhs, operator, precondition, relative, absolute, limit, norm=None
    ):
        """Heat always solves for a zero-initialised increment. Reuse the TVD defect norm."""
        self.solution.zero_()
        if norm is None:
            self._products(rhs, 0, True)
            norm = -1.0
        wp.copy(self.residual, rhs)
        if self.graph_status == "pending":
            self._capture(rhs, operator, precondition)
        self._launch(_start, 1, self.state, self.dots, norm, relative, absolute, limit)
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            while self.state.more.numpy()[0]:
                self._restart(rhs, operator, precondition, False)
        iterations, residual, tolerance, _ = self.state.report.numpy()
        ok = np.isfinite(residual) and residual <= tolerance
        return WarpKrylovResult(bool(ok), int(iterations), float(residual))
