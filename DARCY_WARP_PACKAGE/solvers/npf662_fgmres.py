"""Persistent FP64 flexible GMRES on masked flat 3D NPF equations."""
from time import perf_counter
import numpy as np
import warp as wp

from .face_kernels_3d_f64 import dot_partials_3d_f64_kernel, combine_partials_3d_f64_kernel, BLOCK_SIZE_3D
from .npf662_kernels import combine_scalar_tiled


_BUDGET = wp.constant(0)
_ESTIMATED = wp.constant(1)
_HAPPY = wp.constant(2)
_NONFINITE = wp.constant(3)
_BREAKDOWN = wp.constant(4)
_SINGULAR = wp.constant(5)
_STAGNATION = wp.constant(6)
_COLUMN_THRESHOLD = wp.constant(wp.float64(1.e-14))
_TINY = wp.constant(wp.float64(np.finfo(np.float64).tiny))
_REASONS = ('budget', 'estimated_target', 'happy_breakdown', 'nonfinite_arnoldi',
            'arnoldi_breakdown', 'singular_hessenberg', 'stagnation')


@wp.struct
class RestartState:
    """Device control and a packed report shared across conditional graph bodies."""

    restart_pending: wp.array(dtype=wp.int32)
    column_pending: wp.array(dtype=wp.int32)
    report: wp.array(dtype=wp.float64)
    settings: wp.array(dtype=wp.float64)
    rotations: wp.array(dtype=wp.vec2d)
    hessenberg: wp.array2d(dtype=wp.float64)
    residual: wp.array(dtype=wp.float64)
    weights: wp.array(dtype=wp.float64)
    length: wp.array(dtype=wp.float64)
    columns: wp.array(dtype=wp.int32)


@wp.func
def checked_norm(square: wp.float64):
    result = wp.float64(wp.nan)
    if wp.isfinite(square) and square >= wp.float64(0.):
        result = wp.sqrt(square)
    return result


@wp.kernel
def start_flexible_solve(scalar: wp.array(dtype=wp.float64), state: RestartState):
    beta = checked_norm(scalar[0])
    state.report[0] = wp.float64(0.)  # Total Arnoldi columns attempted.
    state.report[1] = wp.float64(0.)  # Completed restart blocks.
    state.report[2] = wp.float64(_BUDGET)
    state.report[3] = beta  # Latest true residual.
    state.report[4] = beta  # Initial true residual.
    state.restart_pending[0] = int(wp.isfinite(beta) and beta > state.settings[0]
                                   and state.settings[1] > wp.float64(0.))


@wp.kernel
def start_restart(state: RestartState):
    state.columns[0] = 0
    state.column_pending[0] = 1
    state.residual[0] = state.report[3]


@wp.kernel
def normalize_vector(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=wp.float64),
                     free: wp.array(dtype=wp.int32), norm: wp.array(dtype=wp.float64), index: int):
    i = wp.tid()
    dst[i] = wp.float64(0.)
    if (free.shape[0] == 0 or free[i] != 0) and norm[index] > wp.float64(0.):
        dst[i] = src[i] * (wp.float64(1.) / norm[index])


@wp.kernel
def rotate_column(state: RestartState, values: wp.array(dtype=wp.float64), column: int):
    length = values[column + 1]
    state.report[0] = state.report[0] + wp.float64(1.)
    state.length[0] = wp.float64(0.)
    finite = wp.isfinite(length)
    square = wp.float64(0.)
    for row in range(column + 1):
        value = values[row]
        state.hessenberg[row, column] = value
        finite = finite and wp.isfinite(value)
        square += value * value
    if not finite:
        state.report[2] = wp.float64(_NONFINITE)
        state.column_pending[0] = 0
        return
    state.hessenberg[column + 1, column] = length
    happy = length <= _COLUMN_THRESHOLD * wp.max(wp.sqrt(square), _TINY)
    for row in range(column):
        a = state.hessenberg[row, column]
        b = state.hessenberg[row + 1, column]
        cs = state.rotations[row][0]
        sn = state.rotations[row][1]
        state.hessenberg[row, column] = cs * a + sn * b
        state.hessenberg[row + 1, column] = -sn * a + cs * b
    a = state.hessenberg[column, column]
    larger = wp.max(wp.abs(a), length)
    denominator = larger
    if larger > wp.float64(0.):
        ratio = wp.min(wp.abs(a), length) / larger
        denominator = larger * wp.sqrt(wp.float64(1.) + ratio * ratio)
    if denominator == wp.float64(0.) or not wp.isfinite(denominator):
        state.report[2] = wp.float64(_BREAKDOWN)
        state.column_pending[0] = 0
        return
    cs = a / denominator
    sn = length / denominator
    state.rotations[column] = wp.vec2d(cs, sn)
    state.hessenberg[column, column] = denominator
    state.hessenberg[column + 1, column] = wp.float64(0.)
    state.residual[column + 1] = -sn * state.residual[column]
    state.residual[column] = state.residual[column] * cs
    state.columns[0] = column + 1
    if happy or wp.abs(state.residual[column + 1]) <= state.settings[0]:
        state.report[2] = wp.float64(_HAPPY if happy else _ESTIMATED)
        state.column_pending[0] = 0
    elif state.report[0] >= state.settings[1] or column + 1 == state.weights.shape[0]:
        state.column_pending[0] = 0
    else:
        state.length[0] = length


@wp.kernel
def back_substitute(state: RestartState):
    columns = state.columns[0]
    for offset in range(columns):
        row = columns - 1 - offset
        value = state.residual[row]
        for col in range(row + 1, columns):
            value -= state.hessenberg[row, col] * state.weights[col]
        diagonal = state.hessenberg[row, row]
        if diagonal == wp.float64(0.):
            state.report[2] = wp.float64(_SINGULAR)
            state.restart_pending[0] = 0
            return
        state.weights[row] = value / diagonal


@wp.kernel
def accumulate_correction(delta: wp.array(dtype=wp.float64), basis: wp.array(ndim=2),
                          free: wp.array(dtype=wp.int32), state: RestartState):
    i = wp.tid()
    if free.shape[0] == 0 or free[i] != 0:
        value = delta[i]
        for col in range(state.columns[0]):
            value += state.weights[col] * wp.float64(basis[col, i])
        delta[i] = value


@wp.kernel
def gather_vector(grid: wp.array(dtype=wp.float64), packed: wp.array(dtype=wp.float64),
                  rows: wp.array(dtype=wp.int32)):
    slot = wp.tid()
    packed[slot] = grid[rows[slot]]


@wp.kernel
def scatter_vector(packed: wp.array(dtype=wp.float64), grid: wp.array(dtype=wp.float64),
                   rows: wp.array(dtype=wp.int32)):
    slot = wp.tid()
    grid[rows[slot]] = packed[slot]


@wp.kernel
def finish_restart(scalar: wp.array(dtype=wp.float64), state: RestartState):
    beta = checked_norm(scalar[0])
    block = int(state.report[1])
    state.report[5 + 2 * block] = state.report[0]
    state.report[6 + 2 * block] = beta
    state.report[1] = wp.float64(block + 1)
    state.report[3] = beta
    reason = int(state.report[2])
    keep_going = (wp.isfinite(beta) and beta > state.settings[0] and reason != _NONFINITE
                  and reason != _BREAKDOWN and state.columns[0] > 0)
    window = int(state.settings[2])
    if keep_going and window > 0 and block + 1 >= window:
        previous = state.report[4]
        if block >= window:
            previous = state.report[6 + 2 * (block - window)]
        if beta >= previous * (wp.float64(1.) - state.settings[3]):
            state.report[2] = wp.float64(_STAGNATION)
            keep_going = False
    state.restart_pending[0] = int(keep_going and state.report[0] < state.settings[1])


class DiagonalFGMRESPreconditioner:
    """The existing frozen diagonal action, without another operator copy."""
    compact_input = False
    def __init__(self, *, workspace):
        self.owner = workspace
        self.applications = 0
        self.device_seconds = 0.

    def enqueue_apply(self, *, vector, out, diagonal, free):
        self.owner.precondition(x=vector, y=out, z=out, alpha=1., beta=0.)

    def record_applications(self, *, count):
        self.applications += count

    def apply(self, *, vector, out, diagonal, free):
        self.enqueue_apply(vector=vector, out=out, diagonal=diagonal, free=free)
        self.record_applications(count=1)

    def collect_timing(self):
        pass

    def close(self):
        self.owner = None


@wp.kernel
def masked_copy(src: wp.array(dtype=wp.float64), free: wp.array(dtype=wp.int32),
                dst: wp.array(dtype=wp.float64), scale: wp.float64):
    i = wp.tid()
    dst[i] = wp.float64(0.)
    if free.shape[0] == 0 or free[i] != 0:
        dst[i] = scale * src[i]


@wp.kernel
def masked_axpy(y: wp.array(dtype=wp.float64), x: wp.array(ndim=1),
                free: wp.array(dtype=wp.int32), alpha: wp.float64):
    i = wp.tid()
    if free.shape[0] == 0 or free[i] != 0:
        y[i] += alpha * wp.float64(x[i])
    else:
        y[i] = wp.float64(0.)


# Instantiate both correction formats before any CUDA graph capture.
for _dtype in (wp.float32, wp.float64):
    wp.overload(accumulate_correction, {"basis": wp.array2d(dtype=_dtype)})
    wp.overload(masked_axpy, {"x": wp.array(dtype=_dtype)})


@wp.kernel
def masked_axpy_device_scalar(y: wp.array(dtype=wp.float64), x: wp.array(dtype=wp.float64),
    free: wp.array(dtype=wp.int32), scalar: wp.array(dtype=wp.float64),
    column: wp.array(dtype=wp.float64), row: int):
    i = wp.tid()
    if free.shape[0] == 0 or free[i] != 0:
        y[i] -= scalar[0]*x[i]
    else:
        y[i] = wp.float64(0.)
    if i == 0:
        column[row] += scalar[0]


@wp.kernel(enable_backward=False)
def project_and_dot(w: wp.array(dtype=wp.float64), basis: wp.array(dtype=wp.float64),
                    following: wp.array(dtype=wp.float64), free: wp.array(dtype=wp.int32),
                    scalar: wp.array(dtype=wp.float64), column: wp.array(dtype=wp.float64),
                    row: int, norm: bool, partials: wp.array(dtype=wp.float64), span: int, lanes: int):
    """Apply one MGS projection and form partials for the next dot in the same pass."""
    thread = wp.tid()
    block = thread // lanes
    first = block * span
    coefficient = scalar[0]
    total = wp.float64(0.)
    for i in range(first + thread % lanes, wp.min(first + span, w.shape[0]), lanes):
        value = wp.float64(0.)
        if free.shape[0] == 0 or free[i] != 0:
            value = w[i] - coefficient * basis[i]
            if norm:
                total += value * value
            else:
                total += value * following[i]
        w[i] = value
    if lanes == 1:
        partials[block] = total
    else:
        wp.tile_store(partials, wp.tile_sum(wp.tile(total)), offset=block)
    if thread == 0:
        column[row] += coefficient


@wp.kernel
def record_column_norm(scalar: wp.array(dtype=wp.float64),
    column: wp.array(dtype=wp.float64), row: int):
    value = wp.float64(wp.nan)
    if wp.isfinite(scalar[0]) and scalar[0] >= wp.float64(0.):
        value = wp.sqrt(scalar[0])
    column[row] = value


@wp.kernel(enable_backward=False)
def masked_dot_blocks(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
                      free: wp.array(dtype=wp.int32), partials: wp.array(dtype=wp.float64), block_span: int):
    """Accumulate one ordered FP64 partial per CPU lane without per-cell atomics."""
    block = wp.tid()
    first = block * block_span
    total = wp.float64(0.)
    for i in range(first, wp.min(first + block_span, a.shape[0])):
        if free.shape[0] == 0 or free[i] != 0:
            total += a[i] * b[i]
    partials[block] = total


@wp.kernel
def masked_dot_tiles(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
    free: wp.array(dtype=wp.int32), partials: wp.array(dtype=wp.float64), block_span: int):
    i=wp.tid()
    value=wp.float64(0.)
    if free.shape[0] == 0 or free[i] != 0:
        value=a[i]*b[i]
    wp.tile_store(partials,wp.tile_sum(wp.tile(value)),offset=i/block_span)


class RestartedFGMRES3D:
    def __init__(self, *, workspace, restart, iteration_capacity=0):
        self.owner = workspace
        self.device = workspace.device
        self.cpu = wp.get_device(ident=self.device).is_cpu
        self.restart = restart
        self.iteration_capacity = iteration_capacity
        self.shape = workspace.shape
        self.n = workspace.n
        self.compact = None
        self.rows = self.slots = self.grid_rhs = self.grid_solution = None
        self.scalar = wp.zeros(shape=1, dtype=wp.float64, device=self.device)
        self.column_state = wp.zeros(shape=restart+2, dtype=wp.float64, device=self.device)
        self.active = workspace.free.reshape(shape=self.shape)
        self.fixed = wp.zeros(shape=self.shape, dtype=wp.int32, device=self.device)
        self.closed = False
        self.readbacks = 0
        self.synchronization_seconds = 0.
        self.preconditioner_seconds = 0.
        self.arnoldi_graphs = {}
        self.arnoldi_graph_failed = False
        self.restart_graphs = {}
        self.failed_restart_graphs = {}
        self.state = None
        self.host_report = None
        self.host_settings = None

    def _set_layout(self, *, compact):
        if self.compact == compact:
            return
        self.arnoldi_graphs.clear()
        self.restart_graphs.clear()
        self.compact = compact
        self.vector_size = self.n
        self.mask = self.owner.free
        self.delta = self.owner.delta
        if compact:
            if self.rows is None:
                rows = np.flatnonzero(self.owner.active_snapshot & ~self.owner.fixed_snapshot).astype(np.int32)
                slots = np.full(self.n, -1, dtype=np.int32)
                slots[rows] = np.arange(rows.size, dtype=np.int32)
                self.rows = wp.array(rows, dtype=wp.int32, device=self.device)
                self.slots = wp.array(slots, dtype=wp.int32, device=self.device)
            self.vector_size = self.rows.size
            self.mask = wp.empty(shape=0, dtype=wp.int32, device=self.device)
            self.delta = wp.empty(shape=self.vector_size, dtype=wp.float64, device=self.device)
        else:
            self.grid_rhs = self.grid_solution = None
        # Normalisation and preconditioning write every entry, including
        # masked cells. Only completed columns enter the correction.
        self.V = [wp.empty(shape=self.vector_size, dtype=wp.float64, device=self.device)
                  for _ in range(self.restart + 1)]
        self.correction_basis = None
        self.Z = []
        self.r = wp.zeros(shape=self.vector_size, dtype=wp.float64, device=self.device)
        self.w = wp.zeros_like(src=self.r)
        self.Ax = wp.zeros_like(src=self.r)
        partial_count = (self.vector_size + BLOCK_SIZE_3D - 1) // BLOCK_SIZE_3D
        self.partials = wp.zeros(shape=partial_count, dtype=wp.float64, device=self.device)

    def _set_corrections(self, preconditioner):
        # A mixed K-cycle produces FP32 corrections. Store their original
        # bits, widening to FP64 before every product. Arnoldi stays FP64.
        self.mixed_corrections = getattr(preconditioner, 'fp32_corrections', False)
        dtype = wp.float32 if self.mixed_corrections else wp.float64
        if self.correction_basis is not None and self.correction_basis.dtype == dtype:
            return
        self.restart_graphs.clear()
        self.Z = []
        self.correction_basis = wp.empty(shape=(self.restart, self.vector_size), dtype=dtype,
                                         device=self.device)
        self.Z = [self.correction_basis[index] for index in range(self.restart)]

    def invalidate_graphs(self):
        """Discard captures whose operator or preconditioner bindings changed."""
        self.arnoldi_graphs.clear()
        self.restart_graphs.clear()
        self.failed_restart_graphs.clear()

    def _prepare_state(self, *, max_iterations):
        max_iterations = max(max_iterations, self.iteration_capacity)
        if self.state is not None and self.state.report.size >= 5 + 2 * max_iterations:
            return
        self.restart_graphs.clear()
        self.failed_restart_graphs.clear()
        state = RestartState()
        for name in ('restart_pending', 'column_pending', 'columns'):
            setattr(state, name, wp.empty(shape=1, dtype=wp.int32, device=self.device))
        state.settings = wp.empty(shape=4, dtype=wp.float64, device=self.device)
        state.rotations = wp.empty(shape=self.restart, dtype=wp.vec2d, device=self.device)
        state.hessenberg = wp.empty(shape=(self.restart + 1, self.restart),
                                     dtype=wp.float64, device=self.device)
        state.residual = wp.empty(shape=self.restart + 1, dtype=wp.float64, device=self.device)
        state.weights = wp.empty(shape=self.restart, dtype=wp.float64, device=self.device)
        state.length = wp.empty(shape=1, dtype=wp.float64, device=self.device)
        # Each completed block consumes at least one iteration, even when its
        # residual estimate stops Arnoldi early.
        state.report = wp.empty(shape=5 + 2 * max_iterations, dtype=wp.float64, device=self.device)
        self.host_report = wp.empty_like(state.report, device='cpu', pinned=True)
        self.host_settings = wp.empty_like(state.settings, device='cpu', pinned=True)
        self.state = state

    def _enqueue_column(self, *, column, preconditioner):
        vector, out = self.V[column], self.Z[column]
        if self.mixed_corrections:
            # Ax is otherwise unused between true residual checks.
            out = self.Ax
            preconditioner.enqueue_apply(vector=vector, out=out, saved=self.Z[column],
                diagonal=self.owner.scale, free=self.owner.free,
                rows=self.rows if self.compact else None, slots=self.slots if self.compact else None)
        elif self.compact and preconditioner.compact_input:
            preconditioner.enqueue_apply(vector=vector, out=out,
                diagonal=self.owner.scale, free=self.owner.free, rows=self.rows, slots=self.slots)
        elif self.compact:
            wp.launch(kernel=scatter_vector, dim=self.vector_size, device=self.device,
                      inputs=[vector, self.grid_rhs, self.rows])
            preconditioner.enqueue_apply(vector=self.grid_rhs, out=self.grid_solution,
                                         diagonal=self.owner.scale, free=self.owner.free)
            wp.launch(kernel=gather_vector, dim=self.vector_size, device=self.device,
                      inputs=[self.grid_solution, out, self.rows])
        else:
            preconditioner.enqueue_apply(vector=vector, out=out,
                                         diagonal=self.owner.scale, free=self.owner.free)
        self._matvec(x=out, out=self.w)
        self._enqueue_orthogonalize(column=column)
        wp.launch(kernel=rotate_column, dim=1,
                  inputs=[self.state, self.column_state, column], device=self.device)

    def _enqueue_next_column(self, *, column, preconditioner):
        wp.launch(kernel=normalize_vector, dim=self.vector_size,
                  inputs=[self.w, self.V[column], self.mask, self.state.length, 0],
                  device=self.device)
        self._enqueue_column(column=column, preconditioner=preconditioner)

    def _enqueue_true_residual(self):
        wp.launch(kernel=accumulate_correction, dim=self.vector_size,
                  inputs=[self.delta, self.correction_basis, self.mask, self.state],
                  device=self.device)
        self._matvec(x=self.delta, out=self.Ax)
        self._load_rhs()
        self._axpy(y=self.r, x=self.Ax, alpha=-1.)
        self._dot_device(x=self.r, y=self.r)
        wp.launch(kernel=finish_restart, dim=1, inputs=[self.scalar, self.state], device=self.device)

    def _enqueue_restart(self, *, preconditioner):
        state = self.state
        wp.launch(kernel=start_restart, dim=1, inputs=[state], device=self.device)
        wp.launch(kernel=normalize_vector, dim=self.vector_size,
                  inputs=[self.r, self.V[0], self.mask, state.report, 3],
                  device=self.device)
        self._enqueue_column(column=0, preconditioner=preconditioner)
        for column in range(1, self.restart):
            wp.capture_if(condition=state.column_pending, on_true=self._enqueue_next_column,
                          column=column, preconditioner=preconditioner)
        wp.launch(kernel=back_substitute, dim=1, inputs=[state], device=self.device)
        wp.capture_if(condition=state.restart_pending, on_true=self._enqueue_true_residual)

    def _restart_graph(self, *, preconditioner):
        if preconditioner not in self.restart_graphs and preconditioner not in self.failed_restart_graphs:
            if self.compact and not preconditioner.compact_input and self.grid_rhs is None:
                self.grid_rhs = wp.zeros_like(src=self.owner.rhs)
                self.grid_solution = wp.zeros_like(src=self.owner.rhs)
            wp.load_module(module=__name__, device=self.device)
            try:
                with wp.ScopedCapture(device=self.device) as capture:
                    self.owner.delta.zero_()
                    if self.compact:
                        self.delta.zero_()
                    self._load_rhs()
                    self._dot_device(x=self.r, y=self.r)
                    wp.launch(kernel=start_flexible_solve, dim=1,
                              inputs=[self.scalar, self.state], device=self.device)
                    wp.capture_while(condition=self.state.restart_pending,
                                     while_body=self._enqueue_restart, preconditioner=preconditioner)
                    if self.compact:
                        wp.launch(kernel=scatter_vector, dim=self.vector_size, device=self.device,
                                  inputs=[self.delta, self.owner.delta, self.rows])
                if capture.graph is None:
                    raise RuntimeError('Empty FGMRES graph')
                self.restart_graphs[preconditioner] = capture.graph
            except RuntimeError as error:
                self.failed_restart_graphs[preconditioner] = str(error)
        return self.restart_graphs.get(preconditioner)

    def _solve_graph(self, *, graph, preconditioner, max_iterations, absolute_tolerance,
                     progress_callback, stagnation_restarts, stagnation_min_reduction):
        self.host_settings.numpy()[:] = (absolute_tolerance, max_iterations, stagnation_restarts,
                                         stagnation_min_reduction)
        wp.copy(dest=self.state.settings, src=self.host_settings)
        wp.capture_launch(graph=graph)
        start = perf_counter()
        wp.copy(dest=self.host_report, src=self.state.report)
        wp.synchronize_stream(stream_or_device=self.device)
        self.synchronization_seconds = perf_counter() - start
        self.readbacks = 1
        report = self.host_report.numpy()
        used, blocks, reason = (int(value) for value in report[:3])
        beta, initial_residual = (float(value) for value in report[3:5])
        history = [dict(iterations=0, true_residual=initial_residual)]
        for index in range(blocks):
            history.append(dict(iterations=int(report[5 + 2 * index]),
                                true_residual=float(report[6 + 2 * index])))
        preconditioner.record_applications(count=used)
        if progress_callback is not None:
            progress_callback("FGMRES complete", iterations=used, budget=max_iterations,
                              residual=beta, target=absolute_tolerance, blocks=blocks)
        self._finish(used=used, beta=beta, absolute_tolerance=absolute_tolerance,
                     blocks=blocks, reason=_REASONS[reason], history=history,
                     initial_residual=initial_residual, mg_device_seconds=None,
                     device_restart=True)
        return used, beta, absolute_tolerance

    def _copy(self, *, src, dst, scale=1.):
        wp.launch(kernel=masked_copy, dim=self.vector_size, inputs=[src, self.mask, dst, scale], device=self.device)

    def _load_rhs(self):
        if self.compact:
            wp.launch(kernel=gather_vector, dim=self.vector_size, device=self.device,
                      inputs=[self.owner.rhs, self.r, self.rows])
        else:
            self._copy(src=self.owner.rhs, dst=self.r)

    def _axpy(self, *, y, x, alpha):
        wp.launch(kernel=masked_axpy, dim=self.vector_size, inputs=[y, x, self.mask, wp.float64(alpha)], device=self.device)

    def _dot_device(self, *, x, y):
        nz, ny, nx = self.shape
        tiled = not self.cpu and (self.compact or getattr(self.owner, 'device_tiled', False))
        if self.cpu:
            wp.launch(kernel=masked_dot_blocks, dim=self.partials.size,
                      inputs=[x, y, self.mask, self.partials, BLOCK_SIZE_3D], device=self.device)
        elif tiled:
            wp.launch(kernel=masked_dot_tiles,dim=self.vector_size,inputs=[x,y,self.mask,self.partials,BLOCK_SIZE_3D],
                device=self.device,block_dim=BLOCK_SIZE_3D)
        else:
            self.partials.zero_()
            wp.launch(kernel=dot_partials_3d_f64_kernel, dim=self.n,
                inputs=[x.reshape(shape=self.shape), y.reshape(shape=self.shape), self.active, self.fixed,
                        self.partials, nx, ny, nz, BLOCK_SIZE_3D], device=self.device)
        wp.launch(kernel=combine_scalar_tiled if tiled else combine_partials_3d_f64_kernel, dim=256 if tiled else 1,
                  inputs=[self.partials, self.scalar, self.partials.size], device=self.device, block_dim=256)

    def _dot(self, *, x, y):
        self._dot_device(x=x, y=y)
        start = perf_counter()
        value = float(self.scalar.numpy()[0])
        self.synchronization_seconds += perf_counter() - start
        self.readbacks += 1
        return value

    def _enqueue_orthogonalize(self, *, column):
        self.column_state.zero_()
        self._dot_device(x=self.w, y=self.V[0])
        # Keep both modified Gram-Schmidt passes in order. The last
        # projection of the first pass starts the second pass at V[0].
        fused = self.cpu or self.compact or getattr(self.owner, 'device_tiled', False)
        lanes = 1 if self.cpu else BLOCK_SIZE_3D
        for sweep in range(2):
            for row in range(column + 1):
                norm = sweep == 1 and row == column
                following = self.V[row + 1] if row < column else self.V[0]
                if fused:
                    wp.launch(kernel=project_and_dot, dim=self.partials.size * lanes,
                              block_dim=BLOCK_SIZE_3D, device=self.device,
                              inputs=[self.w, self.V[row], following, self.mask, self.scalar,
                                      self.column_state, row, norm, self.partials, BLOCK_SIZE_3D, lanes])
                    wp.launch(kernel=combine_partials_3d_f64_kernel if self.cpu else combine_scalar_tiled,
                              dim=lanes, block_dim=BLOCK_SIZE_3D, device=self.device,
                              inputs=[self.partials, self.scalar, self.partials.size])
                else:
                    wp.launch(kernel=masked_axpy_device_scalar, dim=self.vector_size, device=self.device,
                              inputs=[self.w, self.V[row], self.mask, self.scalar, self.column_state, row])
                    self._dot_device(x=self.w, y=self.w if norm else following)
        wp.launch(kernel=record_column_norm, dim=1,
            inputs=[self.scalar, self.column_state, column+1], device=self.device)

    def _orthogonalize_device(self, *, column):
        if getattr(self.owner, 'fgmres_graphs', False) and not self.arnoldi_graph_failed:
            if column not in self.arnoldi_graphs:
                try:
                    with wp.ScopedCapture(device=self.device) as capture:
                        self._enqueue_orthogonalize(column=column)
                    if capture.graph is None:
                        raise RuntimeError('Empty Arnoldi graph')
                    self.arnoldi_graphs[column] = capture.graph
                except Exception:
                    self.arnoldi_graph_failed = True
            if not self.arnoldi_graph_failed:
                wp.capture_launch(graph=self.arnoldi_graphs[column])
            else:
                self._enqueue_orthogonalize(column=column)
        else:
            self._enqueue_orthogonalize(column=column)
        start = perf_counter()
        values = self.column_state.numpy()[:column+2].copy()
        self.synchronization_seconds += perf_counter()-start
        self.readbacks += 1
        return values

    def _norm(self, *, x):
        if self.compact is None:
            self._set_layout(compact=False)
        if self.compact and x.size != self.vector_size:
            wp.launch(kernel=gather_vector, dim=self.vector_size, device=self.device,
                      inputs=[x, self.Ax, self.rows])
            x = self.Ax
        value = self._dot(x=x, y=x)
        return np.sqrt(value) if np.isfinite(value) and value >= 0. else np.nan

    def _matvec(self, *, x, out):
        if self.compact:
            self.owner.compact_matvec(vector=x, out=out, rows=self.rows, slots=self.slots)
        else:
            self.owner.matvec(x=x, y=out, z=out, alpha=1., beta=0.)

    def solve(self, *, preconditioner, max_iterations, absolute_tolerance,
              progress_callback=None, stagnation_restarts=0,
              stagnation_min_reduction=1e-3):
        """Solve with FP64 flexible Arnoldi and verify each block's true residual.

        :param preconditioner: Selected right preconditioner.
        :param max_iterations: Total Arnoldi column budget.
        :param absolute_tolerance: Target for the true scaled residual norm.
        :param progress_callback: Optional solver progress sink.
        :param stagnation_restarts: Block window for the true-residual check.
        :param stagnation_min_reduction: Required relative reduction over that window.
        :return: Iterations used, true residual norm, and requested target.
        """
        if self.closed:
            raise RuntimeError('FGMRES workspace is closed')
        self.readbacks = 0
        self.synchronization_seconds = self.preconditioner_seconds = 0.
        packed = getattr(preconditioner, 'packed', False)
        if packed and preconditioner.use_cg:
            from .npf662_packed import PackedCG
            if preconditioner.cg is None:
                preconditioner.cg = PackedCG(preconditioner)
            return preconditioner.cg.solve(self, max_iterations, absolute_tolerance, progress_callback)
        if packed:
            self.rows, self.slots = preconditioner.rows, preconditioner.slots
        if getattr(self.owner, 'fgmres_graphs', False) and wp.is_conditional_graph_supported():
            self._prepare_state(max_iterations=max_iterations)
            graph = None
            if preconditioner not in self.failed_restart_graphs:
                compact = packed or (hasattr(self.owner, 'compact_matvec') and
                           0 < self.owner.free_count < self.n / 2)
                self._set_layout(compact=compact)
                self._set_corrections(preconditioner)
                graph = self._restart_graph(preconditioner=preconditioner)
            if graph is not None:
                return self._solve_graph(
                    graph=graph, preconditioner=preconditioner, max_iterations=max_iterations,
                    absolute_tolerance=absolute_tolerance, progress_callback=progress_callback,
                    stagnation_restarts=stagnation_restarts,
                    stagnation_min_reduction=stagnation_min_reduction)
        self._set_layout(compact=packed)
        self._set_corrections(preconditioner)
        self.owner.delta.zero_()
        if self.compact:
            self.delta.zero_()
        self._load_rhs()
        beta = self._norm(x=self.r)
        initial_residual = beta
        history = [dict(iterations=0, true_residual=beta)]
        used = blocks = 0
        mg_device_start = preconditioner.device_seconds
        reason = 'budget'
        last_progress = perf_counter()
        if progress_callback is not None:
            progress_callback("FGMRES started", residual=beta, target=absolute_tolerance)
        while np.isfinite(beta) and beta > absolute_tolerance and used < max_iterations:
            count = min(self.restart, max_iterations - used)
            self._copy(src=self.r, dst=self.V[0], scale=1. / beta)
            H = np.zeros(shape=(count + 1, count), dtype=np.float64)
            g = np.zeros(shape=count + 1, dtype=np.float64)
            cs = np.zeros(shape=count)
            sn = np.zeros(shape=count)
            g[0] = beta
            columns = 0
            breakdown = False
            for column in range(count):
                start = perf_counter()
                if packed:
                    out = self.Z[column]
                    preconditioner.apply(vector=self.V[column], out=out, diagonal=self.owner.scale,
                                         free=self.owner.free, rows=self.rows, slots=self.slots)
                elif self.mixed_corrections:
                    out = self.Ax
                    preconditioner.apply(vector=self.V[column], out=out, saved=self.Z[column],
                                         diagonal=self.owner.scale, free=self.owner.free)
                else:
                    out = self.Z[column]
                    preconditioner.apply(vector=self.V[column], out=out,
                                         diagonal=self.owner.scale, free=self.owner.free)
                self.preconditioner_seconds += perf_counter() - start
                self._matvec(x=out, out=self.w)
                # Reorthogonalized MGS is robust for nonsymmetric scaled J.
                if getattr(self.owner, 'device_arnoldi', False):
                    values = self._orthogonalize_device(column=column)
                    H[:column+1, column] = values[:-1]
                    length = float(values[-1])
                else:
                    for unused in range(2):
                        for row in range(column + 1):
                            value = self._dot(x=self.w, y=self.V[row])
                            H[row, column] += value
                            self._axpy(y=self.w, x=self.V[row], alpha=-value)
                    length = self._norm(x=self.w)
                preconditioner.collect_timing()
                used += 1
                if not np.isfinite(length) or not np.all(np.isfinite(H[:, column])):
                    reason = 'nonfinite_arnoldi'
                    breakdown = True
                    break
                H[column + 1, column] = length
                happy = length <= 1e-14 * max(float(np.linalg.norm(H[:column + 1, column])), np.finfo(float).tiny)
                if not happy:
                    self._copy(src=self.w, dst=self.V[column + 1], scale=1. / length)
                for row in range(column):
                    a, b = H[row, column], H[row + 1, column]
                    H[row, column] = cs[row] * a + sn[row] * b
                    H[row + 1, column] = -sn[row] * a + cs[row] * b
                denominator = float(np.hypot(H[column, column], H[column + 1, column]))
                if denominator == 0. or not np.isfinite(denominator):
                    reason = 'arnoldi_breakdown'
                    breakdown = True
                    break
                cs[column] = H[column, column] / denominator
                sn[column] = H[column + 1, column] / denominator
                H[column, column] = denominator
                H[column + 1, column] = 0.
                g[column + 1] = -sn[column] * g[column]
                g[column] *= cs[column]
                columns = column + 1
                if abs(g[column + 1]) <= absolute_tolerance or happy:
                    reason = 'happy_breakdown' if happy else 'estimated_target'
                    break
            if columns:
                try:
                    weights = np.linalg.solve(a=H[:columns, :columns], b=g[:columns])
                except np.linalg.LinAlgError:
                    reason = 'singular_hessenberg'
                    break
                for index in range(columns):
                    self._axpy(y=self.delta, x=self.Z[index], alpha=float(weights[index]))
            self._matvec(x=self.delta, out=self.Ax)
            self._load_rhs()
            self._axpy(y=self.r, x=self.Ax, alpha=-1.)
            beta = self._norm(x=self.r)
            blocks += 1
            history.append(dict(iterations=used, true_residual=beta))
            if progress_callback is not None:
                now = perf_counter()
                if blocks == 1 or now - last_progress >= 5.0:
                    progress_callback("FGMRES progress", iterations=used,
                                      budget=max_iterations, residual=beta,
                                      target=absolute_tolerance)
                    last_progress = now
            if breakdown or not columns:
                break
            # A restarted Krylov solve can repeat an invariant subspace
            # indefinitely. Use the already measured true residual, not the
            # Hessenberg estimate, and give the nonlinear driver its unused
            # budget back. Ordinary decreasing residual histories are unchanged.
            if (stagnation_restarts > 0 and blocks >= stagnation_restarts
                    and beta > absolute_tolerance and np.isfinite(beta)):
                previous = history[-1-stagnation_restarts]["true_residual"]
                if beta >= previous * (1. - stagnation_min_reduction):
                    reason = 'stagnation'
                    if progress_callback is not None:
                        progress_callback("FGMRES stagnation", iterations=used,
                                          residual=beta, window_start=previous,
                                          target=absolute_tolerance)
                    break
        if self.compact:
            wp.launch(scatter_vector, dim=self.vector_size, device=self.device,
                      inputs=[self.delta, self.owner.delta, self.rows])
        self._finish(used=used, beta=beta, absolute_tolerance=absolute_tolerance,
                     blocks=blocks, reason=reason, history=history, initial_residual=initial_residual,
                     mg_device_seconds=preconditioner.device_seconds - mg_device_start,
                     device_restart=False)
        return used, beta, absolute_tolerance

    def _finish(self, *, used, beta, absolute_tolerance, blocks, reason, history,
                initial_residual, mg_device_seconds, device_restart):
        if not np.isfinite(beta):
            reason = 'nonfinite_true_residual'
        elif beta <= absolute_tolerance:
            reason = 'target'
        self.last_info = dict(iterations=used, restarts=max(blocks - 1, 0), blocks=blocks,
            true_residual=beta, target=absolute_tolerance, converged=bool(np.isfinite(beta) and beta <= absolute_tolerance),
            stopping=reason, history=history, initial_residual=initial_residual,
            relative_reduction=(1. - beta/initial_residual
                if np.isfinite(initial_residual) and initial_residual > 0.
                and np.isfinite(beta) else 0.),
            scalar_readbacks=self.readbacks,
            device_arnoldi=bool(getattr(self.owner, 'device_arnoldi', False)),
            device_restart=device_restart,
            compact_krylov=bool(self.compact),
            restart_graph_error=next(iter(self.failed_restart_graphs.values()), None),
            arnoldi_graphs=len(self.arnoldi_graphs), arnoldi_graph_fallback=self.arnoldi_graph_failed,
            synchronization_seconds=self.synchronization_seconds,
            multigrid_device_seconds=mg_device_seconds,
            preconditioner_enqueue_seconds=self.preconditioner_seconds)

    def close(self):
        if not self.closed:
            self.invalidate_graphs()
            self.V = self.Z = []
            self.correction_basis = self.state = self.host_settings = self.host_report = None
            self.rows = self.slots = self.grid_rhs = self.grid_solution = self.mask = self.delta = None
            self.r = self.w = self.Ax = self.partials = self.scalar = self.column_state = None
            self.active = self.fixed = self.owner = None
            self.closed = True
