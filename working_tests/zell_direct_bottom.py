"""Direct bottom solves for frozen geometric K-cycle benchmarks."""

from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
import warp as wp

from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleWorkspace


def coarse_matrix(*, level):
    """Read the existing coarse stencil, preserving its prescribed-head diagonal."""
    shape = level["dim"]
    ids = np.arange(level["n_cells"]).reshape(shape)
    active = level["active"].numpy().astype(bool)
    free = active & ~level["bc_mask"].numpy().astype(bool)
    anchors = level["storage"].numpy().astype(np.float64)
    diagonal = anchors.copy()
    rows, columns, values = [], [], []
    for axis, positive, negative in zip((2, 1, 0), level["faces"][::2], level["faces"][1::2], strict=True):
        lower, upper = [slice(None)] * 3, [slice(None)] * 3
        lower[axis], upper[axis] = slice(None, -1), slice(1, None)
        lower, upper = tuple(lower), tuple(upper)
        positive = np.where(active[lower] & active[upper], positive.numpy()[lower], 0.)
        negative = np.where(active[lower] & active[upper], negative.numpy()[upper], 0.)
        diagonal[lower] += positive
        diagonal[upper] += negative
        anchors[lower] += positive * ~free[upper]
        anchors[upper] += negative * ~free[lower]
        both = free[lower] & free[upper]
        i, j = ids[lower][both], ids[upper][both]
        rows.extend((i, j))
        columns.extend((j, i))
        values.extend((-positive[both], -negative[both]))
    selected = ids[free & (diagonal > 0.)]
    matrix = sparse.csr_matrix((np.concatenate([*values, diagonal.ravel()[selected]]),
        (np.concatenate([*rows, selected]), np.concatenate([*columns, selected]))),
        shape=(ids.size, ids.size))
    matrix.eliminate_zeros()
    subset = matrix[selected][:, selected].tocsr()
    count, labels = sparse.csgraph.connected_components(csgraph=subset, directed=False)
    anchored = np.bincount(labels, weights=anchors.ravel()[selected] > 0., minlength=count)
    if np.any(anchored == 0.):
        raise ValueError("Bottom level contains an unrestrained connected component")
    return subset, selected, int(free.sum() - selected.size)


class DirectBottomWorkspace(NPF662KCycleWorkspace):
    """Run the existing K-cycle with a direct inverse on its frozen bottom stencil."""

    def __init__(self, **options):
        self.bottom = None
        self.sparse_solver = None
        self.refactor_probe = None
        super().__init__(**options)

    def prepare_bottom(self, *, backend, dense_limit):
        """Factor once and reuse the frozen factors in each K-cycle application."""
        start = perf_counter()
        level = self.work_levels[-1]
        shape = level["dim"]
        matrix, cells, zero_rows = coarse_matrix(level=level)
        if cells.size == 0:
            raise ValueError("Bottom level has no nonzero free equations")
        dtype = np.float32 if self.mixed else np.float64
        analysis_seconds = 0.
        factor_started = perf_counter()
        if backend == "superlu":
            factor = splu(A=matrix.tocsc(), permc_spec="MMD_AT_PLUS_A")

            def apply():
                correction = np.zeros(level["n_cells"], dtype=dtype)
                correction[cells] = factor.solve(level["rhs"].numpy().ravel()[cells].astype(np.float64))
                level["x"].assign(correction.reshape(shape))

        else:
            import cupy as cp
            from cupyx.scipy import linalg as cuda_linalg, sparse as cuda_sparse
            from nvmath.sparse.advanced import DirectSolver

            if backend == "dense_cuda" and cells.size > dense_limit:
                raise ValueError(f"{cells.size} coarse rows exceed the dense limit {dense_limit}")
            stream = cp.cuda.ExternalStream(ptr=wp.get_stream(device=self.device).cuda_stream)
            with stream:
                selected = cp.asarray(cells)
                rhs = cp.asarray(level["rhs"]).ravel()
                x = cp.asarray(level["x"]).ravel()
                packed = cp.zeros(cells.size, dtype=cp.float64)
                if backend == "dense_cuda":
                    from cupy_backends.cuda.libs import cublas, cusolver

                    factors, pivots = cuda_linalg.lu_factor(a=cp.asarray(matrix.toarray()))
                    pivots += 1  # cuSOLVER uses one-based pivots.
                    status = cp.empty(1, dtype=cp.int32)
                    handle = cp.cuda.device.get_cusolver_handle()

                    def solve():
                        cusolver.dgetrs(handle, cublas.CUBLAS_OP_N, cells.size, 1,
                            factors.data.ptr, cells.size, pivots.data.ptr,
                            packed.data.ptr, cells.size, status.data.ptr)
                        return packed

                else:
                    device_matrix = cuda_sparse.csr_matrix(matrix)
                    solver = DirectSolver(a=device_matrix, b=packed, stream=stream)
                    self.sparse_solver = solver
                    solver.plan(stream=stream)
                    stream.synchronize()
                    analysis_seconds = perf_counter() - factor_started
                    factor_started = perf_counter()
                    solver.factorize(stream=stream)

                    def solve():
                        return solver.solve(stream=stream)

                    def refactor_probe():
                        with stream:
                            device_matrix.data *= 1.01
                            stream.synchronize()
                            refactor_started = perf_counter()
                            solver.factorize(stream=stream)
                            stream.synchronize()
                        return perf_counter() - refactor_started

                    self.refactor_probe = refactor_probe

                stream.synchronize()

            def apply():
                with stream:
                    packed[:] = rhs[selected]
                    correction = solve()
                    x.fill(0.)
                    x[selected] = correction

        factor_seconds = perf_counter() - factor_started
        probe = np.zeros(level["n_cells"], dtype=dtype)
        probe[cells] = np.random.default_rng(seed=0).standard_normal(cells.size)
        level["rhs"].assign(probe.reshape(shape))
        apply()
        correction = level["x"].numpy().ravel()[cells]
        defect = probe[cells] - matrix @ correction
        self.bottom = apply
        self.graph = None
        self.graph_failed = False
        self.graph_error = None
        self._enqueue()
        wp.synchronize_device(device=self.device)
        if backend != "superlu" and self.controls.use_cuda_graph:
            try:
                with wp.ScopedCapture(device=self.device) as capture:
                    self._enqueue()
                self.graph = capture.graph
            except Exception as error:
                self.graph_failed = True
                self.graph_error = str(error)
        return dict(coarse_rows=int(cells.size), coarse_zero_free_rows=zero_rows,
            coarse_relative_residual=float(np.linalg.norm(defect) / np.linalg.norm(probe[cells])),
            coarse_analysis_seconds=analysis_seconds, coarse_factor_seconds=factor_seconds,
            coarse_preparation_seconds=perf_counter() - start, coarse_cuda_graph=self.graph is not None,
            coarse_graph_error=self.graph_error)

    def _cycle(self, *, index):
        if self.bottom is not None and index == len(self.work_levels) - 1:
            self.bottom()
            return
        super()._cycle(index=index)

    def close(self):
        self.bottom = None
        self.refactor_probe = None
        super().close()
        if self.sparse_solver is not None:
            self.sparse_solver.free()
            self.sparse_solver = None
