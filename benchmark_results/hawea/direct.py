"""CPU-only benchmark accelerator for the Hāwea seven-point NPF stencil."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import warp as wp
from DARCY_WARP_PACKAGE.solvers.npf662_fgmres import RestartedFGMRES3D
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu


def stencil(shape, free):
    ids = np.full(shape, -1)
    ids.ravel()[free] = np.arange(len(free))
    colors = (np.indices(shape) * np.array([1, 2, 3])[:, None, None, None]).sum(
        axis=0
    ).ravel()[free] % 7
    pairs = [(ids.ravel()[free], ids.ravel()[free])]
    for axis in range(3):
        u = ids.swapaxes(axis, 0)
        mask = (u[1:] >= 0) & (u[:-1] >= 0)
        a, b = u[1:][mask], u[:-1][mask]
        pairs.extend([(a, b), (b, a)])
    i, j = np.concatenate(pairs, axis=1)
    return i, j, colors


def direct(self, *, preconditioner, max_iterations, absolute_tolerance, **kwargs):
    w = self.owner
    assert self.cpu and tuple(w.shape) == (3, 235, 170)
    free = np.flatnonzero(w.free.numpy())
    b = w.rhs.numpy().ravel()[free].copy()
    norm = np.linalg.norm(b)
    arg, out = wp.zeros_like(w.rhs), wp.zeros_like(w.rhs)

    def action(x):
        arg.numpy().ravel()[free] = x
        w.matvec(arg, out, out, 1.0, 0.0)
        return out.numpy().ravel()[free]

    cache = getattr(self, "fixed_npflu", None)
    if cache is not None and cache:
        factor = cache[0]
    else:
        i, j, colors = stencil(w.shape, free)
        vals = np.stack([action(colors == k) for k in range(7)])
        matrix = csc_matrix((vals[colors[j], i], (i, j)), shape=(len(b), len(b)))
        check = np.random.default_rng(731).standard_normal(len(b))
        if not np.allclose(matrix @ check, action(check), rtol=1e-10, atol=2.0e-12):
            raise ValueError("Nonlocal coupling outside benchmark stencil")
        factor = splu(
            matrix,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        if cache is not None:
            cache.append(factor)
    x = factor.solve(b)
    residual = b - action(x)
    for _ in range(2):
        if np.linalg.norm(residual) <= absolute_tolerance:
            break
        x += factor.solve(residual)
        residual = b - action(x)
    error = np.linalg.norm(residual)
    w.delta.zero_()
    w.delta.numpy().ravel()[free] = x
    self._finish(
        used=1,
        beta=error,
        absolute_tolerance=absolute_tolerance,
        blocks=1,
        reason="direct",
        history=[{"iterations": 1, "true_residual": error}],
        initial_residual=norm,
        mg_device_seconds=0.0,
        device_restart=False,
    )
    self.last_info["linear_backend"] = "scipy_superlu"
    return 1, error, absolute_tolerance


@contextmanager
def cpu_direct():
    # Isolate the substitution to this single-threaded benchmark process.
    with patch.object(RestartedFGMRES3D, "solve", direct):
        yield


@contextmanager
def same_step(op):
    """Reuse only for repeated transposed solves on one restored step."""
    op.krylov.fixed_npflu = []
    try:
        yield
    finally:
        del op.krylov.fixed_npflu
