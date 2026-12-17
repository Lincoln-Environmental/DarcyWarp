# SPDX-License-Identifier: AGPL-3.0-or-later
"""Discrete vector-Jacobian products on an accepted layered grid."""

from dataclasses import dataclass

import numpy as np
import warp as wp
from scipy import sparse

from ._heat_krylov import HeatGMRES
from .solvers.local_faces import LeafFaces
from .solvers.local_krylov import SparseRows
from .solvers.transport_faces import _product, _scale


def _transpose_solve(matrix, objective, device):
    """Apply the transpose with the same Warp CSR kernels as the forward solve."""
    a = matrix.T.tocsr()
    a.sum_duplicates()
    a.sort_indices()
    n = len(objective)
    if not np.isfinite(objective).all():
        raise ValueError("Require a finite objective derivative")

    def upload(x, dtype=wp.float64):
        return wp.array(x, dtype=dtype, device=device)

    rows = SparseRows()
    rows.width = 0
    rows.pitch = 0
    rows.offsets = upload(a.indptr, wp.int32)
    rows.columns = upload(a.indices, wp.int32)
    rows.values = upload(a.data)
    diag = a.diagonal()
    if np.any(diag == 0.0):
        raise ValueError("Singular adjoint diagonal")
    inv = upload(1.0 / diag)

    def product(x, y):
        wp.launch(_product, dim=n, inputs=[rows, x, y], device=device)

    def scale(x, y):
        wp.launch(_scale, dim=n, inputs=[inv, x, y], device=device)

    solver = HeatGMRES(size=n, device=device, restart=min(n, 36), use_graph=True)
    result = solver.solve_zero(upload(objective), product, scale, 1.0e-11, 1.0e-24, 5000)
    z = solver.solution.numpy().copy()
    if not result.converged or np.linalg.norm(a @ z - objective) > 1.0e-9 * max(
        np.linalg.norm(objective), 1.0e-13
    ):
        raise RuntimeError("Adjoint failed the transpose residual check")
    return z


@dataclass(frozen=True)
class FlowGradient:
    source: np.ndarray
    recharge: np.ndarray
    previous_head: np.ndarray
    prescribed_head: np.ndarray
    log_conductivity: np.ndarray


def _channel_derivative(model, result):
    """Differentiate the routed residual at the fixed previous channel state.

    A reach affects all its downstream connections. Difference just the
    channel operator, once per distinct coupled cell, without re-solving
    groundwater. Multiple reaches can be attached to the same cell.
    """
    h = result.head
    rows, cols, data = [], [], []
    for package, connected in result._streams:
        cells = np.unique(connected[connected >= 0])
        for i in cells:
            dh = np.cbrt(np.finfo(float).eps) * max(1.0, abs(h.flat[i]))

            def route(sign, i=i, dh=dh, package=package, cells=cells):
                x = h.copy()
                x.flat[i] += sign * dh
                r = package.evaluate(
                    head=x, active=model.active, fixed=model.fixed, device=str(model.linear.device)
                )
                return r.groundwater_rhs.ravel()[cells]

            slope = (route(-1.0) - route(1.0)) / (2 * dh)
            keep = slope != 0.0
            rows.extend(cells[keep])
            cols.extend([i] * int(keep.sum()))
            data.extend(slope[keep])
    return sparse.csr_matrix((data, (rows, cols)), shape=(h.size, h.size))


def flow_adjoint(model, result, objective):
    """dJ/d(source, recharge, h_old, h_fixed, log Kxyz) at this accepted state.

    Conductivity derivatives are per axis and cell. Active sets and upwind
    choices are held fixed. Routed SFR uses numerical channel derivatives.
    """
    if getattr(result, "_owner", None) is not model._token:
        raise ValueError("Expected an accepted step from this model")
    from .local_flow import _saturation

    h = result.head.ravel()
    sat, ds = _saturation(h, model.bottom, model.dz, model.convertible)
    f = model.faces
    B = f.incidence
    rates, scales = f.evaluate(h, sat)
    if not np.array_equal(rates, result.face_flow):
        raise ValueError("Accepted flow was modified")
    donor = np.where(h[f.left] > h[f.right], f.left, f.right)
    extra = np.where(f.axis < 2, ds[donor] * (f.weights @ (B @ h)), 0.0)
    tangent = sparse.csr_matrix((extra, (np.arange(len(extra)), donor)), shape=B.shape)
    jac = B.T @ (sparse.diags(scales) @ f.weights @ B + tangent) + sparse.diags(result._tangent)
    if result.sfr_results:
        jac += _channel_derivative(model, result)
    free = model.free
    grad = np.broadcast_to(np.asarray(objective, float), model.shape).ravel()
    z = np.zeros_like(h)
    z[free] = _transpose_solve(jac[free][:, free], grad[free], model.linear.device)
    fixed = np.where(model.fixed.ravel(), grad - jac.T @ z, 0.0)
    top = model.active.argmax(axis=0) * model.grid.n + np.arange(model.grid.n)
    # Each XT3D row scales by a weighted harmonic mean of the normal
    # conductivities. Its two logarithmic derivatives sum to that row.
    one = np.ones(model.shape)
    t = LeafFaces(model.grid, model._idomain, model._thickness, one, one, one, unit_stencil=True)
    p = t.fraction
    kl = model._k[f.axis, f.left]
    kr = model._k[f.axis, f.right]
    left = (p / kl) / (p / kl + (1 - p) / kr)
    logk = np.zeros_like(model._k)
    g = -(B @ z) * rates
    np.add.at(logk, (f.axis, f.left), g * left)
    np.add.at(logk, (f.axis, f.right), g * (1.0 - left))
    return FlowGradient(
        z.reshape(model.shape),
        model.grid.areas * z[top],
        (z * result._previous).reshape(model.shape),
        fixed.reshape(model.shape),
        logk.reshape((3, *model.shape)),
    )


@dataclass(frozen=True)
class ScalarGradient:
    previous: np.ndarray
    source_rate: np.ndarray
    face_rate: np.ndarray


def scalar_adjoint(solver, objective):
    """Sensitivity to old scalar, additive mass/s or W, and oriented water m³/s.

    The water inventory, boundary coefficients and dispersivity are held fixed.
    For coupled optimisation propagate the previous-state term back in time.
    """
    if solver.bounded:
        raise ValueError("A limited step is not a linear upwind step")
    if solver._linearization is None:
        raise ValueError("Require an accepted wet upwind step")
    diagonal, previous, q, scale, weights = solver._linearization
    f = solver.domain.faces
    B = f.incidence
    donors = np.where(q >= 0.0, f.left, f.right)
    up = sparse.csr_matrix((q, (np.arange(len(q)), donors)), shape=B.shape)
    jac = B.T @ (up + sparse.diags(scale) @ weights @ B) + sparse.diags(diagonal)
    grad = np.broadcast_to(np.asarray(objective, float), solver.shape).ravel()
    use = solver.active.ravel()
    z = np.zeros_like(grad)
    z[use] = _transpose_solve(jac[use][:, use], grad[use], solver.device)
    return ScalarGradient(
        (previous * z).reshape(solver.shape),
        z.reshape(solver.shape) / getattr(solver, "cw", 1.0),
        -(B @ z) * solver._state.ravel()[donors],
    )
