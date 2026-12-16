# SPDX-License-Identifier: AGPL-3.0-or-later
"""Matrix-free differentiation of a converged K-cycle NPF662 step.

The workspace is borrowed until the next forward solve. Nothing here changes
the equation, nonlinear acceptance test or corrected Newton iterates.
"""

from dataclasses import dataclass

import numpy as np
import warp as wp

from . import npf662_kernels as hydraulic
from .npf662_fgmres import RestartedFGMRES3D, gather_vector, scatter_vector
from .npf662_stress_adjoint import StressActions, StressState


@wp.func
def _transpose_row(i: int, row: int, x: wp.array(dtype=wp.float64),
               free: wp.array(dtype=wp.int32), left: wp.array2d(dtype=wp.int32),
               right: wp.array2d(dtype=wp.int32), dl: wp.array2d(dtype=wp.float64),
               dr: wp.array2d(dtype=wp.float64), diagonal: wp.array(dtype=wp.float64),
               scale: wp.array(dtype=wp.float64), compact: bool,
               slots: wp.array(dtype=wp.int32)):
    # Solve D^-1 A^T u = D^-1 g. This is NOT (D^-1 A)^T u = D^-1 g.
    v = diagonal[i] * x[row]
    for axis in range(3):
        j = right[i, axis]
        if j >= 0:
            jump = x[row]
            if free[j] != 0:
                neighbour = j
                if compact:
                    neighbour = slots[j]
                jump -= x[neighbour]
            v += dl[i, axis] * jump
        k = left[i, axis]
        if k >= 0:
            jump = -x[row]
            if free[k] != 0:
                neighbour = k
                if compact:
                    neighbour = slots[k]
                jump += x[neighbour]
            v += dr[k, axis] * jump
    return v / scale[i]


@wp.kernel(enable_backward=False)
def _transpose(x: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64),
               free: wp.array(dtype=wp.int32), left: wp.array2d(dtype=wp.int32),
               right: wp.array2d(dtype=wp.int32), dl: wp.array2d(dtype=wp.float64),
               dr: wp.array2d(dtype=wp.float64), diagonal: wp.array(dtype=wp.float64),
               scale: wp.array(dtype=wp.float64)):
    i = wp.tid()
    if free[i] == 0:
        out[i] = x[i]
    else:
        out[i] = _transpose_row(i, i, x, free, left, right, dl, dr, diagonal, scale, False, free)


@wp.kernel(enable_backward=False)
def _compact_transpose(x: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64),
               free: wp.array(dtype=wp.int32), left: wp.array2d(dtype=wp.int32),
               right: wp.array2d(dtype=wp.int32), dl: wp.array2d(dtype=wp.float64),
               dr: wp.array2d(dtype=wp.float64), diagonal: wp.array(dtype=wp.float64),
               scale: wp.array(dtype=wp.float64), rows: wp.array(dtype=wp.int32),
               slots: wp.array(dtype=wp.int32)):
    row = wp.tid()
    out[row] = _transpose_row(rows[row], row, x, free, left, right, dl, dr, diagonal, scale, True, slots)


@wp.kernel
def _faces(right: wp.array2d(dtype=wp.int32), q: wp.array2d(dtype=wp.float64),
           c0: wp.array2d(dtype=wp.float64), dl: wp.array2d(dtype=wp.float64),
           dr: wp.array2d(dtype=wp.float64), thickness: wp.array(dtype=wp.float64),
           k: wp.array2d(dtype=wp.float64),
           widths: wp.array(dtype=wp.float64), heights: wp.array(dtype=wp.float64),
           barriers: wp.array2d(dtype=wp.int32), characteristic: wp.array(dtype=wp.float64),
           dk: wp.array2d(dtype=wp.float64), dh: wp.array(dtype=wp.float64), db: wp.array(dtype=wp.float64),
           dq: wp.array2d(dtype=wp.float64)):
    i = wp.tid()
    col = i % widths.shape[0]
    row = (i // widths.shape[0]) % heights.shape[0]
    dx = widths[col]
    dy = heights[row]
    for axis in range(3):
        j = right[i, axis]
        change = wp.float64(0.)
        if j >= 0:
            ri = thickness[i] / (dx*dy)
            rj = thickness[j] / (dx*dy)
            if axis == 0:
                ri = dx / (dy * thickness[i])
                rj = widths[col + 1] / (dy * thickness[j])
            elif axis == 1:
                ri = dy / (dx * thickness[i])
                rj = heights[row + 1] / (dx * thickness[j])
            direct = wp.float64(.5) * q[i, axis] * c0[i, axis] * (
                ri * dk[i, axis] / (k[i, axis]*k[i, axis])
                + rj * dk[j, axis] / (k[j, axis]*k[j, axis]))
            if barriers.shape[0] > 0:
                index = barriers[i, axis]
                if index >= 0:
                    b = characteristic[index]
                    if b > wp.float64(0.):
                        width = wp.where(axis == 0, dy, dx)
                        area = width*wp.float64(.5)*(thickness[i]+thickness[j])
                        direct += q[i, axis]*c0[i, axis]*db[index]/(area*b*b)
                    else:
                        # Negative HFB values multiply the base conductance.
                        direct = (-direct+q[i, axis]*db[index])/b
            change = dl[i, axis]*dh[i] + dr[i, axis]*dh[j] + direct
        dq[i, axis] = change


@wp.kernel
def _balance(left: wp.array2d(dtype=wp.int32), free: wp.array(dtype=wp.int32),
             fixed: wp.array(dtype=wp.int32), head: wp.array(dtype=wp.float64),
             old: wp.array(dtype=wp.float64), bottom: wp.array(dtype=wp.float64),
             thick: wp.array(dtype=wp.float64), types: wp.array(dtype=wp.int32),
             ss: wp.array(dtype=wp.float64), sy: wp.array(dtype=wp.float64), factor: wp.float64,
             widths: wp.array(dtype=wp.float64), heights: wp.array(dtype=wp.float64), variable: int,
             ghb: wp.array(dtype=wp.float64), stage: wp.array(dtype=wp.float64),
             dq: wp.array2d(dtype=wp.float64), source: wp.array(dtype=wp.float64),
             dss: wp.array(dtype=wp.float64), dsy: wp.array(dtype=wp.float64),
             previous: wp.array(dtype=wp.float64), dghb: wp.array(dtype=wp.float64),
             dstage: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    v = wp.float64(0.)
    if free[i] != 0:
        v = source[i]
        if ghb.shape[0] > 0:
            v += ghb[i]*dstage[i] + dghb[i]*(stage[i]-head[i])
        for axis in range(3):
            v -= dq[i, axis]
            j = left[i, axis]
            if j >= 0:
                v += dq[j, axis]
        if factor > wp.float64(0.):
            now = hydraulic.saturation_pair(head[i], bottom[i], thick[i], types[i])
            prev = hydraulic.saturation_pair(old[i], bottom[i], thick[i], types[i])
            change = now[0]-prev[0]
            elastic = now[0]*(head[i]-old[i]) + change*(
                old[i]-bottom[i]-wp.float64(.5)*thick[i]*(now[0]+prev[0]))
            storage = ss[i]*(prev[0]+prev[1]*(old[i]-bottom[i]-thick[i]*prev[0]))
            direct = elastic*dss[i]
            if types[i] != 0:
                storage += sy[i]*prev[1]
                direct += change*dsy[i]
            # On stretched grids the resident Ss/Sy already include area,
            # while perturbations are in the original physical units.
            if variable != 0:
                direct *= widths[i % widths.shape[0]] * heights[(i // widths.shape[0]) % heights.shape[0]]
            v += factor*thick[i]*(storage*previous[i]-direct)
    out[i] = v


@wp.kernel(enable_backward=False)
def _check_direction(values: wp.array(dtype=wp.float64), invalid: wp.array(dtype=wp.int32)):
    if not wp.isfinite(values[wp.tid()]):
        wp.atomic_max(invalid, 0, 1)


@wp.kernel(enable_backward=False)
def _weighted_seed(residual: wp.array(dtype=wp.float64), weights: wp.array(dtype=wp.float64),
                   scalar: wp.float64, cutoff: wp.float64, weighted: wp.array(dtype=wp.float64)):
    i = wp.tid()
    weight = scalar
    if weights.shape[0]:
        weight = weights[i]
    value = weight*residual[i]
    if cutoff > wp.float64(0.):
        # rho(r) = r² / (1 + hypot(1, r/c)). Store signed sqrt(2*rho)
        # for the existing device reduction and d(rho)/d(head) for the VJP.
        mag = wp.max(wp.abs(value), cutoff)
        x = value/mag
        y = cutoff/mag
        attenuation = y/wp.sqrt(x*x+y*y)
        weighted[i] = value*wp.sqrt(wp.float64(2.)*attenuation/(wp.float64(1.)+attenuation))
        residual[i] = weight*(value*attenuation)
    else:
        weighted[i] = value
        residual[i] = weight*value


@wp.kernel(enable_backward=False)
def _mask(value: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64),
          free: wp.array(dtype=wp.int32), scale: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = wp.float64(0.)
    if free[i] != 0:
        out[i] = value[i] / scale[i]


@wp.kernel(enable_backward=False)
def _prescribe(dst: wp.array(dtype=wp.float64), src: wp.array(dtype=wp.float64),
               fixed: wp.array(dtype=wp.int32), add: int):
    i = wp.tid()
    if fixed[i] != 0:
        if add != 0:
            dst[i] += src[i]
        else:
            dst[i] = src[i]
    elif add != 0:
        dst[i] = wp.float64(0.)


def _apply(kernel, constants, controls, result, reverse):
    # Both kernels are homogeneous linear maps of their last inputs. No
    # in-place writes and no differentiation of the Newton iteration itself.
    inputs = [*constants, *controls, result]
    if reverse:
        wp.launch(kernel, dim=result.shape[0], device=result.device, inputs=inputs, adjoint=True,
                  adj_inputs=[*[None]*len(constants), *controls, result])
    else:
        wp.launch(kernel, dim=result.shape[0], device=result.device, inputs=inputs)


@dataclass(frozen=True)
class StepState:
    """Accepted cell fields and combined local restraint, no face or Krylov matrices."""
    owner: object
    revision: int
    type_token: object
    head: wp.array
    previous: wp.array
    ss: wp.array
    sy: wp.array
    factor: float
    ghb: wp.array
    stage: wp.array
    diagonal: wp.array
    stress: StressState
    streams: object | None

    @property
    def memory_bytes(self):
        extra = self.stress.memory_bytes
        if self.streams is not None:
            extra += self.streams.memory_bytes
        return extra + sum(field.capacity for field in (
            self.head, self.previous, self.ss, self.sy, self.ghb, self.stage, self.diagonal))


def _cutoff(value):
    if value is None:
        return 0.
    if np.ndim(value) or not np.isfinite(value) or value <= 0.:
        raise ValueError("Expected a finite positive soft-L1 cutoff")
    return float(value)


def observation_loss(standardized, *, cutoff=None):
    """Cost and derivative with respect to standardized observation residuals.

    With cutoff=None return half the sum of squares. A positive cutoff c
    uses c² (hypot(1, r/c) - 1) per residual, with bounded influence.
    """
    r = np.asarray(standardized, dtype=float)
    c = _cutoff(cutoff)
    if not np.isfinite(r).all():
        raise ValueError("Expected finite standardized residuals")
    with np.errstate(over="raise", invalid="raise"):
        if c == 0.:
            return .5*float(np.sum(r*r)), r
        scale = np.hypot(1., r/c)
        return float(np.sum(r*(r/(scale+1.)))), r/scale


class NPFLinearization:
    """One accepted head/face-flow state. Refresh after each new solver step.

    Fields have DIS shape (layer,row,column). Append an axis of length three
    for conductivity and oriented face discharges, ordered x+, y+, z+.
    Source is volumetric injection, including prescribed WEL or cell recharge.
    """

    def __init__(self, solver, *, rtol=1.e-11, max_iterations=500, restart=24):
        if (not 0. < rtol < 1. or any(isinstance(x, (bool, np.bool_)) or
                not isinstance(x, (int, np.integer)) or x < 1 for x in (max_iterations, restart))):
            raise ValueError("Invalid NPF derivative solver controls")
        self.rtol = float(rtol)
        self.max_iterations = int(max_iterations)
        self.closed = False
        self.solver = solver
        self.w = w = self._current()
        self.n, self.shape, self.device = w.n, w.shape, w.device
        self.free, self.scale = w.free, w.scale
        self.axes = [wp.array(np.broadcast_to(a, n).copy(), dtype=wp.float64, device=w.device)
                     for a, n in ((solver.dx, solver.nx), (solver.dy, solver.ny))]
        self.device_arnoldi = w.device_arnoldi
        self.device_tiled = w.device_tiled
        self.rhs = wp.zeros_like(w.head)
        self.delta = wp.zeros_like(w.head)
        self.value = wp.zeros_like(w.head)
        self.flux = wp.zeros_like(w.q)
        self.mode = wp.ones(1, dtype=wp.int32, device=w.device)
        self.counter = wp.zeros(1, dtype=wp.int64, device=w.device)
        self.empty = wp.empty(0, dtype=wp.float64, device=w.device)
        self.invalid_input = wp.zeros(1, dtype=wp.int32, device=w.device)
        self.check_device_input = False
        self.fields = {key: wp.zeros_like(w.head) for key in (
            "source", "ss", "sy", "previous", "ghb_conductance", "ghb_head", "fixed")}
        self.fields["conductivity"] = wp.zeros_like(w.q)
        self.k = wp.zeros_like(w.q)
        self.krylov = RestartedFGMRES3D(workspace=self, restart=min(restart, w.free_count or 1))
        self.diagnostics = {}
        self.workspace = None
        self.stream_vectors = None
        self.free_count = w.free_count
        self.derivative_binding = None
        self.refresh()

    def _current(self):
        if self.closed:
            raise RuntimeError("NPF derivative is closed")
        session = self.solver._session
        holder = getattr(session, "_npf662_workspace_holder", {})
        w = holder.get("workspace")
        if w is None or w.closed or w.multigrid is None:
            raise ValueError("Run a converged native NPF662 K-cycle solve first")
        if w.accepted_step is None or w.accepted_revision != session.revision:
            raise RuntimeError("Solve the current NPF model to convergence before differentiation")
        return w

    def _require_step(self):
        w = self._current()
        if w is not self.w or w.accepted_step is not self.step or w.residual_evaluations != self.revision:
            raise RuntimeError("Refresh the NPF derivative after changing the forward state")

    def _barriers(self):
        records = self.solver._session.hfb_entries
        self.fields.pop("hfb", None)
        if not records:
            self.barriers = wp.empty((0, 3), dtype=wp.int32, device=self.device)
            self.characteristic = self.empty
            return
        left, right, values = zip(*records, strict=True)
        owners = np.ravel_multi_index(np.array(left).T, self.shape)
        axes = (np.array(left)[:, 1] != np.array(right)[:, 1]).astype(int)
        if len(np.unique(3*owners+axes)) != len(values) or 0. in values:
            raise ValueError("Zero or overlapping HFB characteristics are outside the differentiable path")
        table = np.full((self.n, 3), -1, np.int32)
        table[owners, axes] = np.arange(len(values))
        self.barriers = wp.array(table, dtype=wp.int32, device=self.device)
        self.characteristic = wp.array(np.asarray(values), dtype=wp.float64, device=self.device)
        self.fields["hfb"] = wp.zeros_like(self.characteristic)

    def refresh(self, *, conductivity_changed=True):
        w = self.w
        if self._current() is not w:
            raise RuntimeError("NPF workspace changed. Rebind the derivative to the new solver state")
        self.step = None
        if not conductivity_changed and self.face_revision != self.solver._session.face_revision:
            raise RuntimeError("Face conductances changed. Refresh with conductivity_changed=True")
        if conductivity_changed:
            k = np.stack((self.solver._kx_field, self.solver._ky_field, self.solver._kz_field), axis=-1)
            self.k.assign(k.reshape(-1, 3))
        self.face_revision = self.solver._session.face_revision
        if not hasattr(self, "_types") or not np.array_equal(self._types, w.derivative_types):
            self._types = w.derivative_types.copy()
            self.type_token = object()
        self._barriers()
        self.stress = StressActions(self)
        # A converged trial can be accepted without another Newton iteration.
        # Always request the physical derivatives at the final accepted head.
        self._clear_streams()
        if w.has_sfr:
            from .npf662_sfr_adjoint import StreamActions, StreamState, entry_channel
            with entry_channel(w) as pairs:
                w.evaluate(trial=False, linearize=True, ordered=True)
                self.streams = StreamActions(self, StreamState(pairs))
        else:
            w.evaluate(trial=False, linearize=True, ordered=False)
            self.diagonal = w.operator_tangent
        self.step = w.accepted_step
        self.revision = w.residual_evaluations
        self.dl, self.dr, self.c = w.dl, w.dr, w.c
        self.face_inputs = [w.right, w.q, w.c0, w.dl, w.dr, w.thickness, self.k,
                            *self.axes, self.barriers, self.characteristic]
        self.balance_inputs = [w.left, w.free, w.fixed, w.head, w.storage_previous, w.bottom,
                               w.thickness, w.types, w.storage_ss, w.storage_sy, w.storage_factor,
                               *self.axes, int(self.solver._rectilinear),
                               w.ghb_conductance if w.ghb_conductance is not None else self.empty,
                               w.ghb_head if w.ghb_head is not None else self.empty]

    def _clear_streams(self):
        for key in tuple(self.fields):
            if key == "sfr" or key.startswith("sfr_"):
                del self.fields[key]
        self.streams = None

    def checkpoint(self):
        """Save an accepted step after refresh, for fixed geometry and K fields."""
        w = self.w
        self._require_step()
        if self.balance_inputs[3] is not w.head:
            raise RuntimeError("Refresh before capturing the current accepted step")
        def saved(field):
            return wp.clone(field) if field is not None else self.empty

        streams = None
        if self.streams is not None:
            from .npf662_sfr_adjoint import StreamState, entry_channel
            with entry_channel(w) as pairs:
                streams = StreamState(pairs, snapshot=True)
        return StepState(self, self.face_revision, self.type_token, saved(w.head),
                         saved(w.storage_previous) if w.transient else self.empty,
                         saved(w.storage_ss) if w.transient else self.empty,
                         saved(w.storage_sy) if w.transient else self.empty, w.storage_factor,
                         saved(w.ghb_conductance), saved(w.ghb_head), saved(self.diagonal),
                         StressState(self, snapshot=True), streams)

    def restore(self, state):
        """Rebuild face slopes in one private scratch, leaving forward heads untouched.

        Use within one K-cycle workspace with unchanged grid, masks, NPF types
        and conductivities. The final multigrid hierarchy acts as a fixed
        preconditioner. FGMRES still tests the saved step's physical operator.
        """
        w = self.w
        self._require_step()
        if (state.owner is not self or state.revision != self.face_revision
                or state.type_token is not self.type_token):
            raise RuntimeError("Incompatible NPF checkpoint")
        if self.workspace is None:
            self.workspace = tuple(wp.zeros_like(w.q) for _ in range(4))
        q, self.c, self.dl, self.dr = self.workspace
        self.diagonal = state.diagonal
        self.stress = StressActions(self, state.stress)
        self._clear_streams()
        if state.streams is not None:
            from .npf662_sfr_adjoint import StreamActions
            self.streams = StreamActions(self, state.streams, restored=True)
        wp.launch(hydraulic.physical_faces, dim=w.active_rows.size or w.n, device=w.device,
                  inputs=[state.head, w.bottom, w.types, w.right, w.c0, q, self.c,
                          self.dl, self.dr, w.thickness, 1, w.active_rows])
        self.face_inputs = [w.right, q, w.c0, self.dl, self.dr, w.thickness, self.k,
                            *self.axes, self.barriers, self.characteristic]
        self.balance_inputs = [w.left, w.free, w.fixed, state.head, state.previous, w.bottom,
                               w.thickness, w.types, state.ss, state.sy, state.factor,
                               *self.axes, int(self.solver._rectilinear), state.ghb, state.stage]

    def objective_gradient(self, residual, weights, *, fields=None, device=False, cutoff=None):
        """Weighted head loss for simulated minus observed, with optional soft-L1.

        Weights are inverse standard deviations. A positive cutoff is in
        standardized units. Leave it unset for the original least squares.
        """
        c = _cutoff(cutoff)
        self._require_step()
        if isinstance(residual, wp.array) or isinstance(weights, wp.array):
            self._set(self.rhs, residual)
            field, scalar = self.empty, 1.
            if isinstance(weights, wp.array) or np.ndim(weights):
                self._set(self.value, weights)
                field = self.value
            else:
                scalar = float(weights)
            wp.launch(_weighted_seed, dim=self.n, device=self.device,
                      inputs=[self.rhs, field, scalar, c, self.delta])
            cost = .5*float(wp.utils.array_inner(self.delta, self.delta))
            if not np.isfinite(cost):
                raise ArithmeticError("Nonfinite weighted head residual")
            return cost, self.vjp(self.rhs, fields=fields, device=device)
        residual = np.asarray(residual, float)
        weights = np.asarray(weights, float)
        if residual.shape != self.shape or weights.shape not in ((), self.shape):
            raise ValueError("Expected residual and inverse errors on the DIS grid")
        with np.errstate(over="raise", invalid="raise"):
            cost, seed = observation_loss(weights*residual, cutoff=cutoff)
            return cost, self.vjp(seed*weights, fields=fields, device=device)

    def matvec(self, x, y, z, alpha, beta):
        w = self.w
        if self.reverse:
            if alpha != 1. or beta != 0.:
                raise ValueError("Expected an unaccumulated FGMRES action")
            wp.launch(_transpose, dim=self.n, device=self.device,
                      inputs=[x, z, w.free, w.left, w.right, self.dl, self.dr, self.diagonal, w.scale])
        else:
            wp.launch(hydraulic.jacobian_action, dim=self.n, device=self.device,
                      inputs=[x, y, z, w.free, w.left, w.right, self.dl, self.dr, self.c, w.c0, w.scale,
                              self.mode, self.counter, alpha, beta, self.diagonal,
                              w.active_rows, w.active_rows, False])

        if self.streams is not None:
            if alpha != 1. or beta != 0.:
                raise ValueError("Expected an unaccumulated FGMRES action")
            self.streams.apply(x, z, mode=0, reverse=self.reverse)

    def compact_matvec(self, *, vector, out, rows, slots):
        w = self.w
        if self.streams is not None:
            # StreamActions addresses exchanges by full cell index and adds
            # the nonlocal routed derivative after the local NPF action.
            if self.stream_vectors is None:
                self.stream_vectors = wp.zeros_like(w.head), wp.empty_like(w.head)
            x, y = self.stream_vectors
            wp.launch(scatter_vector, dim=rows.size, device=self.device, inputs=[vector, x, rows])
            self.matvec(x, y, y, 1., 0.)
            wp.launch(gather_vector, dim=rows.size, device=self.device, inputs=[y, out, rows])
        elif self.reverse:
            wp.launch(_compact_transpose, dim=rows.size, device=self.device,
                      inputs=[vector, out, w.free, w.left, w.right, self.dl, self.dr,
                              self.diagonal, w.scale, rows, slots])
        else:
            wp.launch(hydraulic.jacobian_action, dim=rows.size, device=self.device,
                      inputs=[vector, out, out, w.free, w.left, w.right, self.dl, self.dr,
                              self.c, w.c0, w.scale, self.mode, self.counter, 1., 0.,
                              self.diagonal, rows, slots, True])

    def _solve(self, reverse):
        # Check once per action, including directions at masked grid entries
        # that would disappear from the norm of the physical right-hand side.
        if self.check_device_input and self.invalid_input.numpy()[0]:
            raise ValueError("Expected finite device directions")
        self.reverse = reverse
        wp.launch(_mask, dim=self.n, device=self.device, inputs=[self.value, self.rhs, self.free, self.scale])
        mg = self.w.multigrid
        packed = getattr(mg, 'packed', False)
        self.device_arnoldi = self.w.device_arnoldi
        self.fgmres_graphs = packed and self.w.fgmres_graphs and self.streams is None
        if packed:
            binding = (reverse, self.dl.ptr, self.dr.ptr, self.diagonal.ptr, id(mg))
            if self.derivative_binding != binding:
                self.krylov.invalidate_graphs()
                self.derivative_binding = binding
            if mg.use_cg and mg.restraint is not self.diagonal:
                # Restored steps may have different GHB, storage or dt.
                mg.refresh(self.w, self.diagonal)
                if mg.invalid_count:
                    raise ArithmeticError('Invalid packed derivative diagonal')
            # _mask has already zeroed every non-free row. Avoid allocating
            # a dense Arnoldi basis just to obtain one norm.
            norm = np.sqrt(wp.utils.array_inner(self.rhs, self.rhs))
        else:
            norm = self.krylov._norm(x=self.rhs)
        if not np.isfinite(norm):
            raise ArithmeticError("Nonfinite NPF derivative RHS")
        used, error, target = self.krylov.solve(preconditioner=self.w.multigrid,
                                                max_iterations=self.max_iterations,
                                                absolute_tolerance=self.rtol*norm)
        self.diagnostics = dict(self.krylov.last_info, transpose=reverse,
                                preconditioner="packed_vcycle" if packed else "K-cycle")
        if self.streams is not None:
            self.diagnostics["sfr_fixed_dry_history"] = self.streams.fixed_dry
        if not np.isfinite(error) or error > target:
            raise ArithmeticError(f"NPF derivative solve failed after {used} iterations ({error} > {target})")

    def _reset(self):
        self._require_step()
        if self.check_device_input:
            self.invalid_input.zero_()
            self.check_device_input = False
        for a in self.fields.values():
            a.zero_()

    def _set(self, array, values, *, packed=False):
        if isinstance(values, wp.array):
            if values.shape != array.shape or values.dtype != array.dtype:
                raise ValueError("Unexpected device direction")
            wp.copy(array, values)
            if array.size:
                self.check_device_input = True
                wp.launch(_check_direction, dim=array.size, device=self.device,
                          inputs=[array.flatten(), self.invalid_input])
            return
        v = np.asarray(values, float)
        shape = array.shape if packed else self.shape+array.shape[1:]
        if v.shape != shape or not np.isfinite(v).all():
            raise ValueError("Expected a finite DIS field")
        array.assign(np.ascontiguousarray(v.reshape(array.shape)))

    def _get(self, array, device, *, packed=False):
        if device:
            return wp.clone(array)
        v = array.numpy().copy().reshape(array.shape if packed else self.shape+array.shape[1:])
        if not np.isfinite(v).all():
            raise ArithmeticError("Nonfinite NPF derivative")
        return v

    def _balance(self, reverse):
        f = self.fields
        _apply(_balance, self.balance_inputs, [self.flux, f["source"], f["ss"], f["sy"], f["previous"],
                                               f["ghb_conductance"], f["ghb_head"]], self.value, reverse)

    def _faces(self, heads, reverse):
        _apply(_faces, self.face_inputs, [self.fields["conductivity"], heads, self.fields.get("hfb", self.empty)], self.flux, reverse)

    def _packed(self, key):
        return key in self.stress.records or key in ("hfb", "sfr") or key.startswith("sfr_")

    def jvp(self, direction, *, face_flows=False, boundary_flows=False, device=False):
        self._reset()
        for key, value in direction.items():
            if key not in self.fields:
                raise ValueError(f"Unsupported NPF control {key}")
            self._set(self.fields[key], value, packed=self._packed(key))
        fixed = self.fields["fixed"]
        self.value.zero_()
        wp.launch(_prescribe, dim=self.n, device=self.device, inputs=[fixed, self.value, self.w.fixed, 1])
        self._faces(fixed, False)
        self._balance(False)
        self.stress.apply(self, 0, self.value)
        if self.streams is not None:
            self.streams.apply(fixed, self.value, mode=1, reverse=False)
        self._solve(False)
        wp.launch(_prescribe, dim=self.n, device=self.device, inputs=[self.delta, fixed, self.w.fixed, 0])
        outputs = [self._get(self.delta, device)]
        if face_flows:
            self._faces(self.delta, False)
            outputs.append(self._get(self.flux, device))
        if boundary_flows:
            observations = self.stress.apply(self, 1, self.delta, device=device)
            if self.streams is not None:
                self.streams.apply(self.delta, self.value, mode=2, reverse=False)
                for key, output in self.streams.outputs.items():
                    observations[key] = self._get(output, device, packed=True)
            outputs.append(observations)
        return tuple(outputs) if len(outputs) > 1 else outputs[0]

    def vjp(self, forcing, *, face_forcing=None, boundary_forcing=None, fields=None, device=False):
        self._reset()
        keys = self.fields.keys() if fields is None else tuple(fields)
        if set(keys) - self.fields.keys():
            raise ValueError("Unsupported NPF controls")
        self._set(self.value, forcing)
        if face_forcing is not None:
            self._set(self.flux, face_forcing)
            self._faces(self.value, True)
        if self.streams is not None and boundary_forcing and self.streams.outputs.keys() & boundary_forcing.keys():
            boundary_forcing = dict(boundary_forcing)
            for key, output in self.streams.outputs.items():
                if key in boundary_forcing:
                    self._set(output, boundary_forcing.pop(key), packed=True)
                else:
                    output.zero_()
            self.streams.apply(self.delta, self.value, mode=2, reverse=True)
        self.stress.apply(self, 2, self.value, forcing=boundary_forcing)
        self._solve(True)
        fixed = self.fields["fixed"]
        wp.launch(_prescribe, dim=self.n, device=self.device, inputs=[fixed, self.value, self.w.fixed, 0])
        wp.copy(self.value, self.delta)
        self.flux.zero_()
        self._balance(True)
        self.stress.apply(self, 3, self.value)
        if self.streams is not None:
            self.streams.apply(self.value, fixed, mode=1, reverse=True)
        self._faces(fixed, True)
        self.value.zero_()
        wp.launch(_prescribe, dim=self.n, device=self.device, inputs=[fixed, self.value, self.w.fixed, 1])
        return {key: self._get(self.fields[key], device, packed=self._packed(key)) for key in keys}

    def close(self):
        if not self.closed:
            self.krylov.close()
            self.closed = True



def stress_partials(kind, records, heads, area):
    """Derivatives of net specified inflow at the converged cell heads.

    One value per MF6 record. Contributions on the same cell must be added.
    At a switch the inactive head slope is selected, as in the forward solve.
    """
    if kind == "wel":
        return {"q": 1.}
    if kind == "rch":
        return {"recharge": area}
    if kind == "ghb":
        return {"bhead": records.cond.astype(float), "cond": records.bhead.astype(float)-heads}
    if kind == "drn":
        height = records.elev.astype(float)-heads
        return {"elev": records.cond.astype(float)*(height < 0.), "cond": np.minimum(height, 0.)}
    if kind == "riv":
        bed = records.rbot.astype(float)
        cond = records.cond.astype(float)
        return {"stage": cond, "rbot": -cond*(heads <= bed),
                "cond": records.stage.astype(float)-np.maximum(heads, bed)}
    raise ValueError(f"No analytical stress derivative for {kind}")

