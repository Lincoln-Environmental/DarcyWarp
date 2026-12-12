"""Persistent A0 plus optional storage inverse using the 3D face-array K-cycle."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.kernels_3d import (
    vertical_line_relaxation_7point_kernel, restrict_blockavg_axes_3d_kernel,
)
from .fast_3d import _build_levels, _sanitise_faces_and_diagonal, _upload_levels
from DARCY_WARP_PACKAGE.solvers_3d import (
    _choose_horizontal_coarsening, _coarsen_max_edge_axes, _coarsen_bc_mask_axes,
)
from .npf662_line import factor_lines, factor_linked_lines, smooth_factored_lines, smooth_linked_lines
from . import npf662_mixed_kernels as mixed
from .face_kernels_3d_f64 import BLOCK_SIZE_3D, axpy_active_device_scalar_3d_kernel


@dataclass(frozen=True)
class NPF662KCycleControls:
    """Control the multigrid approximation used by the outer Krylov solver.

    :param newton_diagonal: Include the upstream saturation derivative on the
        diagonal of the current-coefficient preconditioner for Newton steps.
        Ignored by saturated-coefficient preconditioning and Picard steps.
    :param pass_through_line_factors: Retain long vertical links in the fine
        cached line factors and fine-grid operator.
    """
    levels: int = 5
    min_coarse_n: int = 2
    pre_sweeps: int = 2
    post_sweeps: int = 2
    coarse_sweeps: int = 20
    cycles: int = 1
    omega: float = 0.8
    use_cuda_graph: bool = True
    cycle_kind: str = 'k'
    cached_line_factors: bool = False
    preconditioner_precision: str = 'float64'
    coefficient_state: str = 'saturated'
    line_smoother: str = 'jacobi'
    device_hierarchy_build: bool = False
    newton_diagonal: bool = True
    pass_through_line_factors: bool = False

    def validate(self):
        if not isinstance(self.device_hierarchy_build, (bool, np.bool_)):
            raise ValueError('device_hierarchy_build must be Boolean')
        if self.cycle_kind not in ('k', 'v'):
            raise ValueError('cycle_kind must be k or v')
        if not isinstance(self.cached_line_factors, (bool, np.bool_)):
            raise ValueError('cached_line_factors must be Boolean')
        if self.preconditioner_precision not in ('float64', 'float32'):
            raise ValueError('preconditioner_precision must be float64 or float32')
        if self.preconditioner_precision == 'float32' and not self.cached_line_factors:
            raise ValueError('FP32 preconditioner requires cached_line_factors')
        if self.coefficient_state not in ('saturated', 'current'):
            raise ValueError('coefficient_state must be saturated or current')
        if not isinstance(self.newton_diagonal, (bool, np.bool_)):
            raise ValueError('newton_diagonal must be Boolean')
        if not isinstance(self.pass_through_line_factors, (bool, np.bool_)):
            raise ValueError('pass_through_line_factors must be Boolean')
        if self.pass_through_line_factors and not self.cached_line_factors:
            raise ValueError('Pass-through line factors require cached line factors')
        if self.line_smoother not in ('jacobi', 'red_black'):
            raise ValueError('line_smoother must be jacobi or red_black')
        if self.line_smoother == 'red_black' and not self.cached_line_factors:
            raise ValueError('Red/black line smoothing requires cached_line_factors')
        for name in ('levels', 'min_coarse_n', 'coarse_sweeps', 'cycles'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('pre_sweeps', 'post_sweeps'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if not np.isfinite(self.omega) or not 0. < self.omega <= 1.:
            raise ValueError('Line relaxation omega must be in (0,1]')


@wp.kernel
def scaled_rhs(v: wp.array(dtype=wp.float64), diagonal: wp.array(dtype=wp.float64),
               free: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.float64),
               slots: wp.array(dtype=wp.int32), compact: bool):
    i = wp.tid()
    out[i] = wp.float64(0.)
    if free[i] != 0:
        slot = i
        if compact:
            slot = slots[i]
        out[i] = v[slot] * diagonal[i]


@wp.kernel
def gather_correction(source: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64),
                     rows: wp.array(dtype=wp.int32)):
    slot = wp.tid()
    out[slot] = source[rows[slot]]


@wp.kernel
def unpack_current_faces(coefficients: wp.array2d(dtype=wp.float64), left: wp.array2d(dtype=wp.int32),
    xp: wp.array(dtype=wp.float64), xm: wp.array(dtype=wp.float64),
    yp: wp.array(dtype=wp.float64), ym: wp.array(dtype=wp.float64),
    zp: wp.array(dtype=wp.float64), zm: wp.array(dtype=wp.float64)):
    i = wp.tid()
    xp[i] = coefficients[i,0]
    yp[i] = coefficients[i,1]
    zp[i] = coefficients[i,2]
    xm[i] = wp.float64(0.)
    ym[i] = wp.float64(0.)
    zm[i] = wp.float64(0.)
    if left[i,0] >= 0: xm[i] = coefficients[left[i,0],0]
    if left[i,1] >= 0: ym[i] = coefficients[left[i,1],1]
    if left[i,2] >= 0: zm[i] = coefficients[left[i,2],2]


@wp.kernel
def pass_through_preconditioner(coefficients: wp.array2d(dtype=wp.float64),
    left: wp.array2d(dtype=wp.int32), right: wp.array2d(dtype=wp.int32), stride: int,
    zp: wp.array(dtype=wp.float64), zm: wp.array(dtype=wp.float64),
    diagonal: wp.array(dtype=wp.float64)):
    """Keep long vertical links as endpoint diagonal terms in the K-cycle only.

    :param coefficients: Physical face conductances used by the Newton operator.
    :param left: Upstream neighbor indices for each orientation.
    :param right: Downstream neighbor indices for each orientation.
    :param stride: Flat index stride of a single layer.
    :param zp: Positive vertical faces of the structured preconditioner.
    :param zm: Negative vertical faces of the structured preconditioner.
    :param diagonal: Preconditioner diagonal contribution beyond its six faces.
    """
    i = wp.tid()
    previous = left[i, 2]
    extra = wp.float64(0.)
    if right[i, 2] - i > stride:
        extra += coefficients[i, 2]
        zp[i] = wp.float64(0.)
    if previous >= 0 and i - previous > stride:
        extra += coefficients[previous, 2]
        zm[i] = wp.float64(0.)
    diagonal[i] += extra


@wp.kernel
def gather_vertical_links(upper: wp.array(dtype=wp.int32), faces: wp.array2d(dtype=wp.float64),
                          conductance: wp.array(dtype=wp.float64)):
    edge = wp.tid()
    conductance[edge] = faces[upper[edge], 2]


@wp.kernel
def scatter_vertical_line_coefficients(upper: wp.array(dtype=wp.int32), lower: wp.array(dtype=wp.int32),
                                       conductance: wp.array(dtype=wp.float64),
                                       down: wp.array(dtype=wp.float64), up: wp.array(dtype=wp.float64)):
    edge = wp.tid()
    down[upper[edge]] = conductance[edge]
    up[lower[edge]] = conductance[edge]


@wp.kernel
def add_vertical_link_residual(upper: wp.array(dtype=wp.int32), lower: wp.array(dtype=wp.int32),
                               conductance: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32),
                               fixed: wp.array(dtype=wp.int32), x: wp.array(ndim=1),
                               residual: wp.array(ndim=1)):
    edge = wp.tid()
    a, b = upper[edge], lower[edge]
    g = type(x[0])(conductance[edge])
    if active[a] != 0 and fixed[a] == 0:
        wp.atomic_add(residual, a, g * x[b])
    if active[b] != 0 and fixed[b] == 0:
        wp.atomic_add(residual, b, g * x[a])


@wp.kernel
def add_vertical_link_energy(upper: wp.array(dtype=wp.int32), lower: wp.array(dtype=wp.int32),
                             conductance: wp.array(dtype=wp.float64), correction: wp.array(ndim=1),
                             partials: wp.array(dtype=wp.float64), block_span: int):
    edge = wp.tid()
    a, b = upper[edge], lower[edge]
    cross = -wp.float64(2.) * conductance[edge] * wp.float64(correction[a]) * wp.float64(correction[b])
    wp.atomic_add(partials, a // block_span, cross)


@wp.kernel
def add_newton_diagonal(tangent: wp.array(dtype=wp.float64), left: wp.array2d(dtype=wp.int32),
                        c: wp.array2d(dtype=wp.float64), dl: wp.array2d(dtype=wp.float64),
                        dr: wp.array2d(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    # On an upstream-weighted face, only the donor's diagonal gains dC/dh * dh.
    i = wp.tid()
    extra = wp.float64(0.)
    for axis in range(3):
        extra += dl[i,axis] - c[i,axis]
        j = left[i,axis]
        if j >= 0:
            extra -= dr[j,axis] + c[j,axis]
    out[i] = tangent[i] + wp.max(extra, wp.float64(0.))


@wp.kernel
def coarsen_faces_device(
    xp: wp.array3d(dtype=wp.float64), xm: wp.array3d(dtype=wp.float64),
    yp: wp.array3d(dtype=wp.float64), ym: wp.array3d(dtype=wp.float64),
    zp: wp.array3d(dtype=wp.float64), zm: wp.array3d(dtype=wp.float64),
    active: wp.array3d(dtype=wp.int32), fixed: wp.array3d(dtype=wp.int32),
    cxp: wp.array3d(dtype=wp.float64), cxm: wp.array3d(dtype=wp.float64),
    cyp: wp.array3d(dtype=wp.float64), cym: wp.array3d(dtype=wp.float64),
    czp: wp.array3d(dtype=wp.float64), czm: wp.array3d(dtype=wp.float64),
    springs: wp.array3d(dtype=wp.float64), fy: int, fx: int):
    k,j,i = wp.tid()
    spring = wp.float64(0.)
    for axis in range(6):
        total = wp.float64(0.)
        for y in range(fy):
            for x in range(fx):
                jj = j*fy+y
                ii = i*fx+x
                if jj < active.shape[1] and ii < active.shape[2]:
                    if active[k,jj,ii] != 0 and fixed[k,jj,ii] == 0:
                        nk = k
                        nj = jj
                        ni = ii
                        value = wp.float64(0.)
                        if axis == 0:
                            ni += 1
                            value = xp[k,jj,ii]
                        elif axis == 1:
                            ni -= 1
                            value = xm[k,jj,ii]
                        elif axis == 2:
                            nj += 1
                            value = yp[k,jj,ii]
                        elif axis == 3:
                            nj -= 1
                            value = ym[k,jj,ii]
                        elif axis == 4:
                            nk += 1
                            value = zp[k,jj,ii]
                        else:
                            nk -= 1
                            value = zm[k,jj,ii]
                        if nk >= 0 and nk < active.shape[0] and nj >= 0 and nj < active.shape[1] and ni >= 0 and ni < active.shape[2]:
                            if active[nk,nj,ni] != 0:
                                if fixed[nk,nj,ni] != 0:
                                    spring += value
                                elif nk != k or nj/fy != j or ni/fx != i:
                                    total += value
        total = total/wp.float64(fy*fx)
        if axis == 0: cxp[k,j,i] = total
        elif axis == 1: cxm[k,j,i] = total
        elif axis == 2: cyp[k,j,i] = total
        elif axis == 3: cym[k,j,i] = total
        elif axis == 4: czp[k,j,i] = total
        else: czm[k,j,i] = total
    springs[k,j,i] = spring/wp.float64(fy*fx)


@wp.kernel
def coarsen_storage_device(fine: wp.array3d(dtype=wp.float64),
    active_f: wp.array3d(dtype=wp.int32), fixed_f: wp.array3d(dtype=wp.int32),
    coarse: wp.array3d(dtype=wp.float64), springs: wp.array3d(dtype=wp.float64),
    active_c: wp.array3d(dtype=wp.int32), fixed_c: wp.array3d(dtype=wp.int32),
    fy: int, fx: int):
    k, j, i = wp.tid()
    value = wp.float64(0.)
    if active_c[k,j,i] != 0 and fixed_c[k,j,i] == 0:
        for y in range(fy):
            for x in range(fx):
                jj = j*fy+y
                ii = i*fx+x
                if jj < fine.shape[1] and ii < fine.shape[2]:
                    if active_f[k,jj,ii] != 0 and fixed_f[k,jj,ii] == 0:
                        value += fine[k,jj,ii]
        value = value/wp.float64(fy*fx)+springs[k,j,i]
    coarse[k,j,i] = value


@wp.kernel
def refresh_storage_diagonal(storage: wp.array3d(dtype=wp.float64),
    xp: wp.array3d(dtype=wp.float64), xm: wp.array3d(dtype=wp.float64),
    yp: wp.array3d(dtype=wp.float64), ym: wp.array3d(dtype=wp.float64),
    zp: wp.array3d(dtype=wp.float64), zm: wp.array3d(dtype=wp.float64),
    active: wp.array3d(dtype=wp.int32), diagonal: wp.array3d(dtype=wp.float64)):
    k,j,i = wp.tid()
    value = wp.float64(1.)
    if active[k,j,i] != 0:
        value = storage[k,j,i]+(xp[k,j,i]+xm[k,j,i]+yp[k,j,i]+ym[k,j,i]+zp[k,j,i]+zm[k,j,i])
    diagonal[k,j,i] = value


def build_hierarchy_topology(*, faces, active, fixed, storage, controls):
    """Build only mask topology on the host; device kernels fill coarse values."""
    zeros=np.zeros(shape=active.shape,dtype=np.float64)
    levels=[dict(faces=faces,active=active,bc_mask=fixed,bc_values=zeros,rhs=zeros,
        storage=storage,coarsen_y=1,coarsen_x=1)]
    for unused in range(1,controls.levels):
        fine=levels[-1]
        ny,nx=fine['active'].shape[1:]
        fy,fx=_choose_horizontal_coarsening(ny=ny,nx=nx,min_coarse_n=controls.min_coarse_n)
        if fy==1 and fx==1:break
        active_c=_coarsen_max_edge_axes(mask_f=fine['active'],coarsen_y=fy,coarsen_x=fx)
        fixed_c=_coarsen_bc_mask_axes(bc_mask_f=fine['bc_mask'],active_f=fine['active'],coarsen_y=fy,coarsen_x=fx)
        zeros=np.zeros(shape=active_c.shape,dtype=np.float64)
        levels.append(dict(faces=(zeros,)*6,active=active_c,bc_mask=fixed_c,bc_values=zeros,
            rhs=zeros,storage=zeros,boundary_springs=zeros,coarsen_y=1,coarsen_x=1))
        fine['coarsen_y'],fine['coarsen_x']=int(fy),int(fx)
    return levels


class NPF662KCycleWorkspace:
    compact_input = True
    def __init__(self, *, faces, active, fixed, device, controls, storage_diag=None, vertical_links=None):
        controls.validate()
        start = perf_counter()
        self.device = str(device)
        self.controls = controls
        self.closed = False
        zeros = np.zeros(shape=active.shape, dtype=np.float64)
        storage = zeros if storage_diag is None else np.asarray(storage_diag, dtype=float)
        if storage.shape != active.shape or np.any(~np.isfinite(storage)) or np.any(storage < 0.):
            raise ValueError('Finite nonnegative per-cell storage diagonal required')
        self.snapshots = tuple(np.array(value, copy=True) for value in (*faces, active, fixed, storage))
        if controls.device_hierarchy_build:
            host = build_hierarchy_topology(faces=faces,active=active,fixed=fixed,storage=storage,controls=controls)
        else:
            host = _build_levels(faces=faces, active=active, bc_mask=fixed, bc_values=zeros,
                                 rhs=zeros, storage_diag=storage, max_levels=controls.levels,
                                 min_coarse_n=controls.min_coarse_n)
        self.mixed = controls.preconditioner_precision == 'float32'
        self.fp32_corrections = self.mixed
        self.levels = _upload_levels(host_levels=host, device=self.device, operator_only=self.mixed)
        if vertical_links is not None and controls.pass_through_line_factors:
            upper, lower, values = vertical_links
            fine = self.levels[0]
            fine['long_links'] = (wp.array(data=upper, dtype=wp.int32, device=self.device),
                wp.array(data=lower, dtype=wp.int32, device=self.device),
                wp.array(data=values, dtype=wp.float64, device=self.device))
            fine['line_faces'] = tuple(wp.zeros(shape=active.shape, dtype=wp.float64, device=self.device)
                                       for unused in range(2))
        for level, host_level in zip(self.levels, host):
            level['boundary_springs'] = wp.array(data=host_level.get('boundary_springs',
                np.zeros(shape=level['dim'])), dtype=wp.float64, device=self.device)
            level['c_prime'] = wp.zeros(shape=level['dim'], dtype=wp.float64, device=self.device)
            if not self.mixed:
                level['d_prime'] = wp.zeros(shape=level['dim'], dtype=wp.float64, device=self.device)
            if controls.cached_line_factors:
                level['line_inverse'] = wp.zeros(shape=level['dim'], dtype=wp.float64, device=self.device)
                level['line_lower'] = wp.zeros(shape=level['dim'], dtype=wp.float64, device=self.device)
                if not controls.device_hierarchy_build:self._factor_lines(level=level)
        self.work_levels = self.levels
        if self.mixed:
            self.mixed_invalid = wp.zeros(shape=1, dtype=wp.int32, device=self.device)
            self.work_levels = []
            for index, level in enumerate(self.levels):
                work = dict(level)
                work['faces'] = tuple(wp.zeros(shape=level['dim'], dtype=wp.float32, device=self.device) for unused in level['faces'])
                if controls.line_smoother == 'jacobi' and 'long_links' not in level:
                    work['short_sweep'] = mixed.SHORT_SWEEPS.get(level['nz'])
                if not work.get('short_sweep'):
                    work['d_prime'] = wp.empty(shape=level['dim'], dtype=wp.float32, device=self.device)
                for name in ('storage', 'diag', 'rhs', 'x', 'work', 'residual',
                             'line_inverse', 'line_lower', 'c_prime'):
                    work[name] = wp.zeros(shape=level['dim'], dtype=wp.float32, device=self.device)
                if controls.cycle_kind == 'k':
                    if index:
                        work['z1'] = wp.empty_like(work['x'])
                    if level['project_correction'] and index + 1 < len(self.levels):
                        work['correction'] = wp.empty_like(work['x'])
                self.work_levels.append(work)
            if not controls.device_hierarchy_build:self._refresh_mixed()
        for level in self.work_levels:
            level['flat_faces'] = tuple(face.flatten() for face in level['faces'])
            level['flat_masks'] = (level['active'].flatten(), level['bc_mask'].flatten())
        self.graph = None
        self.refresh_graphs = {}
        self.refresh_graph_failed = False
        self.refresh_graph_replays = 0
        self.applications = self.cycles = self.graph_captures = self.graph_replays = 0
        self.graph_failed = False
        self.graph_error = None
        self.value_refresh_count = 0
        self.device_storage_refresh_count = 0
        self.device_seconds = 0.
        self.cuda = wp.get_device(ident=self.device).is_cuda
        self.start_event = wp.Event(device=self.device, enable_timing=True) if self.cuda else None
        self.end_event = wp.Event(device=self.device, enable_timing=True) if self.cuda else None
        if controls.device_hierarchy_build:self.refresh_storage_device(refresh_faces=True)
        # The cycle only touches persistent arrays. Warp 1.17 can also replay
        # this sequence as a native CPU command stream, avoiding repeated
        # argument packing for the many small, recursive coarse solves.
        if self.cuda:
            self._enqueue()
            wp.synchronize_device(device=self.device)
        if controls.use_cuda_graph:
            try:
                with wp.ScopedCapture(device=self.device) as capture:
                    self._enqueue()
                self.graph = capture.graph
                self.graph_captures = int(self.graph is not None)
            except (RuntimeError, ValueError) as error:
                self.graph_failed = True
                self.graph_error = str(error)
        self.construction_seconds = perf_counter() - start

    def compatible(self, *, faces, active, fixed, device, controls, storage_diag=None):
        storage = np.zeros_like(active, dtype=float) if storage_diag is None else storage_diag
        return (not self.closed and self.device == str(device) and self.controls == controls
                and all(np.array_equal(saved, current) for saved, current
                        in zip(self.snapshots, (*faces, active, fixed, storage))))

    def can_refresh(self, *, faces, active, fixed, device, controls):
        """Use the 2D fast-face structure/value split; K values may change."""
        return (not self.closed and self.device == str(device) and self.controls == controls
            and np.array_equal(self.snapshots[6], active) and np.array_equal(self.snapshots[7], fixed)
            and all(np.array_equal(old > 0., new > 0.) for old, new in zip(self.snapshots[:6], faces)))

    def refresh(self, *, faces, active, fixed, storage_diag=None, vertical_link_values=None):
        storage = np.zeros(active.shape) if storage_diag is None else np.asarray(storage_diag, dtype=float)
        if storage.shape != active.shape or np.any(~np.isfinite(storage)) or np.any(storage < 0.):
            raise ValueError('Finite nonnegative per-cell storage diagonal required')
        faces_changed = any(not np.array_equal(old, new) for old, new in zip(self.snapshots[:6], faces))
        if faces_changed:
            # The flat stencil skips bounds checks on zero boundary faces.
            cleaned, _ = _sanitise_faces_and_diagonal(faces=faces, active=active, storage=storage)
            for target, values in zip(self.levels[0]['faces'], cleaned):
                target.assign(values)
        if vertical_link_values is not None:
            self.levels[0]['long_links'][2].assign(vertical_link_values)
        self.levels[0]['storage'].assign(storage)
        self.refresh_storage_device(refresh_faces=faces_changed)
        # Reuse the six owned face snapshots across storage-only updates.
        saved_faces = tuple(face.copy() for face in faces) if faces_changed else self.snapshots[:6]
        self.snapshots = (*saved_faces, active.copy(), fixed.copy(), storage.copy())
        self.value_refresh_count += 1

    def refresh_storage_device(self, *, refresh_faces=False):
        if self.cuda and self.controls.use_cuda_graph and not self.refresh_graph_failed:
            key = bool(refresh_faces)
            if key not in self.refresh_graphs:
                try:
                    with wp.ScopedCapture(device=self.device) as capture:
                        self._enqueue_refresh(refresh_faces=refresh_faces)
                    if capture.graph is None:
                        raise RuntimeError('Empty NPF refresh graph')
                    self.refresh_graphs[key] = capture.graph
                except Exception:
                    self.refresh_graph_failed = True
            if not self.refresh_graph_failed:
                wp.capture_launch(graph=self.refresh_graphs[key])
                self.refresh_graph_replays += 1
            else:
                self._enqueue_refresh(refresh_faces=refresh_faces)
        else:
            self._enqueue_refresh(refresh_faces=refresh_faces)
        if self.mixed:
            self._check_mixed_coefficients()
        self.device_storage_refresh_count += 1

    def _enqueue_refresh(self, *, refresh_faces):
        for index, level in enumerate(self.levels):
            if index:
                fine = self.levels[index-1]
                if refresh_faces:
                    wp.launch(kernel=coarsen_faces_device, dim=level['dim'], inputs=[
                        *fine['faces'], fine['active'], fine['bc_mask'], *level['faces'],
                        level['boundary_springs'], fine['coarsen_y'], fine['coarsen_x']], device=self.device)
                wp.launch(kernel=coarsen_storage_device, dim=level['dim'], inputs=[
                    fine['storage'], fine['active'], fine['bc_mask'], level['storage'],
                    level['boundary_springs'], level['active'], level['bc_mask'],
                    fine['coarsen_y'], fine['coarsen_x']], device=self.device)
            wp.launch(kernel=refresh_storage_diagonal, dim=level['dim'], inputs=[
                level['storage'], *level['faces'], level['active'], level['diag']], device=self.device)
            if self.controls.cached_line_factors:
                self._factor_lines(level=level)
        if self.mixed:
            self._enqueue_mixed_refresh(refresh_faces=refresh_faces)

    def _refresh_mixed(self):
        self._enqueue_mixed_refresh(refresh_faces=True)
        self._check_mixed_coefficients()

    def _enqueue_mixed_refresh(self, *, refresh_faces):
        self.mixed_invalid.zero_()
        names = ('storage', 'diag', 'line_inverse', 'line_lower', 'c_prime')
        for source, target in zip(self.levels, self.work_levels, strict=True):
            inputs = []
            for level in (source, target):
                inputs.extend(face.flatten() for face in level['faces'])
                inputs.extend(level[name].flatten() for name in names)
            wp.launch(kernel=mixed.cast_level, dim=source['n_cells'], device=self.device,
                      inputs=[*inputs, self.mixed_invalid, refresh_faces])

    def _check_mixed_coefficients(self):
        if self.mixed_invalid.numpy()[0]:
            raise ValueError('NPF coefficients cannot be represented by the FP32 preconditioner; use float64')

    def add_pass_through_diagonal(self, *, workspace, coefficients):
        """Refresh the K-cycle's diagonal approximation to long vertical links.

        :param workspace: Groundwater workspace holding the physical graph.
        :param coefficients: Current or saturated physical face coefficients.
        :return: None.
        """
        fine = self.levels[0]
        wp.launch(kernel=pass_through_preconditioner, dim=workspace.n, device=self.device,
            inputs=[coefficients, workspace.left, workspace.right, workspace.shape[1] * workspace.shape[2],
                    fine['faces'][4].flatten(), fine['faces'][5].flatten(), fine['storage'].flatten()])
        if 'long_links' in fine:
            upper, _, values = fine['long_links']
            wp.launch(kernel=gather_vertical_links, dim=upper.size, device=self.device,
                      inputs=[upper, coefficients, values])

    def refresh_current_operator(self, *, workspace, mode):
        """Refresh the symmetric approximate inverse for this correction.

        :param workspace: Current physical faces and linear correction tangent.
        :param mode: Newton, Picard or saturated correction selector.
        """
        fine = self.levels[0]
        coefficients = workspace.c0 if mode == 2 else workspace.c
        wp.launch(kernel=unpack_current_faces, dim=workspace.n,
            inputs=[coefficients, workspace.left, *(face.flatten() for face in fine['faces'])], device=self.device)
        tangent = workspace.linear_operator_tangent
        if (mode == 1 and self.controls.coefficient_state == 'current'
                and self.controls.newton_diagonal):
            wp.launch(kernel=add_newton_diagonal, dim=workspace.n, device=self.device,
                      inputs=[tangent,workspace.left,workspace.c,workspace.dl,workspace.dr,
                              fine['storage'].flatten()])
        else:
            wp.copy(dest=fine['storage'].flatten(), src=tangent)
        if workspace.has_vertical_links:
            self.add_pass_through_diagonal(workspace=workspace, coefficients=coefficients)
        self.refresh_storage_device(refresh_faces=True)

    def _factor_lines(self, *, level):
        faces = level['faces'][4:]
        factor = factor_lines
        if 'long_links' in level:
            factor = factor_linked_lines
            for target, source in zip(level['line_faces'], faces, strict=True):
                wp.copy(dest=target, src=source)
            faces = level['line_faces']
            wp.launch(kernel=scatter_vertical_line_coefficients, dim=level['long_links'][0].size,
                      inputs=[*level['long_links'], *(face.flatten() for face in faces)], device=self.device)
        wp.launch(kernel=factor, dim=level['dim'][1:], inputs=[level['diag'],
            *faces, level['active'], level['bc_mask'], level['line_inverse'],
            level['c_prime'], level['line_lower']], device=self.device)

    def _smooth(self, *, level, sweeps, start_zero=False):
        x, work = level['x'], level['work']
        short = level.get('short_sweep')
        if short is not None and sweeps:
            plane = level['nx'] * level['ny']
            factors = [level[key].flatten() for key in ('line_inverse', 'c_prime', 'line_lower')]
            coefficients = [*level['flat_faces'][:4], level['diag'].flatten(), level['rhs'].flatten()]
            for step in range(sweeps):
                wp.launch(kernel=short, dim=plane, device=self.device,
                          inputs=[*coefficients, x.flatten(), *factors, work.flatten(),
                                  self.controls.omega, level['nx'], plane, start_zero and step == 0])
                x, work = work, x
            if x is not level['x']:
                wp.copy(dest=level['x'], src=x)
            return
        smoother = mixed.smooth_factored_lines if self.mixed else smooth_factored_lines
        omega = self.controls.omega
        if 'long_links' in level:
            smoother = smooth_linked_lines
            omega = wp.float64(omega)
        if start_zero:
            if (sweeps and self.controls.cached_line_factors and self.controls.line_smoother == 'jacobi'
                    and 'long_links' not in level):
                wp.launch(kernel=mixed.smooth_initial_lines, dim=level['dim'][1:], device=self.device,
                          inputs=[level['rhs'], level['line_inverse'], level['c_prime'], level['line_lower'],
                                  level['d_prime'], work, wp.float64(omega)])
                x, work = work, x
                sweeps -= 1
            else:
                x.zero_()
        for unused in range(sweeps):
            if self.controls.cached_line_factors:
                if self.controls.line_smoother == 'red_black':
                    for color in (0, 1):
                        wp.launch(kernel=smoother,
                            dim=level['dim'][1:], inputs=[*level['faces'][:4], level['diag'], level['active'],
                                level['bc_mask'], level['rhs'], x, level['line_inverse'], level['c_prime'],
                                level['line_lower'], level['d_prime'], x, omega, color], device=self.device)
                    continue
                wp.launch(kernel=smoother, dim=level['dim'][1:], inputs=[
                    *level['faces'][:4], level['diag'], level['active'], level['bc_mask'],
                    level['rhs'], x, level['line_inverse'], level['c_prime'], level['line_lower'],
                    level['d_prime'], work, omega, -1], device=self.device)
            else:
                wp.launch(kernel=vertical_line_relaxation_7point_kernel, dim=level['nx'] * level['ny'],
                    inputs=[*level['faces'], level['active'], level['bc_mask'], level['storage'],
                            level['rhs'], x, level['bc_values'], self.controls.omega,
                            level['c_prime'], level['d_prime'], level['nx'], level['ny'], level['nz'], work],
                    device=self.device)
            x, work = work, x
        if x is not level['x']:
            wp.copy(dest=level['x'], src=x)

    def _residual(self, *, level, out=None):
        if out is None:
            out = level['residual']
        wp.launch(kernel=mixed.residual_3d_kernel, dim=level['n_cells'], device=self.device,
            inputs=[level['x'].flatten(), level['rhs'].flatten(), *level['flat_faces'],
                    level['storage'].flatten(), *level['flat_masks'],
                    out.flatten(), level['nx'], level['nx'] * level['ny']])
        if 'long_links' in level:
            wp.launch(kernel=add_vertical_link_residual, dim=level['long_links'][0].size, device=self.device,
                      inputs=[*level['long_links'], level['active'].flatten(), level['bc_mask'].flatten(),
                              level['x'].flatten(), out.flatten()])

    def _energy_add(self, *, level, base, correction, rhs):
        lanes = BLOCK_SIZE_3D if self.cuda else 1
        wp.launch(kernel=mixed.energy_partials, dim=level['n_partials'] * lanes,
                  device=self.device, block_dim=BLOCK_SIZE_3D,
                  inputs=[correction.flatten(), rhs.flatten(), *level['flat_faces'],
                          level['diag'].flatten(), *level['flat_masks'], level['partials_a'],
                          level['partials_b'], level['nx'], level['nx'] * level['ny'], BLOCK_SIZE_3D, lanes])
        if 'long_links' in level:
            wp.launch(kernel=add_vertical_link_energy, dim=level['long_links'][0].size, device=self.device,
                      inputs=[*level['long_links'], correction.flatten(), level['partials_b'], BLOCK_SIZE_3D])
        wp.launch(kernel=mixed.energy_weight, dim=lanes, device=self.device, block_dim=BLOCK_SIZE_3D,
                  inputs=[level['partials_a'], level['partials_b'], level['alpha'], lanes])
        wp.launch(kernel=mixed.axpy_active_device_scalar_3d_kernel if self.mixed else axpy_active_device_scalar_3d_kernel, dim=level['dim'],
            inputs=[base, correction, level['active'], level['bc_mask'], level['alpha'],
                    level['nx'], level['ny'], level['nz']], device=self.device)

    def _cycle(self, *, index, start_zero=True, first_correction=False):
        level = self.work_levels[index]
        if first_correction:
            # Write the first K-cycle solution directly into its saved buffer.
            # Leave the persistent binding unchanged for other graph branches.
            level = dict(level, x=level['z1'])
        self._smooth(level=level, sweeps=self.controls.pre_sweeps, start_zero=start_zero)
        if index == len(self.work_levels) - 1:
            self._smooth(level=level, sweeps=self.controls.coarse_sweeps)
            return
        coarse = self.work_levels[index + 1]
        if (not level['project_correction'] and 'long_links' not in level
                and level['coarsen_y'] == 2 and level['coarsen_x'] == 2):
            # With no inactive rows or additional vertical edges this
            # residual is used only by the immediately following restriction.
            wp.launch(kernel=mixed.restrict_residual, dim=coarse['dim'], device=self.device,
                      inputs=[level['x'].flatten(), level['rhs'].flatten(), *level['flat_faces'],
                              level['storage'].flatten(), level['flat_masks'][1], coarse['rhs'],
                              level['nx'], level['ny']])
        else:
            self._residual(level=level)
            restrict = mixed.restrict_blockavg_axes_3d_kernel if self.mixed else restrict_blockavg_axes_3d_kernel
            wp.launch(kernel=restrict, dim=coarse['dim'], device=self.device,
                      inputs=[level['residual'], level['active'], level['bc_mask'], coarse['rhs'],
                              level['nx'], level['ny'], level['nz'], coarse['nx'], coarse['ny'], coarse['nz'],
                              level['coarsen_y'], level['coarsen_x']])
        k_cycle = self.controls.cycle_kind == 'k'
        self._cycle(index=index + 1, first_correction=k_cycle)
        correction = coarse['x']
        if k_cycle:
            self._residual(level=dict(coarse, x=coarse['z1']), out=coarse['rhs'])
            self._cycle(index=index + 1)
            self._energy_add(level=coarse, base=coarse['z1'], correction=coarse['x'], rhs=coarse['rhs'])
            correction = coarse['z1']
        project = k_cycle and level['project_correction']
        target = level['correction'] if project else level['x']
        wp.launch(kernel=mixed.prolong_correction, dim=level['dim'], device=self.device,
                  inputs=[correction, target, level['active'], level['bc_mask'],
                          level['coarsen_y'], level['coarsen_x'], project])
        if project:
            self._energy_add(level=level, base=level['x'], correction=target, rhs=level['residual'])
        self._smooth(level=level, sweeps=self.controls.post_sweeps)

    def _enqueue(self):
        for cycle in range(self.controls.cycles):
            self._cycle(index=0, start_zero=cycle == 0)

    def enqueue_apply(self, *, vector, out, diagonal, free, enclosing_graph=True,
                      rows=None, slots=None, saved=None):
        """Enqueue one preconditioner application for an enclosing CUDA graph.

        :param vector: Scaled residual in grid order.
        :param out: Destination for the preconditioned vector.
        :param diagonal: Row scaling used by the Krylov operator.
        :param free: Free-cell mask.
        :param enclosing_graph: Inline the cycle in the containing graph.
        :param rows: Optional grid indices for compact output.
        :param slots: Optional compact slots for grid-ordered RHS assembly.
        :param saved: Optional FP32 copy for mixed flexible GMRES correction columns.
        :return: None.
        """
        fine = self.work_levels[0]
        compact = rows is not None
        wp.launch(kernel=mixed.scaled_rhs if self.mixed else scaled_rhs, dim=free.size,
                  inputs=[vector, diagonal, free, fine['rhs'].flatten(),
                          slots if compact else free, compact], device=self.device)
        if self.graph is not None and not enclosing_graph:
            wp.capture_launch(graph=self.graph)
        else:
            self._enqueue()
        if self.mixed:
            source = fine['x'].flatten()
            wp.launch(kernel=mixed.cast_correction, dim=out.size,
                      inputs=[source, out, rows if compact else free, compact,
                              saved if saved is not None else source, saved is not None], device=self.device)
        elif compact:
            wp.launch(kernel=gather_correction, dim=out.size, inputs=[fine['x'].flatten(), out, rows],
                      device=self.device)
        else:
            wp.copy(dest=out, src=fine['x'].flatten())

    def record_applications(self, *, count, enclosing_graph=True):
        self.applications += count
        self.cycles += count * self.controls.cycles
        if self.graph is not None and not enclosing_graph:
            self.graph_replays += count

    def apply(self, *, vector, out, diagonal, free, saved=None):
        if self.closed:
            raise RuntimeError('K-cycle workspace is closed')
        if self.cuda:
            wp.record_event(event=self.start_event)
        self.enqueue_apply(vector=vector, out=out, diagonal=diagonal, free=free, enclosing_graph=False, saved=saved)
        if self.cuda:
            wp.record_event(event=self.end_event)
        self.record_applications(count=1, enclosing_graph=False)

    def collect_timing(self):
        """Called after Arnoldi's existing norm read; adds no synchronization."""
        if self.cuda:
            self.device_seconds += .001 * wp.get_event_elapsed_time(
                start_event=self.start_event, end_event=self.end_event, synchronize=False)

    def allocated_bytes(self):
        buffers = {}
        for level in (*self.levels, *self.work_levels):
            for value in level.values():
                for array in value if isinstance(value, tuple) else (value,):
                    if isinstance(array, wp.array):buffers[array.ptr] = array.capacity
        return sum(buffers.values())

    def close(self):
        if not self.closed:
            self.graph = None
            self.refresh_graphs.clear()
            self.levels = []
            self.work_levels = []
            self.mixed_invalid = None
            self.snapshots = ()
            self.start_event = self.end_event = None
            self.closed = True
