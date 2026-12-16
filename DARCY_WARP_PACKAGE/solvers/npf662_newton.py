"""Device-resident endpoint Newton/GMRES for the pinned Cartesian contract."""
from dataclasses import asdict,dataclass,replace
from functools import partial
from time import perf_counter
from warnings import warn
import numpy as np
from DARCY_WARP_PACKAGE.grid import cell_area
import warp as wp
from warp.optim.linear import LinearOperator
from DARCY_WARP_PACKAGE.solvers.terrain_gmres_3d import TerrainGMRES3D
from DARCY_WARP_PACKAGE.solvers import npf662_kernels as kernels
from DARCY_WARP_PACKAGE.solvers.npf662_relaxation import DeltaBarDelta
from DARCY_WARP_PACKAGE.validation.head_checks import finite_diagnostics
from DARCY_WARP_PACKAGE.solvers.work_counters_3d import increment_work
from DARCY_WARP_PACKAGE.physics.inputs_3d import positive_integer
from DARCY_WARP_PACKAGE.physics.ghb_3d import npf_ghb_component_anchor, validate_ghb_fields
from DARCY_WARP_PACKAGE.physics.sfr import SFRConvergenceError


@dataclass(frozen=True)
class NPF662NewtonControls:
    """Control numerical directions and line searches for NPF.

    :param ims_outer_dvclose: Optional IMS outer head-change limit in native model units.
    :param steady_initial_shift: Initial correction-diagonal shift in
        conductance units for steady convertible continuation in any number
        of layers. Zero disables it; transient storage is not regularised.
    :param dbd_recovery: Try experimental local under-relaxation after a
        rejected or heavily damped Newton direction. History advances only
        on committed heads.
    :param ptc_recovery_fraction: Experimental retry shift as a fraction of
        the initial continuation shift. Zero disables the retry.
    :param sfr_cudss_first: Try the checked routed SFR sparse Newton direction
        before Krylov on CUDA solves. A rejected direction leaves
        the usual Newton directions available.
    """
    ims_outer_dvclose: float | None = None
    inner_forcing: float = .01
    newton_budget_fraction: float = .75
    line_search_steps: int = 20
    max_head_change_m: float = 50.
    recovery_growth: float = 1.10
    adaptive_forcing: bool = False
    forcing_min: float = 1e-4
    forcing_max: float = .3
    forcing_power: float = 1.5
    timestep_predictor: bool = False
    timestep_predictor_order: int = 1
    tiled_reductions: bool = False
    reuse_trial_state: bool = False
    linear_stagnation_restarts: int = 4
    linear_stagnation_min_reduction: float = 1e-3
    linear_minimum_reduction: float = 1e-2
    steady_initial_shift: float = 0.
    dbd_recovery: bool = False
    ptc_recovery_fraction: float = 0.
    sfr_cudss_first: bool = False

    def validate(self):
        if self.ims_outer_dvclose is not None and (not np.isfinite(self.ims_outer_dvclose) or self.ims_outer_dvclose <= 0.):
            raise ValueError("IMS outer head-change limit must be positive and finite")
        if not isinstance(self.line_search_steps, (int, np.integer)):
            raise ValueError('line_search_steps must be a positive integer')
        positive_integer(value=self.line_search_steps, name='line_search_steps')
        if not 0.<self.inner_forcing<1. or not 0.<self.newton_budget_fraction<=1.:
            raise ValueError('Newton forcing/budget fraction must lie in (0,1]')
        if self.line_search_steps<1 or not np.isfinite(self.max_head_change_m) or self.max_head_change_m<=0.:
            raise ValueError('Positive finite step/search controls required')
        if not 1.<=self.recovery_growth<=1.10:raise ValueError('Recovery growth must be between1 and1.10')
        if not np.isfinite(self.steady_initial_shift) or self.steady_initial_shift < 0.:
            raise ValueError('The steady continuation shift must be finite and nonnegative')
        if not isinstance(self.dbd_recovery, (bool, np.bool_)):
            raise ValueError('dbd_recovery must be Boolean')
        if not isinstance(self.sfr_cudss_first, (bool, np.bool_)):
            raise ValueError('sfr_cudss_first must be Boolean')
        if not np.isfinite(self.ptc_recovery_fraction) or not 0. <= self.ptc_recovery_fraction <= 1.:
            raise ValueError('ptc_recovery_fraction must lie in [0,1]')
        if not 0. < self.forcing_min <= self.forcing_max < 1. or not np.isfinite(self.forcing_power) or self.forcing_power <= 0.:
            raise ValueError('Adaptive forcing bounds/power must be positive, with bounds below one')
        if any(not isinstance(value, (bool, np.bool_)) for value in (self.adaptive_forcing, self.timestep_predictor, self.tiled_reductions, self.reuse_trial_state)):
            raise ValueError('Adaptive forcing and timestep predictor switches must be Boolean')
        if isinstance(self.timestep_predictor_order, (bool, np.bool_)) or self.timestep_predictor_order not in (1, 2):
            raise ValueError('Timestep predictor order must be 1 or 2')
        positive_integer(value=self.linear_stagnation_restarts,
                         name='linear_stagnation_restarts', minimum=0)
        if (not np.isfinite(self.linear_stagnation_min_reduction)
                or not 0. < self.linear_stagnation_min_reduction < 1.
                or not np.isfinite(self.linear_minimum_reduction)
                or not 0. <= self.linear_minimum_reduction < 1.):
            raise ValueError('Linear stagnation and minimum progress fractions must lie in [0,1)')


class NPF662Workspace:
    def __init__(self,*,model,case,restart,krylov_budget,reference=None,initial_head_device=None,
                 evaluate_initial=True):
        self.device=model.device;self.shape=case.active.shape;self.n=case.active.size;self.closed=False
        self.restart=restart;self.active_snapshot=case.active.copy();self.fixed_snapshot=case.fixed.copy()
        self.relaxation = None
        self.sparse_recovery_backends = {}
        self.free_count=int(np.sum((case.active!=0)&(case.fixed==0)))
        active_count = int(np.count_nonzero(case.active))
        active_rows = (np.flatnonzero(case.active).astype(np.int32)
                       if wp.get_device(ident=self.device).is_cuda and 0 < active_count < self.n / 2
                       else np.empty(0, dtype=np.int32))
        self.active_rows = wp.array(data=active_rows, dtype=wp.int32, device=self.device)
        for name in ('head','prescribed','trial','source','bottom','thickness','scale','rhs','trial_rhs','residual','trial_residual','delta',
            'storage_previous','storage_ss','storage_sy','storage_rate','storage_tangent','trial_storage_rate','trial_storage_tangent',
            'principal','previous_storage_tangent','predictor_increment','predictor_older_increment'):
            setattr(self,name,wp.zeros(shape=self.n,dtype=wp.float64,device=self.device))
        self.confined = None
        self.cpu = wp.get_device(ident=self.device).is_cpu
        for name in ('c0', 'q', 'trial_q', 'dr'):
            setattr(self,name,wp.zeros(shape=(self.n,3),dtype=wp.float64,device=self.device))
        for name in ('free','fixed','types'):
            setattr(self,name,wp.zeros(shape=self.n,dtype=wp.int32,device=self.device))
        ids=np.arange(self.n).reshape(self.shape)
        left=np.full((self.n,3),-1,dtype=np.int32);right=left.copy()
        for a,axis in enumerate((2,1,0)):
            l,u=[slice(None)]*3,[slice(None)]*3;l[axis],u[axis]=slice(None,-1),slice(1,None);l,u=tuple(l),tuple(u)
            mask=(case.active[l]!=0)&(case.active[u]!=0)
            i,j=ids[l][mask],ids[u][mask]
            right[i,a]=j;left[j,a]=i
        links = model._session.vertical_links
        self.has_vertical_links = links is not None and links[0].size > 0
        if self.has_vertical_links:
            upper, lower = links
            right[upper, 2] = lower
            left[lower, 2] = upper
        self.left=wp.array(data=left,dtype=wp.int32,device=self.device)
        self.right=wp.array(data=right,dtype=wp.int32,device=self.device)
        self.metrics=wp.zeros(shape=kernels.PHYSICAL_METRIC_COUNT + 3,dtype=wp.float64,device=self.device)
        self.metric_block_size=256
        self.metric_partials=wp.zeros(shape=((self.n+self.metric_block_size-1)//self.metric_block_size,kernels.PHYSICAL_METRIC_COUNT),
            dtype=wp.float64,device=self.device)
        self.certificate=wp.zeros(shape=6,dtype=wp.float64,device=self.device)
        self.maximum=wp.zeros(shape=1,dtype=wp.float64,device=self.device)
        self.correction_limits = wp.zeros(shape=2, dtype=wp.float64, device=self.device)
        self.transition_head = self.transition_original = self.transition_count = None
        self.mode=wp.ones(shape=1,dtype=wp.int32,device=self.device)
        self.jv_counter=wp.zeros(shape=1,dtype=wp.int64,device=self.device)
        self.preconditioner_counter=wp.zeros(shape=1,dtype=wp.int64,device=self.device)
        self.residual_evaluations=0;self.candidate_evaluations=0
        self.multigrid=None;self.flexible=None;self.krylov=None;self.diagonal_flexible=None
        self.commit_graph=None;self.commit_graph_failed=False;self.reuse_trial_state=False
        self.ghb_conductance = self.ghb_head = self.ghb_totals = None
        self.ghb_operator = self.trial_ghb_operator = None
        self.has_drn = case.drn_conductance is not None or case.drn_entries is not None
        self.has_riv = case.riv_conductance is not None or case.riv_entries is not None
        self.has_drn_riv = self.has_drn or self.has_riv
        self.has_reducing_wel = case.reducing_wel_entries is not None
        self.has_evt = case.evt_entries is not None
        self.has_sfr = bool(case.sfr_packages)
        self._sfr_networks = self._sfr_mappings = self._sfr_audit_mappings = ()
        self.sfr_slots = wp.empty(shape=0, dtype=wp.int32, device=self.device)
        self.sfr_cells = wp.empty(shape=0, dtype=wp.vec4d, device=self.device)
        self.trial_sfr_cells = wp.empty_like(self.sfr_cells)
        self.sfr_audit_cells = self.sfr_audit_metrics = None
        self.sfr_failed = wp.zeros(shape=1, dtype=wp.int32, device=self.device) if self.has_sfr else None
        self.sfr_totals = wp.zeros(shape=2, dtype=wp.float64, device=self.device) if self.has_sfr else None
        self.sfr_heads_changed = wp.zeros(shape=1, dtype=wp.int32, device=self.device) if self.has_sfr else None
        self.sfr_activation_routed = False
        self.sfr_routers = ()
        self._entry_offset_cells = {}
        self.has_head_dependent_boundary = self.has_drn_riv or self.has_reducing_wel or self.has_evt or self.has_sfr
        self.evt = kernels.EvtData()
        self.evt.cell_offsets = wp.zeros(shape=0, dtype=wp.int32, device=self.device)
        self.evt.parameters = wp.zeros(shape=0, dtype=wp.vec4d, device=self.device)
        self.evt.knot_offsets = wp.zeros(shape=0, dtype=wp.int32, device=self.device)
        self.evt.knots = wp.zeros(shape=0, dtype=wp.vec2d, device=self.device)
        self.evt_cells = self.evt_entry_rate = self.evt_totals = None
        if self.has_evt:
            self.evt_totals = wp.zeros(shape=2, dtype=wp.float64, device=self.device)
        self.well_offsets = wp.zeros(shape=0, dtype=wp.int32, device=self.device)
        self.well_entries = wp.zeros(shape=0, dtype=wp.vec3d, device=self.device)
        self.well_cells = self.reducing_wel_entry_rate = self.well_totals = None
        if self.has_reducing_wel:
            self.well_offsets = wp.zeros(shape=self.n + 1, dtype=wp.int32, device=self.device)
            self.well_cells = wp.zeros(shape=0, dtype=wp.int32, device=self.device)
            self.reducing_wel_entry_rate = wp.zeros(shape=0, dtype=wp.float64, device=self.device)
            self.well_totals = wp.zeros(shape=2, dtype=wp.float64, device=self.device)
        self.source_gross = None
        self.source_gross_correction = wp.zeros(1, dtype=wp.float64, device=self.device)
        self.gross_source_adjustment = None
        self.zero = wp.zeros(shape=self.n, dtype=wp.float64, device=self.device)
        # Combined previous-state restraint diagonal shared by GHB-only and
        # DRN/RIV workspaces; singular boundary-dominated rows stay nonsingular.
        self.previous_ghb_operator = wp.zeros(shape=self.n, dtype=wp.float64, device=self.device)
        self.package_totals = None
        self.boundary_operator = self.trial_boundary_operator = None
        self.boundary_throughput = self.trial_boundary_throughput = None
        self.boundary_tangent = self.trial_boundary_tangent = None
        self.drn_conductance = self.drn_elevation = None
        self.riv_conductance = self.riv_stage = self.riv_bottom = None
        self.drn_rate = self.riv_rate = None
        self.drn_offsets = self.riv_offsets = None
        self.drn_entry_c = self.drn_entry_elev = None
        self.riv_entry_c = self.riv_entry_stage = self.riv_entry_bottom = None
        self.drn_entry_rate = self.riv_entry_rate = None
        if self.has_head_dependent_boundary:
            for name in ('boundary_operator', 'trial_boundary_operator', 'boundary_throughput',
                         'trial_boundary_throughput', 'boundary_tangent', 'trial_boundary_tangent'):
                setattr(self, name, wp.zeros(shape=self.n, dtype=wp.float64, device=self.device))
            self.drn_rate = wp.zeros(shape=self.n, dtype=wp.float64, device=self.device)
            self.riv_rate = wp.zeros(shape=self.n, dtype=wp.float64, device=self.device)
            self.package_totals = wp.zeros(shape=4, dtype=wp.float64, device=self.device)
            # CSR entry storage; dense single-entry fields reduce to the same
            # representation with one entry per conducting cell.
            self.drn_offsets = wp.zeros(shape=self.n + 1, dtype=wp.int32, device=self.device)
            self.riv_offsets = wp.zeros(shape=self.n + 1, dtype=wp.int32, device=self.device)
            self.drn_entry_c = wp.zeros(shape=0, dtype=wp.float64, device=self.device)
            self.drn_entry_elev = wp.zeros(shape=0, dtype=wp.float64, device=self.device)
            self.riv_entry_c = wp.zeros(shape=0, dtype=wp.float64, device=self.device)
            self.riv_entry_stage = wp.zeros(shape=0, dtype=wp.float64, device=self.device)
            self.riv_entry_bottom = wp.zeros(shape=0, dtype=wp.float64, device=self.device)
            self.drn_entry_rate = wp.zeros(shape=0, dtype=wp.float64, device=self.device)
            self.riv_entry_rate = wp.zeros(shape=0, dtype=wp.float64, device=self.device)
        self.component_anchor = None
        component_links = {}
        if self.has_vertical_links:
            component_links = dict(left=np.broadcast_to(ids.reshape(-1, 1), right.shape).ravel(),
                                   right=right.ravel(), face_conductance=(right.ravel() >= 0))
        unused_anchor, labels, weights = npf_ghb_component_anchor(
            conductance=None, active=case.active, fixed=case.fixed,
            return_layout=True, **component_links)
        self._right_host = right
        self._static_component_labels = labels.ravel().copy()
        self._static_component_weights = weights.ravel().copy()
        self.component_labels = wp.array(labels.ravel(), dtype=wp.int32, device=self.device)
        self.component_weight = wp.array(weights.ravel(), dtype=wp.float64, device=self.device)
        self.component_sums = wp.zeros(self.n + 1, dtype=wp.float64, device=self.device)
        self.active_component_anchor = wp.zeros(self.n, dtype=wp.float64, device=self.device)
        self.component_face_mask = wp.zeros(shape=(self.n, 3), dtype=wp.int32, device=self.device)
        self.component_connectivity_changed = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.device_components = None
        self._component_layout_static = None
        self.connectivity_scalar_readbacks = 0
        self.connectivity_full_grid_readbacks = 0
        self.connectivity_label_rebuilds = 0
        self.anchor_revision = None
        self.roundoff_acceptance = False
        self.physical_tolerance = 1.0e-12
        self.relative_tolerance = 1.0e-8
        self.roundoff_partials = self.roundoff_zero = None
        self.linear_diagonal = None
        self.damp_drying = False
        self.device_native = bool(getattr(reference, 'device_storage_state', False))
        self.load(model=model,case=case,reference=reference,initial_head_device=initial_head_device)
        if evaluate_initial:
            self.evaluate(trial=False,linearize=True)

    def _bind_faces(self, *, confined):
        """Bind invariant confined coefficients or separate nonlinear trial arrays."""
        if self.confined == confined:
            return
        self.commit_graph = None
        self.krylov = None
        if self.flexible is not None:
            self.flexible.invalidate_graphs()
        self.confined = confined
        if confined:
            # Only q changes with head. Both endpoints share the same C
            # and dQ/dh_left. Never write into these bindings during a trial.
            self.c = self.trial_c = self.dl = self.trial_dl = self.c0
            self.trial_dr = self.dr
        else:
            for name in ('c', 'trial_c', 'dl', 'trial_dl', 'trial_dr'):
                setattr(self, name, wp.zeros_like(self.c0))

    def _refresh_component_layout(self, *, conductance):
        """Refresh restraint components when the set of wet faces changes."""
        if self._component_layout_static:
            return
        if wp.get_device(ident=self.device).is_cuda:
            if self.device_components is None:
                from .npf662_connectivity import DeviceHydraulicComponents

                self.device_components = DeviceHydraulicComponents(count=self.n, device=self.device)
            self.connectivity_scalar_readbacks += 1
            rebuilt = self.device_components.refresh(conductance=conductance, right=self.right,
                mask=self.component_face_mask, free=self.free, fixed=self.fixed,
                labels=self.component_labels, weights=self.component_weight)
            self.connectivity_label_rebuilds += int(rebuilt)
            return
        self.component_connectivity_changed.zero_()
        wp.launch(kernel=kernels.detect_connectivity_change, dim=(self.n, 3),
            inputs=[conductance, self.right, self.component_face_mask,
                    self.component_connectivity_changed], device=self.device)
        if self.component_connectivity_changed.numpy()[0] == 0:
            return
        current = np.asarray(conductance.numpy(), dtype=np.float64).reshape((self.n, 3))
        left = np.broadcast_to(
            np.arange(self.n, dtype=np.int64)[:, None], (self.n, 3)).ravel()
        unused_anchor, labels, weights = npf_ghb_component_anchor(
            conductance=None,
            active=self.active_snapshot,
            fixed=self.fixed_snapshot,
            left=left,
            right=self._right_host.ravel(),
            face_conductance=current.ravel(),
            return_layout=True,
        )
        self.component_labels.assign(labels.ravel())
        self.component_weight.assign(weights.ravel())
        self.connectivity_label_rebuilds += 1

    def select_krylov(self,*,method,krylov_budget):
        """Own only the selected basis; share all hydraulic/operator buffers."""
        if self.closed:raise RuntimeError('NPF workspace is closed')
        if method not in ('gmres','fgmres'):raise ValueError('Krylov method must be gmres or fgmres')
        if method=='fgmres':
            self.krylov=None  # Also releases its captured graphs and bound operators.
            reused=self.flexible is not None
            if not reused:
                from .npf662_fgmres import RestartedFGMRES3D
                self.flexible=RestartedFGMRES3D(
                    workspace=self, restart=self.restart, iteration_capacity=krylov_budget)
        else:
            if self.flexible is not None:self.flexible.close()
            self.flexible=None
            reused=self.krylov is not None
            if not reused:
                operator=LinearOperator(shape=(self.n,self.n),dtype=wp.float64,device=wp.get_device(ident=self.device),matvec=self.matvec)
                preconditioner=LinearOperator(shape=(self.n,self.n),dtype=wp.float64,device=wp.get_device(ident=self.device),matvec=self.precondition)
                self.krylov=TerrainGMRES3D(A=operator,b=self.rhs,x=self.delta,M=preconditioner,restart=self.restart,
                    maxiter=max(krylov_budget,1),tol=0.,atol=1e-12,check_every=self.restart)
        return reused

    def compatible(self,*,model,case,restart):
        has_drn = case.drn_conductance is not None or case.drn_entries is not None
        has_riv = case.riv_conductance is not None or case.riv_entries is not None
        same_resident = (getattr(self, '_resident_session', None) is model._session
                         and getattr(case, '_resident_session', None) is model._session)
        return not self.closed and self.device==model.device and self.shape==case.active.shape and self.restart==restart \
            and self.has_drn == has_drn and self.has_riv == has_riv \
            and self.has_reducing_wel == (case.reducing_wel_entries is not None) \
            and self.has_evt == (case.evt_entries is not None) and self.has_sfr == bool(case.sfr_packages) \
            and (same_resident or (np.array_equal(self.active_snapshot,case.active)
                                  and np.array_equal(self.fixed_snapshot,case.fixed)))

    def load(self,*,model,case,reference=None,initial_head_device=None):
        # Loading a step can fail after overwriting part of a borrowed operator.
        self.accepted_step = None
        self._accepted_static_fields = None
        self.anchored_head_tolerance_m = getattr(case, '_anchored_cell_head_tolerance_m', None) or 1.e-6
        native = getattr(reference, 'device_storage_state', False)
        static_reused = native and getattr(self, '_native_state', None) is reference
        session = model._session
        resident = native and getattr(case, '_resident_session', None) is session
        revisions = (getattr(self, '_resident_revisions', {})
                     if static_reused and resident else {})
        conductance, boundary_head = case.ghb_conductance, case.ghb_head
        if not resident:
            conductance, boundary_head = validate_ghb_fields(conductance=conductance,
                head=boundary_head, active=case.active, fixed=case.fixed)
        if self.has_drn_riv and revisions.get('drn_riv') != session.drn_riv_revision:
            self._load_boundary_entries(case=case)
        if self.has_reducing_wel:
            self._load_well_entries(entries=case.reducing_wel_entries,
                                    revision=model._session.reducing_wel_revision)
        if self.has_evt:
            self._load_evt_entries(entries=case.evt_entries, revision=model._session.evt_revision)
        if self.has_sfr:
            self._load_sfr_packages(case=case)
        anchor_revision = (resident, session.ghb_revision if resident else session.operator_revision)
        if self.anchor_revision != anchor_revision:
            anchors = npf_ghb_component_anchor(conductance=conductance, active=case.active, fixed=case.fixed)
            self.component_anchor = (None if anchors is None else
                wp.array(data=anchors.ravel(), dtype=wp.float64, device=self.device))
            self.anchor_revision = anchor_revision
        if conductance is not None and self.ghb_conductance is None:
            for name in ('ghb_conductance', 'ghb_head', 'ghb_operator', 'trial_ghb_operator'):
                setattr(self, name, wp.zeros(shape=self.n, dtype=wp.float64, device=self.device))
            self.ghb_totals = wp.zeros(shape=2, dtype=wp.float64, device=self.device)
            # Existing captured matvec/commit graphs reference the old diagonal.
            self.krylov = None
            if self.flexible is not None:self.flexible.close()
            self.flexible = None
            self.commit_graph = None
            self.commit_graph_failed = False
        if self.ghb_conductance is not None and revisions.get('ghb') != session.ghb_revision:
            if conductance is None:
                self.ghb_conductance.zero_();self.ghb_head.zero_()
            else:
                self.ghb_conductance.assign(conductance.ravel())
                self.ghb_head.assign(boundary_head.ravel())
        if revisions.get('source') != session.source_revision:
            if case.source_gross is None:
                self.source_gross = None
            else:
                gross = np.asarray(case.source_gross, dtype=np.float64)
                if gross.shape != self.shape or not np.all(np.isfinite(gross)) or np.any(gross < np.abs(case.source)):
                    raise ValueError('Invalid gross physical source')
                if self.source_gross is None:
                    self.source_gross = wp.array(gross.ravel(), dtype=wp.float64, device=self.device)
                else:
                    self.source_gross.assign(gross.ravel())
            self.source.assign(case.source.ravel())
            self.gross_source_adjustment = None
        prescribed_changed = (revisions.get('prescribed') != session.prescribed_revision if resident
                              else not static_reused or not np.array_equal(self._prescribed_snapshot, case.values))
        if prescribed_changed:
            self.prescribed.assign(case.values.ravel())
            self._prescribed_snapshot = case.values.copy() if native and not resident else None
        if not static_reused:
            self.free.assign(((case.active!=0)&(case.fixed==0)).astype(np.int32).ravel())
            self.fixed.assign(case.fixed.astype(np.int32).ravel())
            self.bottom.assign(np.asarray(case.bottoms).ravel())
            self.thickness.assign(np.asarray(case.thicknesses).ravel())
        types_changed = (revisions.get('types') != reference.cell_type_revision if resident
                         else not static_reused or not np.array_equal(self._types_snapshot, case.cell_type))
        if types_changed:
            # Keep the host representation for checkpoint compatibility. A
            # scalar type need not be expanded into another full DIS buffer.
            self.derivative_types = np.asarray(case.cell_type)
            self.types.assign(case.cell_types.astype(np.int32).ravel())
            self._types_snapshot = np.asarray(case.cell_type).copy() if not resident else None
        if self.confined is None or types_changed or revisions.get('faces') != session.face_revision:
            barriers = getattr(case, 'hfb_entries', None) or ()
            self._bind_faces(confined=not np.any(case.cell_types != 0))
            static_connectivity = self.confined and all(
                characteristic != 0. for first, second, characteristic in barriers)
            if static_connectivity and self._component_layout_static is not True:
                self.component_labels.assign(self._static_component_labels)
                self.component_weight.assign(self._static_component_weights)
            elif not static_connectivity and self._component_layout_static is not False:
                self.component_face_mask.fill_(-1)
            self._component_layout_static = static_connectivity
        if initial_head_device is None:
            self.head.assign(np.where(case.active,np.where(case.fixed,case.values,case.initial),0.).ravel())
        else:
            wp.launch(kernel=kernels.load_resident_heads, dim=self.n, device=self.device,
                      inputs=[initial_head_device, self.prescribed, self.free, self.fixed], outputs=[self.head])
        # Production C0 comes from the Cartesian session, not the CPU oracle.
        faces=model._session.faces
        self.faces_changed = (revisions.get('faces') != session.face_revision if resident
            else not static_reused or any(not np.array_equal(old, new)
                for old, new in zip(self._faces_snapshot, faces)))
        if self.faces_changed:
            self.c0.assign(np.stack([faces[0].ravel(),faces[2].ravel(),faces[4].ravel()],axis=1))
            self.principal.assign(sum(faces).ravel())
            self._faces_snapshot = tuple(face.copy() for face in faces) if native and not resident else None
        if self.confined and (self.faces_changed or types_changed):
            wp.launch(kernel=kernels.confined_right_derivative, dim=self.n, device=self.device,
                      inputs=[self.c0, self.dr])
        self._resident_session = session if resident else None
        self._resident_revisions = (dict(source=session.source_revision, faces=session.face_revision,
            prescribed=session.prescribed_revision, ghb=session.ghb_revision,
            drn_riv=session.drn_riv_revision, types=reference.cell_type_revision) if resident else {})
        self._native_state = reference if native else None
        self.transient = native or (reference is not None and hasattr(reference, 'previous'))
        same_resident_head = (native and initial_head_device is not None
                              and reference.previous_device is initial_head_device)
        self.storage_factor=0.
        if self.transient:
            if same_resident_head:
                wp.copy(dest=self.storage_previous, src=self.head)
            elif native and reference.previous_device is not None:
                wp.launch(kernel=kernels.load_resident_heads, dim=self.n, device=self.device,
                          inputs=[reference.previous_device, self.prescribed, self.free, self.fixed],
                          outputs=[self.storage_previous])
            else:
                self.storage_previous.assign(reference.previous.ravel())
            variable_area = np.ndim(case.dx) or np.ndim(case.dy)
            if not static_reused or self._storage_revision != reference.storage_revision:
                # Fold area into the resident storage fields once per revision.
                # No geometry fetch or per-Newton-step area raster on device.
                area = cell_area(case.dx, case.dy, self.shape)
                for name in ('ss', 'sy'):
                    scalar = getattr(reference, name+'_scalar', None)
                    buffer = getattr(self, 'storage_'+name)
                    if variable_area and scalar != 0.:
                        buffer.assign((getattr(reference, name) * area).ravel())
                    elif scalar is None:
                        buffer.assign(getattr(reference, name).ravel())
                    else:
                        buffer.fill_(scalar)
                self._storage_revision = reference.storage_revision if native else None
            self.storage_factor = (1. if variable_area else case.dx*case.dy)/reference.dt
            if native:
                wp.launch(kernel=kernels.storage_terms,dim=self.active_rows.size or self.n,
                    inputs=[self.storage_previous,self.storage_previous,self.bottom,self.thickness,
                        self.types,self.storage_ss,self.storage_sy,self.free,self.storage_rate,
                        self.previous_storage_tangent,self.storage_factor,self.active_rows],device=self.device)
                reference.preconditioner_storage_device = self.previous_storage_tangent
            else:
                self.previous_storage_tangent.assign(reference.preconditioner_storage.ravel())
        else:
            for name in ('storage_rate','storage_tangent','trial_storage_rate','trial_storage_tangent'):
                getattr(self,name).zero_()
            self.previous_storage_tangent.zero_()
            # Steady solves test boundary activation at the initial guess.
            wp.copy(dest=self.storage_previous, src=self.head)
        # Storage always uses the physical previous state. Boundary restraint
        # follows the initial active set, including a threshold recovery seed.
        self.refresh_previous_operator(activation_head=None if same_resident_head else self.head)
        self.maximum.zero_()
        wp.launch(kernel=kernels.previous_storage_scale,dim=self.n,
            inputs=[self.principal,self.previous_operator_tangent,self.scale,self.maximum],device=self.device)
        if native and self.maximum.numpy()[0] != 0.:
            raise ValueError('Invalid device previous-state storage tangent')
        self.jv_counter.zero_();self.preconditioner_counter.zero_();self.residual_evaluations=0;self.candidate_evaluations=0
        self.connectivity_scalar_readbacks=0;self.connectivity_full_grid_readbacks=0;self.connectivity_label_rebuilds=0

    def _load_boundary_entries(self, *, case):
        """Rebuild owned CSR entry arrays from the case boundary inputs.

        Dense single-entry fields and sparse entry lists reduce to the same
        CSR representation, so one kernel family evaluates both and dense
        models keep bit-identical single-entry physics.

        :param case: Validated NPF case with current boundary inputs.
        :return: None.
        """
        from DARCY_WARP_PACKAGE.physics.drn_riv_3d import (csr_from_boundary_field,
            validate_drn_fields, validate_riv_fields)
        drn_c, drn_e = validate_drn_fields(conductance=case.drn_conductance,
            elevation=case.drn_elevation, mask=case.drn_mask, active=case.active, fixed=case.fixed)
        riv_c, riv_s, riv_b = validate_riv_fields(conductance=case.riv_conductance,
            stage=case.riv_stage, bottom=case.riv_bottom, mask=case.riv_mask,
            active=case.active, fixed=case.fixed)
        drn_list = (case.drn_entries
            if case.drn_entries is not None
            else (csr_from_boundary_field(conductance=drn_c, levels=[drn_e], shape=self.shape)
                if drn_c is not None else None))
        riv_list = (case.riv_entries
            if case.riv_entries is not None
            else (csr_from_boundary_field(conductance=riv_c, levels=[riv_s, riv_b], shape=self.shape)
                if riv_c is not None else None))
        self._assign_entry_package(package_list=drn_list, offsets_name='drn_offsets',
            conductance_name='drn_entry_c', level_names=('drn_entry_elev',),
            levels=(None if drn_list is None else drn_list.first_level,),
            rate_name='drn_entry_rate')
        self._assign_entry_package(package_list=riv_list, offsets_name='riv_offsets',
            conductance_name='riv_entry_c', level_names=('riv_entry_stage', 'riv_entry_bottom'),
            levels=(None if riv_list is None else riv_list.second_level,
                    None if riv_list is None else riv_list.third_level),
            rate_name='riv_entry_rate')
        cells = [entries.flat_cells for entries in (drn_list, riv_list) if entries is not None]
        rows = np.unique(np.concatenate(cells)) if cells else np.empty(0, dtype=np.int32)
        self.boundary_budget_rows = wp.array(data=rows.astype(np.int32, copy=False),
                                             dtype=wp.int32, device=self.device)
        self.drn_rate.zero_()
        self.riv_rate.zero_()

    def _load_well_entries(self, *, entries, revision):
        """Update reusable device buffers when the well schedule changes.

        :param entries: Validated reducing wells in cell CSR order.
        :param revision: Session revision of the reducing WEL inputs.
        """
        if getattr(self, '_well_revision', None) == revision:
            return
        self.well_offsets = self._load_entry_offsets(name='well', buffer=self.well_offsets,
                                                    offsets=entries.offsets, cells=entries.flat_cells)
        records = np.column_stack((entries.conductance, entries.second_level, entries.third_level))
        cells = entries.flat_cells.astype(np.int32)
        if len(entries) == len(self.well_entries):
            self.well_cells.assign(cells)
            self.well_entries.assign(records)
        else:
            self.well_cells = wp.array(data=cells, dtype=wp.int32, device=self.device)
            self.well_entries = wp.array(data=records, dtype=wp.vec3d, device=self.device)
            self.reducing_wel_entry_rate = wp.empty(shape=len(entries), dtype=wp.float64, device=self.device)
        self._well_revision = revision

    def _load_evt_entries(self, *, entries, revision):
        """Transfer changed EVT schedules into reusable device buffers.

        :param entries: Validated EVT entries and segmented-curve arrays.
        :param revision: Session revision for EVT.
        """
        if getattr(self, '_evt_revision', None) == revision:
            return
        self.evt.cell_offsets = self._load_entry_offsets(name='evt', buffer=self.evt.cell_offsets,
                                                        offsets=entries.offsets, cells=entries.cells)
        for name, values, dtype in (('parameters', entries.parameters, wp.vec4d),
                                    ('knot_offsets', entries.knot_offsets, wp.int32),
                                    ('knots', entries.knots, wp.vec2d)):
            current = getattr(self.evt, name)
            if len(current) == len(values):
                if len(values):
                    current.assign(values)
            else:
                setattr(self.evt, name, wp.array(data=values, dtype=dtype, device=self.device))
        cells = entries.cells.astype(np.int32)
        if self.evt_cells is None or len(self.evt_cells) != len(entries):
            self.evt_cells = wp.array(data=cells, dtype=wp.int32, device=self.device)
            self.evt_entry_rate = wp.empty(shape=len(entries), dtype=wp.float64, device=self.device)
        else:
            self.evt_cells.assign(cells)
        self._evt_revision = revision

    def _load_entry_offsets(self, *, name, buffer, offsets, cells):
        """Keep the grid-sized CSR index on device when its ordered cells are unchanged.

        :param name: Workspace identity of the package index.
        :param buffer: Current device CSR offsets.
        :param offsets: Validated offsets, or None when no entries are installed.
        :param cells: Ordered flat owning cells determining these offsets.
        :return: The current device offsets.
        """
        previous = self._entry_offset_cells.get(name)
        if offsets is None:
            if previous is not None:
                buffer.zero_()
                del self._entry_offset_cells[name]
        elif previous is None or not np.array_equal(previous, cells):
            values = np.asarray(offsets, dtype=np.int32)
            if len(buffer) == len(values):
                buffer.assign(values)
            else:
                buffer = wp.array(data=values, dtype=wp.int32, device=self.device)
            self._entry_offset_cells[name] = cells.copy()
        return buffer

    def _assign_entry_package(self, *, package_list, offsets_name, conductance_name,
                              level_names, levels, rate_name):
        """Rewrite one package's CSR device arrays in place or reallocate.

        The per-entry discharge output buffer is resized with the entry list so
        kernel writes never exceed the allocated storage.

        :param package_list: Owned :class:`BoundaryEntryList`, or None to clear.
        :param offsets_name: Workspace attribute holding the offsets array.
        :param conductance_name: Workspace attribute holding entry conductances.
        :param level_names: Workspace attributes holding entry levels.
        :param levels: Tuple of authoritative per-entry level arrays.
        :param rate_name: Workspace attribute holding per-entry discharge rates.
        :return: None.
        """
        offsets = self._load_entry_offsets(name=offsets_name, buffer=getattr(self, offsets_name),
                                          offsets=None if package_list is None else package_list.offsets,
                                          cells=None if package_list is None else package_list.flat_cells)
        setattr(self, offsets_name, offsets)
        size = 0 if package_list is None else len(package_list)
        rate = getattr(self, rate_name)
        if rate.shape[0] != size:
            setattr(self, rate_name, wp.zeros(shape=size, dtype=wp.float64, device=self.device))
        names = (conductance_name, *level_names)
        for index, name in enumerate(names):
            if package_list is None:
                value = np.zeros(0, dtype=np.float64)
            elif index == 0:
                value = np.ascontiguousarray(package_list.conductance, dtype=np.float64)
            else:
                source = levels[index - 1]
                value = (np.zeros(len(package_list), dtype=np.float64) if source is None
                         else np.ascontiguousarray(source, dtype=np.float64))
            array = getattr(self, name)
            if array.shape[0] == value.shape[0]:
                if value.shape[0]:
                    array.assign(value)
            else:
                setattr(self, name, wp.array(data=value, dtype=wp.float64, device=self.device))

    @property
    def operator_tangent(self):
        if self.has_head_dependent_boundary:
            return self.boundary_operator
        return self.storage_tangent if self.ghb_conductance is None else self.ghb_operator

    @property
    def previous_operator_tangent(self):
        """Combined previous-state restraint diagonal for approximate solves."""
        if self.transient or self.ghb_conductance is not None or self.has_head_dependent_boundary:
            return self.previous_ghb_operator
        return self.previous_storage_tangent

    @property
    def linear_operator_tangent(self):
        """Return the tangent used only for a numerical correction."""
        return self.operator_tangent if self.linear_diagonal is None else self.linear_diagonal

    def set_linear_shift(self, *, value, typical_scale=0., conductance_scale=None):
        """Refresh the correction diagonal without changing physical state.

        :param value: Nonnegative diagonal shift in conductance units.
        :param typical_scale: Median saturated principal diagonal for the
            spatial correction shift. Zero selects a uniform shift.
        """
        if self.linear_diagonal is None:
            if value == 0.:
                return
            self.linear_diagonal = wp.empty_like(self.operator_tangent)
            self.krylov = None
            if self.flexible is not None:
                self.flexible.invalidate_graphs()
        weights = self.scale if conductance_scale is None else conductance_scale
        wp.launch(kernel=kernels.shift_linear_diagonal, dim=self.n,
                  inputs=[self.operator_tangent, weights, value, typical_scale,
                          self.linear_diagonal], device=self.device)

    def _load_sfr_layout(self, *, case):
        """Share one exchange slot per connected cell across all packages.

        Routing gathers heads by grid index. The audit separately reduces
        reach rates using the sorted owning cells, independent of the device
        lookup used by Newton assembly. Workspace masks are fixed.
        """
        networks = tuple(package.network for package in case.sfr_packages)
        if networks == self._sfr_networks:
            return
        mappings = tuple(network.groundwater_mapping(active=case.active, fixed=case.fixed)
                         for network in networks)
        owners = np.unique(np.concatenate(mappings))
        owners = owners[owners >= 0]
        count = self.n
        slots = np.empty(0, dtype=np.int32)
        audit_maps = ()
        if 2 * owners.size < self.n:
            count = owners.size
            if count:
                slots = np.full(self.n, -1, dtype=np.int32)
                slots[owners] = np.arange(count, dtype=np.int32)
                audit_maps = tuple(wp.array(np.where(mapping < 0, -1, np.searchsorted(owners, mapping)),
                                            dtype=wp.int32, device=self.device) for mapping in mappings)
        self.sfr_slots = wp.array(slots, dtype=wp.int32, device=self.device)
        self.sfr_cells = wp.zeros(shape=count, dtype=wp.vec4d, device=self.device)
        self.trial_sfr_cells = wp.empty_like(self.sfr_cells)
        self.sfr_audit_cells = None
        self._sfr_networks = networks
        self._sfr_mappings = mappings
        self._sfr_audit_mappings = audit_maps

    def _load_sfr_packages(self, *, case):
        """Keep device geometry resident across forcing updates.

        :param case: Current model grid, boundary masks and SFR packages.
        :return: None.
        :raises ValueError: If a reach maps outside the groundwater grid.
        """
        from DARCY_WARP_PACKAGE.physics.sfr_kernels import SFRRouter

        self.sfr_activation_routed = False
        self._load_sfr_layout(case=case)
        routers = []
        cached = getattr(self, '_sfr_geometry', {})
        current = {}
        for index, package in enumerate(case.sfr_packages):
            network = package.network
            controls = (package.unit_conversion, package.depth_tolerance, package.max_iterations,
                        package.use_graph, package.storage_weight, package.max_picard, package.routing_backend)
            key = (index, network, controls)
            previous, router = cached.get(key, (None, None))
            sections_changed = previous is None or previous.cross_sections != package.cross_sections
            if sections_changed:
                points, offsets = package.packed_sections()
                if router is not None and len(router.sections.points) != len(points):
                    router = None
            if router is None:
                inputs = package.router_inputs(mapping=self._sfr_mappings[index],
                    section_points=points, section_offsets=offsets, edge_weights=package.connection_weights())
                router = SFRRouter(device=self.device, use_graph=package.use_graph, **inputs)
                if package.routing_backend == 'cpu' and router.device.is_cuda:
                    router.enable_host_routing(router=SFRRouter(device='cpu', use_graph=False, **inputs))
            elif previous is not package:
                destinations = (router,) if router.host_router is None else (router, router.host_router)
                surface_changed = any(not np.array_equal(getattr(previous, name), getattr(package, name))
                                      for name in ('rainfall', 'lateral', 'evaporation'))
                surface = package.surface_forcing() if surface_changed else None
                geometry_changed = sections_changed or any(
                    not np.array_equal(getattr(previous, name), getattr(package, name))
                    for name in ('manning_values', 'bed_k_values'))
                geometry = None
                if geometry_changed:
                    geometry = package.hydraulic_geometry()
                updates = tuple(name for name in ('inflow', 'reach_status', 'constant_stage', 'diversion_values')
                                if not np.array_equal(getattr(previous, name), getattr(package, name)))
                # Inactive receivers also change the fraction normaliser.
                weights = None
                if ('reach_status' in updates or
                        not np.array_equal(previous.upstream_fraction, package.upstream_fraction)):
                    weights = package.connection_weights()
                for destination in destinations:
                    if 'inflow' in updates:
                        destination.inflow.assign(package.inflow)
                    if surface is not None:
                        destination.update_surface(forcing=surface)
                    if 'reach_status' in updates:
                        destination.modes.status.assign(package.reach_status)
                    if 'constant_stage' in updates:
                        destination.modes.stage.assign(package.constant_stage)
                    if weights is not None and weights.size:
                        destination.connections.fractions.assign(weights)
                    if sections_changed:
                        if len(points):
                            destination.sections.points.assign(points)
                        destination.sections.offsets.assign(offsets)
                    if geometry is not None:
                        destination.inputs[0].assign(geometry)
                    if 'diversion_values' in updates:
                        destination.connections.diversion_values.assign(package.diversion_values)
            router.host_routing_calls = router.host_endpoint_copies = 0
            router.ordered_calls = router.parallel_calls = 0
            if router.parallel_inlets is not None:
                router.parallel_inlets.fallbacks.zero_()
            router.update_channel(previous=package.previous, timestep=package.timestep)
            routers.append(router)
            current[key] = (package, router)
        self._sfr_geometry = current
        self.sfr_routers = tuple(routers)

    def _route_sfr(self, *, head, trial=False, parallel=False):
        """Recompute network exchange at a groundwater trial or endpoint.

        :param head: Current device-resident groundwater heads.
        :param trial: Write groundwater contributions into the trial buffer.
        :param parallel: Permit parallel inlet prediction with ordered repair on eligible networks.
        :return: None.
        """
        cells = self.trial_sfr_cells if trial else self.sfr_cells
        cells.zero_()
        self.sfr_failed.zero_()
        for router in self.sfr_routers:
            router.parallel_trial = parallel and router.host_router is None
            try:
                router.assemble(head=head, cells=cells, slots=self.sfr_slots, failed=self.sfr_failed)
            finally:
                router.parallel_trial = False

    def check_sfr_endpoint(self, *, absolute, relative):
        """Verify the resident reach endpoint and accepted groundwater exchange.

        :param absolute: Absolute flow tolerance.
        :param relative: Relative flow tolerance.
        :return: Per-package diagnostics and cell exchange agreement.
        """
        from DARCY_WARP_PACKAGE.physics.sfr_kernels import check_assembled_cell_exchange, sum_audited_cell_exchange

        if self.sfr_audit_cells is None:
            self.sfr_audit_cells = wp.empty(self.sfr_cells.size, dtype=wp.vec3d, device=self.device)
            self.sfr_audit_metrics = wp.zeros(2, dtype=wp.float64, device=self.device)
        self.sfr_audit_cells.zero_()
        self.sfr_audit_metrics.zero_()
        for index, router in enumerate(self.sfr_routers):
            router.enqueue_endpoint_check(absolute=absolute, relative=relative)
            if self.sfr_cells.size:
                mapping = self._sfr_audit_mappings[index] if self._sfr_audit_mappings else router.mapping
                wp.launch(kernel=sum_audited_cell_exchange, dim=router.count, device=self.device,
                          inputs=[mapping, router.exchange, self.sfr_audit_cells])
        if self.sfr_cells.size:
            wp.launch(kernel=check_assembled_cell_exchange, dim=self.sfr_cells.size, device=self.device,
                      inputs=[self.sfr_audit_cells, self.sfr_cells, absolute, relative, self.sfr_audit_metrics])
        flag, error = self.sfr_audit_metrics.numpy()
        audits = tuple(router.endpoint_check() for router in self.sfr_routers)
        return audits, bool(flag == 0. and np.isfinite(error)), float(error)

    def _matches_sfr_activation(self, *, head):
        """Check the candidate heads against the preconditioner activation route.

        :param head: Candidate groundwater heads in device solver order.
        :return: Whether all coupled reach heads are unchanged on this timestep.
        """
        if not self.sfr_activation_routed:
            return False
        return self._matches_routed_heads(head=head)

    def _matches_routed_heads(self, *, head):
        """Check whether the current route already corresponds to given heads.

        :param head: Groundwater heads on the routing device.
        :return: Whether all heads used by stream exchange are unchanged.
        """
        from DARCY_WARP_PACKAGE.physics.sfr_kernels import compare_reach_heads

        self.sfr_heads_changed.zero_()
        for router in self.sfr_routers:
            wp.launch(kernel=compare_reach_heads, dim=router.count, device=self.device,
                      inputs=[head, router.mapping, router.head, self.sfr_heads_changed])
        return self.sfr_heads_changed.numpy()[0] == 0

    def refresh_previous_operator(self, *, activation_head=None):
        """Rebuild the previous-state diagonal from storage, GHB, DRN and RIV.

        DRN and RIV derivatives are evaluated at the previous accepted heads so
        boundary-dominated systems never produce a singular preconditioner.
        Changing activation is picked up by every refresh, including each
        accepted step and each rebuilt workspace. A seeded activation head may
        be supplied when the Newton guess crosses a threshold the previous
        state has not yet reached.

        :param activation_head: Optional replacement heads for the branch tests.
        :return: None.
        """
        if self.transient or self.ghb_conductance is not None or self.has_head_dependent_boundary:
            head = self.storage_previous if activation_head is None else activation_head
            activation_tangent = self.previous_storage_tangent
            if self.transient and activation_head is not None:
                # This tangent is an approximate preconditioner coefficient.
                # The physical previous state and previous storage derivative
                # remain untouched. Trial buffers are scratch at refresh time.
                wp.launch(kernel=kernels.storage_terms, dim=self.active_rows.size or self.n,
                    inputs=[head, self.storage_previous, self.bottom, self.thickness,
                        self.types, self.storage_ss, self.storage_sy, self.free,
                        self.trial_storage_rate, self.trial_storage_tangent, self.storage_factor,self.active_rows],
                    device=self.device)
                activation_tangent = self.trial_storage_tangent
            has_ghb = int(self.ghb_conductance is not None)
            if self.has_sfr:
                self._route_sfr(head=head, parallel=True)
                self.sfr_activation_routed = True
            wp.launch(kernel=kernels.previous_restraint_diagonal, dim=self.n,
                inputs=[self.previous_storage_tangent, activation_tangent,
                    self.ghb_conductance if has_ghb else self.zero,
                    self.drn_offsets, self.drn_entry_c, self.drn_entry_elev,
                    self.riv_offsets, self.riv_entry_c, self.riv_entry_stage,
                    self.riv_entry_bottom, self.well_offsets, self.well_entries, self.evt, self.sfr_cells, self.sfr_slots,
                    head, has_ghb, int(self.has_head_dependent_boundary),
                    self.previous_ghb_operator], device=self.device)

    def boundary_budget(self, *, sfr_endpoint_ready=False):
        """Reduce the accepted groundwater boundary rates.

        :param sfr_endpoint_ready: Whether the shared routing scratch holds the final heads.
        :return: Gross and net boundary exchange rates.
        """
        result = dict(ghb_inflow=0.,ghb_outflow=0.,ghb_net=0.,
                      drn_inflow=0.,drn_outflow=0.,drn_net=0.,
                      riv_inflow=0.,riv_outflow=0.,riv_net=0.)
        if self.ghb_conductance is not None:
            self.ghb_totals.zero_()
            wp.launch(kernel=kernels.ghb_budget,dim=self.n,
                inputs=[self.head,self.ghb_conductance,self.ghb_head,self.ghb_totals],device=self.device)
            inflow,outflow=self.ghb_totals.numpy()
            result.update(ghb_inflow=float(inflow),ghb_outflow=float(outflow),ghb_net=float(inflow-outflow))
        if self.has_drn_riv and self.boundary_budget_rows.size:
            self.package_totals.zero_()
            wp.launch(kernel=kernels.drn_riv_budget,dim=self.boundary_budget_rows.size,inputs=[self.head,
                self.drn_offsets,self.drn_entry_c,self.drn_entry_elev,
                self.riv_offsets,self.riv_entry_c,self.riv_entry_stage,self.riv_entry_bottom,
                self.drn_entry_rate,self.riv_entry_rate,
                self.drn_rate,self.riv_rate,self.package_totals,self.boundary_budget_rows],device=self.device)
            drn_in,drn_out,riv_in,riv_out=self.package_totals.numpy()
            result.update(drn_inflow=float(drn_in),drn_outflow=float(drn_out),drn_net=float(drn_in-drn_out),
                          riv_inflow=float(riv_in),riv_outflow=float(riv_out),riv_net=float(riv_in-riv_out))
        if self.has_reducing_wel:
            self.well_totals.zero_()
            wp.launch(kernel=kernels.reducing_wel_budget, dim=len(self.well_entries),
                inputs=[self.head, self.well_cells, self.well_entries, self.reducing_wel_entry_rate, self.well_totals],
                device=self.device)
            requested, realised = self.well_totals.numpy()
            result.update(reducing_wel_requested_outflow=float(requested), reducing_wel_outflow=float(realised))
        if self.has_evt:
            self.evt_totals.zero_()
            wp.launch(kernel=kernels.evt_budget, dim=len(self.evt_cells),
                inputs=[self.head, self.evt_cells, self.evt, self.evt_entry_rate, self.evt_totals],
                device=self.device)
            inflow, outflow = self.evt_totals.numpy()
            result.update(evt_inflow=float(inflow), evt_outflow=float(outflow))
        if self.has_sfr:
            from DARCY_WARP_PACKAGE.physics.sfr_kernels import sum_exchange

            fresh = sfr_endpoint_ready or self._matches_routed_heads(head=self.head)
            self.sfr_totals.zero_()
            for router in self.sfr_routers:
                if not fresh or not router.last_route_ordered:
                    router.evaluate(head=self.head)
                wp.launch(kernel=sum_exchange, dim=router.count, device=self.device,
                          inputs=[router.exchange, self.sfr_totals])
            inflow, outflow = self.sfr_totals.numpy()
            result.update(sfr_inflow=float(inflow), sfr_outflow=float(outflow))
        return result

    def _sfr_endpoint(self, *, case):
        """Read routed production arrays after evaluating the accepted candidate.

        :param case: Groundwater geometry and current SFR packages.
        :return: Stream budgets in package and reach order.
        """
        return tuple(router.read_result(package=package, head_shape=self.shape)
                     for router, package in zip(self.sfr_routers, case.sfr_packages, strict=True))

    def chd_budget(self):
        totals = wp.zeros(shape=2, dtype=wp.float64, device=self.device)
        wp.launch(kernel=kernels.chd_budget, dim=self.n,
                  inputs=[self.fixed, self.source, self.left, self.right, self.q, totals], device=self.device)
        inflow, outflow = totals.numpy()
        return dict(chd_inflow=float(inflow), chd_outflow=float(outflow))

    def evaluate(self,*,trial,linearize=False,search_current=None,ordered=False):
        """Assemble the physical equation at the current or proposed head.

        :param trial: Evaluate the trial head and keep accepted buffers intact.
        :param linearize: Compute derivatives for the selected head.
        :param search_current: Accepted residual scales for the trial merit.
        :param ordered: Require an ordered physical stream sweep for endpoint certification.
        :return: Physical and scaled residual metrics.
        """
        head=self.trial if trial else self.head
        q=self.trial_q if trial else self.q;c=self.trial_c if trial else self.c
        r=self.trial_residual if trial else self.residual;rhs=self.trial_rhs if trial else self.rhs
        storage=self.trial_storage_rate if trial else self.storage_rate
        tangent=self.trial_storage_tangent if trial else self.storage_tangent
        cache_trial=trial and self.reuse_trial_state
        dl=self.trial_dl if cache_trial else self.dl
        dr=self.trial_dr if cache_trial else self.dr
        if self.transient:
            wp.launch(kernel=kernels.storage_terms,dim=self.active_rows.size or self.n,
                inputs=[head,self.storage_previous,self.bottom,self.thickness,self.types,
                        self.storage_ss,self.storage_sy,self.free,storage,tangent,
                        self.storage_factor,self.active_rows],device=self.device)
        if self.ghb_conductance is not None and not self.has_head_dependent_boundary:
            wp.launch(kernel=kernels.ghb_diagonal,dim=self.n,
                inputs=[tangent,self.ghb_conductance,self.trial_ghb_operator if trial else self.ghb_operator],device=self.device)
        face_row_count = self.active_rows.size or self.n
        if self.confined:
            wp.launch(kernel=kernels.confined_fluxes, dim=face_row_count, device=self.device,
                      inputs=[head, self.right, self.c0, q, self.active_rows])
        else:
            wp.launch(kernel=kernels.physical_faces,dim=face_row_count,inputs=[head,self.bottom,self.types,self.right,
                self.c0,q,c,dl,dr,self.thickness,int(linearize or cache_trial),self.active_rows],device=self.device)
        if not self.cpu:
            self.metric_partials.zero_()
        block_size=self.metric_block_size if (getattr(self,'device_native',False) or
            getattr(self,'device_tiled',False)) else self.n
        tiled = getattr(self,'device_tiled',False)
        row_inputs=[head,self.source,self.free,self.fixed,self.left,self.right,q,c,self.scale,r,rhs,
            self.metric_partials.flatten() if tiled else self.metric_partials,storage,tangent,block_size,
            self.source if self.source_gross is None else self.source_gross,self.physical_tolerance]
        if self.has_sfr:
            if trial or ordered or not self._matches_sfr_activation(head=head):
                self._route_sfr(head=head, trial=trial, parallel=not ordered)
            self.sfr_activation_routed = False
        row_count = self.n
        if self.has_head_dependent_boundary:
            row_kernel = kernels.physical_rows_drn_riv_tiled if tiled else kernels.physical_rows_drn_riv
            row_inputs.extend((
                self.zero if self.ghb_conductance is None else self.ghb_conductance,
                self.zero if self.ghb_head is None else self.ghb_head,
                self.drn_offsets, self.drn_entry_c, self.drn_entry_elev,
                self.riv_offsets, self.riv_entry_c, self.riv_entry_stage, self.riv_entry_bottom,
                self.drn_entry_rate, self.riv_entry_rate,
                self.well_offsets, self.well_entries, self.evt,
                self.trial_sfr_cells if trial else self.sfr_cells, self.sfr_slots,
                self.trial_boundary_throughput if trial else self.boundary_throughput,
                self.trial_boundary_tangent if trial else self.boundary_tangent,
                self.trial_boundary_operator if trial else self.boundary_operator))
            if tiled:
                row_inputs.append(self.active_rows)
                row_count = face_row_count
        else:
            row_kernel=kernels.physical_rows_tiled if tiled else kernels.physical_rows
        if self.ghb_conductance is not None and not self.has_head_dependent_boundary:
            row_kernel=kernels.physical_rows_ghb_tiled if tiled else kernels.physical_rows_ghb
            row_inputs.extend((self.ghb_conductance,self.ghb_head))
        # Preserve the exact FP64 reduction blocks, without CPU atomics.
        span = block_size if self.cpu else 1
        if not tiled:
            row_inputs.append(span)
        wp.launch(kernel=row_kernel,dim=(row_count + span - 1) // span,inputs=row_inputs,
            device=self.device,block_dim=self.metric_block_size)
        metric_count = kernels.PHYSICAL_METRIC_COUNT
        wp.launch(kernel=kernels.combine_metrics_tiled if tiled else kernels.combine_physical_metrics,
            dim=256*metric_count if tiled else metric_count,
            inputs=[self.metric_partials,self.metrics,(row_count+block_size-1)//block_size],device=self.device,block_dim=256)
        if self.has_sfr:
            wp.launch(kernel=kernels.mark_sfr_failure, dim=1, inputs=[self.sfr_failed, self.metrics], device=self.device)
        if search_current is not None:
            wp.launch(kernel=kernels.initial_trial_merit, dim=1, device=self.device,
                      inputs=[self.metrics, max(self.free_count, 1), search_current['physical_rms'],
                              search_current['acceptance_head_residual_rms']])
        self.residual_evaluations+=1
        if trial:self.candidate_evaluations+=1
        m=self.metrics.numpy()
        gross_correction = 0.
        if self.source_gross is not None:
            if self.gross_source_adjustment is None:
                self.source_gross_correction.zero_()
                wp.launch(kernel=kernels.gross_source_correction, dim=self.n,
                    inputs=[self.source, self.source_gross, self.free, self.source_gross_correction], device=self.device)
                self.gross_source_adjustment = float(self.source_gross_correction.numpy()[0])
            gross_correction = self.gross_source_adjustment
        count=max(self.free_count,1)
        result=dict(physical_rms=float(np.sqrt(m[0]/count)),head_residual_rms=float(np.sqrt(m[2]/count)),
            acceptance_head_residual_rms=float(np.sqrt(m[9]/count)),
            relative_cell_imbalance=float(m[1]/max(m[3],np.finfo(float).tiny)),gross_throughput=float(m[3] + gross_correction),
            equation_throughput=float(m[3]),
            residual_l1=float(m[1]),signed_imbalance=float(m[8]),boundary_inflow=float(m[4]),boundary_outflow=float(m[5]),
            scaled_l2=float(np.sqrt(m[7])),finite=bool(m[6]==0 and np.all(np.isfinite(m[[0,1,3,4,5,7,8]]))))
        parallel_trial = not ordered and any(not router.last_route_ordered for router in self.sfr_routers)
        if parallel_trial:
            result['parallel_stream_trial'] = True
        roundoff_candidate = (self.roundoff_acceptance and result['finite'] and
            result['acceptance_head_residual_rms'] <= 1e-12 and
            (result['physical_rms'] <= 1e-12 or result['relative_cell_imbalance'] <= 1e-8))
        if roundoff_candidate or device_accepted(metrics=result, physical_tolerance=self.physical_tolerance,
                                                 relative_tolerance=self.relative_tolerance):
            # Share actual active external derivatives across unprescribed
            # components. An allocated but inactive package supplies no restraint.
            self._refresh_component_layout(conductance=c)
            self.component_sums.zero_()
            wp.launch(kernel=kernels.sum_component_restraint, dim=self.n,
                inputs=[self.component_labels, self.component_weight, tangent,
                    (self.trial_boundary_tangent if trial else self.boundary_tangent)
                    if self.has_head_dependent_boundary else (self.ghb_conductance if self.ghb_conductance is not None else self.zero),
                    self.component_sums], device=self.device)
            wp.launch(kernel=kernels.share_component_restraint, dim=self.n,
                inputs=[self.component_labels, self.component_sums, self.active_component_anchor], device=self.device)
            self.maximum.zero_()
            if self.has_head_dependent_boundary:
                wp.launch(kernel=kernels.check_local_balance_drn_riv, dim=self.n,
                    inputs=[head, self.free, self.fixed,
                        self.source, self.left, self.right, q, c,
                        storage, tangent, r,
                        self.trial_boundary_throughput if trial else self.boundary_throughput,
                        self.trial_boundary_tangent if trial else self.boundary_tangent,
                        self.active_component_anchor,
                        self.physical_tolerance, self.relative_tolerance,
                        self.anchored_head_tolerance_m, self.maximum], device=self.device)
            else:
                wp.launch(kernel=kernels.check_local_balance, dim=self.n,
                    inputs=[head, self.free, self.fixed,
                        self.source, self.left, self.right, q, c,
                            storage, tangent, r, int(self.ghb_conductance is not None),
                            self.ghb_conductance, self.ghb_head, self.active_component_anchor, 1,
                            self.physical_tolerance, self.relative_tolerance,
                            self.anchored_head_tolerance_m, self.maximum], device=self.device)
            result['local_balance_valid'] = bool(self.maximum.numpy()[0] == 0.0)
        if self.roundoff_acceptance:
            result.update(roundoff_mode=True, roundoff_accepted=False, roundoff_bound_ratio_max=None)
            if roundoff_candidate:
                if self.roundoff_partials is None:
                    self.roundoff_partials=wp.zeros(shape=(self.n+255)//256,dtype=wp.float64,device=self.device)
                    self.roundoff_zero=wp.zeros(shape=self.n,dtype=wp.float64,device=self.device)
                self.roundoff_partials.zero_();self.maximum.zero_()
                if self.has_head_dependent_boundary:
                    wp.launch(kernel=kernels.roundoff_rows_drn_riv,dim=self.n,inputs=[head,self.source,r,self.free,
                        self.left,self.right,c,self.roundoff_zero if self.ghb_conductance is None else self.ghb_conductance,
                        self.roundoff_zero if self.ghb_head is None else self.ghb_head,storage,tangent,
                        self.storage_previous,self.previous_storage_tangent,self.types,self.bottom,self.thickness,
                        self.drn_offsets,self.drn_entry_c,self.drn_entry_elev,
                        self.riv_offsets,self.riv_entry_c,self.riv_entry_stage,self.riv_entry_bottom,
                        self.well_offsets,self.well_entries,self.evt,
                        self.roundoff_partials],device=self.device)
                else:
                    wp.launch(kernel=kernels.roundoff_rows,dim=self.n,inputs=[head,self.source,r,self.free,
                        self.left,self.right,c,self.roundoff_zero if self.ghb_conductance is None else self.ghb_conductance,
                        self.roundoff_zero if self.ghb_head is None else self.ghb_head,storage,tangent,
                        self.storage_previous,self.previous_storage_tangent,self.types,self.bottom,self.thickness,
                        self.roundoff_partials],device=self.device)
                wp.launch(kernel=kernels.combine_roundoff,dim=self.roundoff_partials.size,
                    inputs=[self.roundoff_partials,self.maximum],device=self.device)
                ratio=float(self.maximum.numpy()[0])
                result.update(roundoff_bound_ratio_max=ratio,roundoff_accepted=bool(np.isfinite(ratio) and ratio<=1.))
        if parallel_trial and device_accepted(metrics=result, physical_tolerance=self.physical_tolerance,
                                               relative_tolerance=self.relative_tolerance):
            return self.evaluate(trial=trial, linearize=linearize, search_current=search_current, ordered=True)
        if search_current is not None:
            start = kernels.PHYSICAL_METRIC_COUNT
            result['_search'] = tuple(map(float, m[start:start + 3]))
        return result

    def matvec(self,x,y,z,alpha,beta):
        wp.launch(kernel=kernels.jacobian_action,dim=self.n,inputs=[x,y,z,self.free,self.left,self.right,
            self.dl,self.dr,self.c,self.c0,self.scale,self.mode,self.jv_counter,alpha,beta,
            self.linear_operator_tangent,self.active_rows,self.active_rows,False],device=self.device)

    def compact_matvec(self, *, vector, out, rows, slots):
        """Apply the same Jacobian in free-cell order.

        :param vector: FP64 Krylov input in compact order.
        :param out: Output vector in compact order.
        :param rows: Full grid index for each compact row.
        :param slots: Compact index for each free full grid row.
        :return: None.
        """
        wp.launch(kernel=kernels.jacobian_action, dim=rows.size,
            inputs=[vector,out,out,self.free,self.left,self.right,self.dl,self.dr,self.c,self.c0,
                    self.scale,self.mode,self.jv_counter,1.,0.,self.linear_operator_tangent,
                    rows,slots,True], device=self.device)

    def precondition(self,x,y,z,alpha,beta):
        wp.launch(kernel=increment_work, dim=1, inputs=[self.preconditioner_counter, 0], device=self.device)
        wp.launch(kernel=kernels.diagonal_action,dim=self.n,inputs=[x,y,z,self.free,self.left,self.right,
            self.dl,self.dr,self.c,self.c0,self.scale,self.mode,alpha,beta,self.linear_operator_tangent],device=self.device)

    def candidate(self,*,alpha):
        wp.launch(kernel=kernels.candidate_head,dim=self.n,inputs=[self.head,self.delta,self.free,self.trial,
            alpha,self.bottom,self.types,int(self.damp_drying),self.right,self.left,self.c0,self.source],
            device=self.device)
        return self.evaluate(trial=True)

    def first_candidate(self, *, current, correction_limit, sfr_transient):
        """Evaluate the capped first trial and return its metrics with the step length.

        :param current: Accepted residual scales for the dual merit.
        :param correction_limit: Maximum change applied to ordinary wet rows.
        :param sfr_transient: Exclude persistently dry rows from the cap.
        :return: Trial metrics including correction size, step length and merit.
        """
        limits = self.correction_limits if sfr_transient else self.maximum
        limits.zero_()
        if sfr_transient:
            wp.launch(kernel=kernels.correction_limits, dim=self.n, device=self.device,
                      inputs=[self.delta, self.head, self.bottom, self.types, limits])
        else:
            wp.launch(kernel=kernels.correction_max, dim=self.n, device=self.device,
                      inputs=[self.delta, limits])
        wp.launch(kernel=kernels.initial_trial_length, dim=1, device=self.device,
                  inputs=[limits, sfr_transient, correction_limit, self.metrics])
        wp.launch(kernel=kernels.capped_candidate_head, dim=self.n, device=self.device,
            inputs=[self.head,self.delta,self.free,self.trial,self.metrics,self.bottom,self.types,
                    int(self.damp_drying),self.right,self.left,self.c0,self.source])
        return self.evaluate(trial=True,search_current=current)

    def _adverse_transition_trial(self, *, current, trial, physical_tolerance, relative_tolerance):
        return (not self.transient and trial['finite'] and trial['physical_rms'] > current['physical_rms']
                and not device_accepted(metrics=trial, physical_tolerance=physical_tolerance,
                                        relative_tolerance=relative_tolerance))

    def _prepare_transition_buffers(self):
        if self.transition_head is None:
            self.transition_head = wp.empty_like(self.head)
            self.transition_original = wp.empty_like(self.head)
            self.transition_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.transition_count.zero_()

    def _evaluate_transition_trial(self, *, trial):
        if not self.transition_count.numpy()[0]:
            return trial, False
        wp.copy(dest=self.transition_original, src=self.trial)
        wp.copy(dest=self.trial, src=self.transition_head)
        corrected = self.evaluate(trial=True)
        if corrected['finite'] and corrected['physical_rms'] < trial['physical_rms']:
            return corrected, True
        wp.copy(dest=self.trial, src=self.transition_original)
        return self.evaluate(trial=True), False

    def rebalance_drain_trial(self, *, current, trial, physical_tolerance, relative_tolerance):
        """Evaluate a bounded drain-branch correction to an adverse steady trial.

        :param current: Metrics at the accepted heads.
        :param trial: Metrics at the proposed heads.
        :param physical_tolerance: Absolute flow balance allowance.
        :param relative_tolerance: Relative flow balance allowance.
        :return: Trial metrics and whether a correction was retained.
        """
        if (self.drn_entry_c is None or not self.drn_entry_c.shape[0]
                or not self._adverse_transition_trial(current=current, trial=trial,
                    physical_tolerance=physical_tolerance, relative_tolerance=relative_tolerance)):
            return trial, False
        self._prepare_transition_buffers()
        wp.launch(kernel=kernels.rebalance_drain_trial, dim=self.n, device=self.device,
            inputs=[self.head, self.trial, self.residual, self.trial_residual, self.free,
                self.bottom, self.thickness, self.types, self.left, self.right, self.c0, self.source,
                self.zero if self.ghb_conductance is None else self.ghb_conductance,
                self.zero if self.ghb_head is None else self.ghb_head,
                self.drn_offsets, self.drn_entry_c, self.drn_entry_elev,
                self.riv_offsets, self.riv_entry_c, self.riv_entry_stage, self.riv_entry_bottom,
                self.well_offsets, self.well_entries, self.evt,
                max(current['physical_rms'], physical_tolerance),
                self.transition_head, self.transition_count])
        return self._evaluate_transition_trial(trial=trial)

    def rebalance_wetting_trial(self, *, current, trial, physical_tolerance, relative_tolerance):
        """Reduce excessive wetting in a trial by resolving incident face flows.

        :param current: Metrics at the accepted heads.
        :param trial: Metrics at the proposed heads.
        :param physical_tolerance: Absolute flow balance allowance.
        :param relative_tolerance: Relative flow balance allowance.
        :return: Trial metrics and whether a correction was retained.
        """
        if not self._adverse_transition_trial(current=current, trial=trial,
                physical_tolerance=physical_tolerance, relative_tolerance=relative_tolerance):
            return trial, False
        self._prepare_transition_buffers()
        wp.launch(kernel=kernels.rebalance_wetting_trial, dim=self.n, device=self.device,
            inputs=[self.head, self.trial, self.residual, self.trial_residual, self.free,
                self.bottom, self.thickness, self.types, self.left, self.right, self.c0, self.c,
                self.trial_c, self.q, self.trial_q, self.dl, self.dr, self.source,
                self.zero if self.ghb_conductance is None else self.ghb_conductance,
                self.zero if self.ghb_head is None else self.ghb_head,
                self.drn_offsets, self.drn_entry_c, self.drn_entry_elev,
                self.riv_offsets, self.riv_entry_c, self.riv_entry_stage, self.riv_entry_bottom,
                self.well_offsets, self.well_entries, self.evt,
                max(current['physical_rms'], physical_tolerance), self.transition_head, self.transition_count])
        return self._evaluate_transition_trial(trial=trial)

    def rebalance_transition_trial(self, *, current, trial, physical_tolerance, relative_tolerance):
        trial, drain = self.rebalance_drain_trial(current=current, trial=trial,
            physical_tolerance=physical_tolerance, relative_tolerance=relative_tolerance)
        trial, wetting = self.rebalance_wetting_trial(current=current, trial=trial,
            physical_tolerance=physical_tolerance, relative_tolerance=relative_tolerance)
        return trial, drain or wetting

    def dry_projection(self, *, head_tolerance):
        """Try exact dry endpoints for nearly dry, unforced free cells.

        :param head_tolerance: Maximum allowed head displacement.
        """
        wp.launch(kernel=kernels.project_dry_trial, dim=self.n,
                  inputs=[self.head,self.bottom,self.types,self.free,self.source,
                          self.zero if self.ghb_conductance is None else self.ghb_conductance,
                          head_tolerance,self.trial,self.left,self.c0], device=self.device)
        return self.evaluate(trial=True)

    def _enqueue_commit(self):
        for current,trial in (('head','trial'),('q','trial_q'),('c','trial_c'),('dl','trial_dl'),
                ('dr','trial_dr'),('rhs','trial_rhs'),('residual','trial_residual'),
                ('storage_rate','trial_storage_rate'),('storage_tangent','trial_storage_tangent')):
            if getattr(self, current) is not getattr(self, trial):
                wp.copy(dest=getattr(self,current),src=getattr(self,trial))
        if self.ghb_conductance is not None:
            wp.copy(dest=self.ghb_operator,src=self.trial_ghb_operator)
        if self.has_head_dependent_boundary:
            for current, trial in (('boundary_operator','trial_boundary_operator'),
                ('boundary_throughput','trial_boundary_throughput'),('boundary_tangent','trial_boundary_tangent')):
                wp.copy(dest=getattr(self,current),src=getattr(self,trial))

    def accept_trial(self,*,metrics,record_relaxation=True):
        """Commit the evaluated state into stable buffers referenced by graphs.

        :param metrics: Physical checks evaluated on the trial buffers.
        :param record_relaxation: Record a committed displacement in DBD
            history. Temporary recovery probes and checkpoint restores skip it.
        """
        if record_relaxation and self.relaxation is not None:
            self.relaxation.commit(workspace=self)
        if not self.reuse_trial_state:
            wp.copy(dest=self.head,src=self.trial)
            return self.evaluate(trial=False,linearize=True)
        if (wp.get_device(ident=self.device).is_cuda and not self.commit_graph_failed
                and (not getattr(self.multigrid, 'packed', False) or self.multigrid.controls.use_cuda_graph)):
            if self.commit_graph is None:
                try:
                    with wp.ScopedCapture(device=self.device) as capture:
                        self._enqueue_commit()
                    if capture.graph is None:raise RuntimeError('Empty trial commit graph')
                    self.commit_graph=capture.graph
                except Exception:
                    self.commit_graph_failed=True
            if not self.commit_graph_failed:
                wp.capture_launch(graph=self.commit_graph)
            else:self._enqueue_commit()
        else:self._enqueue_commit()
        if self.has_sfr:
            self.sfr_cells, self.trial_sfr_cells = self.trial_sfr_cells, self.sfr_cells
        return metrics

    def final_certificate(self):
        """Check accepted active heads and grounding without reference assembly.

        :return: Reduced head, derivative and grounding diagnostics.
        """
        boundary = self.boundary_tangent if self.has_head_dependent_boundary else self.ghb_conductance
        self.component_sums.zero_()
        wp.launch(kernel=kernels.mark_grounded_components, dim=self.n, device=self.device,
                  inputs=[self.component_labels, self.free, self.fixed, self.storage_tangent,
                          self.zero if boundary is None else boundary, boundary is not None,
                          self.sfr_cells, self.sfr_slots, self.component_sums])
        self.certificate.zero_()
        wp.launch(kernel=kernels.final_storage_certificate,dim=self.n,
            inputs=[self.head,self.prescribed,self.free,self.fixed,self.storage_tangent,self.dl,self.dr,
                    self.component_labels,self.component_sums,self.certificate],device=self.device)
        values=self.certificate.numpy()
        return dict(prescribed_head_error_max_m=float(values[0]),
            all_free_cells_storage_anchored=bool(values[1]==0),
            derivatives_and_storage_finite=bool(values[2]==0 and np.all(np.isfinite(values))),
            ungrounded_free_rows=int(values[3]), invalid_active_heads=int(values[4]), sfr_only_rows=int(values[5]))

    def check_sfr_restraint(self, *, case, head, certificate):
        """Check routed net exchange where SFR is the only apparent restraint.

        :param case: Current physical groundwater and channel equations.
        :param head: Candidate endpoint in structured-grid order.
        :param certificate: Device grounding and head checks to update.
        :return: None.
        :raises SFRConvergenceError: If an exceptional component route fails.
        """
        if not certificate['sfr_only_rows']:
            return
        from DARCY_WARP_PACKAGE.physics.sfr import sfr_routed_restraint

        labels = self.component_labels.numpy()
        candidates = np.flatnonzero(self.component_sums.numpy() == 1.)
        restraint = sfr_routed_restraint(packages=case.sfr_packages, head=head, active=case.active,
            fixed=case.fixed, labels=labels, candidate_labels=candidates, device=self.device)
        floating = restraint.floating
        certificate['sfr_routed_grounded_components'] = len(restraint.restrained)
        certificate['sfr_floating_components'] = len(floating)
        certificate['ungrounded_free_rows'] += int(np.count_nonzero(np.isin(labels[case.active.ravel() != 0], list(floating))))

    def close(self):
        """Break the bound-matvec/Krylov cycle and release owned device buffers."""
        if self.closed:return
        if self.flexible is not None:self.flexible.close()
        if self.multigrid is not None:self.multigrid.close()
        if self.diagonal_flexible is not None:self.diagonal_flexible.close()
        self.flexible=None;self.multigrid=None;self.diagonal_flexible=None
        self.closed=True;self.krylov=None
        self.relaxation = None
        self.transition_head = self.transition_original = self.transition_count = None
        self.commit_graph=None
        self._native_state = self._faces_snapshot = self._types_snapshot = None
        self._resident_session = None
        self.boundary_budget_rows = None
        self.principal = self.previous_storage_tangent = None
        self._accepted_static_fields = None
        self.device_components = None
        self.source_gross = None
        self.well_offsets = self.well_entries = self.well_cells = self.well_totals = None
        self.reducing_wel_entry_rate = None
        self.evt = self.evt_cells = self.evt_entry_rate = self.evt_totals = None
        self.sfr_cells = self.sfr_failed = self.sfr_totals = self._sfr_geometry = None
        self.sfr_slots = self.trial_sfr_cells = self.sfr_audit_cells = self.sfr_audit_metrics = None
        self._sfr_networks = self._sfr_mappings = self._sfr_audit_mappings = ()
        self.sfr_routers = ()
        self.ghb_conductance = self.ghb_head = self.ghb_totals = None
        self.ghb_operator = self.trial_ghb_operator = self.previous_ghb_operator = None
        self.drn_conductance = self.drn_elevation = None
        self.riv_conductance = self.riv_stage = self.riv_bottom = None
        self.drn_rate = self.riv_rate = None
        self.drn_offsets = self.riv_offsets = None
        self.drn_entry_c = self.drn_entry_elev = None
        self.riv_entry_c = self.riv_entry_stage = self.riv_entry_bottom = None
        self.drn_entry_rate = self.riv_entry_rate = None
        self.boundary_operator = self.trial_boundary_operator = None
        self.boundary_throughput = self.trial_boundary_throughput = None
        self.boundary_tangent = self.trial_boundary_tangent = None
        self.package_totals = None
        self.predictor_increment = self.predictor_older_increment = self.predictor_checkpoint = None
        self.roundoff_partials = self.roundoff_zero = None
        self.linear_diagonal = None
        self.component_anchor = None
        self.component_face_mask = self.component_connectivity_changed = None
        for name in ('head','prescribed','trial','source','bottom','thickness','scale','rhs','trial_rhs','residual','trial_residual','delta',
            'c0','q','c','trial_q','trial_c','dl','dr','trial_dl','trial_dr','free','fixed','types','left','right','metrics','maximum','mode','jv_counter','preconditioner_counter',
            'storage_previous','storage_ss','storage_sy','storage_rate','storage_tangent','trial_storage_rate','trial_storage_tangent','certificate','metric_partials'):
            setattr(self,name,None)


def device_accepted(*,metrics,physical_tolerance=1e-12,relative_tolerance=1e-8):
    valid=metrics.get('local_balance_valid', True) and all(np.isfinite(metrics[name]) and metrics[name]>=0. for name in
        ('acceptance_head_residual_rms','physical_rms','relative_cell_imbalance','gross_throughput'))
    if metrics.get('roundoff_mode',False):
        return bool(metrics['finite'] and valid and metrics['acceptance_head_residual_rms']<=1e-12 and
            (metrics['physical_rms']<=1e-12 or metrics['relative_cell_imbalance']<=1e-8) and metrics['roundoff_accepted'])
    return metrics['finite'] and valid and metrics['acceptance_head_residual_rms']<=1e-6 and (
        metrics['physical_rms']<=physical_tolerance or metrics['relative_cell_imbalance']<=relative_tolerance)


def refine_confined_component_datum(*, case, reference, head):
    """Correct the constant mode using the component's external physical balance.

    For confined steady GHB flow, intercell conductances annihilate a uniform
    head shift. Summing external sources and GHB exchange independently avoids
    subtracting large opposing intercell fluxes to determine this weak mode.
    This changes no conductance and introduces no artificial constraint.

    :param case: Solved steady equation with hydraulically confined components.
    :param reference: Independent reference owning the physical connectivity.
    :param head: Current numerical head grid.
    :return: Candidate heads, or None when every component has prescribed heads.
    """
    from math import fsum
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    current_conductance, unused_dl, unused_dr, unused_saturation = reference.face_terms(head=head)
    conducting = current_conductance > 0.
    graph = coo_matrix((np.ones(int(np.sum(conducting))),
        (reference.left[conducting], reference.right[conducting])),
        shape=(case.active.size, case.active.size)).tocsr()
    unused, labels = connected_components(csgraph=graph, directed=False)
    unused_drn, initial_drain, unused_riv, initial_river = reference.boundary_terms(head=head)
    initial_drain_active = initial_drain.diagonal > 0.
    initial_river_active = initial_river.diagonal > 0.
    corrected = None
    active = np.asarray(case.active).ravel() != 0
    fixed = np.asarray(case.fixed).ravel() != 0
    source = np.asarray(case.source).ravel()
    conductance = reference.ghb_conductance.ravel()
    boundary_head = reference.ghb_head.ravel()
    flat = np.asarray(head).ravel()
    for label in np.unique(labels[active]):
        component = (labels == label) & active
        if np.any(fixed[component]) or np.any(case.cell_types.ravel()[component]):
            continue
        if any(np.any(field.ravel()[component] != 0.) for field in
                (initial_drain.discharge, initial_drain.diagonal,
                 initial_river.discharge, initial_river.diagonal)):
            continue
        restraint = fsum(conductance[component])
        if restraint <= 0.:
            continue
        net_source = fsum(source[component])
        boundary_outflow = fsum(conductance[component] * (flat[component] - boundary_head[component]))
        shift = (net_source - boundary_outflow) / restraint
        if not np.isfinite(shift) or shift == 0.:
            continue
        trial = np.array(head, copy=True, order='C')
        trial.ravel()[component] += shift
        trial_conductance, unused_dl, unused_dr, unused_saturation = reference.face_terms(head=trial)
        if not np.array_equal(trial_conductance > 0., conducting):
            continue
        unused_drn, drain, unused_riv, river = reference.boundary_terms(head=trial)
        if (not np.array_equal(drain.diagonal > 0., initial_drain_active)
                or not np.array_equal(river.diagonal > 0., initial_river_active)):
            continue
        if any(np.any(field.ravel()[component] != 0.) for field in
                (drain.discharge, drain.diagonal, river.discharge, river.diagonal)):
            continue
        if corrected is None:
            corrected = np.array(head, copy=True)
        corrected.ravel()[component] += shift
    return corrected


def residual_merit(*,candidate,current):
    """Compare trial flow and head closure on the existing acceptance scales.

    :param candidate: Metrics at the trial heads.
    :param current: Metrics at the accepted heads.
    :return: The squared maximum of the normalised errors.
    """
    if not candidate['finite']:
        return np.inf
    flow = candidate['physical_rms'] / max(current['physical_rms'], 1.e-12)
    current_head = current['acceptance_head_residual_rms']
    head = 0.
    if np.isfinite(current_head):
        head = candidate['acceptance_head_residual_rms'] / max(current_head, 1.e-6)
    return max(flow, head)**2


def search_direction(*,workspace,current,controls,physical_tolerance=1e-12,relative_tolerance=1e-8,
                     polishing=False, sfr_transient=False):
    """Check a Newton direction against the coupled nonlinear residual.

    :param workspace: Accepted state and trial buffers with a linear correction.
    :param current: Physical residual metrics at the accepted iterate.
    :param controls: Newton search and maximum correction controls.
    :param physical_tolerance: Absolute physical convergence tolerance.
    :param relative_tolerance: Relative physical convergence tolerance.
    :param polishing: Require an already physically acceptable trial to improve.
    :param sfr_transient: Use the transient coupled SFR search safeguards
        for dry corrections and crossing between storage or saturation branches.
    :return: Proposed step length, acceptance and physical trial diagnostics.
    """
    if controls.steady_initial_shift > 0. and not workspace.transient:
        wp.launch(kernel=kernels.hold_disconnected_dry_head, dim=workspace.n, device=workspace.device,
                  inputs=[workspace.head, workspace.bottom, workspace.types, workspace.free, workspace.source,
                          workspace.residual, workspace.operator_tangent, workspace.left, workspace.dl,
                          workspace.dr, workspace.delta])
    continuation = controls.steady_initial_shift > 0.
    first_trial = None
    if (isinstance(workspace, NPF662Workspace) and workspace.device_native
            and wp.get_device(ident=workspace.device).is_cuda and not continuation):
        first_trial = workspace.first_candidate(current=current, correction_limit=controls.max_head_change_m,
                                               sfr_transient=sfr_transient)
        maximum, first, first_merit = first_trial.pop('_search')
    elif not sfr_transient:
        workspace.maximum.zero_()
        wp.launch(kernel=kernels.correction_max, dim=workspace.n,
                  inputs=[workspace.delta, workspace.maximum], device=workspace.device)
        maximum = cap_maximum = float(workspace.maximum.numpy()[0])
    else:
        workspace.correction_limits.zero_()
        wp.launch(kernel=kernels.correction_limits, dim=workspace.n,
                  inputs=[workspace.delta, workspace.head, workspace.bottom, workspace.types,
                          workspace.correction_limits], device=workspace.device)
        maximum, cap_maximum = map(float, workspace.correction_limits.numpy())
    if maximum==0. or not np.isfinite(maximum):
        return dict(accepted=False,alpha=0.,mode='zero_or_nonfinite_direction',metrics=current,trials=[],raw_max=maximum)
    if first_trial is None:
        first = controls.max_head_change_m / cap_maximum if cap_maximum > controls.max_head_change_m else 1.
    old=residual_merit(candidate=current,current=current)
    best_flow_alpha = None
    best_flow_rms = current['physical_rms']
    flow_scale = max(best_flow_rms, physical_tolerance)
    rows=[];best=None;best_value=np.inf
    for attempt in range(controls.line_search_steps):
        alpha=first*2.**(-attempt)
        trial = first_trial if attempt == 0 and first_trial is not None else workspace.candidate(alpha=alpha)
        trial_corrected = False
        if continuation:
            trial, trial_corrected = workspace.rebalance_transition_trial(current=current, trial=trial,
                physical_tolerance=physical_tolerance, relative_tolerance=relative_tolerance)
        value = first_merit if attempt == 0 and first_trial is not None else residual_merit(candidate=trial,current=current)
        threshold = old
        if continuation:
            value = (trial['physical_rms']/max(current['physical_rms'],physical_tolerance))**2 if trial['finite'] else np.inf
            threshold = 1. - 1e-4 * alpha
        rows.append(dict(alpha=alpha,merit=value if np.isfinite(value) else None,metrics=trial))
        if value<best_value:best=(alpha,trial);best_value=value
        physically_accepted = device_accepted(metrics=trial, physical_tolerance=physical_tolerance,
                                              relative_tolerance=relative_tolerance)
        descends = value < threshold
        if polishing:
            accepted = physically_accepted and descends
        else:
            accepted = physically_accepted or descends
        if (sfr_transient and not accepted and not polishing and trial['finite']
                and trial['physical_rms'] < .5 * flow_scale
                and trial['relative_cell_imbalance'] < .5 * current['relative_cell_imbalance']):
            return dict(accepted=True, alpha=alpha, mode='transient_physical_descent',
                        metrics=trial, trials=rows, raw_max=maximum)
        if accepted:
            # Across a saturation transition, a change in the hydraulic
            # diagonal can increase the head metric even as flow closes.
            # Prefer a stronger, already tested flow descent over a nearly
            # stationary dual-merit step. Endpoint acceptance is unchanged.
            minimum_progress = 1. - controls.linear_minimum_reduction
            if (sfr_transient and not physically_accepted and best_flow_alpha is not None
                    and value >= minimum_progress * threshold
                    and best_flow_rms < minimum_progress * trial['physical_rms']):
                better = workspace.candidate(alpha=best_flow_alpha)
                if better['finite'] and better['physical_rms'] < current['physical_rms']:
                    return dict(accepted=True, alpha=best_flow_alpha, mode='transient_physical_descent',
                                metrics=better, trials=rows, raw_max=maximum)
                trial = workspace.candidate(alpha=alpha)
            mode = 'physical_descent' if continuation else 'dual_descent'
            if trial_corrected:
                mode = 'physical_descent_after_transition_correction'
            return dict(accepted=True,alpha=alpha,mode=mode,
                        metrics=trial,trials=rows,raw_max=maximum)
        if workspace.transient and not polishing and trial['finite']:
            flow_rms = trial['physical_rms']
            if flow_rms < best_flow_rms and (flow_rms / flow_scale)**2 < 1. - 1.e-4 * alpha:
                best_flow_alpha = alpha
                best_flow_rms = flow_rms
    if best_flow_alpha is not None:
        # A storage or wetting transition can reduce the volume imbalance
        # while changing the diagonal used to express it as a head error.
        # Keep the joint search first. Prefer a measured flow decrease to
        # a bounded increase in the joint merit after that search fails.
        trial = workspace.candidate(alpha=best_flow_alpha)
        if trial['finite'] and trial['physical_rms'] < current['physical_rms']:
            return dict(accepted=True, alpha=best_flow_alpha, mode='transient_physical_descent',
                        metrics=trial, trials=rows, raw_max=maximum)
    if not continuation and best is not None and best_value<=controls.recovery_growth**2*old:
        alpha,unused=best
        trial=workspace.candidate(alpha=alpha)
        return dict(accepted=True,alpha=alpha,mode='bounded_recovery',metrics=trial,trials=rows,raw_max=maximum)
    if continuation and not polishing and getattr(workspace, 'backtracking', None) is not None:
        # MF6 6.6.2 sln_backtracking_xupdate interpolates the already
        # bottom-relaxed displacement. get_backtracking_flag stops before
        # the next reduction would take its maximum below DVCLOSE.
        count, tolerance, reduction, head_limit = workspace.backtracking
        alpha = first
        trial = workspace.candidate(alpha=alpha)
        trial, unused = workspace.rebalance_transition_trial(current=current, trial=trial,
            physical_tolerance=physical_tolerance, relative_tolerance=relative_tolerance)
        for index in range(count + 1):
            factor = 1. if index == 0 else reduction
            workspace.maximum.zero_()
            wp.launch(kernel=kernels.backtrack_head, dim=workspace.n, device=workspace.device,
                      inputs=[workspace.head, workspace.trial, factor, workspace.maximum])
            displacement = float(workspace.maximum.numpy()[0])
            if index:
                alpha *= reduction
                trial = workspace.evaluate(trial=True)
                trial, unused = workspace.rebalance_transition_trial(current=current, trial=trial,
                    physical_tolerance=physical_tolerance, relative_tolerance=relative_tolerance)
            ratio = trial['physical_rms'] / max(current['physical_rms'], physical_tolerance)
            rows.append(dict(alpha=alpha, merit=ratio**2 if np.isfinite(ratio) else None, metrics=trial))
            if displacement == 0.:
                break
            if trial['finite'] and ratio <= tolerance:
                return dict(accepted=True, alpha=alpha, mode='ims_backtracking',
                            metrics=trial, trials=rows, raw_max=maximum)
            # DVCLOSE ends this search. It does not justify accepting an
            # unbalanced trial when the flow test has failed.
            if reduction * displacement < head_limit:
                if trial['finite']:
                    return dict(accepted=False, alpha=alpha, mode='rejected_ims_trial',
                                metrics=trial, trials=rows, raw_max=maximum)
                break
    return dict(accepted=False,alpha=0.,mode='rejected',metrics=current,trials=rows,raw_max=maximum)


def assign_sparse_correction(*, workspace, matrix, residual, cells, host=False):
    """Solve and load the checked sparse correction for the selected rows.

    :param workspace: Accepted workspace owning the device correction buffer.
    :param matrix: Current steady Jacobian, optionally regularised for recovery.
    :param residual: Unmodified physical residual for the selected rows.
    :param cells: Full-grid IDs of the rows in the correction system.
    :param host: Factorize a recovery derivative already assembled on the host.
    :return: Linear diagnostic record. A successful correction is in delta.
    """
    from scipy.sparse.linalg import MatrixRankWarning
    from DARCY_WARP_PACKAGE.validation.npf662_reference import (
        ReferenceLinearControls, solve_reference_correction,
    )
    from .npf662_sparse_cuda import CudaSparseMemoryError, CudaSparseUnavailableError, factor_cuda_correction

    device = wp.get_device(ident=workspace.device)
    use_cuda = device.is_cuda and not host
    backend = 'cudss' if use_cuda else 'scipy_superlu'
    factorize = partial(factor_cuda_correction, device=device) if use_cuda else None
    options = dict(matrix=matrix, rhs=residual, controls=ReferenceLinearControls(), grid_ordering=True)
    fallback_reason = None
    workspace.sparse_recovery_solves += 1
    try:
        try:
            correction, checks = solve_reference_correction(**options, factorize=factorize)
        except (CudaSparseMemoryError, CudaSparseUnavailableError) as error:
            fallback_reason = str(error)
            backend = 'scipy_superlu'
            warn(f'{device}: CUDA sparse recovery is unavailable ({error}). '
                 'Retrying the sparse correction on the CPU with SciPy SuperLU.',
                 RuntimeWarning, stacklevel=2)
            correction, checks = solve_reference_correction(**options)
    except (MatrixRankWarning, MemoryError, RuntimeError, ValueError, np.linalg.LinAlgError) as error:
        checks = dict(linear_accepted=False, stopping=f'{type(error).__name__}: {error}')
    checks['linear_backend'] = backend
    checks['matrix_nonzeros'] = int(matrix.nnz)
    workspace.sparse_recovery_backends[backend] = workspace.sparse_recovery_backends.get(backend, 0) + 1
    if fallback_reason is not None:
        checks['linear_fallback_reason'] = fallback_reason
    if checks['linear_accepted']:
        delta = np.zeros(workspace.n)
        delta[cells] = correction
        workspace.delta.assign(delta)
    return checks


def routed_sfr_jacobian(*, case, head, metrics=None):
    """Differentiate solved stream exchange through upstream network dependencies.

    :param case: Groundwater grid and stream forcing at one physical timestep.
    :param head: Current groundwater heads, including the prescribed values.
    :param metrics: Optional receiver for baseline/perturbation route counts and solved reaches.
    :return: Sparse groundwater-outward SFR derivative for a recovery correction.
    :raises SFRConvergenceError: If a perturbed stream network cannot be routed.
    """
    from scipy.sparse import coo_matrix
    from DARCY_WARP_PACKAGE.physics.sfr_kernels import SFRRouter

    rows, columns, data = [], [], []
    flat_head = head.ravel()
    step = 1.e-4
    for package in case.sfr_packages:
        network = package.network
        owner = network.groundwater_mapping(active=case.active, fixed=case.fixed)
        geometry = package.hydraulic_geometry()
        roots = {}
        for reach in np.flatnonzero((owner >= 0) & (package.reach_status != 0) & (geometry[:, 4] > 0.)):
            roots.setdefault(owner[reach], []).append(reach)
        if not roots:
            continue
        points, offsets = package.packed_sections()
        router = SFRRouter(device='cpu', use_graph=False, **package.router_inputs(mapping=owner,
            section_points=points, section_offsets=offsets, edge_weights=package.connection_weights()))
        router.update_channel(previous=package.previous, timestep=package.timestep)
        reachable = [[] for unused in owner]
        for source, target in zip(network.connection_sources, network.connection_targets, strict=True):
            reachable[source].append(target)
        topological = np.concatenate(network.levels)
        rank = np.empty(len(owner), dtype=np.int32)
        rank[topological] = np.arange(len(owner))
        perturbed_head = router.head.numpy()
        coupled = owner >= 0
        perturbed_head[coupled] = flat_head[owner[coupled]]
        if metrics is not None:
            metrics['network_routing_evaluations'] += 1
            metrics['reach_routing_evaluations'] += len(owner)
        baseline = router.recovery_route(reaches=topological)
        baseline = baseline[rank]
        remaining, diversions = router.connections.remaining.numpy(), router.connections.diversion_rates.numpy()
        previous_remaining, previous_diversions = remaining.copy(), diversions.copy()
        diversion_sources = np.repeat(np.arange(len(owner)), np.diff(network.diversion_offsets))
        touched = np.zeros(len(owner), dtype=bool)
        for column, root_reaches in sorted(roots.items()):
            affected = set(root_reaches)
            pending = root_reaches.copy()
            while pending:
                for target in reachable[pending.pop()]:
                    if target not in affected:
                        pending.append(target)
                        affected.add(target)
            selected = np.asarray(sorted(affected, key=rank.__getitem__), dtype=np.int32)
            perturbed_head[root_reaches] = flat_head[column] + step
            if metrics is not None:
                metrics['network_routing_evaluations'] += 1
                metrics['reach_routing_evaluations'] += len(selected)
            derivative = (router.recovery_route(reaches=selected) - baseline[selected]) / step
            cells = owner[selected]
            changed = (cells >= 0) & (derivative != 0.)
            rows.extend(cells[changed])
            columns.extend(np.full(np.count_nonzero(changed), column, dtype=np.int32))
            data.extend(derivative[changed])
            perturbed_head[root_reaches] = flat_head[column]
            remaining[selected] = previous_remaining[selected]
            touched[selected] = True
            changed_diversions = touched[diversion_sources]
            diversions[changed_diversions] = previous_diversions[changed_diversions]
            touched[selected] = False
    return coo_matrix((data, (rows, columns)), shape=(head.size, head.size)).tocsr()


def steady_sfr_stage_guess(*, case, head):
    """Propose an initial head at the surface-water Manning stage for stiff exchange.

    The proposal follows the steady SFR discharge initialization before
    groundwater leakage. Its acceptance uses the original coupled equations.

    :param case: Current unmodified groundwater and SFR equation inputs.
    :param head: Committed groundwater head before the first nonlinear update.
    :return: Candidate heads with a numerical guess at SFR-connected cells.
    :raises SFRConvergenceError: If the initial Manning depths fail.
    """
    weighted = np.zeros(head.size)
    weights = np.zeros(head.size)
    for package in case.sfr_packages:
        owner = package.network.groundwater_mapping(active=case.active, fixed=case.fixed)
        geometry = package.hydraulic_geometry()
        wettable = (owner >= 0) & (package.reach_status != 0) & (geometry[:, 4] > 0.)
        if not np.any(wettable):
            continue
        initialization = replace(package, bed_k_values=np.zeros(len(owner)))
        stages = initialization.evaluate(head=head, active=case.active, fixed=case.fixed, device='cpu').stage
        geometry = geometry[wettable]
        conductance = geometry[:, 0] * geometry[:, 1] * geometry[:, 4] / geometry[:, 3]
        cells = owner[wettable]
        np.add.at(weighted, cells, conductance * stages[wettable])
        np.add.at(weights, cells, conductance)
    candidate = np.array(head, copy=True, order='C')
    flat = candidate.ravel()
    np.divide(weighted, weights, out=flat, where=weights > 0.)
    return candidate


def stream_recovery_step(*, workspace, reference, case, current, controls,
                         physical_tolerance, relative_tolerance, use_cuda=False):
    """Try a sparse Newton direction that includes the routed SFR derivative.

    :param workspace: Accepted groundwater state and separate trial buffers.
    :param reference: Existing groundwater evaluator for recovery.
    :param case: Current groundwater and stream timestep inputs.
    :param current: Residual metrics at the committed heads.
    :param controls: Unchanged Newton and line search controls.
    :param physical_tolerance: Absolute flow tolerance.
    :param relative_tolerance: Relative flow tolerance.
    :param use_cuda: Permit the optional CUDA sparse factorization.
    :return: Correction and checked production line-search diagnostics.
    """
    started = perf_counter()
    metrics = dict(network_routing_evaluations=0, reach_routing_evaluations=0)
    if hasattr(reference, 'independent'):
        reference = reference.independent()
    head = workspace.head.numpy().reshape(workspace.shape)
    free = reference.free.ravel()
    cells = np.flatnonzero(free)
    try:
        jacobian = reference.jacobian(head=head, include_sfr=False) + routed_sfr_jacobian(
            case=case, head=head, metrics=metrics)
    except SFRConvergenceError as error:
        return dict(linear_accepted=False, stopping=str(error), **metrics,
                    jacobian_seconds=perf_counter() - started, recovery_seconds=perf_counter() - started)
    metrics['jacobian_seconds'] = perf_counter() - started
    residual = workspace.residual.numpy()[free]
    restricted = jacobian[free][:, free].tocsr()
    enabled = restricted.diagonal() > 0.
    if not np.any(enabled) or np.any(residual[~enabled] != 0.):
        return dict(linear_accepted=False, stopping='zero_diagonal', **metrics,
                    recovery_seconds=perf_counter() - started)
    record = assign_sparse_correction(workspace=workspace, matrix=restricted[enabled][:, enabled],
                                      residual=residual[enabled], cells=cells[enabled], host=not use_cuda)
    if record['linear_accepted']:
        # A large displacement entirely below a convertible cell's bottom
        # can otherwise throttle the correction throughout a transient grid.
        # The line search still evaluates every row of the coupled equations.
        search = search_direction(workspace=workspace, current=current, controls=controls,
            physical_tolerance=physical_tolerance, relative_tolerance=relative_tolerance,
            sfr_transient=workspace.transient)
        search['accepted'] &= search['metrics']['physical_rms'] < current['physical_rms']
        record['search'] = search
    record.update(metrics, recovery_seconds=perf_counter() - started)
    return record


def stream_recovery_record(*, recovery):
    """Extract physical acceptance and work counters for one routed correction.

    :param recovery: The checked solver's linear and line-search record.
    :return: Routed correction statistics suitable for the public diagnostics.
    """
    search = recovery.get('search')
    return dict(accepted=bool(search and search['accepted']), **{
        key: recovery.get(key) for key in ('network_routing_evaluations', 'reach_routing_evaluations',
            'jacobian_seconds', 'matrix_nonzeros', 'factorization_seconds', 'recovery_seconds', 'linear_backend')})


def reference_recovery_step(*, workspace, reference, current, controls,
                            physical_tolerance, relative_tolerance):
    """Check a sparse recovery against the physical nonlinear line search.

    :param workspace: Accepted steady state and separate device trial storage.
    :param reference: Existing independent sparse NPF operator.
    :param current: Physical metrics at the accepted heads.
    :param controls: Current Newton correction and search controls.
    :param physical_tolerance: Absolute physical flow tolerance.
    :param relative_tolerance: Relative physical flow tolerance.
    :return: Diagnostic record with a descending candidate in workspace.trial
        when the recorded search succeeds.
    """
    from scipy.sparse import diags

    head = workspace.head.numpy()
    free = reference.free.ravel()
    jacobian = reference.jacobian(head=head.reshape(workspace.shape))[free][:, free].tocsr()
    residual = workspace.residual.numpy()[free]
    enabled = jacobian.diagonal() > 0.
    if not np.any(enabled) or np.any(residual[~enabled] != 0.):
        return dict(linear_accepted=False, stopping='zero_diagonal')
    matrix = jacobian[enabled][:, enabled]
    cells = np.flatnonzero(free)[enabled]
    rhs = residual[enabled]
    record = assign_sparse_correction(workspace=workspace, matrix=matrix, residual=rhs, cells=cells)
    if not record['linear_accepted']:
        return record
    search = search_direction(workspace=workspace, current=current, controls=controls,
        physical_tolerance=physical_tolerance, relative_tolerance=relative_tolerance)
    search = dict(search, accepted=search['accepted']
        and search['metrics']['physical_rms'] < current['physical_rms'])
    record['search'] = search
    if not search['trials']:
        return record
    full_fraction = search['trials'][0]['alpha']
    if search['accepted'] and search['alpha'] >= full_fraction * workspace.backtracking[2]:
        return record

    # Strong damping means the linear direction did not predict the trial
    # fluxes. Infer a local correction restraint from that measured error.
    # The ratio has conductance units and contributes only to the next solve.
    saved_trial = wp.clone(src=workspace.trial) if search['accepted'] else None
    forecast = workspace.candidate(alpha=full_fraction)
    if forecast['finite']:
        displacement = workspace.trial.numpy()[cells] - head[cells]
        actual = workspace.trial_residual.numpy()[cells]
        predicted = rhs - matrix @ displacement
        defect = np.abs(actual - predicted)
        restraint = np.divide(defect, np.abs(displacement), out=np.zeros_like(defect),
                              where=displacement != 0.)
        if np.any(restraint > 0.) and np.all(np.isfinite(restraint)):
            regularised = assign_sparse_correction(workspace=workspace,
                matrix=matrix + diags(restraint, format='csr'), residual=rhs, cells=cells)
            record['local_regularisation'] = regularised
            if regularised['linear_accepted']:
                corrected = search_direction(workspace=workspace, current=current, controls=controls,
                    physical_tolerance=physical_tolerance, relative_tolerance=relative_tolerance)
                regularised['search'] = corrected
                if (corrected['accepted'] and corrected['metrics']['physical_rms']
                        < min(current['physical_rms'], search['metrics']['physical_rms'])):
                    record['search'] = corrected
                    return record
    if saved_trial is not None:
        wp.copy(dest=workspace.trial, src=saved_trial)
        search['metrics'] = workspace.evaluate(trial=True)
    return record


def correct_rejected_recovery(*, workspace, reference, current, controls,
                              physical_tolerance, relative_tolerance):
    """Use an uphill trial as a temporary guess and check the composite change.

    :param workspace: Committed heads and the rejected head guess in trial.
    :param reference: Existing sparse NPF operator for checked corrections.
    :param current: Physical metrics at the committed heads.
    :param controls: Newton controls, including the stagnation window.
    :param physical_tolerance: Absolute physical flow tolerance.
    :param relative_tolerance: Relative physical flow tolerance.
    :return: Accepted composite search record, or None. The committed state
        is restored before returning. A successful candidate remains in trial.
    """
    checkpoint = wp.clone(src=workspace.head)
    improved = None
    candidate = None
    try:
        probe = workspace.accept_trial(metrics=workspace.evaluate(trial=True), record_relaxation=False)
        for unused in range(max(1, controls.linear_stagnation_restarts)):
            recovery = reference_recovery_step(workspace=workspace, reference=reference,
                current=probe, controls=controls, physical_tolerance=physical_tolerance,
                relative_tolerance=relative_tolerance)
            search = recovery.get('search')
            if not search or not search['accepted']:
                break
            next_metrics = search['metrics']
            if next_metrics['physical_rms'] < current['physical_rms']:
                candidate = wp.clone(src=workspace.trial)
                improved = dict(search, mode='corrected_ims_trial')
                break
            probe = workspace.accept_trial(metrics=next_metrics, record_relaxation=False)
    finally:
        wp.copy(dest=workspace.head, src=checkpoint)
        workspace.evaluate(trial=False, linearize=True)
    if candidate is not None:
        wp.copy(dest=workspace.trial, src=candidate)
        improved['metrics'] = workspace.evaluate(trial=True)
        displacement = candidate.numpy() - checkpoint.numpy()
        improved.update(alpha=1., raw_max=float(np.max(np.abs(displacement))))
    return improved


def solve_newton_device(*,model,case,reference,max_outer,krylov_budget,restart,controls,
                        physical_tolerance=1e-12,relative_tolerance=1e-8,
                        npf_preconditioner='diagonal',npf_kcycle_controls=None,npf_krylov_method=None,npf_layout='dense',
                        device_native=False,prepared_workspace=None,device_sequence=False,roundoff_acceptance=False,
                        retain_accepted_state=True,progress_callback=None,acceptance_mode='device',
                        acceptance_interval=None,acceptance_step=1,
                        resident_head=False,initial_head_device=None,defer_sfr_output=False):
    from .acceptance import verification_due

    verify_endpoint = verification_due(mode=acceptance_mode, interval=acceptance_interval, step=acceptance_step)
    controls.validate()
    setup_start=perf_counter()
    if max_outer<0 or krylov_budget<0 or restart<2:raise ValueError('Nonnegative budgets and restart>=2 required')
    method=('fgmres' if npf_preconditioner=='kcycle' else 'gmres') if npf_krylov_method is None else npf_krylov_method
    if method not in ('gmres','fgmres'):raise ValueError('npf_krylov_method must be gmres or fgmres')
    if npf_preconditioner=='kcycle' and method!='fgmres':raise ValueError('K-cycle requires flexible GMRES')
    holder=model._session._npf662_workspace_holder
    workspace=holder.get('workspace')
    if device_sequence and (prepared_workspace is None or not device_native):
        raise ValueError('A device sequence requires its prepared native workspace')
    if prepared_workspace is not None:
        if workspace is not prepared_workspace or workspace.closed or workspace.restart != restart:
            raise ValueError('Prepared NPF workspace is no longer current')
        reused=True
    else:
        reused=workspace is not None and workspace.compatible(model=model,case=case,restart=restart)
    if progress_callback is not None:
        progress_callback("Preparing Newton workspace", reused=reused, method=method.upper(),
                          restart=restart, max_outer=max_outer, krylov_per_outer=krylov_budget)
    if not reused:
        if workspace is not None:workspace.close()
        workspace=NPF662Workspace(model=model,case=case,restart=restart,krylov_budget=krylov_budget,
                                  reference=reference,initial_head_device=initial_head_device,
                                  evaluate_initial=False)
        holder['workspace']=workspace
    elif prepared_workspace is None:
        workspace.load(model=model,case=case,reference=reference,initial_head_device=initial_head_device)
    initial_shift = controls.steady_initial_shift
    if initial_shift and (workspace.transient or not np.any(case.cell_types[case.active != 0])):
        raise ValueError('Steady continuation requires a convertible steady model')
    workspace.damp_drying = getattr(model, '_mf6_newton_under_relaxation', False)
    workspace.backtracking = getattr(model, '_mf6_backtracking', None) if initial_shift else None
    if workspace.backtracking is not None and workspace.backtracking[0] == 0:
        workspace.backtracking = None
    conductance_scale = None
    if workspace.backtracking is not None:
        # The correction shift still uses saturated conductance units when
        # FGMRES measures error in the flow units used by IMS backtracking.
        conductance_scale = wp.clone(workspace.scale)
        workspace.scale.fill_(1.)
    typical_scale = 0.
    if initial_shift:
        principal = workspace.principal.numpy()
        selected = workspace.free.numpy().astype(bool) & (principal > 0.)
        if np.any(selected):
            typical_scale = float(np.median(principal[selected]))
    workspace.set_linear_shift(value=initial_shift, typical_scale=typical_scale,
                               conductance_scale=conductance_scale)
    krylov_reused=workspace.select_krylov(method=method,krylov_budget=krylov_budget)
    tiled = bool(controls.tiled_reductions and wp.get_device(ident=model.device).is_cuda)
    if tiled != getattr(workspace,'device_tiled',False) and workspace.flexible is not None:
        workspace.flexible.invalidate_graphs()
    workspace.device_tiled = tiled
    workspace.device_arnoldi = workspace.cpu or device_native or tiled
    workspace.fgmres_graphs = workspace.device_arnoldi and wp.get_device(ident=model.device).is_cuda
    workspace.device_native=device_native
    workspace.reuse_trial_state=controls.reuse_trial_state
    workspace.roundoff_acceptance=roundoff_acceptance
    workspace.physical_tolerance = physical_tolerance
    workspace.relative_tolerance = relative_tolerance
    workspace.relaxation = None
    if controls.dbd_recovery:
        workspace.relaxation = DeltaBarDelta(workspace=workspace, threshold=1.e-7,
                                             decrease=.7, increase=.05, floor=.15)
    blocks_start=getattr(workspace.krylov, 'restart_blocks', 0) if method=='gmres' else 0
    graph_start=(getattr(workspace.krylov, 'graph_captures', 0), getattr(workspace.krylov, 'graph_replays', 0))
    mg_reused=False;mg_seconds=0.;linear_history=[];mg_values_refreshed=False
    from .npf662_packed import layout_reason, prepare_hierarchy
    dense_reason = layout_reason(workspace, npf_layout, npf_preconditioner, npf_kcycle_controls)
    if dense_reason is None:
        mg, mg_reused = prepare_hierarchy(workspace, npf_kcycle_controls, npf_krylov_method)
        if mg.invalid_count:
            dense_reason = f'{mg.invalid_count} nonpositive or nonfinite multigrid diagonals'
        else:
            mg_seconds = 0. if mg_reused else mg.construction_seconds
            mg_values_refreshed = mg_reused
            mg_start = (mg.applications, mg.cycles, mg.graph_replays)
    packed = dense_reason is None
    if not packed and getattr(workspace.multigrid, 'packed', False):
        if workspace.flexible is not None:
            workspace.flexible.invalidate_graphs()
        workspace.multigrid.close()
        workspace.multigrid = None
    if (packed and workspace.cpu and workspace.active_rows.size == 0
            and workspace.free_count < workspace.n / 2):
        rows = np.flatnonzero(workspace.active_snapshot).astype(np.int32)
        workspace.active_rows = wp.array(rows, dtype=wp.int32, device=workspace.device)
    if npf_preconditioner=='kcycle' and not packed:
        from .npf662_kcycle import NPF662KCycleControls,NPF662KCycleWorkspace
        mg_controls=NPF662KCycleControls() if npf_kcycle_controls is None else npf_kcycle_controls
        if not isinstance(mg_controls,NPF662KCycleControls):raise ValueError('npf_kcycle_controls must be NPF662KCycleControls')
        mg_controls.validate()
        workspace.fgmres_graphs &= mg_controls.use_cuda_graph
        if progress_callback is not None:
            progress_callback("Preparing K-cycle hierarchy", levels=mg_controls.levels,
                              precision=mg_controls.preconditioner_precision,
                              coefficient_state=mg_controls.coefficient_state)
        direct_refresh = (device_native and workspace.multigrid is not None
            and not workspace.multigrid.closed and workspace.multigrid.controls == mg_controls
            and not workspace.faces_changed)
        storage_diagonal = None if direct_refresh else getattr(reference,'preconditioner_storage',None)
        if not direct_refresh and (workspace.transient or workspace.ghb_conductance is not None or workspace.has_head_dependent_boundary):
            storage_diagonal=workspace.previous_operator_tangent.numpy().reshape(case.active.shape)
        mg_faces = model._session.faces
        vertical_links = None
        if workspace.has_vertical_links and not direct_refresh:
            upper, lower = model._session.vertical_links
            zp, zm = mg_faces[4].copy(), mg_faces[5].copy()
            if mg_controls.pass_through_line_factors:
                vertical_links = (upper, lower, zp.ravel()[upper])
            storage_diagonal = (np.zeros(case.active.shape) if storage_diagonal is None
                                else np.array(storage_diagonal, copy=True))
            storage_diagonal.ravel()[upper] += zp.ravel()[upper]
            storage_diagonal.ravel()[lower] += zm.ravel()[lower]
            zp.ravel()[upper] = 0.
            zm.ravel()[lower] = 0.
            mg_faces = (*mg_faces[:4], zp, zm)
        mg_reused=direct_refresh or (workspace.multigrid is not None and workspace.multigrid.compatible(
            faces=mg_faces,active=case.active,fixed=case.fixed,device=model.device,controls=mg_controls,
            storage_diag=storage_diagonal))
        if direct_refresh:
            refresh_start=perf_counter()
            wp.copy(dest=workspace.multigrid.levels[0]['storage'].flatten(), src=workspace.previous_operator_tangent)
            # Current-coefficient preconditioning refreshes the complete
            # hierarchy immediately before each Krylov solve. Avoid preparing
            # an intermediate previous-state hierarchy that is never applied.
            if mg_controls.coefficient_state != 'current':
                if workspace.has_vertical_links:
                    workspace.multigrid.add_pass_through_diagonal(workspace=workspace, coefficients=workspace.c0)
                workspace.multigrid.refresh_storage_device()
            workspace.multigrid.value_refresh_count += 1
            # Host storage snapshot is deliberately unavailable after a device
            # refresh. A later host path must compare or refresh real values.
            workspace.multigrid.snapshots = (*workspace.multigrid.snapshots[:-1], None)
            mg_seconds=perf_counter()-refresh_start
            mg_values_refreshed=True
        # A change in the storage tangent at the first transient step
        # does not change the saturated hierarchy's topology.
        refresh_saturated = (mg_controls.device_hierarchy_build and mg_controls.coefficient_state == 'saturated'
                             and not workspace.has_vertical_links)
        if (not mg_reused and (device_native or refresh_saturated) and workspace.multigrid is not None
                and workspace.multigrid.can_refresh(faces=mg_faces, active=case.active, fixed=case.fixed,
                                                    device=model.device, controls=mg_controls)):
            refresh_start=perf_counter()
            workspace.multigrid.refresh(faces=mg_faces,active=case.active,fixed=case.fixed,
                storage_diag=storage_diagonal,
                vertical_link_values=None if vertical_links is None else vertical_links[2])
            mg_seconds=perf_counter()-refresh_start
            mg_reused=True;mg_values_refreshed=True
        if not mg_reused:
            if workspace.multigrid is not None:
                workspace.flexible.invalidate_graphs()
                workspace.multigrid.close()
            workspace.multigrid=NPF662KCycleWorkspace(faces=mg_faces,active=case.active,
                fixed=case.fixed,device=model.device,controls=mg_controls,storage_diag=storage_diagonal,
                vertical_links=vertical_links)
            mg_seconds=workspace.multigrid.construction_seconds
        mg_start=(workspace.multigrid.applications,workspace.multigrid.cycles,workspace.multigrid.graph_replays)
    elif not packed and npf_preconditioner!='diagonal':raise ValueError('npf_preconditioner must be diagonal or kcycle')
    if method=='fgmres':
        if npf_preconditioner=='kcycle':flex_preconditioner=workspace.multigrid
        else:
            if workspace.diagonal_flexible is None:
                from .npf662_fgmres import DiagonalFGMRESPreconditioner
                workspace.diagonal_flexible=DiagonalFGMRESPreconditioner(workspace=workspace)
            flex_preconditioner=workspace.diagonal_flexible
        applications_start=flex_preconditioner.applications
    if wp.get_device(ident=model.device).is_cuda:wp.synchronize_device(device=model.device)
    start=perf_counter();total=0;fallbacks=0;saturated=0;backtracks=0;history=[];reason='outer_budget'
    setup_seconds=start-setup_start
    if progress_callback is not None:
        level_shapes = ([level.shape if packed else level['dim'] for level in workspace.multigrid.levels]
                        if npf_preconditioner == 'kcycle' else None)
        progress_callback("Solver setup complete", seconds=setup_seconds,
                          hierarchy_reused=mg_reused, hierarchy_shapes=level_shapes)
        progress_callback("Evaluating initial residual")
    current=workspace.evaluate(trial=False,linearize=True)
    if packed and workspace.multigrid.use_cg:
        # The reference also permits a balanced floating component with a datum.
        # Its singular operator cannot be passed to PCG.
        workspace.multigrid.use_cg = workspace.final_certificate()['ungrounded_free_rows'] == 0
    predictor_used=False
    predictor_continuation=False
    checkpoint=getattr(workspace,'predictor_checkpoint',None)
    if controls.timestep_predictor and workspace.transient and checkpoint is not None:
        last_head,last_dt,quadratic_available=checkpoint
        if device_sequence or initial_head_device is not None or (
                np.array_equal(reference.previous,last_head) and np.array_equal(case.initial,reference.previous)):
            predictor_continuation=True
            quadratic=controls.timestep_predictor_order == 2 and quadratic_available and reference.dt == last_dt
            wp.launch(kernel=kernels.predict_timestep_head,dim=workspace.n,
                inputs=[workspace.head,workspace.predictor_increment,workspace.predictor_older_increment,
                    workspace.free,workspace.trial,reference.dt/last_dt,int(quadratic)],
                device=workspace.device)
            predicted=workspace.evaluate(trial=True)
            if predicted['finite'] and predicted['scaled_l2'] < current['scaled_l2'] and residual_merit(candidate=predicted,current=current)<1.:
                current=workspace.accept_trial(metrics=predicted)
                predictor_used=True
    forcing_previous=current['scaled_l2']
    initial_physical_rms = current['physical_rms']
    dry_projection_used = False
    physical_balance_unscaled = False
    stalled_linear_solves = 0
    saturated_preconditioner_retries = 0
    diagonal_preconditioner_retries = 0
    recovery_head = None
    recovery_checkpoint = None
    checkpoint_rms = np.inf
    head_refinements = 0
    sparse_recovery_attempts = 0
    sparse_recovery_updates = 0
    sparse_recovery_seconds = 0.
    stream_recovery_records = []
    last_stream_recovery_outer = -1
    prioritize_routed = (controls.sfr_cudss_first and workspace.has_sfr
                         and wp.get_device(ident=workspace.device).is_cuda)
    sfr_transient = workspace.has_sfr and workspace.transient
    stream_stage_tried = False
    local_regularised_updates = 0
    corrected_recovery_updates = 0
    ptc_enabled = (controls.ptc_recovery_fraction > 0. and initial_shift > 0. and method == 'fgmres'
                   and npf_preconditioner == 'kcycle' and workspace.backtracking is not None)
    ptc_shift = controls.ptc_recovery_fraction * initial_shift
    ptc_retry_after = np.inf
    ptc_attempts = ptc_updates = 0
    ptc_seconds = 0.
    workspace.sparse_recovery_solves = 0
    workspace.sparse_recovery_backends.clear()
    observer = None if workspace.transient else getattr(progress_callback, "steady_run_observer", None)
    if observer is not None:
        resume = observer.restore(workspace=workspace, conductance_scale=conductance_scale)
        if resume is not None:
            history = resume['history']
            linear_history = resume['linear_history']
            total = sum(row['krylov'] for row in history)
            initial_physical_rms = resume['initial_physical_rms']
            forcing_previous = resume['forcing_previous']
            physical_balance_unscaled = resume['physical_balance_unscaled']
            dry_projection_used = resume['dry_projection_used']
            current = workspace.evaluate(trial=False, linearize=True)
        observer.begin(workspace=workspace, reference=reference, controls=controls, metrics=current)
    reuse_current_inverse = False
    inverse_residual = np.inf
    ims_head_change = None
    ims_stream_changes = None
    ims_stream_check = controls.ims_outer_dvclose is not None and workspace.has_sfr and not roundoff_acceptance
    unshifted_trial_limit = getattr(model, "_mf6_unshifted_trial_limit", None) or controls.ims_outer_dvclose
    for outer in range(len(history),max_outer):
        polishing = device_accepted(metrics=current, physical_tolerance=physical_tolerance,
                                    relative_tolerance=relative_tolerance)
        if ims_stream_check:
            # A small groundwater residual alone cannot certify the package changes.
            polishing = False
        if polishing:
            previous_attempts = history[-1]['attempts'] if history and history[-1]['accepted'] else []
            last_search = previous_attempts[-1]['search'] if previous_attempts else {}
            displacement = last_search.get('alpha', 0.) * last_search.get('raw_max', 0.)
            # A small backward flow error can coexist with a finite head
            # correction in a weakly restrained patch. Confirm the endpoint
            # at half the 5 mm regional head comparison scale when possible.
            if workspace.backtracking is None or displacement <= 0.0025:
                reason = 'converged'
                break
            if progress_callback is not None:
                progress_callback("Refining accepted heads", previous_correction_m=displacement)
        if ims_stream_check:
            for router in workspace.sfr_routers:
                router.save_outer_heads(head=workspace.head)
        shift = 0.
        full_step = False
        if initial_shift:
            ratio = current['physical_rms']/max(initial_physical_rms,physical_tolerance)
            if (not physical_balance_unscaled and ratio > 1e-10
                    and current['relative_cell_imbalance'] > relative_tolerance):
                shift = initial_shift * min(ratio, 1.)
            if not polishing and shift == 0. and current['relative_cell_imbalance'] <= relative_tolerance:
                projected = workspace.dry_projection(head_tolerance=1e-6)
                if device_accepted(metrics=projected,physical_tolerance=physical_tolerance,relative_tolerance=relative_tolerance):
                    # A dry projection changes a numerical head guess, not
                    # the physical equation. Require the same independent
                    # acceptance before committing the candidate.
                    projected_head = workspace.trial.numpy().reshape(case.active.shape)
                    projected_checks, unused = reference.evaluate(
                        head=projected_head, physical_tolerance=physical_tolerance,
                        relative_tolerance=relative_tolerance,
                        roundoff_acceptance=roundoff_acceptance)
                    if projected_checks['independent_accepted']:
                        current=workspace.accept_trial(metrics=projected)
                        dry_projection_used = True
                        reason='converged'
                        if progress_callback is not None:
                            progress_callback("Accepted dry-cell projection", head_rms=current["head_residual_rms"])
                        break
                elif (projected['finite']
                        and projected['acceptance_head_residual_rms'] < current['acceptance_head_residual_rms']
                        and projected['relative_cell_imbalance'] <= relative_tolerance):
                    # Remove near-zero dry rows before finishing local balance.
                    current = workspace.accept_trial(metrics=projected)
                    dry_projection_used = True
                    if progress_callback is not None:
                        progress_callback("Dry-cell projection before local balance",
                                          head_rms=current["head_residual_rms"])
            full_step = (bool(history) and history[-1]['accepted']
                         and history[-1]['attempts'][-1]['search']['alpha'] == 1.)
            if full_step and workspace.backtracking is not None:
                previous_attempt = history[-1]['attempts'][-1]
                full_step = (previous_attempt['direction'] == 'newton'
                             and previous_attempt['search']['mode'] == 'physical_descent')
            small_shift = typical_scale > 0. and shift <= relative_tolerance * typical_scale
            if (not physical_balance_unscaled
                    and (current['relative_cell_imbalance'] <= relative_tolerance
                         or (full_step and small_shift))):
                # A full step with a negligible dimensionless shift can
                # enter physical refinement before the bulk balance check.
                workspace.scale.fill_(1.)
                current = workspace.evaluate(trial=False, linearize=True)
                forcing_previous = current['scaled_l2']
                physical_balance_unscaled = True
                shift = 0.
        workspace.set_linear_shift(value=shift, typical_scale=typical_scale,
                                   conductance_scale=conductance_scale)
        if progress_callback is not None:
            progress_callback("Newton outer", outer=outer+1, max_outer=max_outer,
                              head_rms=current["head_residual_rms"],
                              relative_imbalance=current["relative_cell_imbalance"],
                              scaled_l2=current["scaled_l2"], linear_shift=shift)
        forcing=controls.inner_forcing
        if controls.adaptive_forcing and outer:
            forcing=float(np.clip((current['scaled_l2']/max(forcing_previous,np.finfo(float).tiny))**controls.forcing_power,
                controls.forcing_min,controls.forcing_max))
        forcing_previous=current['scaled_l2']
        remaining=krylov_budget;accepted=False;attempts=[]
        stream_recovery_tried = False
        recovery_attempt = None
        # Keep the benchmarked direction/preconditioner first. Retry the same
        # physical Newton Jacobian with alternative preconditioners only when
        # the primary linear solve fails to make useful progress. A saturated
        # preconditioner is an approximate inverse, not saturated physics.
        retry_newton = False
        ptc_trigger = None
        linear_budget_exhausted = False
        directions = [(1, 'selected'), (1, 'saturated_retry'),
                      (1, 'diagonal_retry'), (0, 'selected'), (2, 'selected')]
        if polishing:
            directions = directions[:1]
        else:
            if ptc_enabled and current['relative_cell_imbalance'] > relative_tolerance:
                directions.insert(1, (1, 'ptc_retry'))
            if workspace.has_sfr and krylov_budget > 0:
                position = 0 if prioritize_routed else len(directions)
                directions.insert(position, (None, 'routed_sfr_recovery'))
        for mode, pc_choice in directions:
            if pc_choice == 'routed_sfr_recovery':
                if last_stream_recovery_outer == outer:
                    continue
                last_stream_recovery_outer = outer
                sparse_recovery_attempts += 1
                recovery = stream_recovery_step(workspace=workspace, reference=reference, case=case,
                    current=current, controls=controls, physical_tolerance=physical_tolerance,
                    relative_tolerance=relative_tolerance, use_cuda=True)
                attempts.append(dict(direction='routed_sfr_recovery', krylov=0, remaining=remaining, **recovery))
                stream_recovery_records.append(stream_recovery_record(recovery=recovery))
                sparse_recovery_seconds += recovery['recovery_seconds']
                backend = recovery.get('linear_backend')
                if backend == 'scipy_superlu':
                    prioritize_routed = False
                corrected = recovery.get('search')
                if corrected is not None:
                    backtracks += max(len(corrected['trials']) - 1, 0)
                    if corrected['accepted']:
                        current = workspace.accept_trial(metrics=corrected['metrics'])
                        sparse_recovery_updates += 1
                        accepted = True
                if progress_callback is not None:
                    progress_callback('Checked routed SFR recovery', accepted=accepted,
                                      backend=backend, physical_rms=current['physical_rms'])
                if accepted:
                    break
                continue
            if linear_budget_exhausted:
                continue
            retry_ptc = pc_choice == 'ptc_retry'
            if retry_ptc:
                if (remaining <= 0 or ptc_trigger is None or current['physical_rms'] >= ptc_retry_after
                        or ptc_shift <= shift):
                    continue
                ptc_started = perf_counter()
                ptc_attempts += 1
                workspace.set_linear_shift(value=ptc_shift, typical_scale=typical_scale,
                                           conductance_scale=conductance_scale)
            elif pc_choice != 'selected':
                if not retry_newton or method != 'fgmres' or npf_preconditioner != 'kcycle':
                    continue
                if (pc_choice == 'saturated_retry'
                        and workspace.multigrid.controls.coefficient_state != 'current'):
                    continue
            if pc_choice == 'saturated_retry':
                saturated_preconditioner_retries += 1
            elif pc_choice == 'diagonal_retry':
                diagonal_preconditioner_retries += 1
            if remaining <= 0:
                reason = 'krylov_budget'
                linear_budget_exhausted = True
                continue
            direction={1:'newton',0:'picard',2:'full_saturated_safeguard'}[mode]
            if mode!=1:fallbacks+=1
            workspace.maximum.zero_()
            wp.launch(kernel=kernels.impossible_linear_rows,dim=workspace.n,inputs=[workspace.rhs,workspace.free,
                workspace.left,workspace.right,workspace.dl,workspace.dr,workspace.c,workspace.c0,mode,workspace.maximum,
                workspace.linear_operator_tangent],device=workspace.device)
            impossible=int(workspace.maximum.numpy()[0])
            if impossible:
                attempts.append(dict(direction=direction,preconditioner=pc_choice,krylov=0,remaining=remaining,stopping='zero_row_nonzero_rhs',zero_rows=impossible))
                if retry_ptc:
                    workspace.set_linear_shift(value=shift, typical_scale=typical_scale,
                                               conductance_scale=conductance_scale)
                    ptc_seconds += perf_counter() - ptc_started
                    ptc_retry_after = .5 * current['physical_rms']
                if progress_callback is not None:
                    progress_callback("Linear direction skipped", direction=direction,
                                      zero_rows=impossible)
                # A different preconditioner cannot repair a zero Jacobian row.
                if mode == 1 and not retry_ptc:
                    retry_newton = False
                    ptc_trigger = 'zero_row_nonzero_rhs'
                continue
            if mode==2:saturated+=1
            if retry_ptc:
                allowance = min(remaining, 3 * restart)
            elif polishing or (mode == 1 and physical_balance_unscaled and full_step):
                # Full steps in the refinement phase can spend the existing
                # per-outer budget on cell balance instead of reserving work
                # for Picard and saturated fallback directions.
                allowance = remaining
            elif mode == 1:
                allowance = min(remaining, max(1, int(controls.newton_budget_fraction * krylov_budget)))
            elif mode == 0:
                allowance = max(1, remaining // 2)
            else:
                allowance = remaining
            workspace.mode.fill_(mode);workspace.delta.zero_()
            linear_pc = flex_preconditioner if method == 'fgmres' else None
            if pc_choice == 'diagonal_retry':
                if workspace.diagonal_flexible is None:
                    from .npf662_fgmres import DiagonalFGMRESPreconditioner
                    workspace.diagonal_flexible = DiagonalFGMRESPreconditioner(workspace=workspace)
                linear_pc = workspace.diagonal_flexible
            pc_label = npf_preconditioner if pc_choice == 'selected' else pc_choice
            if packed and pc_choice == 'selected':
                pc_label = 'packed_vcycle'
            if progress_callback is not None:
                progress_callback("Linear solve", direction=direction, preconditioner=pc_label,
                                  budget=allowance,
                                  target=max(forcing*current['scaled_l2'],np.finfo(float).tiny))
            if (npf_preconditioner == 'kcycle' and pc_choice != 'diagonal_retry'
                    and workspace.multigrid.controls.coefficient_state == 'current'):
                # Reuse only after a successful inexpensive solve and continued
                # nonlinear descent. Recovery directions get their own factors.
                if not (reuse_current_inverse and current['acceptance_head_residual_rms'] <= 1.e-6
                        and mode == 1 and pc_choice == 'selected'
                        and current['scaled_l2'] < inverse_residual):
                    workspace.multigrid.refresh_current_operator(
                        workspace=workspace, mode=2 if pc_choice == 'saturated_retry' else mode)
                inverse_residual = current['scaled_l2']
            if method=='gmres':
                workspace.krylov._maxiter=allowance
                workspace.krylov._atol=max(forcing*current['scaled_l2'],np.finfo(float).tiny)
                used,error,target=workspace.krylov()
            else:
                used,error,target=workspace.flexible.solve(preconditioner=linear_pc,max_iterations=allowance,
                    absolute_tolerance=max(forcing*current['scaled_l2'],np.finfo(float).tiny),
                    progress_callback=progress_callback,
                    stagnation_restarts=controls.linear_stagnation_restarts,
                    stagnation_min_reduction=controls.linear_stagnation_min_reduction)
                linear_history.append(dict(outer=outer+1,direction=direction,
                                           preconditioner=pc_label,**workspace.flexible.last_info))
            reuse_current_inverse = (device_native and workspace.transient and mode == 1
                                    and pc_choice == 'selected' and error <= target
                                    and used <= restart and shift == 0.)
            total+=int(used);remaining-=int(used)
            if retry_ptc:
                workspace.set_linear_shift(value=shift, typical_scale=typical_scale,
                                           conductance_scale=conductance_scale)
            initial_linear = (workspace.flexible.last_info['initial_residual']
                              if method == 'fgmres' else current['scaled_l2'])
            reduction = (1. - error/initial_linear if np.isfinite(error)
                         and np.isfinite(initial_linear) and initial_linear > 0. else 0.)
            stopping = (workspace.flexible.last_info['stopping'] if method == 'fgmres'
                        else ('target' if error <= target else 'budget_or_breakdown'))
            if progress_callback is not None:
                progress_callback("Linear solve complete", krylov=int(used), residual=float(error),
                                  target=float(target), stopping=stopping, relative_reduction=reduction)
            # Never accept a nearly unchanged linear residual as a Newton
            # update just because nonlinear damping yields a tiny decrease in
            # one physical metric. Retain useful inexact corrections, but
            # reject a nonfinite or negligible failed direction before search.
            inadequate = (not np.isfinite(error) or
                          (controls.linear_stagnation_restarts > 0 and error > target
                           and reduction < controls.linear_minimum_reduction))
            if inadequate:
                stalled_linear_solves += 1
                attempts.append(dict(direction=direction,preconditioner=pc_label,
                    krylov=int(used),remaining=remaining,achieved_scaled_l2=float(error),
                    requested_scaled_l2=float(target),target_reached=False,
                    stopping=stopping,relative_reduction=float(reduction),
                    rejected='inadequate_linear_progress'))
                if mode == 1 and pc_choice == 'selected':
                    retry_newton = True
                    ptc_trigger = 'inadequate_linear_progress'
                if retry_ptc:
                    attempts[-1].update(trigger=ptc_trigger, correction_shift=ptc_shift)
                    ptc_seconds += perf_counter() - ptc_started
                    ptc_retry_after = .5 * current['physical_rms']
                if progress_callback is not None:
                    progress_callback("Rejecting stalled linear direction", direction=direction,
                                      preconditioner=pc_label, relative_reduction=reduction)
                continue
            search=search_direction(workspace=workspace,current=current,controls=controls,
                physical_tolerance=physical_tolerance,relative_tolerance=relative_tolerance,
                polishing=polishing,sfr_transient=sfr_transient)
            backtracks+=max(len(search['trials'])-1,0)
            attempts.append(dict(direction=direction,preconditioner=pc_label,krylov=int(used),remaining=remaining,
                achieved_scaled_l2=float(error),requested_scaled_l2=float(target),target_reached=bool(error<=target),
                stopping=stopping,relative_reduction=float(reduction),search=search))
            if retry_ptc:
                attempts[-1].update(trigger=ptc_trigger, correction_shift=ptc_shift)
                ratio = search['metrics']['physical_rms'] / max(current['physical_rms'], physical_tolerance)
                search['accepted'] = search['accepted'] and ratio < 1. - controls.linear_minimum_reduction
                ptc_seconds += perf_counter() - ptc_started
                if search['accepted']:
                    ptc_updates += 1
                    # Successive evolution relaxation in inverse-timestep units.
                    ptc_shift *= ratio
                    ptc_retry_after = np.inf
                else:
                    ptc_retry_after = .5 * current['physical_rms']
                    continue
            if observer is not None and search['accepted']:
                observer.trial(outer=outer+1, workspace=workspace, current=current,
                               search=search, direction=direction, remaining=remaining)
            bounded_uphill = (workspace.backtracking is not None and search['accepted']
                and search['metrics']['physical_rms'] > current['physical_rms']
                and not device_accepted(metrics=search['metrics'], physical_tolerance=physical_tolerance,
                                        relative_tolerance=relative_tolerance))
            if bounded_uphill or search['mode'] == 'rejected_ims_trial':
                # Keep the best bounded recovery available while testing
                # directions that may reduce the physical residual.
                if (recovery_attempt is None or search['metrics']['physical_rms']
                        < recovery_attempt['search']['metrics']['physical_rms']):
                    if recovery_head is None:
                        recovery_head = wp.empty_like(workspace.head)
                    wp.copy(dest=recovery_head, src=workspace.trial)
                    recovery_attempt = dict(direction=direction, preconditioner=pc_label,
                                            krylov=0, reused_candidate=True, search=search.copy())
                search.update(accepted=False, deferred=True)
            if (mode == 1 and not retry_ptc and not polishing
                    and (not search['accepted'] or search['alpha'] <= .25)
                    and workspace.relaxation is not None and workspace.relaxation.apply(workspace=workspace)):
                original_trial = wp.clone(src=workspace.trial) if search['accepted'] else None
                best_rms = (min(current['physical_rms'], search['metrics']['physical_rms'])
                            if search['accepted'] else current['physical_rms'])
                relaxed_search = search_direction(workspace=workspace, current=current, controls=controls,
                    physical_tolerance=physical_tolerance, relative_tolerance=relative_tolerance,
                    sfr_transient=sfr_transient)
                backtracks += max(len(relaxed_search['trials']) - 1, 0)
                relaxed_search['accepted'] = (relaxed_search['accepted']
                    and relaxed_search['metrics']['physical_rms'] < best_rms)
                dbd_attempt = dict(direction='dbd_newton', preconditioner=pc_label,
                                   krylov=0, remaining=remaining, search=relaxed_search)
                if original_trial is not None and not relaxed_search['accepted']:
                    wp.copy(dest=workspace.trial, src=original_trial)
                    search['metrics'] = workspace.evaluate(trial=True)
                    attempts.insert(len(attempts) - 1, dbd_attempt)
                else:
                    if search['accepted']:
                        search.update(accepted=False, replaced_by_dbd=True)
                    attempts.append(dbd_attempt)
                    search = relaxed_search
            if (workspace.has_sfr and not workspace.transient and outer == 0 and mode == 1
                    and not stream_stage_tried and not polishing
                    and (not search['accepted'] or search['mode'] == 'bounded_recovery')):
                stream_stage_tried = True
                deferred_stage_trial = wp.clone(src=workspace.trial) if search['accepted'] else None
                previous_head = workspace.head.numpy().reshape(workspace.shape)
                try:
                    guess = steady_sfr_stage_guess(case=case, head=previous_head)
                    workspace.trial.assign(guess.ravel())
                    candidate_metrics = workspace.evaluate(trial=True)
                    best_rms = min(current['physical_rms'], search['metrics']['physical_rms']) if search['accepted'] else current['physical_rms']
                    use_guess = (candidate_metrics['finite'] and candidate_metrics['physical_rms'] < best_rms
                                 and residual_merit(candidate=candidate_metrics, current=current) < 1.)
                    guess_search = dict(accepted=use_guess, alpha=1., mode='sfr_stage_initialization',
                        metrics=candidate_metrics, trials=[], raw_max=float(np.max(np.abs(guess - previous_head))))
                    attempts.append(dict(direction='sfr_stage_initialization', krylov=0, remaining=remaining,
                                         search=guess_search))
                    if use_guess:
                        search.update(accepted=False, replaced_by_stream_stage=True)
                        search = guess_search
                except SFRConvergenceError as error:
                    attempts.append(dict(direction='sfr_stage_initialization', krylov=0, remaining=remaining,
                                         stopping=str(error)))
                    use_guess = False
                if not use_guess and deferred_stage_trial is not None:
                    wp.copy(dest=workspace.trial, src=deferred_stage_trial)
                    search['metrics'] = workspace.evaluate(trial=True)
            weak_saturated_update = (mode == 2 and search['accepted']
                and search['metrics']['physical_rms'] >= (1. - controls.linear_minimum_reduction)
                * current['physical_rms'])
            stalled_local_balance = (workspace.has_sfr and search['accepted']
                and current.get('local_balance_valid') is False
                and current['relative_cell_imbalance'] <= relative_tolerance
                and (search['mode'] == 'bounded_recovery' or search['alpha'] <= 1. / 64.)
                and search['metrics']['physical_rms'] >= (1. - controls.linear_minimum_reduction)
                * current['physical_rms'])
            weak_safeguard_update = weak_saturated_update or stalled_local_balance
            early_stream_recovery = (mode == 1 and not stream_recovery_tried
                and (not search['accepted'] or search['mode'] == 'bounded_recovery'))
            if (workspace.has_sfr and not polishing and last_stream_recovery_outer != outer
                    and (early_stream_recovery or weak_safeguard_update)):
                stream_recovery_tried = True
                last_stream_recovery_outer = outer
                sparse_recovery_attempts += 1
                deferred_trial = wp.clone(src=workspace.trial) if search['accepted'] else None
                recovery = stream_recovery_step(workspace=workspace, reference=reference, case=case,
                    current=current, controls=controls, physical_tolerance=physical_tolerance,
                    relative_tolerance=relative_tolerance,
                    use_cuda=weak_safeguard_update or workspace._native_state is not None)
                attempts.append(dict(direction='routed_sfr_recovery', krylov=0, remaining=remaining, **recovery))
                corrected = recovery.get('search')
                if (weak_safeguard_update and corrected and corrected['accepted']
                        and corrected['metrics']['physical_rms'] >= search['metrics']['physical_rms']):
                    corrected['accepted'] = False
                    replacement = ('replaced_by_saturated_direction' if weak_saturated_update
                                   else 'replaced_by_damped_direction')
                    corrected[replacement] = True
                stream_recovery_records.append(stream_recovery_record(recovery=recovery))
                sparse_recovery_seconds += recovery['recovery_seconds']
                if corrected is not None:
                    backtracks += max(len(corrected['trials']) - 1, 0)
                if corrected and corrected['accepted']:
                    sparse_recovery_updates += 1
                    search.update(accepted=False, replaced_by_stream_recovery=True)
                    search = corrected
                elif deferred_trial is not None:
                    wp.copy(dest=workspace.trial, src=deferred_trial)
                    search['metrics'] = workspace.evaluate(trial=True)
            if progress_callback is not None:
                progress_callback("Line search", direction=direction, accepted=search['accepted'],
                                  mode=search['mode'], alpha=search['alpha'],
                                  maximum_correction=search['raw_max'])
            if mode == 1 and pc_choice == 'selected' and not search['accepted']:
                ptc_trigger = 'nonlinear_correction_rejected'
            if mode == 1 and pc_choice != 'selected':
                # A usable alternate solve whose line search rejects should
                # move on to a different nonlinear direction.
                retry_newton = False
            if search['accepted']:
                current=workspace.accept_trial(metrics=search['metrics'])
                accepted=True;break
        if not accepted and not polishing and workspace.backtracking is not None and hasattr(reference, 'jacobian'):
            sparse_started = perf_counter()
            sparse_recovery_attempts += 1
            if progress_callback is not None:
                progress_callback('Starting checked sparse recovery',
                                  backend='cudss' if wp.get_device(ident=workspace.device).is_cuda else 'scipy_superlu')
            recovery = reference_recovery_step(workspace=workspace, reference=reference,
                current=current, controls=controls, physical_tolerance=physical_tolerance,
                relative_tolerance=relative_tolerance)
            record = dict(direction='checked_sparse_newton', krylov=0, remaining=remaining, **recovery)
            search = record.get('search')
            if (recovery_attempt is not None and not recovery_attempt['search']['accepted']
                    and (not search or not search['accepted'] or search['metrics']['physical_rms']
                         >= (1. - controls.linear_minimum_reduction) * current['physical_rms'])):
                descending = wp.clone(src=workspace.trial) if search and search['accepted'] else None
                wp.copy(dest=workspace.trial, src=recovery_head)
                corrected = correct_rejected_recovery(workspace=workspace, reference=reference,
                    current=current, controls=controls, physical_tolerance=physical_tolerance,
                    relative_tolerance=relative_tolerance)
                if corrected is not None and (descending is None or corrected['metrics']['physical_rms']
                                               < search['metrics']['physical_rms']):
                    record.update(direction=recovery_attempt['direction'], search=corrected)
                    search = corrected
                elif descending is not None:
                    wp.copy(dest=workspace.trial, src=descending)
                    search['metrics'] = workspace.evaluate(trial=True)
            if search is not None:
                backtracks += max(len(search['trials']) - 1, 0)
                accepted = search['accepted']
                if accepted:
                    current = workspace.accept_trial(metrics=search['metrics'])
                    sparse_recovery_updates += 1
                    if search is recovery.get('local_regularisation', {}).get('search'):
                        local_regularised_updates += 1
                    if search['mode'] == 'corrected_ims_trial':
                        corrected_recovery_updates += 1
            attempts.append(record)
            sparse_recovery_seconds += perf_counter() - sparse_started
            if progress_callback is not None:
                progress_callback("Checked sparse recovery", accepted=accepted,
                                  physical_rms=current['physical_rms'],
                                  local_regularised_updates=local_regularised_updates)
        if not accepted and recovery_attempt is not None and recovery_attempt['search']['accepted']:
            if current['physical_rms'] < checkpoint_rms:
                if recovery_checkpoint is None:
                    recovery_checkpoint = wp.empty_like(workspace.head)
                wp.copy(dest=recovery_checkpoint, src=workspace.head)
                checkpoint_rms = current['physical_rms']
            wp.copy(dest=workspace.trial, src=recovery_head)
            recovery_metrics = workspace.evaluate(trial=True)
            current = workspace.accept_trial(metrics=recovery_metrics)
            recovery_attempt['remaining'] = remaining
            attempts.append(recovery_attempt)
            accepted = True
            if progress_callback is not None:
                progress_callback("Accepted deferred backtracking step", direction=recovery_attempt['direction'],
                                  physical_rms=recovery_metrics['physical_rms'], remaining=remaining)
        if polishing:
            if not accepted:
                # The already acceptable device state is still current.
                reason = 'converged'
                break
            head_refinements += 1
        history.append(dict(outer=outer+1,accepted=accepted,krylov=krylov_budget-remaining,attempts=attempts,
                            metrics=current,inner_forcing=forcing,linear_shift=shift))
        if progress_callback is not None:
            progress_callback("Newton update", outer=outer+1, accepted=accepted,
                              krylov_total=total, head_rms=current["head_residual_rms"],
                              relative_imbalance=current["relative_cell_imbalance"])
        if controls.ims_outer_dvclose is not None and accepted and not roundoff_acceptance:
            # IMS checks the full nonlinear correction before under-relaxation.
            # A damped trial, recovery direction or artificial diagonal shift
            # can be small even while the physical Newton correction is large.
            last = attempts[-1]
            search = last['search']
            if (last['direction'] == 'newton' and search['alpha'] == 1.
                    and search['mode'] in ('physical_descent', 'dual_descent', 'transient_physical_descent')):
                if shift == 0. and search['raw_max'] <= controls.ims_outer_dvclose:
                    if ims_stream_check:
                        for router in workspace.sfr_routers:
                            router.ordered_outer_state()
                        current = workspace.evaluate(trial=False, linearize=True, ordered=True)
                        changes = [router.outer_changes(timestep=reference.dt if workspace.transient else 0.)
                                   for router in workspace.sfr_routers]
                        ims_stream_changes = np.max(changes, axis=0)
                    if ims_stream_changes is None or np.all(ims_stream_changes <= controls.ims_outer_dvclose):
                        ims_head_change = search['raw_max']
                        reason = 'ims_outer_dvclose'
                        break
                if shift > 0. and search['raw_max'] <= unshifted_trial_limit:
                    # Keep the transition to the physical Jacobian identical
                    # when comparing different outer stopping tolerances.
                    physical_balance_unscaled = True
                    workspace.scale.fill_(1.)
                    current = workspace.evaluate(trial=False, linearize=True)
        if observer is not None and accepted:
            observer.accepted(workspace=workspace, conductance_scale=conductance_scale,
                              history=history, linear_history=linear_history,
                              initial_physical_rms=initial_physical_rms, forcing_previous=forcing_previous,
                              physical_balance_unscaled=physical_balance_unscaled, dry_projection_used=dry_projection_used)
        if not accepted:
            if hasattr(reference, 'seed_unanchored_boundary_components'):
                numerical_head = workspace.head.numpy().reshape(case.active.shape)
                try:
                    seeded, recovery_seeds = reference.seed_unanchored_boundary_components(head=numerical_head)
                except SFRConvergenceError:
                    recovery_seeds = ()
                if recovery_seeds:
                    # This is a new numerical guess, never a change to the
                    # physical previous head or an accepted historical state.
                    workspace.head.assign(seeded.ravel())
                    if workspace.relaxation is not None:
                        workspace.relaxation.reset()
                    workspace.refresh_previous_operator(activation_head=workspace.head)
                    workspace.maximum.zero_()
                    wp.launch(kernel=kernels.previous_storage_scale, dim=workspace.n,
                        inputs=[workspace.principal, workspace.previous_operator_tangent,
                            workspace.scale, workspace.maximum], device=workspace.device)
                    if workspace.maximum.numpy()[0] != 0.:
                        raise ValueError('Invalid active-set recovery restraint diagonal')
                    if conductance_scale is not None:
                        wp.copy(dest=conductance_scale, src=workspace.scale)
                    if physical_balance_unscaled or conductance_scale is not None:
                        workspace.scale.fill_(1.)
                    if packed:
                        workspace.multigrid.refresh(workspace)
                        if workspace.multigrid.invalid_count:
                            raise ArithmeticError('Invalid packed restraint after active-set recovery')
                    elif workspace.multigrid is not None:
                        wp.copy(dest=workspace.multigrid.levels[0]['storage'].flatten(),
                            src=workspace.previous_operator_tangent)
                        if workspace.multigrid.controls.coefficient_state != 'current':
                            workspace.multigrid.refresh_storage_device()
                    current = workspace.evaluate(trial=False, linearize=True)
                    history[-1]['active_set_recovery'] = recovery_seeds
                    continue
            if reason!='krylov_budget':
                linear_stalled = attempts and all(
                    attempt.get('rejected') == 'inadequate_linear_progress'
                    or attempt.get('stopping') == 'zero_row_nonzero_rhs'
                    for attempt in attempts)
                if (linear_stalled and not physical_balance_unscaled and not workspace.transient
                        and workspace._component_layout_static and method == 'fgmres'
                        and npf_preconditioner == 'kcycle'):
                    # Retry the same confined equations in flow units when
                    # diagonal scaling stalls on a long-range balance mode.
                    workspace.scale.fill_(1.)
                    current = workspace.evaluate(trial=False, linearize=True)
                    forcing_previous = current['scaled_l2']
                    physical_balance_unscaled = True
                    history[-1]['physical_krylov_retry'] = True
                    if progress_callback is not None:
                        progress_callback("Retrying confined FGMRES in physical flow units")
                    continue
                reason = 'linear_stagnation' if linear_stalled else 'line_search_failed'
            break
    restored_recovery_checkpoint = (ims_head_change is None and recovery_checkpoint is not None
        and checkpoint_rms < current['physical_rms']
        and not device_accepted(metrics=current, physical_tolerance=physical_tolerance,
                                relative_tolerance=relative_tolerance))
    if restored_recovery_checkpoint:
        # Reassemble fluxes, saturation-dependent derivatives, and package
        # terms from the checkpoint heads instead of carrying trial buffers.
        wp.copy(dest=workspace.trial, src=recovery_checkpoint)
        current = workspace.accept_trial(metrics=workspace.evaluate(trial=True), record_relaxation=False)
        if workspace.relaxation is not None:
            workspace.relaxation.reset()
    workspace.mode.fill_(1)
    workspace.set_linear_shift(value=0.)
    # No head/source/storage/scaling mutation follows the accepted evaluation.
    # Rejected trials have separate flux, derivative and storage buffers.
    sfr_endpoint_ready = ims_head_change is not None or not controls.reuse_trial_state or bool(current.get('parallel_stream_trial'))
    # A successful IMS stream comparison just assembled this exact ordered endpoint.
    if sfr_endpoint_ready and not (ims_stream_check and ims_head_change is not None):
        current = workspace.evaluate(trial=False, linearize=True, ordered=True)
    if wp.get_device(ident=model.device).is_cuda:wp.synchronize_device(device=model.device)
    iteration_finished = perf_counter()
    seconds = iteration_finished - start
    if progress_callback is not None:
        progress_callback("Final physical acceptance", seconds=seconds,
                          outer=len(history), krylov=total)
    resident_outputs = device_sequence or resident_head
    head=None if resident_outputs else workspace.head.numpy().reshape(case.active.shape).copy()
    certificate_started = perf_counter()
    certificate = workspace.final_certificate()
    nullspace_datum = []
    sfr_restraint_verified = True
    if (certificate['ungrounded_free_rows'] or certificate['sfr_only_rows']) and (ims_head_change is not None or device_accepted(
            metrics=current, physical_tolerance=physical_tolerance, relative_tolerance=relative_tolerance)):
        datum_input = workspace.head.numpy().reshape(case.active.shape).copy() if head is None else head
        try:
            workspace.check_sfr_restraint(case=case, head=datum_input, certificate=certificate)
            if certificate['ungrounded_free_rows'] and hasattr(reference, 'apply_nullspace_datum'):
                datum_head, nullspace_datum = reference.apply_nullspace_datum(head=datum_input)
                if nullspace_datum:
                    workspace.head.assign(datum_head.ravel())
                    current = workspace.evaluate(trial=False, linearize=True, ordered=True)
                    sfr_endpoint_ready = True
                    head = workspace.head.numpy().reshape(case.active.shape).copy()
                    certificate = workspace.final_certificate()
                    workspace.check_sfr_restraint(case=case, head=head, certificate=certificate)
        except SFRConvergenceError:
            sfr_restraint_verified = False
            reason = 'sfr_grounding_check_failed'
    certificate_seconds = perf_counter() - certificate_started
    datum_refined = False
    if (not workspace.transient and case.ghb_conductance is not None and not workspace.has_head_dependent_boundary
            and not np.any(case.cell_types) and np.any(workspace._static_component_weights > 0.)):
        datum_input = workspace.head.numpy().reshape(case.active.shape).copy() if head is None else head
        corrected = refine_confined_component_datum(case=case, reference=reference, head=datum_input)
        if corrected is not None:
            workspace.trial.assign(corrected.ravel())
            refined_metrics = workspace.evaluate(trial=True, linearize=True)
            sfr_endpoint_ready = False
            refined_checks, unused = reference.evaluate(head=corrected,
                physical_tolerance=physical_tolerance, relative_tolerance=relative_tolerance)
            if (refined_checks['independent_accepted'] and device_accepted(metrics=refined_metrics,
                    physical_tolerance=physical_tolerance, relative_tolerance=relative_tolerance)):
                current = workspace.accept_trial(metrics=refined_metrics)
                head = workspace.head.numpy().reshape(case.active.shape).copy()
                datum_refined = True
                sfr_endpoint_ready = True
                certificate = workspace.final_certificate()
    device_passed=device_accepted(metrics=current,physical_tolerance=physical_tolerance,relative_tolerance=relative_tolerance)
    strict_device_passed = device_passed
    ims_passed = bool(ims_head_change is not None and current['finite']
                      and sfr_restraint_verified and not nullspace_datum)
    device_passed = ims_passed if ims_stream_check else device_passed or ims_passed
    safeguard = None
    if certificate['ungrounded_free_rows']:
        safeguard = 'balanced or dry ungrounded components'
    elif roundoff_acceptance:
        safeguard = 'explicit roundoff acceptance'
    independent_performed = verify_endpoint or safeguard is not None
    if independent_performed and head is None:
        head = workspace.head.numpy().reshape(case.active.shape).copy()
    solution_finished = perf_counter()
    ghb_budget = workspace.boundary_budget(sfr_endpoint_ready=sfr_endpoint_ready)
    chd_budget = workspace.chd_budget()
    current = dict(current, **chd_budget, **ghb_budget,
                   free_boundary_inflow=current['boundary_inflow'], free_boundary_outflow=current['boundary_outflow'],
                   boundary_inflow=chd_budget['chd_inflow'] + ghb_budget['ghb_inflow'] +
                       ghb_budget['drn_inflow'] + ghb_budget['riv_inflow'] + ghb_budget.get('evt_inflow', 0.) +
                       ghb_budget.get('sfr_inflow', 0.),
                   boundary_outflow=chd_budget['chd_outflow'] + ghb_budget['ghb_outflow'] +
                       ghb_budget['drn_outflow'] + ghb_budget['riv_outflow'] +
                       ghb_budget.get('reducing_wel_outflow', 0.) + ghb_budget.get('evt_outflow', 0.) +
                       ghb_budget.get('sfr_outflow', 0.))
    production_accepted = bool(device_passed and sfr_restraint_verified and certificate['derivatives_and_storage_finite']
        and certificate['invalid_active_heads'] == 0 and certificate['prescribed_head_error_max_m'] <= 1e-10)
    streams = ()
    audits = ()
    exchange_error = 0.
    if production_accepted and workspace.has_sfr:
        audits, exchange_ok, exchange_error = workspace.check_sfr_endpoint(
            absolute=physical_tolerance, relative=relative_tolerance)
        production_accepted = exchange_ok and all(audit['accepted'] for audit in audits)
        if production_accepted and (not defer_sfr_output or independent_performed):
            streams = workspace._sfr_endpoint(case=case)
        elif not production_accepted:
            reason = 'sfr_physical_acceptance_failed'
    production_seconds = certificate_seconds + perf_counter() - solution_finished
    independent_seconds = 0.
    accepted = production_accepted
    if independent_performed:
        independent_started = perf_counter()
        try:
            checks,accepted_fields=reference.evaluate(head=head,physical_tolerance=physical_tolerance,relative_tolerance=relative_tolerance,
                **(dict(roundoff_acceptance=True) if roundoff_acceptance else {}))
        except SFRConvergenceError as error:
            checks = dict(independent_accepted=False, ungrounded_current_components=0,
                          requested_thresholds_met=False, sfr_convergence_error=str(error))
            reason = 'sfr_reach_convergence_failed'
        if streams:
            from DARCY_WARP_PACKAGE.physics.sfr import audit_stream_endpoint

            verified = tuple(audit_stream_endpoint(package=package, result=routed, head=head,
                active=case.active, fixed=case.fixed, absolute=physical_tolerance, relative=relative_tolerance)
                for package, routed in zip(case.sfr_packages, streams, strict=True))
            checks['sfr_independent_verification'] = verified
            checks['independent_accepted'] &= all(audit['accepted'] for audit in verified)
        independent_seconds = perf_counter() - independent_started
        if ims_passed:
            if streams:
                accepted &= all(audit['accepted'] for audit in verified)
            accepted &= (checks['input_valid'] and checks['boundary_condition_valid']
                         and checks['physical_metrics_valid'] and checks['ungrounded_current_components'] == 0)
        else:
            accepted &= checks['independent_accepted']
    else:
        checks=dict(**current,**certificate,ungrounded_current_components=0,
            accepted=accepted,acceptance_source='device physical reductions and hydraulic grounding certificate')
    if audits:
        checks['sfr_physical_acceptance'] = audits
        checks['sfr_groundwater_exchange_error'] = exchange_error
    if controls.ims_outer_dvclose is not None:
        checks.update(ims_outer_dvclose=controls.ims_outer_dvclose,
                      ims_outer_head_change=ims_head_change, ims_closed=ims_passed,
                      strict_device_accepted=strict_device_passed)
    if ims_stream_changes is not None:
        checks.update(ims_sfr_stage_change=float(ims_stream_changes[0]),
                      ims_sfr_inflow_change_length=float(ims_stream_changes[1]))
    checks['production_accepted'] = production_accepted
    checks['accepted'] = accepted
    converged=bool(accepted and device_passed)
    requested_met=bool(current['finite'] and current['acceptance_head_residual_rms']<=1e-6 and
        (current['physical_rms']<=physical_tolerance or current['relative_cell_imbalance']<=relative_tolerance))
    if roundoff_acceptance:
        if independent_performed:requested_met=bool(requested_met and checks['requested_thresholds_met'])
        checks.update(requested_thresholds_met=requested_met,precision_limited=bool(converged and not requested_met))
    if converged:
        workspace.predictor_checkpoint = None
    if controls.timestep_predictor and workspace.transient and converged:
        wp.copy(dest=workspace.predictor_older_increment,src=workspace.predictor_increment)
        wp.launch(kernel=kernels.store_head_increment,dim=workspace.n,
            inputs=[workspace.head,workspace.storage_previous,workspace.free,workspace.predictor_increment],device=workspace.device)
        workspace.predictor_checkpoint = (None if resident_outputs else head.copy(), reference.dt,
            bool(predictor_continuation and reference.dt == checkpoint[1]))
    if not device_passed and accepted:reason='device_acceptance_failed'
    if not converged and reason=='converged':reason='independent_acceptance_failed' if independent_performed else 'device_certificate_failed'
    if checks['ungrounded_current_components']>0:reason='ungrounded_saturation_components'
    result=dict(converged=converged,stop_reason='converged' if converged else reason,outer_iterations=len(history),
        krylov_iterations=total,jacobian_vector_products=int(workspace.jv_counter.numpy()[0]),
        nonlinear_residual_evaluations=workspace.residual_evaluations,candidate_evaluations=workspace.candidate_evaluations,
        nonlinear_backtracks=backtracks,fallback_count=fallbacks,outer_history=history,
        stalled_linear_solves=stalled_linear_solves,
        physical_krylov_retry=any(row.get('physical_krylov_retry', False) for row in history),
        saturated_preconditioner_retries=saturated_preconditioner_retries,
        diagonal_preconditioner_retries=diagonal_preconditioner_retries,
        dry_projection_used=dry_projection_used,
        independent_acceptance=checks if independent_performed else None,physical_acceptance=checks,
        independent_audit_performed=independent_performed,device_native=device_native,tiled_reductions=tiled,
        full_saturated_safeguard_solves=saturated,timestep_predictor_used=predictor_used,
        device_final_metrics=current,workspace_reused=reused,seconds=seconds,setup_seconds=setup_seconds,controls=asdict(controls),
        solution_retrieval_seconds=solution_finished-iteration_finished-certificate_seconds,
        numerical_solution_seconds=solution_finished-setup_start-certificate_seconds,
        independent_acceptance_seconds=independent_seconds, production_acceptance_seconds=production_seconds,
        acceptance_mode=acceptance_mode, acceptance_safeguard=safeguard,
        linear_budget_units='Krylov iterations shared across Newton and Picard per outer',
        max_krylov_per_outer=krylov_budget,max_outer=max_outer,krylov_restart=restart,
        scaling=('fixed full-saturated principal diagonal until local balance refinement, then physical residual'
                 if physical_balance_unscaled else 'fixed full-saturated principal diagonal; S*J and S*R'),
        preconditioner='fixed diagonal within each GMRES solve')
    if conductance_scale is not None:
        result['scaling'] = 'physical flow residual throughout IMS backtracking'
    if ptc_enabled:
        result.update(ptc_recovery_attempts=ptc_attempts, ptc_recovery_updates=ptc_updates,
                      ptc_recovery_seconds=ptc_seconds)
    if controls.dbd_recovery:
        searches = [attempt['search'] for row in history for attempt in row['attempts']
                    if attempt['direction'] == 'dbd_newton']
        result.update(dbd_recovery_attempts=len(searches),
                      dbd_recovery_updates=sum(search['accepted'] for search in searches))
    result['balanced_nullspace_datum'] = nullspace_datum
    result['component_datum_refined'] = datum_refined
    result['component_connectivity'] = dict(
        static=bool(workspace._component_layout_static),
        scalar_device_to_host_transfers=workspace.connectivity_scalar_readbacks,
        full_grid_device_to_host_transfers=workspace.connectivity_full_grid_readbacks,
        label_rebuilds=workspace.connectivity_label_rebuilds,
    )
    result['krylov_method']=method.upper()
    if roundoff_acceptance:
        result.update(roundoff_accepted=converged,requested_thresholds_met=requested_met,
            precision_limited=bool(converged and not requested_met),
            roundoff_bound_ratio_max=current.get('roundoff_bound_ratio_max'))
    result['ghb_budget']=ghb_budget
    result['chd_budget']=chd_budget
    if converged and workspace.has_drn_riv:
        result['drn_budget'] = dict(inflow=ghb_budget['drn_inflow'],
            outflow=ghb_budget['drn_outflow'], net=ghb_budget['drn_net'])
        result['riv_budget'] = dict(inflow=ghb_budget['riv_inflow'],
            outflow=ghb_budget['riv_outflow'], net=ghb_budget['riv_net'])
        if not resident_outputs:
            result['drn_discharge_rate_array'] = workspace.drn_rate.numpy().reshape(case.active.shape).copy()
            result['riv_discharge_rate_array'] = workspace.riv_rate.numpy().reshape(case.active.shape).copy()
            if len(workspace.drn_entry_rate):
                result['drn_entry_rates'] = workspace.drn_entry_rate.numpy().copy()
            if len(workspace.riv_entry_rate):
                result['riv_entry_rates'] = workspace.riv_entry_rate.numpy().copy()
        result['package_outputs_resident'] = resident_outputs
    if converged and workspace.has_reducing_wel:
        result['reducing_wel_budget'] = dict(requested_outflow=ghb_budget['reducing_wel_requested_outflow'],
            outflow=ghb_budget['reducing_wel_outflow'])
        if not resident_outputs:
            result['reducing_wel_entry_rates'] = workspace.reducing_wel_entry_rate.numpy().copy()
    if converged and workspace.has_evt:
        inflow = ghb_budget['evt_inflow']
        outflow = ghb_budget['evt_outflow']
        result['evt_budget'] = dict(inflow=inflow, outflow=outflow, net=inflow-outflow)
        if not resident_outputs:
            result['evt_entry_rates'] = workspace.evt_entry_rate.numpy().copy()
    if converged and workspace.has_sfr:
        if defer_sfr_output:
            result['sfr_output_resident'] = True
        else:
            result['sfr_results'] = streams
        inflow = ghb_budget['sfr_inflow']
        outflow = ghb_budget['sfr_outflow']
        result['sfr_budget'] = dict(inflow=inflow, outflow=outflow, net=inflow-outflow)
    if workspace.has_sfr:
        fallbacks = sum(int(r.parallel_inlets.fallbacks.numpy()[0]) for r in workspace.sfr_routers
                        if r.parallel_calls and r.parallel_inlets is not None)
        result['sfr_routing_work'] = dict(
            exchange_slots=workspace.sfr_cells.size,
            exchange_buffer_bytes=sum(buffer.capacity for buffer in (
                workspace.sfr_cells, workspace.trial_sfr_cells, workspace.sfr_slots,
                workspace.sfr_audit_cells, *workspace._sfr_audit_mappings) if buffer is not None),
            ordered_sweeps=sum(r.ordered_calls for r in workspace.sfr_routers) + fallbacks,
            parallel_evaluations=sum(r.parallel_calls for r in workspace.sfr_routers),
            ordered_fallbacks=fallbacks)
        result['sfr_routing_transfers'] = dict(
            sparse_device_to_host=sum(router.host_routing_calls for router in workspace.sfr_routers),
            sparse_host_to_device=sum(3 * router.host_routing_calls + router.host_endpoint_copies
                                      for router in workspace.sfr_routers))
    accepted_state = None
    if retain_accepted_state and converged and (workspace.has_head_dependent_boundary or getattr(model, '_track_well_sources', False)
                                               or getattr(model, '_record_water_receipts', False)):
        from .accepted_npf_state import own_accepted_state
        accepted_state = own_accepted_state(session=model._session,
            workspace=workspace, dt=float(reference.dt) if workspace.transient else None,
            resident_outputs=resident_outputs,
            record_transport=getattr(model, '_record_water_receipts', False))
    if not converged and workspace.transient and not resident_outputs:
        wp.copy(dest=workspace.head, src=workspace.storage_previous)
    result['krylov_workspace_reused']=krylov_reused
    result.update(requested_layout=npf_layout, npf_layout='packed' if packed else 'dense',
                  layout_reason=dense_reason, free_unknowns=workspace.free_count)
    result['npf_preconditioner']='packed_vcycle' if packed else npf_preconditioner
    result.update(accepted_updates=sum(row['accepted'] for row in history),
        rejected_updates=sum(not row['accepted'] for row in history),
        rejected_direction_attempts=sum(not attempt.get('search', {}).get('accepted', False) for row in history for attempt in row['attempts']))
    result['restored_recovery_checkpoint'] = restored_recovery_checkpoint
    result['head_refinements'] = head_refinements
    result['sparse_recovery_attempts'] = sparse_recovery_attempts
    result['sparse_recovery_updates'] = sparse_recovery_updates
    result['sparse_recovery_solves'] = workspace.sparse_recovery_solves
    result['sparse_recovery_backends'] = dict(workspace.sparse_recovery_backends)
    result['sparse_recovery_seconds'] = sparse_recovery_seconds
    result['routed_sfr_recovery'] = stream_recovery_records
    result['local_regularised_updates'] = local_regularised_updates
    result['corrected_recovery_updates'] = corrected_recovery_updates
    if method=='gmres':
        result.update(krylov_restart_blocks=getattr(workspace.krylov, 'restart_blocks', 0)-blocks_start,
            preconditioner_applications=int(workspace.preconditioner_counter.numpy()[0]), preconditioner_cycles=0,
            cuda_graph_captures=getattr(workspace.krylov, 'graph_captures', 0)-graph_start[0],
            cuda_graph_replays=getattr(workspace.krylov, 'graph_replays', 0)-graph_start[1])
    if method=='fgmres':
        result.update(linear_history=linear_history,krylov_restarts=sum(row['restarts'] for row in linear_history),
            krylov_restart_blocks=sum(row['blocks'] for row in linear_history),
            fgmres_graph_solves=sum(bool(row.get('device_restart')) for row in linear_history),
            compact_krylov_solves=sum(bool(row.get('compact_krylov')) for row in linear_history),
            preconditioner_applications=flex_preconditioner.applications-applications_start,
            preconditioner_cycles=workspace.multigrid.cycles-mg_start[1] if npf_preconditioner=='kcycle' else 0,
            krylov_synchronization_seconds=sum(row['synchronization_seconds'] for row in linear_history),
            krylov_scalar_readbacks=sum(row['scalar_readbacks'] for row in linear_history))
    if packed:
        mg = workspace.multigrid
        if mg.use_cg and all(row.get('method') == 'PCG' for row in linear_history):
            result['krylov_method'] = 'PCG'
        result['jacobian_vector_products'] += sum(
            row['iterations'] for row in linear_history if row.get('method') == 'PCG')
        result.update(preconditioner='saturated Galerkin V-cycle on free cells',
            multigrid=dict(controls=dict(levels=mg.controls.levels, use_cuda_graph=mg.controls.use_cuda_graph),
                smoother='red_black', cycle_kind='v', coarse_gain=mg.coarse_gain,
                storage_order='direction_major' if mg.direction_major else 'cell_major',
                vertical_pass_through='diagonal preconditioner, exact Jacobian' if workspace.has_vertical_links else None,
                coefficient_state='saturated', precision='float64',
                dimensions=[list(level.shape) for level in mg.levels],
                unknowns=[level.n for level in mg.levels], actual_levels=len(mg.levels),
                construction_seconds=mg_seconds, hierarchy_reused=mg_reused,
                coefficients_refreshed=mg_values_refreshed, value_refresh_count=mg.value_refresh_count,
                allocated_device_bytes=mg.allocated_bytes(), applications=mg.applications-mg_start[0],
                cycles=mg.cycles-mg_start[1], graph_replays=result['fgmres_graph_solves'],
                graph_capture_failed=bool(workspace.flexible.failed_restart_graphs),
                preconditioner_enqueue_seconds=sum(row['preconditioner_enqueue_seconds'] for row in linear_history)))
    elif npf_preconditioner=='kcycle':
        mg=workspace.multigrid
        result.update(preconditioner='full-saturated A0 K-cycle; physical RHS D0*v; homogeneous corrections',
            linear_history=linear_history,krylov_restarts=sum(row['restarts'] for row in linear_history),
            multigrid=dict(controls=asdict(mg.controls),smoother='vertical_line',
                coefficient_state=mg.controls.coefficient_state,precision=mg.controls.preconditioner_precision,
                dimensions=[list(level['dim']) for level in mg.levels],actual_levels=len(mg.levels),
                coarsening_factors=[[level['coarsen_y'],level['coarsen_x']] for level in mg.levels[:-1]],
                construction_seconds=mg_seconds,hierarchy_reused=mg_reused,
                coefficients_refreshed=mg_values_refreshed,value_refresh_count=mg.value_refresh_count,
                device_storage_refresh_count=mg.device_storage_refresh_count,
                refresh_graph_captures=len(mg.refresh_graphs),refresh_graph_replays=mg.refresh_graph_replays,
                refresh_graph_fallback=mg.refresh_graph_failed,
                allocated_device_bytes=mg.allocated_bytes(),
                applications=mg.applications-mg_start[0],cycles=mg.cycles-mg_start[1],
                graph_captures=int(not mg_reused)*mg.graph_captures,graph_replays=mg.graph_replays-mg_start[2],
                graph_capture_failed=mg.graph_failed,graph_error=mg.graph_error,
                inner_scalar_readbacks=0,
                scalar_readbacks=sum(row['scalar_readbacks'] for row in linear_history),
                synchronization_seconds=sum(row['synchronization_seconds'] for row in linear_history),
                device_apply_seconds=(None if any(row.get('device_restart') for row in linear_history)
                    else sum(row['multigrid_device_seconds'] for row in linear_history)),
                preconditioner_enqueue_seconds=sum(row['preconditioner_enqueue_seconds'] for row in linear_history)))
    result = finite_diagnostics(value=result)
    if accepted_state is not None:
        # Keep the owning token out of the JSON diagnostic normaliser.  Turning
        # this dict subclass into a plain dict releases its session snapshot.
        result['accepted_state'] = accepted_state
    # Residual counters restart at zero every step. A distinct token also
    # detects two successive solves taking exactly the same number of iterations.
    workspace.accepted_step = object() if converged else None
    workspace.accepted_revision = model._session.revision
    return (workspace.head if resident_head else head), result
