"""Opt-in pinned NPF flow and implicit STO, retaining the legacy session backend."""
import numpy as np
from dataclasses import asdict, replace
from time import perf_counter
from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Case,NPF662LayeredCase,NPF662Reference
from DARCY_WARP_PACKAGE.validation.npf662_metrics import final_tolerances
from DARCY_WARP_PACKAGE.validation.npf662_transient_reference import NPF662TransientReference
from DARCY_WARP_PACKAGE.physics.inputs_3d import positive_integer


def case_from_model(*,model,top,cell_type=0):
    if model.geometry not in ('cartesian','structured_dis_layered') or any(k is None for k in (model._kx_field,model._ky_field,model._kz_field)):
        raise ValueError('mf6_6_6_2_npf requires build_from_K_fields or build_from_layers; arbitrary faces/terrain unsupported')
    s=model._session
    initial = np.zeros(s.shape) if s.initial_head is None else s.initial_head
    if model.geometry=='structured_dis_layered':
        case = NPF662LayeredCase(kx=model._kx_field,ky=model._ky_field,kz=model._kz_field,active=s.active,fixed=s.bc_mask,
            values=s.bc_values,source=s.rhs,source_gross=model._gross_source_field(),initial=initial,dx=model.dx,dy=model.dy,
            z_interfaces=s.z_interfaces,cell_type=cell_type,pass_through=s.pass_through,
            drn_conductance=s.drn_conductance,drn_elevation=s.drn_elevation,
            riv_conductance=s.riv_conductance,riv_stage=s.riv_stage,riv_bottom=s.riv_bottom,
            drn_entries=getattr(s,'drn_entries',None),riv_entries=getattr(s,'riv_entries',None),
            reducing_wel_entries=s.reducing_wel_entries,
            evt_entries=s.evt_entries,
            hfb_entries=s.hfb_entries,
            sfr_packages=s.sfr_packages,
            ghb_conductance=s.ghb_conductance,ghb_head=s.ghb_head)
        case._anchored_cell_head_tolerance_m = getattr(model, '_anchored_cell_head_tolerance_m', None)
        return case
    return NPF662Case(kx=model._kx_field,ky=model._ky_field,kz=model._kz_field,active=s.active,fixed=s.bc_mask,
        values=s.bc_values,source=s.rhs,source_gross=model._gross_source_field(),initial=initial,
        dx=model.dx,dy=model.dy,dz=model.dz,top=top,cell_type=cell_type,
        drn_conductance=s.drn_conductance,drn_elevation=s.drn_elevation,
        riv_conductance=s.riv_conductance,riv_stage=s.riv_stage,riv_bottom=s.riv_bottom,
        drn_entries=getattr(s,'drn_entries',None),riv_entries=getattr(s,'riv_entries',None),
        reducing_wel_entries=s.reducing_wel_entries,
        evt_entries=s.evt_entries,
        hfb_entries=s.hfb_entries,
        sfr_packages=s.sfr_packages,
        ghb_conductance=s.ghb_conductance,ghb_head=s.ghb_head)


def independent_reference(*, model, case, storage=None):
    """Reuse only independently assembled geometry/K operators with equal inputs.

    Forcing, prescribed values and initial heads remain live case inputs.
    Owned snapshots detect in-place mutation as well as public updates.
    """
    case.validate()
    package_values = ('drn_conductance', 'drn_elevation', 'drn_mask', 'riv_conductance',
                      'riv_stage', 'riv_bottom', 'riv_mask', 'drn_entries', 'riv_entries',
                      'reducing_wel_entries', 'evt_entries', 'hfb_entries', 'sfr_packages')
    names = tuple(name for name in case.__dataclass_fields__
        if name not in ('source', 'source_gross', 'values', 'initial', *package_values))
    values = tuple(np.asarray(getattr(case, name)) for name in names)
    holder = model._session._npf662_workspace_holder
    reference_type = NPF662Reference if storage is None else NPF662TransientReference
    cached = holder.get('reference')
    same_grid = (cached is not None and cached[0] == names
        and cached[2].case.hfb_entries == case.hfb_entries and all(
            np.array_equal(saved, current) for saved, current in zip(cached[1], values, strict=True)))
    reused = same_grid and type(cached[2]) is reference_type
    if reused:
        reference = cached[2]
        reference.refresh_drn_riv_fields(case=case)
        if storage is not None:
            reference.initial_datum = np.array(case.initial, dtype=np.float64, copy=True)
            reference.refresh_storage(**storage)
    else:
        # Carry only verified, independently assembled geometry across a
        # steady/transient switch. Release any sparse operators before STO.
        faces = snapshots = None
        if same_grid:
            snapshots = cached[1]
            prior = cached[2]
            faces = (prior.left, prior.right, prior.c0, prior.axes)
            del prior
        holder.pop('reference', None)
        del cached
        reference = reference_type(case=case, _face_arrays=faces, **(storage or {}))
        if snapshots is None:
            # The importer owns its grid and replaces the session if the
            # fixed mask changes. GHB fields can still change in place.
            importer_owned = getattr(model, '_importer_owned_session', None) is model._session
            snapshots = tuple(value if importer_owned and name not in ('ghb_head', 'ghb_conductance')
                              else value.copy() for name, value in zip(names, values, strict=True))
        holder['reference'] = (names, snapshots, reference)
    return reference, reused


def prepare_sfr_step(*, model, packages, timestep):
    """Bind current settings to the previously accepted channel endpoint flows.

    :param model: Owning 3D groundwater model.
    :param packages: Current package settings in the model's package order.
    :param timestep: Duration for transient routing or None for a steady step.
    :return: Package settings for the current physical equation.
    """
    if not packages:
        return ()
    return tuple(replace(package, previous=previous, timestep=timestep) if previous is not None else package
                 for package, previous in zip(packages, model.sfr_state(), strict=True))


def accept_sfr_step(*, model, packages, info):
    """Publish channel state only after successful coupled acceptance.

    :param model: Owning 3D groundwater model.
    :param packages: Settings bound to the previous physical channel state.
    :param info: Coupled solve diagnostics and accepted reach results.
    :return: None.
    """
    if not info['converged'] or not packages:
        return
    from DARCY_WARP_PACKAGE.physics.sfr import ChannelState

    workspace = model._session._npf662_workspace_holder['workspace']
    if info.get('sfr_output_resident'):
        model._sfr_states = {
            (index, package.network): router.accept_channel_device(
                network_id=package.network.fingerprint, timestep=package.timestep)
            for index, (package, router) in enumerate(zip(packages, workspace.sfr_routers, strict=True))
            if package.previous is not None
        }
        return
    updated = {}
    for index, (package, routed, router) in enumerate(
            zip(packages, info['sfr_results'], workspace.sfr_routers, strict=True)):
        if package.previous is not None:
            # MF6 usinflow is assigned by sfr_calc_transient alone.
            upstream = (np.where(package.reach_status == 1, routed.upstream, package.previous.upstream)
                        if package.timestep is not None else package.previous.upstream)
            checkpoint = ChannelState(upstream=upstream, downstream=routed.outflow,
                network_id=package.network.fingerprint)
            router.accept_channel(state=checkpoint, timestep=package.timestep)
            updated[index, package.network] = checkpoint
    model._sfr_states = updated


def solve_npf662(*,model,unconfined=False,top_elevation=None,npf_cell_type=None,max_cycles=2000,rel_tol=None,
    abs_tol_min=1e-12,final_budget_relative_tol=1e-8,max_levels=None,min_coarse_n=None,
    return_info=True,max_outer=None,krylov_restart=None,npf_newton_controls=None,
    npf_preconditioner=None,npf_kcycle_controls=None,npf_krylov_method=None,npf_layout='dense',
    transient=False,dt=None,head_prev=None,ss=None,sy=None,npf_final_relative_tolerance=None,
    npf_device_native=None,npf_roundoff_acceptance=False,progress_callback=None,
    acceptance_mode='device',acceptance_interval=None,acceptance_step=1,
    _resident_head=False, _initial_head_device=None, **unsupported):
    """Solve the pinned 3D NPF and optional STO equations.

    :param model: Built 3D NPF groundwater model.
    :param unconfined: Enable convertible-cell Newton saturation.
    :param top_elevation: Flat aquifer top for uniform Cartesian geometry.
    :param npf_cell_type: Scalar or cellwise confined and convertible mask.
    :param max_cycles: Linear iteration budget per nonlinear iteration.
    :param rel_tol: Relative residual tolerance for the direct confined backend.
    :param abs_tol_min: Absolute physical flow residual tolerance.
    :param final_budget_relative_tol: Relative cell imbalance tolerance.
    :param max_levels: Maximum levels for the direct confined hierarchy.
    :param min_coarse_n: Minimum coarse size for the direct confined hierarchy.
    :param return_info: Return diagnostics alongside the head field.
    :param max_outer: Maximum nonlinear iterations.
    :param krylov_restart: Restart size for GMRES or FGMRES.
    :param npf_newton_controls: Nonlinear recovery and line-search controls.
    :param npf_layout: 'dense' (default), 'packed' free-row V-cycle or conservative 'auto'.
    :param npf_preconditioner: K-cycle or diagonal preconditioner.
    :param npf_kcycle_controls: Controls for the NPF K-cycle hierarchy.
    :param npf_krylov_method: Explicit GMRES or FGMRES selection.
    :param transient: Enable backward-Euler STO.
    :param dt: Physical timestep duration for a transient solve.
    :param head_prev: Accepted previous groundwater head field.
    :param ss: Specific storage coefficient or cellwise array.
    :param sy: Specific yield coefficient or cellwise array.
    :param npf_final_relative_tolerance: Explicit alternative relative imbalance tolerance.
    :param npf_device_native: Select device storage assembly, defaulting to enabled for CUDA transients.
    :param npf_roundoff_acceptance: Enable the componentwise roundoff safeguard.
    :param progress_callback: Optional progress logger.
    :param acceptance_mode: Device, independent, or periodic verification.
    :param acceptance_interval: Positive timestep interval for periodic verification.
    :param acceptance_step: One-based physical timestep index.
    :param _resident_head: Internal importer mode returning the workspace head for immediate device capture.
    :param _initial_head_device: Internal accepted device head used to seed the next equation.
    :param unsupported: Extra arguments, which are rejected.
    :return: Owned head field or the head and solve diagnostics.
    :raises ValueError: If the physical inputs or solve controls are invalid.
    :raises GroundwaterConvergenceError: If a head-only solve fails acceptance.
    """
    from .acceptance import accepted_head_result, verification_due

    verification_due(mode=acceptance_mode, interval=acceptance_interval, step=acceptance_step)
    started = perf_counter()
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("progress_callback must be callable")
    # Omitted controls stay with their numerical backend. Explicit selections must
    # either reach their backend or be rejected, even when equal to a former
    # signature default (e.g. max_levels=6 with a two-level NPF hierarchy).
    legacy_overrides = any(value is not None for value in (rel_tol, max_levels, min_coarse_n))
    iteration_overrides = max_outer is not None or krylov_restart is not None
    if npf_layout not in ('dense', 'packed', 'auto'):
        raise ValueError("npf_layout must be dense, packed or auto")
    preconditioner_selected = (npf_preconditioner is not None or npf_kcycle_controls is not None
                               or (npf_layout == 'packed' and not legacy_overrides))
    rel_tol = 1e-12 if rel_tol is None else rel_tol
    max_levels = 6 if max_levels is None else max_levels
    min_coarse_n = 2 if min_coarse_n is None else min_coarse_n
    max_outer = 2000 if max_outer is None else max_outer
    krylov_restart = 24 if krylov_restart is None else krylov_restart
    # The constructor's fast K-cycle selection also governs Newton solves.
    # Keep preconditioner_selected tied to the explicit argument above so
    # prescribed sources alone retain the direct confined Cartesian solve.
    npf_preconditioner = 'kcycle' if npf_preconditioner is None else npf_preconditioner
    if unsupported:raise ValueError(f'Unsupported mf6_6_6_2_npf controls: {sorted(unsupported)}')
    if npf_device_native is None:
        npf_device_native = bool(transient and str(model.device).startswith('cuda'))
    if not isinstance(npf_device_native,(bool,np.bool_)):
        raise ValueError('npf_device_native must be Boolean')
    if not isinstance(npf_roundoff_acceptance,(bool,np.bool_)):
        raise ValueError('npf_roundoff_acceptance must be Boolean')
    if npf_device_native and not transient:
        raise ValueError('npf_device_native currently requires transient=True')
    if _resident_head and (not return_info or not str(model.device).startswith('cuda')
                           or (transient and not npf_device_native)):
        raise ValueError('Resident output requires CUDA Newton and device transient storage')
    if _initial_head_device is not None and not _resident_head:
        raise ValueError('Only the resident importer can provide an accepted device head')
    if transient and any(value is None for value in (dt,head_prev,ss,sy)):
        raise ValueError('Unsupported incomplete transient controls: dt, head_prev, ss and sy required')
    if not transient and any(value is not None for value in (dt,head_prev,ss,sy)):
        raise ValueError('Storage inputs require transient=True')
    if npf_preconditioner not in ('diagonal','kcycle'):raise ValueError('npf_preconditioner must be diagonal or kcycle')
    if npf_preconditioner=='diagonal' and npf_kcycle_controls is not None:
        raise ValueError('npf_kcycle_controls requires npf_preconditioner=kcycle')
    if npf_krylov_method not in (None,'gmres','fgmres'):raise ValueError('npf_krylov_method must be gmres or fgmres')
    if npf_preconditioner=='kcycle' and npf_krylov_method=='gmres':raise ValueError('K-cycle requires flexible GMRES')
    max_cycles = positive_integer(value=max_cycles, name='max_cycles', minimum=0)
    max_outer = positive_integer(value=max_outer, name='max_outer', minimum=0)
    krylov_restart = positive_integer(value=krylov_restart, name='krylov_restart', minimum=2)
    max_levels = positive_integer(value=max_levels, name='max_levels')
    min_coarse_n = positive_integer(value=min_coarse_n, name='min_coarse_n')
    if npf_final_relative_tolerance is not None and final_budget_relative_tol != 1e-8:
        raise ValueError('Choose npf_final_relative_tolerance or final_budget_relative_tol, not both')
    if isinstance(npf_final_relative_tolerance, (bool, np.bool_)):
        raise ValueError('npf_final_relative_tolerance must be a numerical scalar, not Boolean')
    relative_tolerance = final_budget_relative_tol if npf_final_relative_tolerance is None else npf_final_relative_tolerance
    thresholds=final_tolerances(physical_tolerance=abs_tol_min,relative_tolerance=relative_tolerance)
    if npf_roundoff_acceptance:thresholds['roundoff_acceptance']=True
    if np.ndim(rel_tol)!=0 or not np.isfinite(rel_tol) or rel_tol<0.:
        raise ValueError('Krylov relative tolerance must be a finite nonnegative scalar')
    layered=model.geometry=='structured_dis_layered'
    if layered and top_elevation is not None:raise ValueError('Layered interfaces are authoritative; top_elevation override is unsupported')
    if unconfined and top_elevation is None and not layered:raise ValueError('Matched unconfined mode requires explicit flat top_elevation')
    types=int(unconfined) if npf_cell_type is None else npf_cell_type
    if progress_callback is not None:
        progress_callback("Preparing NPF physical inputs")
    case=case_from_model(model=model,top=0. if top_elevation is None else top_elevation,cell_type=types)
    importer_owned = getattr(model, '_importer_owned_session', None) is model._session
    if _resident_head and importer_owned:
        case._resident_session = model._session
    case.sfr_packages = prepare_sfr_step(model=model, packages=case.sfr_packages, timestep=dt if transient else None)
    anchored_head_tolerance = getattr(case, '_anchored_cell_head_tolerance_m', None)
    if anchored_head_tolerance is not None:
        thresholds['anchored_cell_head_error_m'] = anchored_head_tolerance
    has_head_dependent_boundary = (case.drn_conductance is not None or case.riv_conductance is not None
        or case.drn_entries is not None or case.riv_entries is not None
        or case.reducing_wel_entries is not None or case.evt_entries is not None or bool(case.sfr_packages))
    if case.reducing_wel_entries is not None and np.any(
            case.cell_types.ravel()[case.reducing_wel_entries.flat_cells] == 0):
        raise ValueError('Flow-reducing WEL entries require convertible cells; use ordinary WEL for confined pumping')
    if progress_callback is not None:
        progress_callback("Preparing NPF reference/state", device_native=npf_device_native)
    if transient:
        if npf_device_native:
            from .npf662_state import NPF662TransientState
            holder=model._session._npf662_workspace_holder
            holder.pop('reference', None)
            reference=holder.get('native_state')
            reference_reused=reference is not None
            if reference is None:
                reference=NPF662TransientState(model=model,case=case,previous=head_prev,dt=dt,ss=ss,sy=sy)
                holder['native_state']=reference
            else:
                if not reference.compatible(model=model,case=case):
                    raise ValueError('Native NPF geometry/topology changed; rebuild the model')
                reference.refresh(model=model,case=case,previous=head_prev,dt=dt,ss=ss,sy=sy)
        else:
            reference, reference_reused = independent_reference(
                model=model, case=case, storage=dict(previous=head_prev, dt=dt, ss=ss, sy=sy))
    else:
        reference, reference_reused = independent_reference(model=model, case=case)
    reference_seconds = perf_counter()-started
    if progress_callback is not None:
        progress_callback("Checking hydraulic components", reference_seconds=reference_seconds,
                          reference_reused=reference_reused)
    reference.check_components()
    active_set_seeds = []
    # A steady continuation shift already supplies a correction diagonal
    # for disconnected convertible cells. Start Newton at the supplied
    # heads so recharge can open a lateral outlet before reaching a drain.
    steady_continuation = (unconfined and not transient
                           and getattr(npf_newton_controls, "steady_initial_shift", 0.) > 0.)
    # The native Newton loop already has checked activation recovery when a
    # direction cannot advance. Build the independent dry-grid audit only
    # when that recovery is needed, after trying the resident equation.
    defer_activation = npf_device_native and str(model.device).startswith('cuda')
    if (not defer_activation and not steady_continuation
            and hasattr(reference, 'seed_unanchored_boundary_components')):
        if progress_callback is not None:
            progress_callback("Preparing active-set initial guess")
        from DARCY_WARP_PACKAGE.physics.sfr import SFRConvergenceError

        try:
            # A steady step may need its independent active-set seed. The
            # transient device path handles activation in nonlinear recovery.
            activation_head = case.initial if _initial_head_device is None else _initial_head_device.numpy().reshape(case.active.shape)
            case.initial, active_set_seeds = reference.seed_unanchored_boundary_components(head=activation_head)
            if active_set_seeds:
                _initial_head_device = None
        except SFRConvergenceError:
            # Leave the trial heads intact. The coupled solver owns the
            # rejection and reports the failed reach without advancing state.
            pass
    if not unconfined and np.any(case.cell_types):raise ValueError('Convertible cell types require unconfined=True')
    if transient or unconfined or layered or has_head_dependent_boundary or preconditioner_selected or npf_krylov_method is not None or npf_newton_controls is not None or npf_final_relative_tolerance is not None or npf_roundoff_acceptance or _resident_head:
        if model.implementation!='fast' or model.solver!='kcycle':
            raise ValueError('Matched Newton requires implementation=fast and solver=kcycle; legacy backends remain separate')
        if unconfined and not np.any(case.cell_types[case.active!=0]):raise ValueError('unconfined=True requires convertible active cells')
        if unconfined and (rel_tol!=1e-12 or abs_tol_min!=1e-12 or final_budget_relative_tol!=1e-8 or max_levels!=6 or min_coarse_n!=2):
            raise ValueError('Matched unconfined final acceptance is fixed by V1; npf_newton_controls controls iteration only. Confined tolerance/MG overrides are unsupported')
        if legacy_overrides:
            raise ValueError('NPF Newton/GMRES uses npf_newton_controls.inner_forcing and npf_kcycle_controls.levels/min_coarse_n; rel_tol/max_levels/min_coarse_n overrides are unsupported')
        from DARCY_WARP_PACKAGE.solvers.npf662_newton import solve_newton_device,NPF662NewtonControls
        controls=NPF662NewtonControls() if npf_newton_controls is None else npf_newton_controls
        if not isinstance(controls,NPF662NewtonControls):raise ValueError('npf_newton_controls must be NPF662NewtonControls')
        preparation_seconds = perf_counter() - started
        head,info=solve_newton_device(model=model,case=case,reference=reference,max_outer=max_outer,
            krylov_budget=max_cycles,restart=krylov_restart,controls=controls,
            physical_tolerance=abs_tol_min,relative_tolerance=relative_tolerance,
            npf_preconditioner=npf_preconditioner,npf_kcycle_controls=npf_kcycle_controls,
            npf_krylov_method=npf_krylov_method,npf_layout=npf_layout,device_native=npf_device_native,
            roundoff_acceptance=npf_roundoff_acceptance,
            retain_accepted_state=return_info and not (_resident_head or importer_owned),
            progress_callback=progress_callback,acceptance_mode=acceptance_mode,
            acceptance_interval=acceptance_interval,acceptance_step=acceptance_step,
            resident_head=_resident_head,initial_head_device=_initial_head_device,defer_sfr_output=_resident_head)
        info['numerical_solution_seconds'] += preparation_seconds
        info['numerical_setup_seconds'] = preparation_seconds + info['setup_seconds']
        info.update(formulation='mf6_6_6_2_npf',geometry=case.geometry,
            device=model.device,precision='float64',
            implementation='device_newton_'+info['krylov_method'].lower(),session_backend='npf662_newton',
            reference_contract=case.contract+('_Newton' if unconfined else '_confined')+('_STO_v1' if transient else ''),reference_version='6.6.2',
            final_acceptance_thresholds=thresholds,
            effective_options=dict(xt3d=False,newton=unconfined,
                cell_type=None if _resident_head or importer_owned else case.cell_types.tolist(),saturation_epsilon=1e-6,
                conductance_floor_m=0.,variablecv=False,perched=False,thickstrt=False,rewet=False,storage=bool(transient),
                packages=['CHD','WEL_SOURCE']+(['GHB'] if case.ghb_conductance is not None else [])
                +(['DRN'] if case.drn_conductance is not None or case.drn_entries is not None else [])
                +(['RIV'] if case.riv_conductance is not None or case.riv_entries is not None else [])
                +(['WEL'] if case.reducing_wel_entries is not None else [])
                +(['EVT'] if case.evt_entries is not None else [])+(['SFR'] if case.sfr_packages else [])
                +(['STO'] if transient else [])))
        if transient:
            info.update(dt=float(dt),storage_formulation='MF6 6.6.2 default SsTerms/SyTerms; Newton saturation smoothing',
                storage_previous_fixed=True,
                scaling='full-saturated principal diagonal plus previous-state storage tangent; S*J and S*R')
            if npf_preconditioner=='kcycle' and info['npf_layout'] == 'dense':
                info['preconditioner']='A0 plus previous-state storage tangent K-cycle; physical RHS D0*v; homogeneous corrections'
                if info['multigrid']['controls']['coefficient_state'] == 'current':
                    info['preconditioner']='Current Picard conductances plus current storage tangent; saturated safeguard on fallback; physical RHS D0*v'
        info['effective_solver_settings'] = dict(backend=info['implementation'], krylov_method=info['krylov_method'],
            restart=krylov_restart, krylov_budget_per_outer=max_cycles, max_outer=max_outer,
            nonlinear=asdict(controls), hierarchy=info.get('multigrid'),
            preconditioner=info['npf_preconditioner'], layout=info['npf_layout'], convergence=thresholds)
        info['enabled_packages'] = info['effective_options']['packages']
        if npf_final_relative_tolerance is not None:
            info['acceptance_override'] = dict(relative_cell_imbalance=relative_tolerance,
                default_relative_cell_imbalance=1e-8)
        info.update(reference_reused=reference_reused, reference_setup_seconds=reference_seconds,
                    public_total_seconds=perf_counter()-started)
        if defer_activation:
            active_set_seeds = [seed for row in info['outer_history']
                                for seed in row.get('active_set_recovery', ())]
        info['active_set_seeds'] = active_set_seeds
        info['source_budgets'] = model.physical_source_budgets()
        info['physical_acceptance'].setdefault('final_acceptance_thresholds', thresholds)
        accept_sfr_step(model=model, packages=case.sfr_packages, info=info)
        return accepted_head_result(head=head, info=info, return_info=return_info)
    if iteration_overrides:
        raise ValueError('max_outer/krylov_restart require npf_krylov_method=gmres or fgmres; uniform confined default uses the historical direct K-cycle backend')
    head,info=model._session.solve(solver=model.solver,device=model.device,implementation=model.implementation,
        unconfined=False,max_cycles=max_cycles,rel_tol=rel_tol,abs_tol_min=abs_tol_min,
        final_budget_relative_tol=final_budget_relative_tol,max_levels=max_levels,min_coarse_n=min_coarse_n,
        diag_preconditioner_backend=model.diag_preconditioner_backend,dh_rms_tol=None,return_info=True)
    checks,unused=reference.evaluate(head=head,physical_tolerance=abs_tol_min,relative_tolerance=final_budget_relative_tol)
    info.update(npf_layout='dense', requested_layout=npf_layout, layout_reason='direct confined backend')
    info['backend_converged']=bool(info['converged'])
    info['dt']=None  # No timestep exists in this explicitly steady contract.
    info.update(formulation='mf6_6_6_2_npf',geometry='orthogonal_cartesian_uniform_dz',
        device=model.device,precision='float64',
        reference_contract='NPF662_CARTESIAN_V1_confined',reference_version='6.6.2',
        independent_acceptance=checks,converged=bool(checks['independent_accepted']),
        independent_audit_performed=True, acceptance_mode=acceptance_mode,
        acceptance_safeguard='legacy confined direct endpoint qualification',
        final_acceptance_thresholds=thresholds,
        effective_options=dict(xt3d=False,newton=False,icelltype=0,variablecv=False,perched=False,thickstrt=False,
            rewet=False,storage=False,packages=['CHD','WEL_SOURCE']+(['GHB'] if case.ghb_conductance is not None else [])),
        stop_reason='converged' if checks['independent_accepted'] else 'independent_acceptance_failed')
    info['effective_solver_settings'] = dict(backend=info.get('session_backend'), krylov_method=None,
        hierarchy=dict(max_levels=max_levels, min_coarse_n=min_coarse_n, actual_levels=info.get('n_levels'),
                       dimensions=info.get('level_shapes')),
        max_cycles=max_cycles, rel_tol=rel_tol, nonlinear=None, convergence=thresholds)
    info.update(reference_reused=reference_reused, reference_setup_seconds=reference_seconds,
                public_total_seconds=perf_counter()-started)
    info['source_budgets'] = model.physical_source_budgets()
    return accepted_head_result(head=head, info=info, return_info=return_info)
