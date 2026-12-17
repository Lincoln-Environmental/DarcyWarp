# SPDX-License-Identifier: AGPL-3.0-or-later
"""Channel checkpoint ownership and native SFR2 initialization checks."""

from dataclasses import replace

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.physics.sfr import (
    Reach, SFRConvergenceError, SFRNetwork, SFRPackage, manning_depth, manning_flow, solve_transient_reach,
)


def build_history_model(*, solver_device, package, initial):
    """Build a single transient SFR reach connected to a confined aquifer.

    :param solver_device: Warp backend identifier.
    :param package: Native SFR package to install on the groundwater model.
    :param initial: Initial heads for the two groundwater cells.
    :return: Built model owned by the caller.
    """
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    model = WarpDarcySolver3D(nx=2, ny=1, nz=1, dx=10., dy=10., device=solver_device,
                            formulation='mf6_6_6_2_npf', implementation='fast', solver='kcycle')
    conductivity = np.ones_like(initial)
    model.build_from_layers(z_interfaces=np.array([[[15., 15.]], [[0., 0.]]]),
        kx_field=conductivity, ky_field=conductivity, kz_field=conductivity,
        active=np.ones_like(initial, dtype=bool), bc_mask=np.array([[[True, False]]]),
        bc_values=initial, initial_head=initial, sfr_packages=[package])
    return model


def test_connected_and_floating_streams(subtests, solver_device):
    for initial_head in [10.5, 8.0]:
        for acceptance_mode in ["device", "independent"]:
            for transient in [False, True]:
                with subtests.test(
                    "stream_can_ground_an_aquifer",
                    initial_head=initial_head,
                    acceptance_mode=acceptance_mode,
                    transient=transient,
                ):
                    _check_stream_can_ground_an_aquifer(
                        solver_device=solver_device,
                        transient=transient,
                        acceptance_mode=acceptance_mode,
                        initial_head=initial_head,
                    )
    for guess in [8.01, 8.03, 8.05]:
        for acceptance_mode in ["device", "independent"]:
            with subtests.test(
                "internal_stream_recirculation_does_not_ground_cell",
                guess=guess,
                acceptance_mode=acceptance_mode,
            ):
                _check_internal_stream_recirculation_does_not_ground_cell(
                    solver_device=solver_device,
                    acceptance_mode=acceptance_mode,
                    guess=guess,
                )
    for acceptance_mode in ["device", "independent"]:
        with subtests.test(
            "streams_share_one_floating_groundwater_datum",
            acceptance_mode=acceptance_mode,
        ):
            _check_streams_share_one_floating_groundwater_datum(
                solver_device=solver_device, acceptance_mode=acceptance_mode
            )
    with subtests.test("routed_restraint_resolves_weak_external_exchange"):
        _check_routed_restraint_resolves_weak_external_exchange(
            solver_device=solver_device
        )


def _check_stream_can_ground_an_aquifer(*, solver_device, transient, acceptance_mode, initial_head):
    """Balance a groundwater source through the only physical outlet, an SFR reach.

    :param solver_device: Warp backend identifier.
    :param transient: Include a zero-storage STO step in the solution.
    :param acceptance_mode: Production-only or additional independent verification.
    :param initial_head: Start above the stream or below its bed base.
    :return: None.
    """
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    reach = Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=.001,
                  slope=.001, manning_n=.03, cell=(0, 0, 0))
    source = .02
    inflow = 1.
    package = SFRPackage(network=SFRNetwork(reaches=[reach], connections=[]),
                         inflow=[inflow], lateral=[0.], depth_tolerance=1.e-11)
    initial = np.full((1, 1, 1), initial_head)
    conductivity = np.ones_like(initial)
    with WarpDarcySolver3D(nx=1, ny=1, nz=1, dx=10., dy=10., device=solver_device,
                           formulation='mf6_6_6_2_npf', implementation='fast', solver='kcycle') as model:
        model.build_from_layers(z_interfaces=np.array([[[15.]], [[0.]]]),
            kx_field=conductivity, ky_field=conductivity, kz_field=conductivity, rhs=np.full_like(initial, source),
            active=np.ones_like(initial, dtype=bool), bc_mask=np.zeros_like(initial, dtype=bool),
            bc_values=initial, initial_head=initial, sfr_packages=[package])
        controls = dict(transient=True, head_prev=initial, dt=1., ss=0., sy=0.,
                        npf_device_native=True) if transient else {}
        head, info = model.solve(acceptance_mode=acceptance_mode, **controls)
    assert info['converged']
    assert info['independent_audit_performed'] == (acceptance_mode == 'independent')
    solved = info['sfr_results'][0]
    conductance = reach.length * reach.width * reach.bed_k / reach.bed_thickness
    expected_head = solved.stage[0] + source / conductance
    assert head.item() == pytest.approx(expected_head, abs=1.e-7)
    assert solved.exchange[0] == pytest.approx(source, abs=1.e-9)
    assert solved.outflow[0] == pytest.approx(inflow + source, abs=1.e-9)


def _check_internal_stream_recirculation_does_not_ground_cell(*, solver_device, acceptance_mode, guess):
    """Preserve the groundwater datum when all stream discharge returns to its source cell.

    :param solver_device: Warp execution backend.
    :param acceptance_mode: Production-only or independent verification.
    :param guess: Numerical starting head, distinct from the physical previous head.
    :return: None.
    """
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    gaining = Reach(length=10., width=3., bed_top=8., bed_thickness=.5, bed_k=.01,
                    slope=.001, manning_n=.03, cell=(0, 0, 0))
    losing = replace(gaining, bed_top=9., bed_k=.1)
    package = SFRPackage(network=SFRNetwork(reaches=[gaining, losing], connections=[(0, 1, 1.)]),
                         inflow=[0., 0.], lateral=[0., 0.], depth_tolerance=1.e-10)
    previous = np.full((1, 1, 1), 8.03)
    initial = np.full_like(previous, guess)
    with WarpDarcySolver3D(nx=1, ny=1, nz=1, dx=10., dy=10., device=solver_device,
                           formulation='mf6_6_6_2_npf', implementation='fast', solver='kcycle') as model:
        model.build_from_layers(z_interfaces=np.array([[[15.]], [[0.]]]),
            kx_field=np.ones_like(initial), ky_field=np.ones_like(initial), kz_field=np.ones_like(initial),
            active=np.ones_like(initial, dtype=bool), bc_mask=np.zeros_like(initial, dtype=bool),
            bc_values=initial, initial_head=initial, sfr_packages=[package])
        heads, info = model.solve(transient=True, head_prev=previous, dt=1., ss=0., sy=0.,
                                  acceptance_mode=acceptance_mode)
    assert info['converged']
    assert info['physical_acceptance']['sfr_floating_components'] == 1
    assert float(heads.item()) == pytest.approx(previous.item(), abs=1.e-12)
    stream = info['sfr_results'][0]
    assert stream.exchange[0] > 0.
    assert stream.exchange[1] == -stream.exchange[0]
    np.testing.assert_array_equal(stream.outlet, [0., 0.])


def _check_streams_share_one_floating_groundwater_datum(*, solver_device, acceptance_mode):
    """Two opposing stream routes exchange groundwater without fixing its mean head."""
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
    from DARCY_WARP_PACKAGE.solvers.npf662_3d import case_from_model
    from DARCY_WARP_PACKAGE.validation.npf662_transient_reference import NPF662TransientReference

    gain = Reach(length=10., width=3., bed_top=7.9, bed_thickness=.5, bed_k=.01,
                 slope=.001, manning_n=.03, cell=(0, 0, 0))
    lose = replace(gain, bed_top=9., bed_k=.1, cell=(0, 0, 2))
    reaches = [gain, lose, replace(gain, cell=lose.cell), replace(lose, cell=gain.cell)]
    network = SFRNetwork(reaches=reaches, connections=[(0, 1, 1.), (2, 3, 1.)])
    package = SFRPackage(network=network, inflow=[0.] * 4, lateral=[0.] * 4,
                         reach_status=[-1, 1, -1, 1], constant_stage=[8., 9., 8., 9.],
                         depth_tolerance=1e-10)
    active = np.array([[[True, False, True]]])
    initial = np.full(active.shape, 8.02)
    previous = np.full(active.shape, 8.05)
    with WarpDarcySolver3D(nx=3, ny=1, nz=1, dx=10., dy=10., device=solver_device,
                           formulation="mf6_6_6_2_npf", implementation="fast", solver="kcycle") as model:
        model.build_from_layers(z_interfaces=np.array([[[15.] * 3], [[0.] * 3]]),
            kx_field=np.ones_like(initial), ky_field=np.ones_like(initial), kz_field=np.ones_like(initial),
            active=active, bc_mask=np.zeros_like(active), bc_values=initial,
            initial_head=initial, sfr_packages=[package])
        head, info = model.solve(transient=True, head_prev=previous, dt=1., ss=0., sy=0.,
                                 acceptance_mode=acceptance_mode)
        # An injection into the closed pair has no outlet along its shared mode.
        model.update_rhs(rhs=np.where(active, 1e-9, 0.))
        case = case_from_model(model=model, top=0.)
        reference = NPF662TransientReference(case=case, previous=previous, dt=1., ss=0., sy=0.)
        incompatible, _ = reference.evaluate(head=head)
    assert info["converged"]
    np.testing.assert_allclose(head[active], previous[active], rtol=0., atol=1e-12)
    assert info["physical_acceptance"]["sfr_floating_components"] == 2
    stream = info["sfr_results"][0]
    assert stream.exchange[0] > 0.
    np.testing.assert_array_equal(stream.outlet, [0.] * 4)
    np.testing.assert_array_equal(stream.groundwater_rhs, np.zeros_like(initial))
    assert incompatible["ungrounded_current_components"] == 2
    assert not incompatible["independent_accepted"]


def _check_routed_restraint_resolves_weak_external_exchange(*, solver_device):
    """Resolve an absolute SFR datum even when the bed has very low conductance."""
    from DARCY_WARP_PACKAGE.physics.sfr import sfr_routed_restraint

    reach = Reach(length=10., width=3., bed_top=7.9, bed_thickness=.5, bed_k=1e-14,
                  slope=.001, manning_n=.03, cell=(0, 0, 0))
    package = SFRPackage(network=SFRNetwork(reaches=[reach], connections=[]),
                         inflow=[0.], lateral=[0.], reach_status=[-1], constant_stage=[8.])
    head = np.full((1, 1, 1), 8.03)
    result = sfr_routed_restraint(packages=[package], head=head, active=np.ones_like(head, dtype=bool),
                                 fixed=np.zeros_like(head, dtype=bool), labels=[0], candidate_labels={0},
                                 device=solver_device)
    assert result.restrained == {0}
    assert not result.floating
    np.testing.assert_allclose(result.component_exchange_response, [[6e-13]], rtol=1e-10, atol=0.)


def test_sfr_resident_history_and_restart(
    subtests, solver_device, request, tmp_path_factory
):
    for native_reference in [False, True]:
        for use_graph in [True, False]:
            with subtests.test(native_reference=native_reference, use_graph=use_graph):
                _check_sfr_resident_history_and_restart(
                    solver_device=solver_device,
                    use_graph=use_graph,
                    native_reference=native_reference,
                    request=request,
                    tmp_path=tmp_path_factory.mktemp("model"),
                )


def _check_sfr_resident_history_and_restart(*, solver_device, use_graph, native_reference, request, tmp_path):
    """Compare individual, contiguous, split and restarted resident histories.

    :param solver_device: Warp backend identifier.
    :param use_graph: Whether to capture and replay CUDA routing launches.
    :param native_reference: Also compare the accepted history with native MF6.
    :param request: Pytest request for the optional pinned executable.
    :param tmp_path: Isolated directory for the original native input files.
    :return: None.
    """
    reach = Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=.001,
                  slope=.001, manning_n=.03, cell=(0, 0, 1))
    network = SFRNetwork(reaches=[reach], connections=[])
    original = SFRPackage(network=network, inflow=[1.], lateral=[0.], storage_weight=1.,
                          depth_tolerance=1.e-10, initial_stage=[10.], use_graph=use_graph)
    settings = tuple((replace(original, inflow=[flow]),) for flow in (1., 2., 1.5, 3.))
    durations = [30., 60., 20., 80.]
    head0 = np.full((1, 1, 2), 9.)
    storage = dict(ss=.001, sy=0.)
    expected_heads, expected_results = [], []
    with build_history_model(solver_device=solver_device, package=original, initial=head0) as model:
        previous = head0
        for dt, packages in zip(durations, settings, strict=True):
            model.update_sfr_packages(packages=packages)
            model.update_initial_head(initial_head=previous)
            previous, info = model.solve(head_prev=previous, dt=dt, transient=True, **storage)
            assert info['converged']
            expected_heads.append(previous)
            expected_results.append(info['sfr_results'][0])

    with build_history_model(solver_device=solver_device, package=original, initial=head0) as model:
        contiguous, info = model.solve_transient_npf(head_prev=head0, dt=durations, sfr_forcing=settings, **storage)
        assert info['converged']
        router = model._session._npf662_workspace_holder['workspace'].sfr_routers[0]
        checkpoint = info['sfr_states'][0]
        assert router.resident_state is checkpoint
        np.testing.assert_array_equal(router.channel.upstream.numpy(), checkpoint.upstream)
        np.testing.assert_array_equal(router.channel.downstream.numpy(), checkpoint.downstream)
    np.testing.assert_allclose(contiguous, expected_heads, atol=1.e-9, rtol=0.)
    for expected, period in zip(expected_results, info['periods'], strict=True):
        actual = period['sfr_results'][0]
        for name in ('stage', 'upstream', 'outflow', 'exchange', 'storage', 'storage_volume'):
            np.testing.assert_allclose(getattr(actual, name), getattr(expected, name), atol=1.e-9, rtol=0.)

    with build_history_model(solver_device=solver_device, package=original, initial=head0) as model:
        first, prefix = model.solve_transient_npf(head_prev=head0, dt=durations[:2], sfr_forcing=settings[:2], **storage)
        assert prefix['converged']
        rest, suffix = model.solve_transient_npf(head_prev=first[-1], dt=durations[2:], sfr_forcing=settings[2:], **storage)
        assert suffix['converged']
    np.testing.assert_allclose(np.concatenate((first, rest)), contiguous, atol=1.e-9, rtol=0.)

    with build_history_model(solver_device=solver_device, package=original, initial=head0) as model:
        model.restore_sfr_state(states=prefix['sfr_states'])
        restarted, replay = model.solve_transient_npf(head_prev=first[-1], dt=durations[2:], sfr_forcing=settings[2:], **storage)
        assert replay['converged']
    np.testing.assert_allclose(restarted, rest, atol=1.e-9, rtol=0.)
    for name in ('upstream', 'downstream'):
        np.testing.assert_allclose(getattr(replay['sfr_states'][0], name),
                                   getattr(info['sfr_states'][0], name), atol=1.e-9, rtol=0.)
    if native_reference:
        compare_native_history(executable=request.getfixturevalue('pinned_mf6'), directory=tmp_path, package=original,
            durations=durations, settings=settings, initial=head0, ss=storage['ss'],
            heads=contiguous, results=expected_results)


def compare_native_history(*, executable, directory, package, durations, settings, initial, ss,
                           heads, results):
    """Run the same resident-history fixture through native MF6.

    :param executable: Pinned native executable.
    :param directory: Original model workspace.
    :param package: Initial native SFR geometry and channel state inputs.
    :param durations: Physical transient timestep lengths.
    :param settings: Per-timestep stream inflows.
    :param initial: Initial groundwater heads.
    :param ss: Confined specific storage.
    :param heads: Accepted DarcyWarp resident groundwater heads.
    :param results: Per-step DarcyWarp reach results.
    :return: None.
    """
    import flopy

    sim = flopy.mf6.MFSimulation(sim_name='resident', sim_ws=directory, exe_name=str(executable))
    flopy.mf6.ModflowTdis(simulation=sim, nper=len(durations),
                         perioddata=[(duration, 1, 1.) for duration in durations])
    flopy.mf6.ModflowIms(simulation=sim, outer_dvclose=1.e-12, inner_dvclose=1.e-13,
                         rcloserecord=[1.e-12, 'STRICT'], outer_maximum=100, inner_maximum=100)
    model = flopy.mf6.ModflowGwf(simulation=sim, modelname='gwf', save_flows=True)
    flopy.mf6.ModflowGwfdis(model=model, nlay=1, nrow=1, ncol=2, delr=10., delc=10., top=15., botm=0.)
    flopy.mf6.ModflowGwfic(model=model, strt=initial)
    flopy.mf6.ModflowGwfnpf(model=model, icelltype=0, k=1.)
    flopy.mf6.ModflowGwfsto(model=model, iconvert=0, ss=ss, transient={0: True})
    flopy.mf6.ModflowGwfchd(model=model, stress_period_data=[((0, 0, 0), float(initial[0, 0, 0]))])
    reach = package.network.reaches[0]
    data = [(0, reach.cell, reach.length, reach.width, reach.slope, reach.bed_top,
             reach.bed_thickness, reach.bed_k, reach.manning_n, 0, 1., 0)]
    flopy.mf6.ModflowGwfsfr(model=model, nreaches=1, packagedata=data, connectiondata=[(0,)],
        perioddata={index: [(0, 'INFLOW', step[0].inflow[0])] for index, step in enumerate(settings)},
        storage=True, initialstages=[(0, package.initial_stage[0])], maximum_depth_change=package.depth_tolerance,
        stage_filerecord='sfr.stg', budget_filerecord='sfr.cbc', save_flows=True)
    flopy.mf6.ModflowGwfoc(model=model, head_filerecord='gwf.hds', budget_filerecord='gwf.cbc',
                          saverecord=[('HEAD', 'ALL'), ('BUDGET', 'ALL')])
    sim.write_simulation(silent=True)
    ran, messages = sim.run_simulation(silent=True, report=True)
    assert ran, '\n'.join(messages)
    np.testing.assert_allclose(heads, model.output.head().get_alldata(), atol=1.e-7, rtol=0.)
    stages = flopy.utils.HeadFile(directory / 'sfr.stg', text='STAGE', precision='double').get_alldata()
    budgets = flopy.utils.CellBudgetFile(directory / 'sfr.cbc', precision='double')
    for index, (stage, routed) in enumerate(zip(stages, results, strict=True)):
        key = (0, index)
        np.testing.assert_allclose(routed.stage, stage.ravel(), atol=1.e-7, rtol=0.)
        for name, term, sign in (('upstream', 'EXT-INFLOW', 1.), ('exchange', 'GWF', 1.),
                                 ('outflow', 'EXT-OUTFLOW', -1.), ('storage', 'STORAGE', 1.)):
            comparison = budgets.get_data(text=term, kstpkper=key)[0]
            np.testing.assert_allclose(getattr(routed, name), sign * comparison['q'], atol=1.e-7, rtol=0.)


def test_resident_restart_and_rollback(subtests, solver_device, monkeypatch):
    with subtests.test("sfr_restart_and_rejected_timestep"):
        _check_sfr_restart_and_rejected_timestep(solver_device=solver_device)
    with subtests.test("sfr_failed_resident_step_retains_previous_network_state"):
        _check_sfr_failed_resident_step_retains_previous_network_state(
            solver_device=solver_device
        )
    with (
        subtests.test("periodic_sfr_verification_failure_rolls_back"),
        monkeypatch.context() as patch,
    ):
        _check_periodic_sfr_verification_failure_rolls_back(
            solver_device=solver_device, monkeypatch=patch
        )


def _check_sfr_restart_and_rejected_timestep(*, solver_device):
    """Restore accepted endpoint state and repeat a previously accepted step.

    :param solver_device: Warp CPU or CUDA fixture device.
    :return: None.
    """
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    reach = Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=.001,
                  slope=.001, manning_n=.03, cell=(0, 0, 1))
    network = SFRNetwork(reaches=[reach], connections=[])
    first = SFRPackage(network=network, inflow=[1.], lateral=[0.], storage_weight=1.,
                       depth_tolerance=1.e-10, initial_stage=[9.7])
    second = replace(first, inflow=[3.])
    shape = (1, 1, 2)
    initial = np.full(shape, 9.)
    conductivity = np.ones(shape)
    with WarpDarcySolver3D(nx=2, ny=1, nz=1, dx=10., dy=10., device=solver_device,
                          formulation='mf6_6_6_2_npf', implementation='fast', solver='kcycle') as model:
        model.build_from_layers(z_interfaces=np.array([[[15., 15.]], [[0., 0.]]]),
            kx_field=conductivity, ky_field=conductivity, kz_field=conductivity,
            active=np.ones(shape, dtype=bool), bc_mask=np.array([[[True, False]]]),
            bc_values=initial, initial_head=initial, sfr_packages=[first])
        controls = dict(transient=True, dt=20., ss=.0001, sy=0.)
        initial_stream = model.sfr_state()
        with pytest.raises(RuntimeError, match='Groundwater solve failed'):
            model.solve(head_prev=initial, max_outer=0, return_info=False, **controls)
        state_after_first_failure = model.sfr_state()[0]
        assert state_after_first_failure.network_id == initial_stream[0].network_id
        np.testing.assert_array_equal(state_after_first_failure.upstream, initial_stream[0].upstream)
        np.testing.assert_array_equal(state_after_first_failure.downstream, initial_stream[0].downstream)
        head, info = model.solve(head_prev=initial, **controls)
        assert info['converged']
        checkpoint = model.sfr_state()
        model.update_sfr_packages(packages=[second])
        model.update_initial_head(initial_head=head)
        _, rejected = model.solve(head_prev=head, max_outer=0, **controls)
        assert not rejected['converged']
        assert 'sfr_budget' not in rejected and 'sfr_results' not in rejected
        with pytest.raises(RuntimeError, match='Groundwater solve failed'):
            model.solve(head_prev=head, max_outer=0, return_info=False, **controls)
        workspace = model._session._npf662_workspace_holder['workspace']
        np.testing.assert_array_equal(workspace.head.numpy(), head.ravel())
        assert model.sfr_state() == checkpoint
        expected, accepted = model.solve(head_prev=head, **controls)
        assert accepted['converged']
        model.restore_sfr_state(states=checkpoint)
        model.update_initial_head(initial_head=head)
        actual, repeated = model.solve(head_prev=head, **controls)
        assert repeated['converged']
        np.testing.assert_allclose(actual, expected, atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(repeated['sfr_results'][0].outflow,
                                   accepted['sfr_results'][0].outflow, atol=1.e-12, rtol=0.)


def test_dry_stream_and_acceptance_modes(subtests, solver_device, monkeypatch):
    for mode in ["device", "independent", "periodic"]:
        with subtests.test(
            "exact_dry_stream_accepts_zero_absolute_tolerance", mode=mode
        ):
            _check_exact_dry_stream_accepts_zero_absolute_tolerance(
                solver_device=solver_device, mode=mode
            )
    with subtests.test("sfr_acceptance_modes"):
        _check_sfr_acceptance_modes(solver_device=solver_device)
    with (
        subtests.test("confined_storage_skips_setup_physical_reference"),
        monkeypatch.context() as patch,
    ):
        _check_confined_storage_skips_setup_physical_reference(monkeypatch=patch)


def _check_exact_dry_stream_accepts_zero_absolute_tolerance(*, solver_device, mode):
    """Accept exactly balanced zero-flow stream and groundwater equations.

    :param solver_device: Warp execution backend.
    :param mode: Public endpoint verification mode.
    :return: None.
    """
    reach = Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=.001,
                  slope=.001, manning_n=.03, cell=(0, 0, 1))
    package = SFRPackage(network=SFRNetwork(reaches=[reach], connections=[]), inflow=[0.], lateral=[0.])
    head = np.full((1, 1, 2), 9.)
    with build_history_model(solver_device=solver_device, package=package, initial=head) as model:
        _, info = model.solve(abs_tol_min=0., acceptance_mode=mode,
                              acceptance_interval=1 if mode == 'periodic' else None)
    assert info['converged']
    assert info['physical_acceptance']['sfr_physical_acceptance'][0]['continuity_scaled_rms'] == 0.


def _check_sfr_failed_resident_step_retains_previous_network_state(*, solver_device):
    """Reject a resident reach failure and preserve accepted network identity.

    :param solver_device: Warp CPU or CUDA backend fixture.
    :return: None.
    """
    reach = Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=.001,
                  slope=.001, manning_n=.03, cell=(0, 0, 1))
    network = SFRNetwork(reaches=[reach], connections=[])
    original = SFRPackage(network=network, inflow=[1.], lateral=[0.], storage_weight=1.,
                          initial_stage=[10.], depth_tolerance=1.e-10)
    rejected = replace(original, inflow=[2.], max_iterations=1)
    other = replace(original, network=SFRNetwork(reaches=[replace(reach, width=2.)], connections=[]))
    initial = np.full((1, 1, 2), 9.)
    with build_history_model(solver_device=solver_device, package=original, initial=initial) as model:
        _, info = model.solve_transient_npf(head_prev=initial, dt=[30., 60.], ss=.001, sy=0.,
                                           sfr_forcing=[(original,), (rejected,)], max_outer=5)
        assert not info['converged']
        assert info['accepted_steps'] == 1
        state = info['sfr_states'][0]
        np.testing.assert_array_equal(state.downstream, info['periods'][0]['sfr_results'][0].outflow)
        model.update_sfr_packages(packages=[other, original])
        assert model.sfr_state()[1] is state
        model.update_sfr_packages(packages=[other])
        with pytest.raises(ValueError, match='ordered network'):
            model.restore_sfr_state(states=(state,))
        model.update_sfr_packages(packages=[original])
        np.testing.assert_array_equal(model.sfr_state()[0].downstream, original.initial_state().downstream)


def _check_sfr_acceptance_modes(*, solver_device):
    """Verify periodic and independent histories against the default device history.

    :param solver_device: Warp CPU or CUDA fixture.
    :return: None.
    """
    reach = Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=.001,
                  slope=.001, manning_n=.03, cell=(0, 0, 1))
    package = SFRPackage(network=SFRNetwork(reaches=[reach], connections=[]), inflow=[1.],
                         lateral=[0.], storage_weight=1., initial_stage=[10.], depth_tolerance=1.e-10)
    initial = np.full((1, 1, 2), 9.)
    expected = None
    runs = [('device', None, [False, False], 'device'), ('independent', None, [True, True], 'device'),
            ('periodic', 2, [False, True], 'device'), ('device', None, [False, False], 'cpu')]
    for mode, interval, scheduled, backend in runs:
        configured = replace(package, routing_backend=backend)
        with build_history_model(solver_device=solver_device, package=configured, initial=initial) as model:
            heads, info = model.solve_transient_npf(head_prev=initial, dt=[30., 60.], ss=.001, sy=0.,
                acceptance_mode=mode, acceptance_interval=interval)
            assert info['converged']
            assert [row['independent_audit_performed'] for row in info['periods']] == scheduled
            assert all(row['physical_acceptance']['sfr_physical_acceptance'][0]['accepted'] for row in info['periods'])
            if expected is None:
                expected = heads
            elif backend == 'cpu':
                np.testing.assert_allclose(heads, expected, atol=1.e-12, rtol=0.)
                if solver_device.startswith('cuda'):
                    assert all(row['sfr_routing_transfers']['sparse_device_to_host'] > 0 for row in info['periods'])
            else:
                np.testing.assert_array_equal(heads, expected)


def _check_confined_storage_skips_setup_physical_reference(*, monkeypatch):
    """Avoid a duplicate complete CPU residual on a storage-grounded timestep.

    :param monkeypatch: Patches the independent evaluator to detect attempted calls.
    :return: None.
    """
    from DARCY_WARP_PACKAGE.validation.npf662_transient_reference import NPF662TransientReference

    def unexpected_evaluation(*args, **kwargs):
        """Fail if production constructs the complete physical oracle during the solve."""
        pytest.fail('Device mode evaluated the complete independent groundwater equations')

    monkeypatch.setattr(NPF662TransientReference, 'evaluate', unexpected_evaluation)
    reach = Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=.001,
                  slope=.001, manning_n=.03, cell=(0, 0, 1))
    package = SFRPackage(network=SFRNetwork(reaches=[reach], connections=[]), inflow=[1.],
                         lateral=[0.], storage_weight=1., initial_stage=[10.])
    initial = np.full((1, 1, 2), 9.)
    with build_history_model(solver_device='cpu', package=package, initial=initial) as model:
        _, info = model.solve(transient=True, head_prev=initial, dt=30., ss=.001, sy=0.,
                              npf_device_native=False, acceptance_mode='device')
    assert info['converged'] and not info['independent_audit_performed']


def _check_periodic_sfr_verification_failure_rolls_back(*, solver_device, monkeypatch):
    """Prevent a failed scheduled verification from advancing either physical state.

    :param solver_device: Warp CPU or CUDA fixture.
    :param monkeypatch: Pytest patch helper.
    :return: None.
    """
    from DARCY_WARP_PACKAGE.solvers.npf662_history import DeviceHistoryReference

    actual = DeviceHistoryReference.evaluate

    def reject(reference, *, head, **tolerances):
        """Force failure of the second-step independent verification."""
        checks, fields = actual(reference, head=head, **tolerances)
        checks['independent_accepted'] = False
        return checks, fields

    monkeypatch.setattr(DeviceHistoryReference, 'evaluate', reject)
    reach = Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=.001,
                  slope=.001, manning_n=.03, cell=(0, 0, 1))
    package = SFRPackage(network=SFRNetwork(reaches=[reach], connections=[]), inflow=[1.],
                         lateral=[0.], storage_weight=1., initial_stage=[10.], depth_tolerance=1.e-10)
    initial = np.full((1, 1, 2), 9.)
    with build_history_model(solver_device=solver_device, package=package, initial=initial) as model:
        heads, info = model.solve_transient_npf(head_prev=initial, dt=[30., 60.], ss=.001, sy=0.,
                                               acceptance_mode='periodic', acceptance_interval=2)
        assert info['accepted_steps'] == 1
        assert not info['converged']
        assert info['periods'][1]['stop_reason'] == 'independent_acceptance_failed'
        np.testing.assert_array_equal(info['accepted_head'], heads[0])
        workspace = model._session._npf662_workspace_holder['workspace']
        np.testing.assert_array_equal(workspace.head.numpy(), heads[0].ravel())
        np.testing.assert_array_equal(info['sfr_states'][0].downstream,
                                     info['periods'][0]['sfr_results'][0].outflow)


def test_corrupted_device_stream_endpoint_is_rejected(
    subtests, solver_device, monkeypatch
):
    for field in ["exchange", "storage", "courant", "connection", "groundwater"]:
        with subtests.test(field=field), monkeypatch.context() as patch:
            _check_corrupted_device_stream_endpoint_is_rejected(
                solver_device=solver_device, field=field, monkeypatch=patch
            )


def _check_corrupted_device_stream_endpoint_is_rejected(*, solver_device, field, monkeypatch):
    """Reject corrupted device outputs during production physical acceptance.

    :param solver_device: Warp CPU or CUDA fixture.
    :param field: Device output to corrupt immediately before its physical audit.
    :param monkeypatch: Pytest patch helper.
    :return: None.
    """
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662Workspace

    real_check = NPF662Workspace.check_sfr_endpoint

    def corrupt(workspace, *, absolute, relative):
        """Inject an error into one device buffer, then invoke the real check."""
        router = workspace.sfr_routers[0]
        if field == 'storage' or field == 'courant':
            values = router.diagnostics.numpy().copy()
            column = 0 if field == 'storage' else 2
            values[0, column] = 0. if field == 'courant' else values[0, column] + .01
            router.diagnostics.assign(values)
        elif field == 'groundwater':
            values = workspace.sfr_cells.numpy().copy()
            values[1, 0] += .01
            workspace.sfr_cells.assign(values)
        else:
            array = router.exchange if field == 'exchange' else router.connections.edge_rates
            values = array.numpy().copy()
            values[0] += .01
            array.assign(values)
        return real_check(workspace, absolute=absolute, relative=relative)

    monkeypatch.setattr(NPF662Workspace, 'check_sfr_endpoint', corrupt)
    reach = Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=.001,
                  slope=.001, manning_n=.03, cell=(0, 0, 1))
    network = SFRNetwork(reaches=[reach, replace(reach, bed_top=8.0)], connections=[(0, 1, 1.)])
    package = SFRPackage(network=network, inflow=[1., 0.], lateral=[0., 0.], storage_weight=1.,
                         initial_stage=[10., 8.5], depth_tolerance=1.e-10)
    initial = np.full((1, 1, 2), 9.)
    with build_history_model(solver_device=solver_device, package=package, initial=initial) as model:
        _, info = model.solve(head_prev=initial, dt=30., transient=True, ss=.001, sy=0.)
        assert not info['converged']
        assert not info['independent_audit_performed']
        assert info['stop_reason'] == 'sfr_physical_acceptance_failed'
        assert model._sfr_states == {}


def test_tabular_rating_inversion(subtests, solver_device):
    with subtests.test("tabular_depth_dry_start_fallback"):
        _check_tabular_depth_dry_start_fallback()
    for iterations in [2, 100]:
        for acceptance_mode in ["device", "independent"]:
            with subtests.test(
                "public_tabular_inversion_convergence",
                iterations=iterations,
                acceptance_mode=acceptance_mode,
            ):
                _check_public_tabular_inversion_convergence(
                    solver_device=solver_device,
                    acceptance_mode=acceptance_mode,
                    iterations=iterations,
                )


def _check_tabular_depth_dry_start_fallback():
    """Check native Manning continuity when the dry-start derivative vanishes.

    :return: None.
    """
    reach = Reach(length=100., width=2., bed_top=10., bed_thickness=.5, bed_k=0.,
        slope=.001, manning_n=.03, cross_section=((0., .8, 1.), (.4, .5, 1.2),
            (.8, 0., .9), (1.2, 0., .7), (1.6, .3, 1.5), (2., .7, 2.)))
    target = 2.5
    depth = manning_depth(flow=target, reach=reach, depth_tolerance=1.e-10, max_iterations=200)
    assert 0. < depth < 5.
    np.testing.assert_allclose(manning_flow(depth=depth, reach=reach), target, atol=1.e-9, rtol=0.)


def _check_public_tabular_inversion_convergence(*, solver_device, acceptance_mode, iterations):
    """Require Manning continuity through the public coupled solver.

    :param solver_device: Warp execution device.
    :param acceptance_mode: Production or additional independent verification.
    :param iterations: Reach inversion iteration cap.
    :return: None.
    """
    reach = Reach(length=100., width=2., bed_top=10., bed_thickness=.5, bed_k=0.,
        slope=.001, manning_n=.03, cell=(0, 0, 1), cross_section=((0., .8, 1.), (.4, .5, 1.2),
            (.8, 0., .9), (1.2, 0., .7), (1.6, .3, 1.5), (2., .7, 2.)))
    package = SFRPackage(network=SFRNetwork(reaches=[reach], connections=[]),
                         inflow=[2.5], lateral=[0.], depth_tolerance=1.e-10, max_iterations=iterations)
    initial = np.full((1, 1, 2), 9.)
    with build_history_model(solver_device=solver_device, package=package, initial=initial) as model:
        _, info = model.solve(acceptance_mode=acceptance_mode)
    assert info['converged'] == (iterations == 100)
    if iterations == 100:
        depth = info['sfr_results'][0].depth[0]
        assert depth == pytest.approx(1.45667331622, abs=1.e-9)
        assert manning_flow(depth=depth, reach=reach) == pytest.approx(2.5, abs=1.e-9)


def test_transient_continuity_and_courant_limits(subtests):
    for iteration_options in [(1, 100), (100, 1)]:
        with subtests.test(
            "sfr_transient_rejects_iteration_exhaustion",
            iteration_options=iteration_options,
        ):
            _check_sfr_transient_rejects_iteration_exhaustion(
                iteration_options=iteration_options
            )
    with subtests.test("zero_outflow_cannot_hide_transient_continuity_residual"):
        _check_zero_outflow_cannot_hide_transient_continuity_residual()
    for dt in [0.5, 40.0]:
        with subtests.test("storage_release_both_courant_branches", dt=dt):
            _check_storage_release_both_courant_branches(dt=dt)


def _check_sfr_transient_rejects_iteration_exhaustion(*, iteration_options):
    """Reject independent exhaustion of the discharge and exchange iterations.

    :param iteration_options: Native discharge and exchange iteration limits.
    :return: None.
    """
    reach = Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=.001,
                  slope=.001, manning_n=.03)
    max_iterations, max_picard = iteration_options
    with pytest.raises(SFRConvergenceError):
        solve_transient_reach(reach=reach, upstream=3., lateral=0., head=9., connected=True,
            old_in=1., old_out=.8, dt=20., weight=1., unit_conversion=1.,
            depth_tolerance=1.e-10, max_iterations=max_iterations, max_picard=max_picard)


def _check_zero_outflow_cannot_hide_transient_continuity_residual():
    """Reject a dry step whose discrete storage demand exceeds its supply.

    :return: None.
    """
    reach = Reach(length=100., width=2., bed_top=10., bed_thickness=.5, bed_k=0.,
                  slope=.001, manning_n=.03)
    with pytest.raises(SFRConvergenceError):
        solve_transient_reach(reach=reach, upstream=1.5, lateral=0., head=10., connected=False,
            old_in=0., old_out=0., dt=1., weight=1., unit_conversion=1.,
            depth_tolerance=1.e-10, max_iterations=100, max_picard=100)


def _check_storage_release_both_courant_branches(*, dt):
    """Verify numerical storage release independently under both temporal schemes.

    :param dt: Small or large step for the same hydraulic geometry.
    :return: None.
    """
    reach = Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=0.,
                  slope=.001, manning_n=.03)
    original, upstream, weight = 1., 1.02, .7
    result = solve_transient_reach(reach=reach, upstream=upstream, lateral=0., head=9., connected=False,
        old_in=original, old_out=original, dt=dt, weight=weight, unit_conversion=1.,
        depth_tolerance=1.e-10, max_iterations=100, max_picard=100)
    assert (result.courant > 1.) == (dt > 1.)
    aa = reach.width * manning_depth(flow=original, reach=reach)
    ac = reach.width * manning_depth(flow=upstream, reach=reach)
    ad = reach.width * manning_depth(flow=result.outflow, reach=reach)
    if result.courant > 1.:
        release = (aa - ac) * reach.length / dt
        flow_difference = result.outflow - upstream
    else:
        release = (2. * aa - ac - ad) * .5 * reach.length / dt
        flow_difference = weight * (result.outflow - upstream)
    assert result.storage == pytest.approx(release, abs=1.e-12)
    assert flow_difference == pytest.approx(release, abs=1.e-10)


def test_diversions_supply_and_shared_cells(subtests, solver_device):
    for rates in [(0.0, 0.0), (2.0, 3.0), (2.0, 8.0)]:
        with subtests.test(
            "diversion_only_routes_conserve_external_outflow", rates=rates
        ):
            _check_diversion_only_routes_conserve_external_outflow(
                solver_device=solver_device, rates=rates
            )
    with subtests.test("surface_water_sinks_follow_native_supply_order"):
        _check_surface_water_sinks_follow_native_supply_order(
            solver_device=solver_device
        )
    with subtests.test("sparse_exchange_shared_cells_status_change_and_remap"):
        _check_sparse_exchange_shared_cells_status_change_and_remap(solver_device)


def _check_diversion_only_routes_conserve_external_outflow(*, solver_device, rates):
    """Conserve the released flow when a source has only diversion edges.

    :param solver_device: Warp CPU or CUDA backend fixture.
    :param rates: Two requested diversion allocations.
    :return: None.
    """
    reach = Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=0.,
                  slope=.001, manning_n=.03)
    network = SFRNetwork(reaches=[reach] * 4, connections=[(1, 3, 1.), (2, 3, 1.)],
        diversions=[(0, 1, 'UPTO'), (0, 2, 'THRESHOLD')])
    package = SFRPackage(network=network, inflow=[10., 0., 0., 0.], lateral=np.zeros(4),
                         diversion_values=rates)
    for device in (None, solver_device):
        head = np.ones((1, 1))
        result = package.evaluate(head=head, active=head == 1., fixed=head == 0., device=device)
        transferred = np.zeros(4)
        np.add.at(transferred, network.connection_sources, result.connection_flows)
        np.testing.assert_allclose(result.outflow, transferred + result.outlet, atol=1.e-13, rtol=0.)
        np.testing.assert_allclose(result.outlet, [10. - sum(rates), 0., 0., sum(rates)], atol=1.e-13, rtol=0.)
        assert result.outlet.sum() == 10.


def test_native_sfr2_trailing_wave_initialization(*, solver_device):
    """Check dry-recession wave grouping and Brooks–Corey velocities.

    :param solver_device: Warp CPU or CUDA fixture device.
    :return: None.
    """
    from DARCY_WARP_PACKAGE.physics.sfr2_waves import initialize_trailing_waves

    previous_theta = .3
    residual, saturated = .1, .5
    vertical_k, epsilon = .05, 4.
    old_flux = vertical_k * ((previous_theta - residual) / (saturated - residual)) ** epsilon
    counts, waves, flags = initialize_trailing_waves(previous_theta=[previous_theta, previous_theta],
        new_flux=[0., old_flux - 1.e-12], residual=residual, saturated=saturated,
        vertical_k=vertical_k, epsilon=epsilon, ntrail=4, device=solver_device)
    np.testing.assert_array_equal(counts, [4, 1])
    theta = previous_theta - 1.e-8 - np.array([0., 2., 5., 9.]) * (previous_theta - residual) / 9.
    theta = np.maximum(theta, residual + 1.e-6)
    np.testing.assert_allclose(waves[0, :, 0], theta, atol=1.e-14, rtol=0.)
    relative = (theta - residual) / (saturated - residual)
    np.testing.assert_allclose(waves[0, :, 1], vertical_k * relative ** epsilon, atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(waves[0, 0, 2], epsilon * vertical_k * relative[0] ** (epsilon - 1.)
                               / (saturated - residual), atol=1.e-14, rtol=0.)
    np.testing.assert_array_equal(waves[0, 1:, 2:], 0.)
    np.testing.assert_array_equal(flags[0], [[0, 1], [3, 0], [0, 0], [0, 0]])


def _check_surface_water_sinks_follow_native_supply_order(*, solver_device):
    """Check runoff priority, fully limited evaporation and a dry endpoint.

    :param solver_device: Warp CPU or CUDA backend fixture.
    :return: None.
    """
    from DARCY_WARP_PACKAGE.physics.sfr import audit_stream_endpoint

    reach = Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=0.,
                  slope=.001, manning_n=.03)
    network = SFRNetwork(reaches=[reach] * 3, connections=[])
    package = SFRPackage(network=network, inflow=[1., 1., 0.], lateral=[-2., -.4, 0.],
                         rainfall=[.2, .2, 0.], evaporation=[1., 1., 1.])
    head = np.ones((1, 1))
    active = head == 1.
    fixed = head == 0.
    result = package.evaluate(head=head, active=active, fixed=fixed, device=solver_device)
    np.testing.assert_allclose(result.runoff, [-1.2, -.4, 0.], atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(result.evaporation, [0., .8, 0.], atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(result.outlet, 0., atol=1.e-13, rtol=0.)
    audit = audit_stream_endpoint(package=package, result=result, head=head, active=active, fixed=fixed,
                                  absolute=1.e-11, relative=1.e-11)
    assert audit['accepted']


def _check_sparse_exchange_shared_cells_status_change_and_remap(solver_device):
    """Keep signed and gross rates across coincident packages and network replacement."""
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    shape = (2, 3, 11)
    head = np.full(shape, 10.)
    fixed = np.zeros(shape, dtype=bool)
    fixed[:, :, 0] = True
    shared = (0, 1, 7)
    reach = Reach(length=10., width=3., bed_top=9.6, bed_thickness=.5, bed_k=.001,
                  slope=.001, manning_n=.03, cell=shared)
    branches = SFRNetwork(reaches=[reach, replace(reach, cell=None), replace(reach, cell=(0, 0, 0))],
                          connections=[(0, 1, .25), (0, 2, .75)])
    split = SFRPackage(network=branches, inflow=[1., 0., 0.], lateral=[0.] * 3,
                       unit_conversion=86400., depth_tolerance=1.e-10)
    losing = SFRPackage(network=SFRNetwork([replace(reach, bed_top=10.5)], []),
                        inflow=[2.], lateral=[0.], unit_conversion=86400., depth_tolerance=1.e-10)
    k = np.ones(shape)
    with WarpDarcySolver3D(nx=11, ny=3, nz=2, dx=10., dy=10., device=solver_device,
                           formulation='mf6_6_6_2_npf', implementation='fast', solver='kcycle') as model:
        interfaces = np.broadcast_to(np.array([15., 5., 0.])[:, None, None], (3, 3, 11)).copy()
        model.build_from_layers(z_interfaces=interfaces, kx_field=k, ky_field=k, kz_field=k,
            active=np.ones_like(fixed), bc_mask=fixed, bc_values=head, initial_head=head,
            sfr_packages=[split, losing])
        for status, fraction in (([1, 1, 1], .25), ([1, 1, 0], 1.)):
            model.update_sfr_packages(packages=[replace(split, reach_status=status), losing])
            _, info = model.solve(acceptance_mode='independent')
            assert info['converged']
            assert info['sfr_routing_work']['exchange_slots'] == 1
            a, b = info['sfr_results']
            assert a.upstream[1] == pytest.approx(fraction * a.outflow[0])
            assert a.exchange[0] > 0. > b.exchange[0]
            assert info['sfr_budget']['inflow'] == pytest.approx(-b.exchange[0])
            assert info['sfr_budget']['outflow'] == pytest.approx(a.exchange[0])
        for cell in ((1, 2, 5), None):
            new_network = SFRNetwork([replace(reach, cell=cell)], [])
            model.update_sfr_packages(packages=[replace(losing, network=new_network)])
            _, info = model.solve(acceptance_mode='independent')
            assert info['converged']
            assert info['sfr_routing_work']['exchange_slots'] == int(cell is not None)
            rhs = info['sfr_results'][0].groundwater_rhs
            assert np.count_nonzero(rhs) == int(cell is not None)
            if cell is not None:
                assert rhs[cell] < 0.
