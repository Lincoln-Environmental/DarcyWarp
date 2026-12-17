# SPDX-License-Identifier: AGPL-3.0-or-later
"""Equation checks for the isolated rectangular SFR port."""
import math

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.physics.sfr import (
    Reach, SFRNetwork, channel_smoothing, groundwater_exchange,
    kinematic_residual, kinematic_storage, manning_depth, manning_flow,
    sfr2_rectangular_infiltration, sfr2_unsat_bottom_flow, solve_steady_reach,
)


def make_reach(cell=None, bed_k=0.001):
    return Reach(100.0, 2.0, 10.0, 0.5, bed_k, 0.001, 0.03, cell)


def test_manning_exchange_and_midpoint(subtests):
    with subtests.test("manning_and_smoothing"):
        _check_manning_and_smoothing()
    with subtests.test("exchange_bed_clipping_and_fixed_cells"):
        _check_exchange_bed_clipping_and_fixed_cells()
    for head, upstream, lateral in [
        (9.0, 1.0, 0.2),
        (12.0, 0.3, 0.0),
        (12.0, 0.0, 0.0),
        (8.0, 0.01, 0.0),
        (8.0, 0.0, 0.0),
    ]:
        with subtests.test(
            "steady_midpoint_and_water_balance",
            head=head,
            upstream=upstream,
            lateral=lateral,
        ):
            _check_steady_midpoint_and_water_balance(head, upstream, lateral)
    with subtests.test("no_exchange_midpoint"):
        _check_no_exchange_midpoint()


def _check_manning_and_smoothing():
    reach = make_reach()
    depth = 0.4
    expected = 2.0 * depth ** (5.0 / 3.0) * math.sqrt(0.001) / 0.03
    assert manning_flow(depth, reach) == pytest.approx(expected)
    assert manning_depth(expected, reach) == pytest.approx(depth)
    assert channel_smoothing(-1.0) == 0.0
    assert channel_smoothing(0.0) == 0.0
    assert channel_smoothing(5.0e-6) == pytest.approx(0.75)
    assert channel_smoothing(1.0e-5) == 1.0


def _check_exchange_bed_clipping_and_fixed_cells():
    reach = make_reach()
    conductance = 0.001 * 100.0 * 2.0 / 0.5
    assert groundwater_exchange(0.2, 11.0, reach) == pytest.approx(conductance * 0.8)
    assert groundwater_exchange(0.2, 8.0, reach) == pytest.approx(-conductance * 0.7)
    assert groundwater_exchange(0.2, 9.5, reach) == pytest.approx(-conductance * 0.7)
    assert groundwater_exchange(0.2, 11.0, reach, connected=False) == 0.0
    assert groundwater_exchange(0.0, 11.0, reach) == 0.0


def _check_steady_midpoint_and_water_balance(head, upstream, lateral):
    reach = make_reach()
    result = solve_steady_reach(reach, upstream=upstream, lateral=lateral, head=head)
    assert result.depth >= 0.0
    assert result.outflow >= 0.0
    assert result.exchange >= -(upstream + lateral)
    assert result.outflow == pytest.approx(upstream + lateral + result.exchange, abs=1.0e-11)
    midpoint = upstream + 0.5 * lateral + 0.5 * result.exchange
    if result.outflow > 0.0 or upstream + lateral == 0.0:
        assert manning_flow(result.depth, reach) == pytest.approx(midpoint, abs=1.0e-8)
    if head == 12.0 and upstream == 0.0:
        assert result.exchange > 0.0
    if head == 8.0 and upstream == 0.01:
        assert result.outflow == 0.0


def _check_no_exchange_midpoint():
    reach = make_reach()
    result = solve_steady_reach(reach, upstream=1.0, lateral=0.4, head=9.0, connected=False)
    assert result.depth == pytest.approx(manning_depth(1.2, reach))
    assert result.outflow == pytest.approx(1.4)
    assert result.exchange == 0.0


def network_fixture():
    # Deliberately non-topological numbering, a split and a confluence,
    # two reaches sharing one groundwater cell, and an external reach.
    reaches = [
        make_reach((0, 0, 0)), make_reach(None),
        make_reach((0, 0, 1)), make_reach((0, 0, 0)),
    ]
    network = SFRNetwork(reaches, [(3, 1, 0.25), (3, 2, 0.75),
                                  (1, 0, 1.0), (2, 0, 1.0)])
    heads = np.array([[[9.0, 12.0]]])
    inflow = np.array([0.0, 0.0, 0.0, 2.0])
    lateral = np.array([0.1, 0.1, 0.1, 0.1])
    return network, heads, inflow, lateral


def test_network_topology_and_masks(subtests):
    with subtests.test("network_mass_balance_and_duplicate_groundwater_cell"):
        _check_network_mass_balance_and_duplicate_groundwater_cell()
    with subtests.test("network_rejects_cycle_and_incomplete_split"):
        _check_network_rejects_cycle_and_incomplete_split()
    with subtests.test("network_masks"):
        _check_network_masks()


def _check_network_mass_balance_and_duplicate_groundwater_cell():
    network, heads, inflow, lateral = network_fixture()
    result = network.solve_steady(heads, inflow=inflow, lateral=lateral)
    assert result.upstream[1] == pytest.approx(0.25 * result.outflow[3])
    assert result.upstream[2] == pytest.approx(0.75 * result.outflow[3])
    assert result.upstream[0] == pytest.approx(result.outflow[1] + result.outflow[2])
    assert result.groundwater_rhs[0, 0, 0] == pytest.approx(-result.exchange[0] - result.exchange[3])
    assert result.groundwater_rhs[0, 0, 1] == pytest.approx(-result.exchange[2])
    assert np.sum(result.outlet) + np.sum(result.groundwater_rhs) == pytest.approx(
        np.sum(inflow) + np.sum(lateral), abs=1.0e-11)


def test_routed_linear_recovery(subtests, solver_device):
    for transient in [False, True]:
        with subtests.test(
            "sparse_sfr_recovery_routes_downstream_only", transient=transient
        ):
            _check_sparse_sfr_recovery_routes_downstream_only(transient=transient)
    with subtests.test("coupled_sfr_recovers_after_unusable_linear_directions"):
        _check_coupled_sfr_recovers_after_unusable_linear_directions(
            solver_device=solver_device
        )
    with subtests.test("sfr_routed_correction_cap_preserves_branch_crossings"):
        _check_sfr_routed_correction_cap_preserves_branch_crossings(
            solver_device=solver_device
        )


def _check_sparse_sfr_recovery_routes_downstream_only(*, transient):
    """Match full-route derivatives for non-topological reach IDs, diversions and storage.

    :param transient: Include a passive channel history in both evaluations.
    :return: None.
    """
    from types import SimpleNamespace
    from DARCY_WARP_PACKAGE.physics.sfr import ChannelState, SFRPackage
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import routed_sfr_jacobian

    reaches = [make_reach(cell=(0, 0, column)) for column in (0, 1, 1, 2, 3, 0)]
    network = SFRNetwork(reaches=reaches, connections=[(5, 2, 1.), (2, 0, 1.), (1, 0, 1.)],
                         diversions=[(5, 1, 'FRACTION')])
    head = np.array([[[11., 10.7, 10.4, 10.2]]])
    active = np.ones(head.shape, dtype=bool)
    fixed = np.zeros_like(active)
    inflow = np.array([0., 0., 0., 2., 1., 3.])
    history = ChannelState(upstream=np.ones(6), downstream=np.ones(6), network_id=network.fingerprint)
    package = SFRPackage(network=network, inflow=inflow, lateral=np.zeros(6),
                         diversion_values=np.array([.2]), storage_weight=1. if transient else None,
                         previous=history if transient else None, timestep=500. if transient else None)
    case = SimpleNamespace(active=active, fixed=fixed, sfr_packages=(package,))
    counts = dict(network_routing_evaluations=0, reach_routing_evaluations=0)
    derivative = routed_sfr_jacobian(case=case, head=head, metrics=counts)
    baseline = package.evaluate(head=head, active=active, fixed=fixed, device='cpu').groundwater_rhs.ravel()
    full = np.empty((head.size, head.size))
    for column in range(head.size):
        shifted = head.copy()
        shifted.ravel()[column] += 1.e-4
        rates = package.evaluate(head=shifted, active=active, fixed=fixed, device='cpu').groundwater_rhs.ravel()
        full[:, column] = (baseline - rates) / 1.e-4
    np.testing.assert_allclose(derivative.toarray(), full, atol=1.e-11, rtol=0.)
    assert counts == dict(network_routing_evaluations=5, reach_routing_evaluations=15)


def _check_coupled_sfr_recovers_after_unusable_linear_directions(*, solver_device):
    """Exercise routed recovery when the normal directions fail their linear gate.

    :param solver_device: Warp CPU or CUDA device.
    :return: None.
    """
    from DARCY_WARP_PACKAGE.physics.sfr import SFRPackage
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    shape = (1, 1, 6)
    conduit = np.ones(shape)
    fixed = np.array([[[True, False, False, False, False, True]]])
    initial = np.array([[[12., 11.2, 10., 11.5, 10.5, 10.]]])
    network = SFRNetwork(reaches=[make_reach(cell=(0, 0, i)) for i in range(1, 5)],
                         connections=[(i, i + 1, 1.) for i in range(3)])
    package = SFRPackage(network=network, inflow=np.array([4., 0., 0., 0.]), lateral=np.zeros(4),
                         depth_tolerance=1.e-9)
    with WarpDarcySolver3D(nx=6, ny=1, nz=1, dx=1., dy=1., device=solver_device,
                           implementation='fast', formulation='mf6_6_6_2_npf') as model:
        model.build_from_layers(z_interfaces=np.array([[[14.] * 6], [[0.] * 6]]),
            kx_field=conduit, ky_field=conduit, kz_field=conduit, active=np.ones(shape, dtype=bool),
            bc_mask=fixed, bc_values=initial, initial_head=initial, sfr_packages=(package,))
        ordinary, expected = model.solve(return_info=True, npf_preconditioner='diagonal')
        assert expected['converged']
        model.update_initial_head(initial_head=initial)
        constrained, actual = model.solve(return_info=True, npf_preconditioner='diagonal',
            max_cycles=1, max_outer=25, npf_krylov_method='fgmres',
            npf_newton_controls=NPF662NewtonControls(linear_minimum_reduction=.9999))
    assert actual['converged']
    np.testing.assert_allclose(constrained, ordinary, atol=1.e-7, rtol=0.)
    assert any(entry['accepted'] for entry in actual['routed_sfr_recovery'])


@pytest.mark.parametrize('reject_first', [False, True])
@pytest.mark.parametrize('transient', [False, True])
def test_sfr_cudss_first_uses_checked_directions(*, solver_device, monkeypatch, reject_first, transient):
    """Check CUDA direction ordering, fallback and the coupled endpoint.

    :param solver_device: Warp test device.
    :param monkeypatch: Pytest fixture for first-direction rejection.
    :param reject_first: Reject the first sparse correction before its line search.
    :param transient: Include groundwater storage in the coupled solve.
    :return: None.
    """
    import warp as wp

    from DARCY_WARP_PACKAGE.physics.sfr import SFRPackage
    from DARCY_WARP_PACKAGE.solvers import npf662_newton
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    if not wp.get_device(ident=solver_device).is_cuda:
        pytest.skip('cuDSS-first direction ordering requires CUDA')
    pytest.importorskip('nvmath.sparse.advanced')
    shape = (1, 1, 4)
    conductivity = np.ones(shape)
    initial = np.array([[[12., 11.2, 10.5, 10.]]])
    fixed = np.array([[[True, False, False, True]]])
    network = SFRNetwork(reaches=[make_reach(cell=(0, 0, i)) for i in (1, 2)],
                         connections=[(0, 1, 1.)])
    package = SFRPackage(network=network, inflow=np.array([4., 0.]), lateral=np.zeros(2),
                         depth_tolerance=1.e-9)
    sparse_step = npf662_newton.stream_recovery_step

    def reject_once(**options):
        monkeypatch.setattr(npf662_newton, 'stream_recovery_step', sparse_step)
        return dict(linear_accepted=False, stopping='test rejection', recovery_seconds=0.)

    solve_options = dict(return_info=True, npf_krylov_method='fgmres', npf_preconditioner='diagonal')
    if transient:
        solve_options.update(transient=True, head_prev=initial, dt=1., ss=.1, sy=0.)
    with WarpDarcySolver3D(nx=4, ny=1, nz=1, dx=1., dy=1., device=solver_device,
                           implementation='fast', formulation='mf6_6_6_2_npf') as model:
        model.build_from_layers(z_interfaces=np.array([[[14.] * 4], [[0.] * 4]]),
            kx_field=conductivity, ky_field=conductivity, kz_field=conductivity,
            active=np.ones(shape, dtype=bool), bc_mask=fixed, bc_values=initial,
            initial_head=initial, sfr_packages=(package,))
        expected_head, expected = model.solve(**solve_options)
        model.update_initial_head(initial_head=initial)
        if reject_first:
            monkeypatch.setattr(npf662_newton, 'stream_recovery_step', reject_once)
        actual_head, actual = model.solve(**solve_options,
            npf_newton_controls=npf662_newton.NPF662NewtonControls(sfr_cudss_first=True))
    assert expected['converged'] and actual['converged']
    np.testing.assert_allclose(actual_head, expected_head, atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(actual['sfr_results'][0].exchange, expected['sfr_results'][0].exchange,
                               atol=1.e-8, rtol=0.)
    first, *following = actual['outer_history'][0]['attempts']
    assert first['direction'] == 'routed_sfr_recovery'
    if reject_first:
        assert first['stopping'] == 'test rejection'
        assert any(attempt['krylov'] > 0 for attempt in following)
    else:
        assert first['linear_backend'] == 'cudss' and first['search']['accepted']
        assert not following


def _check_sfr_routed_correction_cap_preserves_branch_crossings(*, solver_device):
    """Cap confined, wet, drying and rewetting corrections on the solve device.

    :param solver_device: Warp test device.
    :return: None.
    """
    import warp as wp

    from DARCY_WARP_PACKAGE.solvers.npf662_kernels import correction_limits

    def floats(*, values):
        return wp.array(data=values, dtype=wp.float64, device=solver_device)

    delta = floats(values=[-800., 700., -5., -6., 4., 12., 3.])
    head = floats(values=[-20., -800., 4., -10., -4., -9., 4.])
    bottom = floats(values=[0.] * 7)
    types = wp.array(data=[1, 1, 1, 0, 1, 1, 1], dtype=wp.int32, device=solver_device)
    maximum = wp.zeros(shape=2, dtype=wp.float64, device=solver_device)
    wp.launch(kernel=correction_limits, dim=delta.size,
              inputs=[delta, head, bottom, types, maximum], device=solver_device)
    np.testing.assert_array_equal(maximum.numpy(), [800., 12.])


def _check_network_rejects_cycle_and_incomplete_split():
    reaches = [make_reach(), make_reach()]
    with pytest.raises(ValueError, match="cycle"):
        SFRNetwork(reaches, [(0, 1, 1.0), (1, 0, 1.0)])
    with pytest.raises(ValueError, match="sum to one"):
        SFRNetwork(reaches, [(0, 1, 0.8)])


def _check_network_masks():
    network, heads, inflow, lateral = network_fixture()
    fixed = np.array([[[True, False]]])
    active = np.array([[[True, False]]])
    result = network.solve_steady(heads, inflow=inflow, lateral=lateral, fixed=fixed, active=active)
    np.testing.assert_array_equal(result.exchange, 0.0)
    np.testing.assert_array_equal(result.groundwater_rhs, 0.0)


def test_warp_routing_and_parallel_inlets(subtests, request, solver_device):
    with subtests.test("warp_steady_matches_python"):
        _check_warp_steady_matches_python(request)
    with subtests.test("warp_kinematic_and_sfr2_primitives"):
        _check_warp_kinematic_and_sfr2_primitives(request)
    for chain in [True, False]:
        with subtests.test(
            "parallel_inlet_repair_matches_ordered_channel", chain=chain
        ):
            _check_parallel_inlet_repair_matches_ordered_channel(solver_device, chain)


def _check_warp_steady_matches_python(request):
    pytest.importorskip("warp")
    solver_device = request.getfixturevalue("solver_device")
    network, heads, inflow, lateral = network_fixture()
    reference = network.solve_steady(heads, inflow=inflow, lateral=lateral)
    for device in dict.fromkeys(("cpu", solver_device)):
        actual = network.solve_steady(heads, inflow=inflow, lateral=lateral, device=device)
        for name in ("depth", "stage", "upstream", "outflow", "exchange", "outlet", "groundwater_rhs"):
            np.testing.assert_allclose(getattr(actual, name), getattr(reference, name),
                                       rtol=1.0e-10, atol=1.0e-9)


def test_kinematic_and_unsaturated_primitives(subtests):
    with subtests.test("kinematic_branches"):
        _check_kinematic_branches()
    with subtests.test("legacy_sfr2_infiltration_and_wave_capacity"):
        _check_legacy_sfr2_infiltration_and_wave_capacity()


def _check_kinematic_branches():
    args = (1.0, 2.0, 3.0, 5.0, 0.2, 0.3, 0.4, 0.7, 0.02, 100.0, 0.7, 10.0)
    assert kinematic_residual(*args, 2.0) == pytest.approx(0.02)
    assert kinematic_residual(*args, 0.5) == pytest.approx(0.027)
    assert kinematic_storage(0.2, 0.3, 0.4, 0.7, 100.0, 10.0, 2.0) == pytest.approx(-2.0)
    assert kinematic_storage(0.2, 0.3, 0.4, 0.7, 100.0, 10.0, 0.5) == pytest.approx(3.0)


def _check_legacy_sfr2_infiltration_and_wave_capacity():
    args = dict(depth=0.5, bed_k=0.1, unsat_k=0.05, wet_perimeter=2.0,
                bed_thickness=0.5, max_area=20.0, length=10.0, flow_check=1.0e-8,
                max_waves=100, ntrail=10, old_bottom_flow=0.0, near_zero=1.0e-12)
    assert sfr2_unsat_bottom_flow(**args, wave_counts=[10]) == pytest.approx(1.0)
    assert sfr2_unsat_bottom_flow(**args, wave_counts=[80]) == 0.0
    assert sfr2_rectangular_infiltration(0.5, 0.1, 0.05, 0.5, 2.0, 10.0, 0.2, 1.0) == pytest.approx(0.01)
    assert sfr2_rectangular_infiltration(0.5, 0.1, 0.05, 0.5, 2.0, 10.0, 0.2, 0.0) == 0.0


def test_native_reach_and_diversion_rates(
    subtests, pinned_mf6, tmp_path_factory, solver_device
):
    for boundary_head, inflow in [
        (9.0, 1.0),
        (12.0, 1.0),
        (12.0, 0.0),
        (8.0, 0.01),
        (8.0, 1e-10),
        (10.000001, 0.0),
    ]:
        with subtests.test(
            "mf6_rectangular_at_native_heads",
            boundary_head=boundary_head,
            inflow=inflow,
        ):
            _check_mf6_rectangular_at_native_heads(
                pinned_mf6,
                tmp_path_factory.mktemp("model"),
                boundary_head,
                inflow,
            )
    with subtests.test("mf6_diversion_priorities_and_runoff"):
        _check_mf6_diversion_priorities_and_runoff(
            pinned_mf6=pinned_mf6,
            tmp_path=tmp_path_factory.mktemp("model"),
            solver_device=solver_device,
        )


def _check_mf6_rectangular_at_native_heads(pinned_mf6, tmp_path, boundary_head, inflow):
    """Matched-head SFR stage/exchange/outflow comparison, not coupled parity."""
    import flopy

    sim = flopy.mf6.MFSimulation(sim_name="sfr", sim_ws=str(tmp_path), exe_name=str(pinned_mf6))
    flopy.mf6.ModflowTdis(sim, time_units="SECONDS", nper=1, perioddata=[(1.0, 1, 1.0)])
    flopy.mf6.ModflowIms(sim, outer_dvclose=1.0e-10, inner_dvclose=1.0e-11,
                        rcloserecord=1.0e-10, outer_maximum=200, inner_maximum=200)
    gwf = flopy.mf6.ModflowGwf(sim, modelname="gwf", save_flows=True)
    flopy.mf6.ModflowGwfdis(gwf, nlay=1, nrow=1, ncol=3, delr=100.0, delc=100.0,
                           top=15.0, botm=0.0)
    flopy.mf6.ModflowGwfic(gwf, strt=boundary_head)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=0, k=10.0)
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=[((0, 0, 0), boundary_head),
                                                     ((0, 0, 2), boundary_head)])
    reach = make_reach((0, 0, 1))
    flopy.mf6.ModflowGwfsfr(
        gwf, nreaches=1, packagedata=[
            (0, reach.cell, reach.length, reach.width, reach.slope, reach.bed_top,
             reach.bed_thickness, reach.bed_k, reach.manning_n, 0, 1.0, 0)],
        connectiondata=[(0,)], perioddata={0: [(0, "INFLOW", inflow)]},
        maximum_depth_change=1.0e-10, maximum_iterations=200,
        stage_filerecord="sfr.stg", budget_filerecord="sfr.cbc", save_flows=True)
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="gwf.hds", budget_filerecord="gwf.cbc",
                           saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")])
    sim.write_simulation(silent=True)
    success, output = sim.run_simulation(silent=True, report=True)
    assert success, "\n".join(output)
    heads = gwf.output.head().get_data()
    result = SFRNetwork([reach], []).solve_steady(heads, inflow=[inflow], lateral=[0.0])
    stage = flopy.utils.HeadFile(str(tmp_path / "sfr.stg"), text="STAGE", precision="double").get_data()
    budget = flopy.utils.CellBudgetFile(str(tmp_path / "sfr.cbc"), precision="double")
    gain = float(budget.get_data(text="GWF")[0]["q"].sum())
    outlet = -float(budget.get_data(text="EXT-OUTFLOW")[0]["q"].sum())
    expected_stage = float(stage.ravel()[0])
    if expected_stage == -1.0e30:
        expected_stage = reach.bed_top
    assert result.stage[0] == pytest.approx(expected_stage, abs=1.0e-7)
    assert result.exchange[0] == pytest.approx(gain, abs=1.0e-7)
    assert result.outflow[0] == pytest.approx(outlet, abs=1.0e-7)


def test_coupled_mf6_sfr_import(subtests, pinned_mf6, tmp_path_factory):
    for stretched in [False, True]:
        for storage, tabular in [
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ]:
            for device in ["cpu", "cuda:0"]:
                with subtests.test(
                    stretched=stretched, storage=storage, tabular=tabular, device=device
                ):
                    _check_coupled_mf6_sfr_import(
                        pinned_mf6=pinned_mf6,
                        tmp_path=tmp_path_factory.mktemp("model"),
                        device=device,
                        storage=storage,
                        tabular=tabular,
                        stretched=stretched,
                    )


def _check_coupled_mf6_sfr_import(*, pinned_mf6, tmp_path, device, storage, tabular, stretched):
    """Verify coupled heads, routed flow and source ownership across stress periods.

    :param pinned_mf6: MODFLOW 6.6.2 executable.
    :param tmp_path: Isolated model and result directories.
    :param device: Warp execution backend.
    :param storage: Enable transient stream channel storage.
    :param tabular: Use an irregular cross section with variable roughness.
    :return: None.
    """
    import flopy
    import warp as wp
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('Warp CUDA unavailable')
    native = tmp_path / 'native'
    sim = flopy.mf6.MFSimulation(sim_name='coupled', sim_ws=native, exe_name=str(pinned_mf6))
    # A wet transient fixture with enough water to fill the endpoint storage.
    # A constrained dry step with nonzero residual is tested separately.
    flopy.mf6.ModflowTdis(sim, time_units='seconds', nper=3,
                         perioddata=[(1., 1, 1.), (2000., 2, 1.), (1500., 1, 1.)])
    flopy.mf6.ModflowIms(sim, outer_dvclose=1.e-11, inner_dvclose=1.e-12,
        rcloserecord=[1.e-11, 'STRICT'], outer_maximum=100, inner_maximum=100)
    gwf = flopy.mf6.ModflowGwf(sim, modelname='aquifer', save_flows=True)
    flopy.mf6.ModflowGwfdis(gwf, nlay=1, nrow=2, ncol=4, delr=[125., 85., 75., 110.] if stretched else 100.,
                            delc=[90., 105.] if stretched else 100., top=15., botm=0.)
    flopy.mf6.ModflowGwfic(gwf, strt=10.)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=0, k=0.6)
    flopy.mf6.ModflowGwfsto(gwf, iconvert=0, ss=0.0001, steady_state={0: True}, transient={1: True})
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=[((0, 0, 0), 9.), ((0, 1, 3), 12.)])
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[((0, 0, 1), -0.12)])
    flopy.mf6.ModflowGwfdrn(gwf, stress_period_data=[((0, 1, 2), 10., 0.1)])
    cells = [(0, 0, 1), (0, 1, 1), (0, 1, 1), (0, 1, 2)]
    data = [(i, cell, 100., 2., 0.001, 10.2 - 0.1 * i, 0.5, 0.002, 0.03,
             ncon, fraction, 0)
            for i, (cell, ncon, fraction) in enumerate(zip(cells, [2, 2, 2, 2], [1., 0.3, 0.7, 1.], strict=True))]
    cross_sections = None
    first_period = [(0, 'INFLOW', 1.5), (2, 'RAINFALL', 0.0005),
                    (2, 'EVAPORATION', 0.0001), (1, 'RUNOFF', -0.01)]
    if tabular:
        table = [(0., 0.8, 1.), (0.2, 0.5, 1.2), (0.4, 0., 0.9),
                 (0.6, 0., 0.7), (0.8, 0.3, 1.5), (1., 0.7, 2.)]
        flopy.mf6.ModflowUtlsfrtab(gwf, nrow=len(table), ncol=3, filename='channel.tab', table=table)
        cross_sections = [(2, 'channel.tab')]
        first_period.append((2, 'INFLOW', 2.))
    final_period = [(0, 'INFLOW', 0.8), (1, 'UPSTREAM_FRACTION', .6),
                    (2, 'UPSTREAM_FRACTION', .4), (1, 'MANNING', .025), (3, 'BEDK', .003)]
    if tabular:
        replacement = [(x, z * .8, n) for x, z, n in table]
        flopy.mf6.ModflowUtlsfrtab(gwf, nrow=len(replacement), ncol=3,
                                  filename='updated.tab', table=replacement)
        final_period.append((2, 'CROSS_SECTION', 'updated.tab'))
    flopy.mf6.ModflowGwfsfr(gwf, pname='stream', nreaches=4, packagedata=data,
        storage=storage or None, crosssections=cross_sections,
        initialstages=[(i, 10.7 - 0.1 * i) for i in range(4)] if storage else None,
        connectiondata=[(0, -1, -2), (1, 0, -3), (2, 0, -3), (3, 1, 2)],
        perioddata={0: first_period, 2: final_period},
        maximum_depth_change=1.e-7 if tabular else 1.e-10, maximum_iterations=200,
        stage_filerecord='sfr.stg', budget_filerecord='sfr.cbc', save_flows=True)
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord='aquifer.hds', budget_filerecord='aquifer.cbc',
                          saverecord=[('HEAD', 'ALL'), ('BUDGET', 'ALL')])
    sim.write_simulation(silent=True)
    success, stdout = sim.run_simulation(silent=True, report=True)
    assert success, '\n'.join(stdout)

    output = tmp_path / 'darcywarp'
    report = run_mf6_model(native, output, device=device, verbose=False, detailed_diagnostics=True)
    if not storage and not tabular:
        limit = 0.01
        comparison = run_mf6_model(model_directory=native, output_directory=tmp_path / 'authored',
                                   device=device, closure='mf6', outer_head_change_limit=limit, verbose=False)
        for row in comparison['steps']:
            checks = row['physical_acceptance']
            assert checks['ims_closed'] and checks['accepted']
            assert max(checks['ims_outer_head_change'], checks['ims_sfr_stage_change'],
                       checks['ims_sfr_inflow_change_length']) <= limit
    heads = flopy.utils.HeadFile(output / 'darcywarp.hds', precision='double').get_alldata()
    np.testing.assert_allclose(heads, gwf.output.head().get_alldata(), atol=1.e-6, rtol=0.)
    stages = flopy.utils.HeadFile(native / 'sfr.stg', text='STAGE', precision='double').get_alldata()
    budgets = flopy.utils.CellBudgetFile(native / 'sfr.cbc', precision='double')
    for step, stage, exchange, outlet, channel_storage in zip(report['steps'], stages, budgets.get_data(text='GWF'),
            budgets.get_data(text='EXT-OUTFLOW'), budgets.get_data(text='STORAGE'), strict=True):
        result = step['sfr_reaches']['stream']
        np.testing.assert_allclose(result['stage'], stage.ravel(), atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(result['exchange'], exchange['q'], atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(result['outlet'], -outlet['q'], atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(result['storage_volume'], channel_storage['VOLUME'], atol=2.e-5, rtol=0.)
        key = (step['kstp'] - 1, step['kper'] - 1)
        for name, sign in (('rainfall', 1.), ('runoff', 1.), ('evaporation', -1.)):
            native_surface = budgets.get_data(text=name.upper(), kstpkper=key)[0]['q']
            np.testing.assert_allclose(result[name], sign * native_surface, atol=1.e-7, rtol=0.)
        lateral = np.asarray(result['rainfall']) + result['runoff'] - result['evaporation']
        predicted = (np.asarray(result['upstream']) + lateral + result['exchange']
                     + np.asarray(result['storage']))
        np.testing.assert_allclose(result['outflow'], predicted, atol=1.e-8, rtol=0.)
        assert abs(step['sfr']['net'] + np.sum(result['exchange'])) < 1.e-12

    if device == 'cuda:0' and storage and tabular:
        resident_output = tmp_path / 'resident'
        resident = run_mf6_model(model_directory=native, output_directory=resident_output, device=device,
                                 resident_history=True, acceptance_mode='periodic', acceptance_interval=2,
                                 detailed_diagnostics=True, verbose=False)
        with flopy.utils.HeadFile(resident_output / 'darcywarp.hds', precision='double') as resident_heads:
            np.testing.assert_allclose(resident_heads.get_alldata(), heads, atol=1.e-8, rtol=0.)
        assert resident['resident_history']['device_storage_steps'] == 3
        assert resident['resident_history']['accepted_device_heads'] == 4
        assert resident['resident_history']['device_stream_report_steps'] == 4
        assert resident['resident_history']['output_history_downloads'] == 1
        assert resident['checkpoint_file'] is None
        for index, (actual, expected) in enumerate(zip(resident['steps'], report['steps'], strict=True), start=1):
            assert actual['independent_audit_performed'] == (index % 2 == 0)
            for name in ('stage', 'exchange', 'outlet', 'storage_volume'):
                np.testing.assert_allclose(actual['sfr_reaches']['stream'][name],
                                           expected['sfr_reaches']['stream'][name], atol=1.e-8, rtol=0.)


def _check_mf6_diversion_priorities_and_runoff(*, pinned_mf6, tmp_path, solver_device):
    """Compare sequential diversion priorities and supply-limited negative runoff.

    :param pinned_mf6: Pinned MODFLOW 6 executable.
    :param tmp_path: Isolated model and results directory.
    :param solver_device: Warp device for DarcyWarp's solve.
    :return: None.
    """
    import flopy
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

    source = tmp_path / 'native'
    sim = flopy.mf6.MFSimulation(sim_ws=source, exe_name=str(pinned_mf6))
    flopy.mf6.ModflowTdis(sim, nper=3, perioddata=[(1., 1, 1.)] * 3)
    flopy.mf6.ModflowIms(sim)
    gwf = flopy.mf6.ModflowGwf(sim, modelname='gwf', save_flows=True)
    flopy.mf6.ModflowGwfdis(gwf, nlay=1, nrow=1, ncol=2, top=10., botm=0.)
    flopy.mf6.ModflowGwfic(gwf, strt=9.)
    flopy.mf6.ModflowGwfnpf(gwf, k=1.)
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=[((0, 0, 0), 9.)])
    priorities = ('EXCESS', 'FRACTION', 'THRESHOLD', 'UPTO')
    data = [(i, (0, 0, 1), 10., 2., 0.001, 9., 0.5, 0., 0.03,
             5 if i == 0 else 1, float(i in (0, 5)), 4 if i == 0 else 0) for i in range(6)]
    flopy.mf6.ModflowGwfsfr(gwf, pname='stream', nreaches=6, packagedata=data,
        connectiondata=[(0, -1, -2, -3, -4, -5), *((i, 0) for i in range(1, 6))],
        diversions=[(0, i, i + 1, priority) for i, priority in enumerate(priorities)],
        perioddata={0: [(0, 'INFLOW', 10.), (0, 'DIVERSION', 0, 8.), (0, 'DIVERSION', 1, 0.5),
                        (0, 'DIVERSION', 2, 5.), (0, 'DIVERSION', 3, 6.), (2, 'RUNOFF', -6.)],
                    1: [(0, 'INFLOW', 6.), (0, 'DIVERSION', 2, 2.)], 2: [(0, 'INFLOW', 0.)]},
        budget_filerecord='sfr.cbc', save_flows=True)
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord='gwf.hds', budget_filerecord='gwf.cbc',
                          saverecord=[('HEAD', 'ALL'), ('BUDGET', 'ALL')])
    sim.write_simulation(silent=True)
    success, listing = sim.run_simulation(silent=True, report=True)
    assert success, '\n'.join(listing)
    report = run_mf6_model(source, tmp_path / 'darcywarp', device=solver_device, verbose=False,
                           detailed_diagnostics=True)
    budget = flopy.utils.CellBudgetFile(source / 'sfr.cbc', precision='double')
    for step, runoff, outlet in zip(report['steps'], budget.get_data(text='RUNOFF'),
                                    budget.get_data(text='EXT-OUTFLOW'), strict=True):
        routed = step['sfr_reaches']['stream']
        np.testing.assert_allclose(routed['diversion'], routed['upstream'][1:5], atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(routed['lateral'], runoff['q'], atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(routed['outlet'], -outlet['q'], atol=1.e-12, rtol=0.)


def _check_warp_kinematic_and_sfr2_primitives(request):
    wp = pytest.importorskip("warp")
    from DARCY_WARP_PACKAGE.physics import sfr_kernels

    @wp.kernel
    def evaluate(waves: wp.array2d(dtype=wp.int32), result: wp.array2d(dtype=wp.float64)):
        i = wp.tid()
        courant = wp.float64(0.5)
        if i == 1:
            courant = wp.float64(2.0)
        result[i, 0] = sfr_kernels.kinematic_residual(
            wp.float64(1.0), wp.float64(2.0), wp.float64(3.0), wp.float64(5.0),
            wp.float64(0.2), wp.float64(0.3), wp.float64(0.4), wp.float64(0.7),
            wp.float64(0.02), wp.float64(100.0), wp.float64(0.7),
            wp.float64(10.0), courant)
        result[i, 1] = sfr_kernels.kinematic_storage(
            wp.float64(0.2), wp.float64(0.3), wp.float64(0.4), wp.float64(0.7),
            wp.float64(100.0), wp.float64(10.0), courant)
        bottom_flow = sfr_kernels.sfr2_bottom_flow(
            wp.float64(0.5), wp.float64(0.1), wp.float64(0.05),
            wp.float64(2.0), wp.float64(0.5), wp.float64(20.0),
            wp.float64(10.0), wp.float64(1.0e-8), waves, i, 100, 10,
            wp.float64(0.0), wp.float64(1.0e-12))
        result[i, 2] = bottom_flow
        result[i, 3] = sfr_kernels.sfr2_rectangular_infiltration(
            wp.float64(0.5), wp.float64(0.1), wp.float64(0.05),
            wp.float64(0.5), wp.float64(2.0), wp.float64(10.0),
            wp.float64(0.2), bottom_flow)

    expected = np.array([[0.027, 3.0, 1.0, 0.01],
                         [0.02, -2.0, 0.0, 0.0]])
    solver_device = request.getfixturevalue("solver_device")
    for device in dict.fromkeys(("cpu", solver_device)):
        waves = wp.array(np.array([[10], [80]], dtype=np.int32), dtype=wp.int32, device=device)
        result = wp.zeros((2, 4), dtype=wp.float64, device=device)
        wp.launch(evaluate, dim=2, inputs=[waves], outputs=[result], device=device)
        np.testing.assert_allclose(result.numpy(), expected, rtol=1.0e-12, atol=1.0e-12)


def _check_parallel_inlet_repair_matches_ordered_channel(solver_device, chain):
    """Recheck predicted inlets across a split, diversion, confluence and channel storage."""
    import warp as wp
    from DARCY_WARP_PACKAGE.physics.sfr import SFRPackage
    from DARCY_WARP_PACKAGE.physics.sfr_kernels import SFRRouter
    from DARCY_WARP_PACKAGE.physics.sfr_parallel import ParallelInlets

    count = 96
    reaches = [Reach(length=20., width=3., bed_top=9.8 - .002 * i, bed_thickness=.5,
                     bed_k=.0005, slope=.0001, manning_n=.03, cell=(0, 0, i)) for i in range(count)]
    edges = [(i, i + 1, 1.) for i in range(count - 1)]
    diversions = []
    if not chain:
        edges[2:6] = [(2, 3, .65), (2, 4, .35), (3, 6, 1.), (4, 6, 1.), (5, 6, 1.)]
        diversions = [(2, 5, 'FRACTION')]
    network = SFRNetwork(reaches=reaches, connections=edges, diversions=diversions)
    inflow = np.zeros(count)
    inflow[0] = 2000.
    previous_flow = np.full(count, inflow[0])
    if not chain:
        previous_flow[3:6] *= [.65 * .9, .35 * .9, .1]
    depths = (previous_flow * .03 / (3. * .01 * 86400.)) ** .6
    package = SFRPackage(network=network, inflow=inflow, lateral=np.zeros(count),
                         unit_conversion=86400., storage_weight=1., diversion_values=[] if chain else [.1],
                         initial_stage=network.geometry[:, 2] + depths, depth_tolerance=1.e-9)
    points, offsets = package.packed_sections()
    inputs = package.router_inputs(mapping=np.arange(count, dtype=np.int32), section_points=points,
                                   section_offsets=offsets, edge_weights=package.connection_weights())
    router = SFRRouter(device=solver_device, **inputs)
    predictor = ParallelInlets.build(router=router, predecessors=network.predecessors)
    assert predictor.chain == chain
    heads = wp.array(np.linspace(10., 9., count), device=solver_device, dtype=wp.float64)
    arrays = (router.upstream, router.outflow, router.exchange, router.depth, router.diagnostics,
              router.errors, router.connections.edge_rates, router.connections.diversion_rates)
    for timestep in (None, 1., .0001):
        router.update_channel(previous=package.initial_state(), timestep=timestep)
        router.evaluate(head=heads)
        assert not np.any(router.errors.numpy()), timestep
        expected = [array.numpy().copy() for array in arrays]
        # Test the actual prediction kernels on CPU too, independent of
        # CUDA graph support. Force one exact repair after a stale guess.
        predictor.guess.assign(expected[0] * .97)
        predictor._evaluate()
        predictor._correct()
        assert predictor.pending.numpy()[0]
        predictor._ordered_fallback()
        for array, reference in zip(arrays, expected, strict=True):
            np.testing.assert_array_equal(array.numpy(), reference)
        # Recompute every hydraulic solution from the current inputs,
        # including reaches whose inlet still matches the previous guess.
        router.exchange.fill_(np.nan)
        router.upstream.assign(expected[0] * .97)
        predictor.ordered()
        for array, reference in zip(arrays, expected, strict=True):
            np.testing.assert_array_equal(array.numpy(), reference)
        if chain:
            predictor.seed_chain()
        else:
            router.upstream.assign(expected[0] * .97)
        if router.device.is_cpu:
            # Replay the conditional graph with both stored and steady flows.
            predictor.route()
        elif wp.is_conditional_graph_supported():
            router.parallel_trial = True
            router.evaluate(head=heads)
            router.parallel_trial = False
            assert router.parallel_calls
        else:
            continue
        for array, reference in zip(arrays, expected, strict=True):
            np.testing.assert_array_equal(array.numpy(), reference)
