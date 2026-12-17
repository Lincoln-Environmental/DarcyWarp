# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regression tests for the MF6 input adapter and its binary output."""

import os
import subprocess
import sys

import numpy as np
import pytest

flopy = pytest.importorskip("flopy")

from DARCY_WARP_PACKAGE.mf6_import import (
    UnsupportedMF6Model, import_simulation, load_mf6_workspace, run_mf6_model,
    timestep_lengths, _schedules, _stress_period, _add_array_recharge,
    _prepare_interfaces, _prepare_run_outputs, _import_solver_options,
)


def make_simulation(workspace, *, xt3d=False, nonuniform=False, convertible=False):
    """Create a native structured model with mixed stress-period behaviour.

    :param workspace: MF6 workspace path.
    :param xt3d: Enable an unsupported option.
    :param nonuniform: Construct an asymmetrically spaced grid.
    :param convertible: Enable matched convertible NPF and STO in the grid.
    """
    sim = flopy.mf6.MFSimulation(sim_name="import", sim_ws=str(workspace))
    flopy.mf6.ModflowTdis(sim, time_units="DAYS", nper=3,
        perioddata=[(1.0, 1, 1.0), (3.0, 2, 2.0), (1.0, 1, 1.0)])
    gwf = flopy.mf6.ModflowGwf(sim, modelname="aquifer", save_flows=True,
                               newtonoptions="UNDER_RELAXATION" if convertible else None)
    flopy.mf6.ModflowIms(sim, complexity="COMPLEX", outer_dvclose=1e-10,
                        inner_dvclose=1e-12, rcloserecord=[1e-10, "STRICT"],
                        linear_acceleration="BICGSTAB")
    flopy.mf6.ModflowGwfdis(gwf, nlay=2, nrow=3, ncol=5, top=10.0,
        botm=[5.0, 0.0], delr=[15, 7, 4, 5, 9] if nonuniform else 10.0,
        delc=[21, 8, 12] if nonuniform else 20.0, xorigin=30., yorigin=45., length_units="METERS")
    flopy.mf6.ModflowGwfic(gwf, strt=9.0)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=int(convertible), k=2.0, k33=0.5,
                          xt3doptions=True if xt3d else None)
    flopy.mf6.ModflowGwfsto(gwf, iconvert=int(convertible), ss=0.001, sy=0.0,
                          steady_state={0: True}, transient={1: True})
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data={
        0: [((k, j, 0), 9.0) for k in range(2) for j in range(3)]})
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=[
        ((0, 1, 4), 8.0, 2.0), ((0, 1, 4), 9.0, 1.0)])
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data={
        0: [((1, 1, 3), -0.25), ((1, 1, 3), 0.05)], 2: []})
    flopy.mf6.ModflowGwfrcha(gwf, recharge={0: 0.001, 1: 0.002}, fixed_cell=True)
    flopy.mf6.ModflowGwfdrn(gwf, stress_period_data=[((0, 0, 3), 8.5, 0.1)])
    flopy.mf6.ModflowGwfriv(gwf, stress_period_data=[((0, 2, 3), 8.7, 0.2, 7.0)])
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="aquifer.hds",
                         budget_filerecord="aquifer.cbc",
                         saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")])
    sim.write_simulation(silent=True)
    return sim


def test_time_and_outer_iteration_controls(subtests, tmp_path_factory, solver_device):
    with subtests.test("timestep_sequence"):
        _check_timestep_sequence()
    with subtests.test("mxiter_after_ims_keeps_archived_inputs"):
        _check_mxiter_after_ims_keeps_archived_inputs(tmp_path_factory.mktemp("model"))
    for override in [None, 0.1]:
        with subtests.test("authored_outer_closure_prepared", override=override):
            _check_authored_outer_closure_prepared(
                tmp_path_factory.mktemp("model"),
                solver_device,
                override,
            )


def _check_timestep_sequence():
    """TDIS geometric timesteps preserve duration and ratio."""
    np.testing.assert_allclose(timestep_lengths(7, 3, 2), [1, 2, 4])
    np.testing.assert_allclose(timestep_lengths(7, 3, 0.5), [4, 2, 1])
    np.testing.assert_allclose(timestep_lengths(6, 3, 1), [2, 2, 2])
    with pytest.raises(UnsupportedMF6Model):
        timestep_lengths(1, 0, 1)


def test_well_and_evapotranspiration_equations(subtests, solver_device):
    with subtests.test("reducing_well_cubic_and_jacobian"):
        _check_reducing_well_cubic_and_jacobian(solver_device)
    with subtests.test("evt_linear_and_segmented_extinction"):
        _check_evt_linear_and_segmented_extinction()


def _check_reducing_well_cubic_and_jacobian(solver_device):
    """Check the MF6 cubic branches, independent entries and device tangent."""
    import warp as wp

    from DARCY_WARP_PACKAGE.physics.drn_riv_3d import csr_entry_terms, validate_boundary_entries
    from DARCY_WARP_PACKAGE.solvers.npf662_kernels import reducing_wel_budget

    shape = (1, 1, 4)
    records = [((0, 0, index), 16., 4., 0.) for index in range(shape[-1])]
    records.append(((0, 0, 2), 8., 2., 0.))
    entries = validate_boundary_entries(entries=records, package='WEL', shape=shape,
        active=np.ones(shape), fixed=np.zeros(shape))
    head = np.array([-1., 0., 1., 5.])

    def evaluate(*, heads):
        return csr_entry_terms(head_flat=heads, entries=entries, package='WEL', shape=shape)

    rates, terms = evaluate(heads=head)
    np.testing.assert_allclose(rates, [0., 0., 2.5, 4., 16.], atol=1e-14)
    np.testing.assert_allclose(terms.diagonal.ravel(), [0., 0., 10.5, 0.], atol=1e-14)
    increment = 1e-5
    _, upper = evaluate(heads=head + increment)
    _, lower = evaluate(heads=head - increment)
    np.testing.assert_allclose((upper.discharge - lower.discharge) / (2. * increment),
        terms.diagonal, rtol=1e-7, atol=2e-5)
    realised = wp.empty(shape=len(entries), dtype=wp.float64, device=solver_device)
    totals = wp.zeros(shape=2, dtype=wp.float64, device=solver_device)
    wp.launch(kernel=reducing_wel_budget, dim=len(entries), device=solver_device, inputs=[
        wp.array(data=head, dtype=wp.float64, device=solver_device),
        wp.array(data=entries.flat_cells.astype(np.int32), dtype=wp.int32, device=solver_device),
        wp.array(data=np.column_stack((entries.conductance, entries.second_level, entries.third_level)),
                 dtype=wp.vec3d, device=solver_device), realised, totals])
    np.testing.assert_allclose(realised.numpy(), rates, atol=1e-14)
    np.testing.assert_allclose(totals.numpy(), [72., 22.5], atol=1e-14)


def test_native_transient_well_and_evapotranspiration(
    subtests, tmp_path_factory, solver_device, pinned_mf6
):
    with subtests.test("transient_reducing_well_matches_mf6"):
        _check_transient_reducing_well_matches_mf6(
            tmp_path_factory.mktemp("model"),
            solver_device,
            pinned_mf6,
        )
    for nonuniform in [False, True]:
        with subtests.test(
            "transient_evt_and_evta_match_native_mf6", nonuniform=nonuniform
        ):
            _check_transient_evt_and_evta_match_native_mf6(
                tmp_path_factory.mktemp("model"),
                solver_device,
                pinned_mf6,
                nonuniform,
            )
    with subtests.test("native_array_aux_multiplier_period_reset"):
        _check_native_array_aux_multiplier_period_reset(
            tmp_path=tmp_path_factory.mktemp("model"),
            solver_device=solver_device,
            pinned_mf6=pinned_mf6,
        )


def _check_transient_reducing_well_matches_mf6(tmp_path, solver_device, pinned_mf6):
    """Match drawdown and recovery with simultaneous reducing and fixed wells."""
    from DARCY_WARP_PACKAGE.solvers.npf662_3d import case_from_model
    from DARCY_WARP_PACKAGE.validation.npf662_transient_reference import NPF662TransientReference
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    shape = (1, 1, 3)
    cells = [(0, 0, index) for index in range(shape[-1])]
    types = np.array([[[1, 0, 1]]])
    archive = tmp_path / 'mf6'
    sim = flopy.mf6.MFSimulation(sim_name='reducing_wel', sim_ws=str(archive), exe_name=str(pinned_mf6))
    flopy.mf6.ModflowTdis(sim, time_units='DAYS', nper=3,
        perioddata=[(0.025, 1, 1.), (1., 2, 1.), (2., 2, 1.)])
    gwf = flopy.mf6.ModflowGwf(sim, modelname='aquifer', newtonoptions='NEWTON', save_flows=True)
    flopy.mf6.ModflowIms(sim, complexity='COMPLEX', outer_dvclose=1e-12, inner_dvclose=1e-13,
        rcloserecord=[1e-12, 'STRICT'], linear_acceleration='BICGSTAB')
    flopy.mf6.ModflowGwfdis(gwf, nlay=shape[0], nrow=shape[1], ncol=shape[2],
        top=10., botm=0., delr=1., delc=1., length_units='METERS')
    flopy.mf6.ModflowGwfic(gwf, strt=8.)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=types, k=0.01)
    flopy.mf6.ModflowGwfsto(gwf, iconvert=types, ss=0.001, sy=0.1, transient={0: True})
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=[(cell, 8., 1.) for cell in cells])
    flopy.mf6.ModflowGwfwel(gwf, pname='WEL_A', auto_flow_reduce=0.5, stress_period_data={
        0: [(cells[0], -1.), (cells[1], -1.), (cells[2], 0.5)],
        1: [(cells[0], -10.), (cells[1], -1.), (cells[2], 0.5)],
        2: [(cells[0], -0.5), (cells[1], -1.), (cells[2], 0.5)]})
    flopy.mf6.ModflowGwfwel(gwf, pname='WEL_B', auto_flow_reduce=0.75,
        stress_period_data={0: [(cells[0], -0.2)], 1: [(cells[0], -5.)], 2: []})
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord='aquifer.hds', budget_filerecord='aquifer.cbc',
        saverecord=[('HEAD', 'ALL'), ('BUDGET', 'ALL')])
    sim.write_simulation(silent=True)
    success, output = sim.run_simulation(silent=True, report=True)
    assert success, '\n'.join(output)

    model = import_simulation(simulation=load_mf6_workspace(directory=archive))
    forcing = _stress_period(model=model, schedules=_schedules(model=model), kper=1)
    assert forcing['wel_entries'] == [(cells[1], -1.), (cells[2], 0.5)]
    assert forcing['reducing_wel_entries'] == [(cells[0], 10., 5., 0.), (cells[0], 5., 7.5, 0.)]
    report = run_mf6_model(archive, tmp_path / 'dw', device=solver_device,
        solver_options={'npf_device_native': True}, verbose=False)
    assert report['accepted_steps'] == 5
    with flopy.utils.HeadFile(archive / 'aquifer.hds') as native:
        expected = native.get_alldata()
    with flopy.utils.HeadFile(tmp_path / 'dw' / 'darcywarp.hds') as darcywarp:
        heads = darcywarp.get_alldata()
    np.testing.assert_allclose(heads, expected, atol=5e-6, rtol=0.)
    assert heads[0, 0, 0, 0] > 7.5
    assert 0. < heads[2, 0, 0, 0] < 5.
    assert heads[-1, 0, 0, 0] > 5.
    previous = model.initial
    schedules = _schedules(model=model)
    with (flopy.utils.CellBudgetFile(archive / 'aquifer.cbc', precision='double') as budget,
          WarpDarcySolver3D(nx=shape[2], ny=shape[1], nz=shape[0], dx=model.dx, dy=model.dy,
              device='cpu', formulation='mf6_6_6_2_npf') as audit_model):
        for step, head in zip(report['steps'], heads, strict=True):
            index = (step['kstp'] - 1, step['kper'] - 1)
            records = budget.get_data(kstpkper=index, text='WEL')
            reduced = -sum(np.sum(block['q'][block['node'] == 1]) for block in records)
            assert step['reducing_wel']['outflow'] == pytest.approx(reduced, abs=1e-5)
            forcing = _stress_period(model=model, schedules=schedules, kper=index[1])
            audit_model.build_from_layers(z_interfaces=model.interfaces, kx_field=model.kx,
                ky_field=model.ky, kz_field=model.kz, active=model.active, initial_head=previous, **forcing)
            case = case_from_model(model=audit_model, top=0., cell_type=types)
            independent = NPF662TransientReference(case=case, previous=previous,
                dt=step['dt'], ss=model.ss, sy=model.sy)
            checks, fields = independent.evaluate(head=head,
                relative_tolerance=report['resolved_solver_controls']['npf_final_relative_tolerance'])
            assert checks['independent_accepted']
            assert fields['reducing_wel_outflow'][cells[0]] == pytest.approx(reduced, abs=1e-5)
            previous = head


def _check_evt_linear_and_segmented_extinction():
    """Check EVT at the surface, knots and extinction, including zero depth."""
    from DARCY_WARP_PACKAGE.physics.evt_3d import evt_entry_terms, validate_evt_entries

    shape = (1, 1, 8)
    records = [((0, 0, index), 10., 10., 5., (), (), 1.) for index in range(5)]
    records += [((0, 0, 5), 10., 10., 10., (0.2, 0.5), (0.3, 0.1), 1.),
                ((0, 0, 6), 10., 10., 10., (0.2, 0.5), (0.3, 0.1), 1.),
                ((0, 0, 7), 10., 10., 0., (), (), 0.8),
                ((0, 0, 7), 1., 10., 0., (), (), 1.)]
    entries = validate_evt_entries(entries=records, shape=shape, active=np.ones(shape), fixed=np.zeros(shape))
    head = np.array([4., 5., 6., 10., 11., 8., 6., 10.]).reshape(shape)
    rate, tangent, terms = evt_entry_terms(head=head, entries=entries)
    np.testing.assert_allclose(rate, [0., 0., 2., 10., 10., 3., 5. / 3., 8., 1.])
    np.testing.assert_allclose(tangent, [0., 0., 2., 0., 0., 3.5, 2. / 3., 0., 0.])
    assert terms.discharge[0, 0, 7] == 9.


def _check_transient_evt_and_evta_match_native_mf6(tmp_path, solver_device, pinned_mf6, nonuniform):
    """Match mixed EVT inputs with wells, recharge, drains, rivers and GHB."""
    archive = tmp_path / 'mf6'
    sim = make_simulation(workspace=archive, convertible=True, nonuniform=nonuniform)
    sim.exe_name = str(pinned_mf6)
    gwf = sim.get_model()
    flopy.mf6.ModflowGwfevt(gwf, pname='EVT_LIST', nseg=3, surf_rate_specified=True,
        stress_period_data={0: [((0, 1, 3), 9.1, 0.0008, 1., 0.1, 0.4, 0.6, 0.2, 0.8),
                                ((0, 1, 3), 9.2, 0.0003, 1., 0.2, 0.5, 0.65, 0.3, 1.),
                                ((0, 1, 0), 9.2, 0.0003, 1., 0.2, 0.5, 0.65, 0.3, 1.)],
                             2: []})
    rate = np.zeros((3, 5))
    rate[1, 4] = 0.001
    rate[2, 3] = 0.0003
    flopy.mf6.ModflowGwfevta(gwf, pname='EVT_ARRAY', ievt={0: 1, 1: 0},
        surface={0: 9., 2: 8.8}, rate={0: rate, 1: 0.5 * rate}, depth=2.)
    sim.write_simulation(silent=True)
    success, output = sim.run_simulation(silent=True, report=True)
    assert success, '\n'.join(output)

    report = run_mf6_model(archive, tmp_path / 'dw', device=solver_device, verbose=False)
    assert report['accepted_steps'] == 4
    assert report['excluded_boundary_entries'][0]['packages']['EVT']['chd']['count'] == 1
    with (flopy.utils.HeadFile(archive / 'aquifer.hds', precision='double') as native,
          flopy.utils.HeadFile(tmp_path / 'dw' / 'darcywarp.hds', precision='double') as darcywarp):
        np.testing.assert_allclose(darcywarp.get_alldata(), native.get_alldata(), atol=5e-6, rtol=0.)
    with flopy.utils.CellBudgetFile(archive / 'aquifer.cbc', precision='double') as budget:
        for step in report['steps']:
            index = (step['kstp'] - 1, step['kper'] - 1)
            rates = -sum(np.sum(block['q']) for package in ('EVT', 'EVTA')
                         for block in budget.get_data(kstpkper=index, text=package))
            assert step['evt']['outflow'] == pytest.approx(rates, abs=1e-6)


def _check_native_array_aux_multiplier_period_reset(*, tmp_path, solver_device, pinned_mf6):
    """Match RCHA/EVTA multiplier resets and inheritance in native MF6 6.6.2.

    :param tmp_path: Independent workspaces for both solvers.
    :param solver_device: Warp CPU or CUDA execution device.
    :param pinned_mf6: Native MODFLOW 6.6.2 executable.
    :return: None.
    """
    archive = tmp_path / 'native'
    simulation = flopy.mf6.MFSimulation(sim_name='auxiliary', sim_ws=archive, exe_name=str(pinned_mf6))
    flopy.mf6.ModflowTdis(simulation=simulation, time_units='days', nper=5, perioddata=[(1., 1, 1.)] * 5)
    flopy.mf6.ModflowIms(simulation=simulation, outer_dvclose=1.e-10, inner_dvclose=1.e-11,
                         rcloserecord=[1.e-11, 'STRICT'])
    gwf = flopy.mf6.ModflowGwf(simulation=simulation, modelname='auxiliary', save_flows=True)
    flopy.mf6.ModflowGwfdis(model=gwf, nlay=1, nrow=1, ncol=4, length_units='meters', delr=2., delc=3.,
                            top=10., botm=0.)
    flopy.mf6.ModflowGwfic(model=gwf, strt=9.)
    flopy.mf6.ModflowGwfnpf(model=gwf, icelltype=0, k=1.)
    flopy.mf6.ModflowGwfsto(model=gwf, iconvert=0, ss=.005, transient={0: True})
    flopy.mf6.ModflowGwfchd(model=gwf, stress_period_data=[((0, 0, 0), 9.), ((0, 0, 3), 9.)])
    multipliers = {0: np.full((1, 1, 4), .5), 3: np.full((1, 1, 4), .25)}
    recharge = {0: [[0., .01, .01, 0.]], 1: [[0., .02, .02, 0.]]}
    evaporation = {0: [[0., .005, .005, 0.]], 1: [[0., .01, .01, 0.]]}
    flopy.mf6.ModflowGwfrcha(model=gwf, recharge=recharge, auxiliary=['multiplier'], auxmultname='multiplier',
                             aux=multipliers)
    flopy.mf6.ModflowGwfevta(model=gwf, surface=10., depth=5., rate=evaporation,
                             auxiliary=['multiplier'], auxmultname='multiplier', aux=multipliers)
    flopy.mf6.ModflowGwfoc(model=gwf, head_filerecord='auxiliary.hds', budget_filerecord='auxiliary.cbc',
                           saverecord=[('HEAD', 'ALL'), ('BUDGET', 'ALL')])
    simulation.write_simulation(silent=True)
    success, messages = simulation.run_simulation(silent=True, report=True)
    assert success, '\n'.join(messages)
    report = run_mf6_model(archive, tmp_path / 'computed', device=solver_device, verbose=False)
    assert report['accepted_steps'] == 5
    with (flopy.utils.HeadFile(archive / 'auxiliary.hds', precision='double') as native,
          flopy.utils.HeadFile(report['head_file'], precision='double') as computed):
        np.testing.assert_allclose(computed.get_alldata(), native.get_alldata(), atol=1.e-7, rtol=0.)
    with flopy.utils.CellBudgetFile(archive / 'auxiliary.cbc', precision='double') as native:
        for step in report['steps']:
            index = (step['kstp'] - 1, step['kper'] - 1)
            rates = native.get_data(kstpkper=index, text='EVTA')[0]['q']
            assert step.get('evt', {}).get('outflow', 0.) == pytest.approx(-rates.sum(), abs=1.e-8)
        rates = [native.get_data(kstpkper=(0, period), text='RCHA')[0]['q'].sum() for period in range(5)]
        np.testing.assert_allclose(rates, [.06, 0., 0., .06, .06], atol=1.e-12, rtol=0.)


def test_native_barriers_and_vertical_pass_through(
    subtests, tmp_path_factory, solver_device, pinned_mf6
):
    for stretched in [False, True]:
        for convertible in [False, True]:
            with subtests.test(
                "native_hfb_conductance_and_replacement",
                stretched=stretched,
                convertible=convertible,
            ):
                _check_native_hfb_conductance_and_replacement(
                    tmp_path=tmp_path_factory.mktemp("model"),
                    solver_device=solver_device,
                    pinned_mf6=pinned_mf6,
                    convertible=convertible,
                    stretched=stretched,
                )
    for stretched in [False, True]:
        with subtests.test(
            "native_vertical_pass_through_between_owning_layers", stretched=stretched
        ):
            _check_native_vertical_pass_through_between_owning_layers(
                tmp_path=tmp_path_factory.mktemp("model"),
                solver_device=solver_device,
                pinned_mf6=pinned_mf6,
                stretched=stretched,
            )


def _check_native_hfb_conductance_and_replacement(*, tmp_path, solver_device, pinned_mf6, convertible, stretched):
    """Match native barrier resistance, multipliers, closure, inheritance and removal.

    :param tmp_path: Isolated original-input and DarcyWarp workspaces.
    :param solver_device: Warp execution backend.
    :param pinned_mf6: MODFLOW 6.6.2 reference executable.
    :param convertible: Use native Newton saturation with the barrier.
    :return: None.
    """
    archive = tmp_path / 'native'
    simulation = flopy.mf6.MFSimulation(sim_name='barrier', sim_ws=archive, exe_name=str(pinned_mf6))
    flopy.mf6.ModflowTdis(simulation=simulation, time_units='days', nper=4,
                          perioddata=[(1., 1, 1.)] * 4)
    flopy.mf6.ModflowIms(simulation=simulation, outer_dvclose=1.e-10, inner_dvclose=1.e-11,
                         rcloserecord=[1.e-11, 'STRICT'], outer_maximum=200, inner_maximum=200,
                         linear_acceleration='BICGSTAB' if convertible else 'CG')
    gwf = flopy.mf6.ModflowGwf(simulation=simulation, modelname='barrier', save_flows=True,
                               newtonoptions='NEWTON' if convertible else None)
    flopy.mf6.ModflowGwfdis(model=gwf, length_units='meters', nlay=1, nrow=2, ncol=5,
                            delr=[9., 7., 6., 10., 12.] if stretched else 10.,
                            delc=[14., 21.] if stretched else 20., top=15., botm=0.)
    flopy.mf6.ModflowGwfic(model=gwf, strt=9.)
    flopy.mf6.ModflowGwfnpf(model=gwf, icelltype=int(convertible), k=1.)
    flopy.mf6.ModflowGwfsto(model=gwf, iconvert=int(convertible), ss=1.e-4, sy=.15,
                            steady_state={0: True}, transient={1: True})
    fixed = [((0, row, column), head) for row in range(2) for column, head in ((0, 10.), (4, 8.))]
    flopy.mf6.ModflowGwfchd(model=gwf, stress_period_data=fixed)
    flopy.mf6.ModflowGwfhfb(model=gwf, maxhfb=2, stress_period_data={
        0: [((0, 0, 2), (0, 0, 3), .02), ((0, 1, 2), (0, 1, 3), -.25)],
        2: [((0, 0, 2), (0, 0, 3), 0.)], 3: []})
    flopy.mf6.ModflowGwfoc(model=gwf, head_filerecord='barrier.hds', budget_filerecord='barrier.cbc',
                           saverecord=[('HEAD', 'ALL'), ('BUDGET', 'ALL')])
    simulation.write_simulation(silent=True)
    success, messages = simulation.run_simulation(silent=True, report=True)
    assert success, '\n'.join(messages)
    report = run_mf6_model(archive, tmp_path / 'computed', device=solver_device,
                           acceptance_mode='independent', verbose=False)
    assert report['accepted_steps'] == 4
    with (flopy.utils.HeadFile(archive / 'barrier.hds', precision='double') as native,
          flopy.utils.HeadFile(report['head_file'], precision='double') as computed):
        np.testing.assert_allclose(computed.get_alldata(), native.get_alldata(), atol=1.e-6, rtol=0.)
    with flopy.utils.CellBudgetFile(archive / 'barrier.cbc', precision='double') as native:
        for step in report['steps']:
            rates = native.get_data(kstpkper=(step['kstp'] - 1, step['kper'] - 1), text='CHD')[0]['q']
            assert step['final_metrics']['chd_inflow'] == pytest.approx(rates[rates > 0.].sum(), abs=1.e-6)
            assert step['final_metrics']['chd_outflow'] == pytest.approx(-rates[rates < 0.].sum(), abs=1.e-6)


def _check_native_vertical_pass_through_between_owning_layers(*, tmp_path, solver_device, pinned_mf6, stretched):
    """Compare skipped-cell flux, transient storage and recharge ownership with MF6.

    :param tmp_path: Independent native and DarcyWarp files.
    :param solver_device: Warp execution backend.
    :param pinned_mf6: MODFLOW 6.6.2 executable.
    :return: None.
    """
    archive = tmp_path / 'native'
    simulation = flopy.mf6.MFSimulation(sim_name='passage', sim_ws=archive, exe_name=str(pinned_mf6))
    flopy.mf6.ModflowTdis(simulation=simulation, time_units='days', nper=2, perioddata=[(1., 1, 1.), (2., 2, 1.)])
    flopy.mf6.ModflowIms(simulation=simulation, outer_dvclose=1.e-10, inner_dvclose=1.e-11,
                         rcloserecord=[1.e-11, 'STRICT'], outer_maximum=200, inner_maximum=200)
    gwf = flopy.mf6.ModflowGwf(simulation=simulation, modelname='passage', save_flows=True)
    domain = np.array([[1, 1, 1], [-1, -1, -1], [-1, 0, -1], [1, 1, 1]])[:, None, :]
    flopy.mf6.ModflowGwfdis(model=gwf, nlay=4, nrow=1, ncol=3, length_units='meters',
                            delr=[3., 1., 4.] if stretched else 2., delc=3.,
                            top=14., botm=[10., 10., 10., 0.], idomain=domain)
    flopy.mf6.ModflowGwfic(model=gwf, strt=13.)
    flopy.mf6.ModflowGwfnpf(model=gwf, icelltype=0, k=1., k33=[2., 1., 1., .25])
    flopy.mf6.ModflowGwfsto(model=gwf, iconvert=0, ss=.005, sy=0.,
                            steady_state={0: True}, transient={1: True})
    flopy.mf6.ModflowGwfchd(model=gwf, stress_period_data={
        0: [((0, 0, 0), 15.), ((3, 0, 2), 12.)],
        1: [((0, 0, 0), 16.), ((3, 0, 2), 11.)]})
    flopy.mf6.ModflowGwfrcha(model=gwf, recharge=[[.1, .2, .3]], irch=[[3, 1, 0]])
    flopy.mf6.ModflowGwfoc(model=gwf, head_filerecord='passage.hds', budget_filerecord='passage.cbc',
                           saverecord=[('HEAD', 'ALL'), ('BUDGET', 'ALL')])
    simulation.write_simulation(silent=True)
    success, messages = simulation.run_simulation(silent=True, report=True)
    assert success, '\n'.join(messages)
    report = run_mf6_model(archive, tmp_path / 'computed', device=solver_device,
                           acceptance_mode='independent', verbose=False)
    assert report['accepted_steps'] == 3
    assert report['resolved_solver_controls']['npf_kcycle_controls']['pass_through_line_factors']
    valid = domain > 0
    with (flopy.utils.HeadFile(archive / 'passage.hds', precision='double') as native,
          flopy.utils.HeadFile(report['head_file'], precision='double') as computed):
        np.testing.assert_allclose(computed.get_alldata()[:, valid], native.get_alldata()[:, valid],
                                   atol=1.e-6, rtol=0.)
    with flopy.utils.CellBudgetFile(archive / 'passage.cbc', precision='double') as native:
        for step in report['steps']:
            index = (step['kstp'] - 1, step['kper'] - 1)
            rates = native.get_data(kstpkper=index, text='CHD')[0]['q']
            assert step['final_metrics']['chd_inflow'] == pytest.approx(rates[rates > 0.].sum(), abs=1.e-6)
            assert step['final_metrics']['chd_outflow'] == pytest.approx(-rates[rates < 0.].sum(), abs=1.e-6)
            recharge = native.get_data(kstpkper=index, text='RCHA')[0]['q']
            np.testing.assert_allclose(recharge, [0.9, 3.6] if stretched else [0.6, 1.8], atol=1.e-12, rtol=0.)


def test_sfr_benchmark_heads_detect_bad_output_and_datum_drift(
    subtests, tmp_path_factory
):
    for invalid in [None, "nan", "missing", "dry", "extra_wet"]:
        with subtests.test(invalid=invalid):
            _check_sfr_benchmark_heads_detect_bad_output_and_datum_drift(
                tmp_path=tmp_path_factory.mktemp("model"),
                invalid=invalid,
            )


def _check_sfr_benchmark_heads_detect_bad_output_and_datum_drift(*, tmp_path, invalid):
    """Use native-format records to detect drifting datum and invalid calculated heads.

    :param tmp_path: Isolated output directory.
    :param invalid: Missing record or invalid calculated value to inject.
    :return: None.
    """
    from DARCY_WARP_PACKAGE.mf6_import import _write_heads
    from working_tests.benchmark_sfr import compare_heads, comparison_gates

    native = tmp_path / 'native.hds'
    actual = tmp_path / 'computed.hds'
    shape = (1, 1, 3)
    reference = np.array([[[10., 11., -1.e30]]])
    for path in (native, actual):
        with path.open('wb') as output:
            for index in (1, 2):
                if path == actual and index == 2 and invalid == 'missing':
                    break
                heads = reference.copy()
                if path == actual:
                    heads[0, 0, :2] += 0.1 if index == 1 else 1.1
                    if invalid == 'nan':
                        heads[0, 0, 0] = np.nan
                    if invalid == 'dry':
                        heads[0, 0, 0] = -1.e30
                    if invalid == 'extra_wet':
                        heads[0, 0, 2] = 10.
                _write_heads(stream=output, head=heads, active=np.ones(shape, dtype=bool),
                             kstp=index, kper=1, pertim=float(index), totim=float(index))
    head = compare_heads(calculated=actual, reference=native, floating_datum=True)
    gate = comparison_gates(run=dict(head=head, sfr={}, accepted_steps=2, failure=None),
        expected_steps=2, length_units='meters', head_atol=1.e-6, stream_atol=1.e-6, stream_rtol=1.e-6)
    assert not gate['head']['passed']
    if invalid is None:
        assert head['maximum'] == pytest.approx(1.1)
        assert head['datum_adjusted_maximum'] == pytest.approx(1.)
        assert head['datum_drift_maximum'] == pytest.approx(1.)
    elif invalid == 'nan':
        assert head['invalid_calculated_cells'] == 2
    elif invalid == 'dry':
        assert head['wetting_drying']['native_wet_darcywarp_dry'] == 2
        assert head['invalid_calculated_cells'] == 0
        assert not gate['head']['wetting_agrees']
    elif invalid == 'extra_wet':
        assert head['wetting_drying']['native_dry_darcywarp_wet'] == 2
        assert head['invalid_calculated_cells'] == 0
        assert not gate['head']['wetting_agrees']


def _check_mxiter_after_ims_keeps_archived_inputs(tmp_path):
    """FloPy can load a native-valid trailing MXITER without editing input."""
    workspace = tmp_path / "archive"
    original = make_simulation(workspace=workspace)
    original.get_model().npf.k.store_as_external_file(external_file_path="conductivity.txt")
    original.write_simulation(silent=True)
    namefile = workspace / "mfsim.nam"
    lines = namefile.read_text().splitlines(keepends=True)
    ims = next(index for index, line in enumerate(lines) if line.lstrip().upper().startswith("IMS6 "))
    lines.insert(ims + 1, "  MXITER 1\n")
    namefile.write_text("".join(lines))
    archived = namefile.read_bytes()

    with pytest.warns(UserWarning, match="MXITER before IMS6"):
        loaded = import_simulation(simulation=load_mf6_workspace(directory=workspace))
    assert namefile.read_bytes() == archived
    np.testing.assert_array_equal(loaded.kx[loaded.active], 2.)


def test_translation_and_unsupported_inputs(subtests, tmp_path_factory):
    with subtests.test("import_translation"):
        _check_import_translation(tmp_path_factory.mktemp("model"))
    for options in [{"xt3d": True}, {"xt3d": True, "nonuniform": True}]:
        with subtests.test("unsupported_options", options=options):
            _check_unsupported_options(tmp_path_factory.mktemp("model"), options)
    with subtests.test("unknown_external_series_with_digits"):
        _check_unknown_external_series_with_digits(tmp_path_factory.mktemp("model"))


def _check_import_translation(tmp_path):
    """Read actual MF6 files, with inherited and explicitly cleared lists."""
    make_simulation(tmp_path)
    sim = flopy.mf6.MFSimulation.load(sim_ws=str(tmp_path), verbosity_level=0)
    model = import_simulation(sim)
    assert model.shape == (2, 3, 5)
    assert (model.dx, model.dy) == (10, 20)
    assert [period[0] for period in model.periods] == [False, True, True]
    np.testing.assert_allclose(model.periods[1][1], [1.0, 2.0])
    np.testing.assert_allclose(model.ky, model.kx)
    np.testing.assert_allclose(model.kz, 0.5)
    schedules = _schedules(model)
    first = _stress_period(model, schedules, 0)
    second = _stress_period(model, schedules, 1)
    third = _stress_period(model, schedules, 2)
    assert len(first["wel_entries"]) == len(second["wel_entries"]) == 2
    assert third["wel_entries"] is None
    assert first["ghb_conductance"][0, 1, 4] == 3.0
    assert first["ghb_head"][0, 1, 4] == pytest.approx(25 / 3)
    assert first["drn_entries"] == [((0, 0, 3), 0.1, 8.5)]
    assert first["riv_entries"] == [((0, 2, 3), 0.2, 8.7, 7.0)]
    assert first["rhs"].sum() == pytest.approx(2.4)
    assert second["rhs"].sum() == third["rhs"].sum() == pytest.approx(4.8)


def _check_unsupported_options(tmp_path, options):
    """Reject unsupported physics and geometry before solving."""
    sim = make_simulation(tmp_path, **options)
    with pytest.raises(UnsupportedMF6Model):
        import_simulation(sim)


def test_steady_to_transient_initialisation(
    subtests, tmp_path_factory, monkeypatch, solver_device
):
    with (
        subtests.test("sfr_steady_to_transient_workspace"),
        monkeypatch.context() as patch,
    ):
        _check_sfr_steady_to_transient_workspace(
            tmp_path_factory.mktemp("model"), patch
        )
    with subtests.test(
        "convertible_mixed_import_uses_continuation_only_during_steady_steps"
    ):
        _check_convertible_mixed_import_uses_continuation_only_during_steady_steps(
            tmp_path_factory.mktemp("model"), solver_device
        )


def _check_sfr_steady_to_transient_workspace(tmp_path, monkeypatch):
    """Release the steady operator before the first STO solve on the same SFR grid."""
    import weakref
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
    from working_tests.build_sfr_benchmark import build_model

    source = tmp_path / "input"
    build_model(output=source, rows=12, columns=24, count=96, branching=False, transient_steps=3)
    solve = WarpDarcySolver3D.solve
    steady = []
    reused = []

    def check_step(model, **options):
        heads, info = solve(model, **options)
        assert "accepted_state" not in info
        holder = model._session._npf662_workspace_holder
        reference = holder["reference"][2]
        if options["transient"]:
            assert steady[0]() is None
            assert steady[1]() is reference.c0
            reused.append(info["reference_reused"])
        else:
            assert "matrix" not in vars(reference)
            # Even a materialised steady audit must not survive the switch.
            steady.extend((weakref.ref(reference.matrix), weakref.ref(reference.c0)))
        return heads, info

    monkeypatch.setattr(WarpDarcySolver3D, "solve", check_step)
    report = run_mf6_model(source, tmp_path / "output", device="cpu", verbose=False,
                           acceptance_mode="device")
    assert report["accepted_steps"] == 4 and report["recovered_step_count"] == 0
    assert reused == [False, True, True]
    for step in report["steps"][1:]:
        assert step["workspace_reused"] and step["hierarchy_reused"]
        assert step["sfr_physical_acceptance"] and step["converged"]


def test_benchmark_profile_and_run(subtests, tmp_path_factory, solver_device):
    with subtests.test("import_run"):
        _check_import_run(tmp_path_factory.mktemp("model"), solver_device)
    with subtests.test("import_benchmark_profile_and_overrides"):
        _check_import_benchmark_profile_and_overrides(tmp_path_factory.mktemp("model"))


def _check_import_run(tmp_path, solver_device):
    """Execute the imported model and read every accepted binary HEAD record."""
    workspace = tmp_path / "mf6"
    make_simulation(workspace)
    output = tmp_path / "dw"
    report = run_mf6_model(workspace, output, device=solver_device)
    assert report["accepted_steps"] == 4
    assert ("resident_history" in report) == str(solver_device).startswith("cuda")
    for step in report["steps"]:
        assert step["state_update_seconds"] >= 0.
        assert step["numerical_solution_seconds"] >= step["numerical_setup_seconds"]
        assert isinstance(step["workspace_reused"], bool)
        assert isinstance(step["hierarchy_reused"], bool)
        assert step["hierarchy_setup_seconds"] >= 0.
    heads = flopy.utils.HeadFile(report["head_file"], precision="double")
    try:
        np.testing.assert_allclose(heads.get_times(), [1, 2, 4, 5])
        assert heads.get_alldata().shape == (4, 2, 3, 5)
        np.testing.assert_allclose(heads.get_alldata()[:, :, :, 0], 9.0)
    finally:
        heads.close()


def test_prepared_replay_and_restart(
    subtests, tmp_path_factory, solver_device, monkeypatch
):
    for nonuniform in [False, True]:
        with (
            subtests.test(
                "prepared_setup_replays_without_mf6_files", nonuniform=nonuniform
            ),
            monkeypatch.context() as patch,
        ):
            _check_prepared_setup_replays_without_mf6_files(
                tmp_path=tmp_path_factory.mktemp("model"),
                solver_device=solver_device,
                monkeypatch=patch,
                nonuniform=nonuniform,
            )
    for resident, prepared in (
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ):
        with (
            subtests.test(
                "resume_import_keeps_groundwater_and_channel_state",
                resident=resident,
                prepared=prepared,
            ),
            monkeypatch.context() as patch,
        ):
            _check_resume_import_keeps_groundwater_and_channel_state(
                tmp_path=tmp_path_factory.mktemp("model"),
                solver_device=solver_device,
                monkeypatch=patch,
                resident=resident,
                prepared=prepared,
            )


def _check_prepared_setup_replays_without_mf6_files(*, tmp_path, solver_device, monkeypatch, nonuniform):
    """Preserve native forcing, outputs and reference comparison in a portable setup.

    :param tmp_path: Independent source, setup and run locations.
    :param solver_device: Warp CPU or CUDA execution device.
    :param monkeypatch: Patch the MF6 reader to reject calls during replay.
    """
    from DARCY_WARP_PACKAGE import mf6_import
    from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup

    workspace = tmp_path / 'mf6'
    simulation = make_simulation(workspace=workspace, nonuniform=nonuniform)
    model = simulation.get_model()
    well = model.get_package('wel')
    well.stress_period_data.set_data({0: [((1, 1, 3), 'pumping')], 2: []})
    well.ts.initialize(filename='pumping.ts', time_series_namerecord='pumping',
                       interpolation_methodrecord='LINEAR', timeseries=[(0., -.2), (5., -.1)])
    flopy.mf6.ModflowGwfsfr(model, pname='stream', nreaches=2, unit_conversion=1.,
        packagedata=[(0, (0, 1, 2), 10., 2., 0.001, 8.8, 0.5, 0.001, 0.035, 1, 1., 0),
                     (1, (0, 1, 3), 10., 2., 0.001, 8.7, 0.5, 0.001, 0.035, 1, 1., 0)],
        connectiondata=[(0, -1), (1, 0)], perioddata={0: [(0, 'INFLOW', 0.1)]})
    simulation.write_simulation(silent=True)
    baseline = run_mf6_model(model_directory=workspace, output_directory=tmp_path / 'direct',
                              device=solver_device, verbose=False)
    setup_file = tmp_path / 'prepared' / 'test.dw'
    receipt = prepare_mf6_setup(model_directory=workspace, setup_file=setup_file)
    assert receipt['timesteps'] == 4
    assert receipt['bytes'] == setup_file.stat().st_size
    from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
    grid = PreparedSetup(path=setup_file).model.grid
    assert grid.extent == ((30., 45., 70., 86.) if nonuniform else (30., 45., 80., 105.))
    with pytest.raises(FileExistsError):
        prepare_mf6_setup(model_directory=workspace, setup_file=setup_file)
    workspace.rename(tmp_path / 'archived_mf6')

    def reject_mf6_access(**unused):
        raise AssertionError('Prepared execution must not open the MF6 workspace')

    monkeypatch.setattr(mf6_import, 'load_mf6_workspace', reject_mf6_access)
    monkeypatch.setattr(mf6_import, '_stress_period', reject_mf6_access)
    monkeypatch.setitem(sys.modules, 'flopy', None)
    prepared = run_mf6_model(model_directory=setup_file, output_directory=tmp_path / 'prepared_output',
                              reference_head_file=baseline['head_file'], device=solver_device, verbose=False)
    assert prepared['accepted_steps'] == 4
    assert prepared['setup_file'] == str(setup_file)
    assert prepared['sfr_topology'] == baseline['sfr_topology']
    assert len(prepared['head_comparison']) == 4
    assert all(step['max_abs'] == 0. for step in prepared['head_comparison'])
    assert [step['outer_iterations'] for step in prepared['steps']] == [
        step['outer_iterations'] for step in baseline['steps']]


def _check_resume_import_keeps_groundwater_and_channel_state(*, tmp_path, solver_device, monkeypatch, resident, prepared):
    """Continue inside a transient period after interrupting an output commit.

    :param tmp_path: Independent input and output locations.
    :param solver_device: Warp CPU or CUDA device.
    :param monkeypatch: Interrupt a checkpoint write.
    :param resident: Stage accepted groundwater and channel state on CUDA.
    :param prepared: Replay an independent DarcyWarp setup that moves before restart.
    """
    from DARCY_WARP_PACKAGE.mf6_checkpoint import RunCheckpoint

    if resident and not str(solver_device).startswith("cuda"):
        pytest.skip("Resident head staging requires CUDA")
    options = (dict(resident_history=True, checkpoint_interval=2, output_buffer_steps=1,
                    head_output_interval=3, detailed_diagnostics=True)
               if resident else dict(resident_history=False))
    workspace = tmp_path / "mf6"
    sim = make_simulation(workspace)
    package = flopy.mf6.ModflowGwfsfr(
        model=sim.get_model(), nreaches=1, storage=True,
        packagedata=[(0, (0, 1, 2), 10., 3., .001, 8.5, .5, .001, .03, 0, 1., 0)],
        connectiondata=[(0,)], initialstages=[(0, 9.)],
        perioddata={0: [(0, "INFLOW", 1.)], 1: [(0, "INFLOW", "supply")]})
    package.ts.initialize(time_series_namerecord="supply", interpolation_methodrecord="LINEAR",
                          timeseries=[(0., 1.), (2., 1.), (4., 2.), (5., 3.)])
    sim.write_simulation(silent=True)
    input_path = workspace
    if prepared:
        from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup

        input_path = tmp_path / 'original.dw'
        prepare_mf6_setup(model_directory=workspace, setup_file=input_path)
    uninterrupted = run_mf6_model(model_directory=input_path, output_directory=tmp_path / "full",
                                  device=solver_device, verbose=False, **options)
    output = tmp_path / "resumed"
    save = RunCheckpoint.save
    save_batch = RunCheckpoint.save_batch

    def interrupt_third_step(self, **values):
        """Leave uncommitted head bytes after the last accepted checkpoint."""
        if (values["record"]["kper"], values["record"]["kstp"]) == (2, 2):
            raise InterruptedError("test interruption")
        save(self, **values)

    def interrupt_second_batch(self, **values):
        """Keep the first committed batch when the final commit is interrupted."""
        if len(values["records"]) == 2 and values["records"][-1]["totim"] == 5.:
            raise InterruptedError("test interruption")
        save_batch(self, **values)

    with monkeypatch.context() as patch:
        if resident:
            patch.setattr(RunCheckpoint, "save_batch", interrupt_second_batch)
        else:
            patch.setattr(RunCheckpoint, "save", interrupt_third_step)
        with pytest.raises(InterruptedError, match="test interruption"):
            run_mf6_model(model_directory=input_path, output_directory=output,
                          device=solver_device, verbose=False, **options)
    if prepared:
        input_path = input_path.rename(tmp_path / 'relocated.dw')
    resumed = run_mf6_model(model_directory=input_path, output_directory=output,
                            device=solver_device, verbose=False, resume=True, **options)
    assert resumed["recovered_step_count"] == 2
    assert resumed["accepted_steps"] == uninterrupted["accepted_steps"] == 4
    with (flopy.utils.HeadFile(resumed["head_file"], precision="double") as recovered,
          flopy.utils.HeadFile(uninterrupted["head_file"], precision="double") as expected):
        assert recovered.get_kstpkper() == expected.get_kstpkper()
        if resident:
            assert recovered.get_times() == [4., 5.]
        np.testing.assert_allclose(recovered.get_alldata(), expected.get_alldata(), rtol=0., atol=1e-8)
    for restored, original in zip(resumed["steps"], uninterrupted["steps"], strict=True):
        for name, results in restored["sfr_reaches"].items():
            for quantity in ("stage", "outflow", "storage", "exchange"):
                np.testing.assert_allclose(results[quantity], original["sfr_reaches"][name][quantity],
                                           rtol=0., atol=1e-8)


def _check_convertible_mixed_import_uses_continuation_only_during_steady_steps(tmp_path, solver_device):
    """The leading steady equation needs the ordinary steady continuation."""
    workspace = tmp_path / "mf6"
    make_simulation(workspace, convertible=True)
    report = run_mf6_model(workspace, tmp_path / "dw", device=solver_device, verbose=False)
    assert report["steps"][0]["steady_continuation_shift"] > 0.
    assert all(step["steady_continuation_shift"] == 0. for step in report["steps"][1:])


def test_transient_acceptance_and_line_search(subtests, solver_device):
    with subtests.test("transient_audit_distinguishes_representable_wetting"):
        _check_transient_audit_distinguishes_representable_wetting()
    with subtests.test("transient_line_search_recovers_with_physical_flow_descent"):
        _check_transient_line_search_recovers_with_physical_flow_descent(solver_device)
    for first_imbalance, trials in [(0.1, 2), (0.01, 1)]:
        with subtests.test(
            "routed_transient_search_uses_stronger_checked_flow_descent",
            first_imbalance=first_imbalance,
            trials=trials,
        ):
            _check_routed_transient_search_uses_stronger_checked_flow_descent(
                solver_device=solver_device,
                first_imbalance=first_imbalance,
                trials=trials,
            )
    with subtests.test("short_uphill_fallback_preserves_accepted_state"):
        _check_short_uphill_fallback_preserves_accepted_state(solver_device)


def _check_transient_audit_distinguishes_representable_wetting():
    """Report bottom-roundoff signs and still reject a resolvable dry/wet mismatch."""
    from types import SimpleNamespace
    from working_tests.benchmark_transient_mf6 import head_step_metrics

    bottom = np.full((1, 1, 2), 32.)
    case = SimpleNamespace(active=np.ones_like(bottom, dtype=bool),
                           cell_types=np.ones_like(bottom, dtype=int),
                           bottoms=bottom, thicknesses=np.full_like(bottom, 10.))
    native = bottom.copy()
    head = bottom.copy()
    head[0, 0, 0] = np.nextafter(32., np.inf)
    head[0, 0, 1] += 1.e-5
    metrics = head_step_metrics(initial=bottom, previous=bottom, native_previous=bottom,
        head=head, native=native, case=case, metres_per_unit=1., head_gate_m=.005,
        head_rms_gate_m=.0001, spatial_max=np.zeros_like(bottom))
    assert metrics["raw_drying_disagreements"] == 2
    assert metrics["drying_disagreements"] == 1
    assert not metrics["passed"]


def _check_transient_line_search_recovers_with_physical_flow_descent(solver_device):
    """A wetting step may lower flow error while head normalization rises."""
    from types import SimpleNamespace
    import warp as wp
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls, search_direction

    alphas = []

    def candidate(*, alpha):
        alphas.append(alpha)
        return dict(finite=True, physical_rms=1.-.75*alpha,
                    acceptance_head_residual_rms=2., relative_cell_imbalance=.1, gross_throughput=1.)

    current = dict(finite=True, physical_rms=1., acceptance_head_residual_rms=1.)
    workspace = SimpleNamespace(device=solver_device, n=1, transient=True, candidate=candidate,
        maximum=wp.zeros(shape=1, dtype=wp.float64, device=solver_device),
        delta=wp.array(data=np.ones(1), dtype=wp.float64, device=solver_device))
    controls = NPF662NewtonControls(line_search_steps=3)
    search = search_direction(workspace=workspace, current=current, controls=controls)
    assert search["accepted"]
    assert search["mode"] == "transient_physical_descent"
    assert search["alpha"] == alphas[-1] == 1.
    assert search["metrics"]["physical_rms"] == .25


def _check_routed_transient_search_uses_stronger_checked_flow_descent(*, solver_device, first_imbalance, trials):
    """Keep the tested flow descent when the joint merit barely improves.

    :param solver_device: Warp test device.
    :param first_imbalance: Relative imbalance of the first trial.
    :param trials: Evaluations required to accept the flow descent.
    :return: None.
    """
    from types import SimpleNamespace
    import warp as wp
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls, search_direction

    def candidate(*, alpha):
        flow, head = (.25, 2.) if alpha == 1. else (.999, .999)
        return dict(finite=True, physical_rms=flow, acceptance_head_residual_rms=head,
                    relative_cell_imbalance=first_imbalance if alpha == 1. else .1, gross_throughput=1.)

    current = dict(finite=True, physical_rms=1., acceptance_head_residual_rms=1., relative_cell_imbalance=.1)
    workspace = SimpleNamespace(device=solver_device, n=1, transient=True, candidate=candidate,
        maximum=wp.zeros(shape=1, dtype=wp.float64, device=solver_device),
        correction_limits=wp.zeros(shape=2, dtype=wp.float64, device=solver_device),
        delta=wp.ones(shape=1, dtype=wp.float64, device=solver_device),
        head=wp.ones(shape=1, dtype=wp.float64, device=solver_device),
        bottom=wp.zeros(shape=1, dtype=wp.float64, device=solver_device),
        types=wp.ones(shape=1, dtype=wp.int32, device=solver_device))
    controls = NPF662NewtonControls(line_search_steps=3)
    ordinary = search_direction(workspace=workspace, current=current, controls=controls)
    routed = search_direction(workspace=workspace, current=current, controls=controls, sfr_transient=True)
    assert ordinary['accepted'] and ordinary['alpha'] == .5
    assert routed['accepted'] and routed['alpha'] == 1.
    assert routed['mode'] == 'transient_physical_descent'
    assert routed['metrics']['physical_rms'] == .25
    assert len(routed['trials']) == trials


def test_solver_recovery_and_floating_components(
    subtests, tmp_path_factory, solver_device, monkeypatch
):
    with (
        subtests.test("stalled_confined_krylov_retries_in_flow_units"),
        monkeypatch.context() as patch,
    ):
        _check_stalled_confined_krylov_retries_in_flow_units(
            tmp_path_factory.mktemp("model"), solver_device, patch
        )
    with subtests.test("importer_solves_balanced_floating_component"):
        _check_importer_solves_balanced_floating_component(
            tmp_path_factory.mktemp("model"), solver_device
        )


def _check_stalled_confined_krylov_retries_in_flow_units(tmp_path, solver_device, monkeypatch):
    """Retry the same confined equation when scaled linear directions stall."""
    from DARCY_WARP_PACKAGE.solvers.npf662_fgmres import RestartedFGMRES3D

    original_solve = RestartedFGMRES3D.solve
    scales = []

    def stall_scaled(workspace, **controls):
        used, residual, target = original_solve(workspace, **controls)
        if not workspace.owner.transient:
            scaled = bool(np.any(workspace.owner.scale.numpy() != 1.))
            scales.append(scaled)
            if scaled:
                workspace.last_info["stopping"] = "stagnation"
                return used, workspace.last_info["initial_residual"], target
        return used, residual, target

    monkeypatch.setattr(RestartedFGMRES3D, "solve", stall_scaled)
    archive = tmp_path / "mf6"
    make_simulation(archive)
    report = run_mf6_model(archive, tmp_path / "dw", device=solver_device, verbose=False)
    assert scales[0] and not scales[-1]
    assert report["steps"][0]["physical_acceptance"]["production_accepted"]


def _check_importer_solves_balanced_floating_component(tmp_path, solver_device):
    """The public MF6 solver solves a balanced, hydraulically floating island."""
    workspace = tmp_path / "floating_mf6"
    sim = flopy.mf6.MFSimulation(sim_name="floating", sim_ws=str(workspace))
    flopy.mf6.ModflowTdis(sim, time_units="DAYS", nper=1,
                          perioddata=[(1., 1, 1.)])
    gwf = flopy.mf6.ModflowGwf(sim, modelname="aquifer", save_flows=True)
    flopy.mf6.ModflowIms(sim, complexity="COMPLEX", outer_dvclose=1e-10,
        inner_dvclose=1e-12, rcloserecord=[1e-10, "STRICT"],
        linear_acceleration="BICGSTAB")
    flopy.mf6.ModflowGwfdis(gwf, nlay=1, nrow=1, ncol=4, top=20.,
        botm=0., idomain=np.array([[[1, 0, 1, 1]]]), delr=10., delc=10.,
        length_units="METERS")
    flopy.mf6.ModflowGwfic(gwf, strt=10.)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=0, k=1., k33=1., save_flows=True)
    flopy.mf6.ModflowGwfsto(gwf, iconvert=0, ss=0., sy=0.,
        steady_state={}, transient={0: True})
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=[((0, 0, 0), 10.)])
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[
        ((0, 0, 2), -1.), ((0, 0, 3), 1.)])
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="aquifer.hds",
        budget_filerecord="aquifer.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")])
    sim.write_simulation(silent=True)

    report = run_mf6_model(workspace, tmp_path / "dw_floating", device=solver_device,
                            solver_options={"npf_device_native": True})
    assert report["accepted_steps"] == 1
    assert report["resolved_solver_controls"]["npf_device_native"]
    step = report["steps"][-1]
    assert step["transient"]
    assert step["converged"]
    assert step["physical_acceptance"]["independent_accepted"]
    assert step["physical_acceptance"]["balanced_nullspace_components"] == 1
    heads = flopy.utils.HeadFile(report["head_file"], precision="double")
    try:
        final = heads.get_data()
    finally:
        heads.close()
    pair = final[0, 0, 2:4]
    assert pair[0] != pytest.approx(pair[1])
    assert np.mean(pair) == pytest.approx(10., abs=1e-8)


def test_native_flow_parity(subtests, tmp_path_factory, solver_device, pinned_mf6):
    for options in [
        {},
        {"nonuniform": True},
        {"nonuniform": True, "convertible": True},
    ]:
        with subtests.test("native_parity", options=options):
            _check_native_parity(
                tmp_path_factory.mktemp("model"),
                solver_device,
                pinned_mf6,
                options,
            )
    with subtests.test("excluded_geometry_native_parity"):
        _check_excluded_geometry_native_parity(
            tmp_path_factory.mktemp("model"),
            solver_device,
            pinned_mf6,
        )
    with subtests.test("chd_overlaps_native_parity"):
        _check_chd_overlaps_native_parity(
            tmp_path_factory.mktemp("model"),
            solver_device,
            pinned_mf6,
        )
    with subtests.test("multilayer_convertible_newton_matches_native_mf6"):
        _check_multilayer_convertible_newton_matches_native_mf6(
            tmp_path_factory.mktemp("model"),
            solver_device,
            pinned_mf6,
        )


def _check_native_parity(tmp_path, solver_device, pinned_mf6, options):
    """Compare an independently executed MF6 workspace at each time step."""
    workspace = tmp_path / "mf6"
    sim = make_simulation(workspace, **options)
    sim.exe_name = str(pinned_mf6)
    success, output = sim.run_simulation(silent=True, report=True)
    assert success, output
    report = run_mf6_model(workspace, tmp_path / "dw", device=solver_device,
                           reference_head_file=workspace / "aquifer.hds")
    assert len(report["head_comparison"]) == 4
    for comparison in report["head_comparison"]:
        assert comparison["max_abs"] < 1e-6, comparison

    from working_tests.qualify_mf6_corpus import native_rates, solved_rates
    model = import_simulation(sim)
    schedules = _schedules(model)
    previous = model.initial
    with (flopy.utils.CellBudgetFile(workspace / "aquifer.cbc", precision="double") as native,
          flopy.utils.HeadFile(report["head_file"], precision="double") as heads):
        for step in report["steps"]:
            key = (step["kstp"] - 1, step["kper"] - 1)
            head = heads.get_data(kstpkper=key)
            measured = native_rates(budget=native, key=key)
            solved = solved_rates(step=step, model=model, previous=previous, head=head,
                                  forcing=_stress_period(model, schedules, key[1]))
            for name in ("STO-SS", "STO-SY", "RCH", "WEL", "CHD"):
                np.testing.assert_allclose(solved.get(name, np.zeros(2)), measured.get(name, np.zeros(2)),
                                           atol=1.e-6, rtol=0., err_msg=f"{name} at {key}")
            previous = head


def test_inactive_cells_and_recharge_layers(subtests, tmp_path_factory):
    with subtests.test("array_recharge_idomain_and_irch"):
        _check_array_recharge_idomain_and_irch(tmp_path_factory.mktemp("model"))
    with subtests.test("single_layer_excluded_geometry"):
        _check_single_layer_excluded_geometry(tmp_path_factory.mktemp("model"))
    with subtests.test("inactive_list_entries_require_explicit_opt_in"):
        _check_inactive_list_entries_require_explicit_opt_in(
            tmp_path_factory.mktemp("model")
        )


def _check_array_recharge_idomain_and_irch(tmp_path):
    """Excluded IDOMAIN and fixed-head cells do not receive array recharge."""
    sim = make_simulation(tmp_path)
    model = import_simulation(sim)
    model.active[0, 1, 1] = False
    fixed = np.zeros(model.shape, dtype=bool)
    fixed[0, :, 0] = True
    rhs = np.zeros(model.shape)
    _add_array_recharge(rhs, model, 0.01, 0, fixed)
    assert rhs[0, 1, 1] == rhs[1, 1, 1] == 0.0
    assert rhs.sum() == pytest.approx(22.0)
    rhs.fill(0)
    irch = np.zeros(model.shape[1:], dtype=int)
    irch[1, 1] = 1
    _add_array_recharge(rhs, model, 0.01, irch, fixed)
    assert rhs[1, 1, 1] == pytest.approx(2.0)
    assert rhs.sum() == pytest.approx(24.0)


def test_vertical_geometry_validation(subtests):
    with subtests.test("excluded_geometry_preserves_active_interfaces"):
        _check_excluded_geometry_preserves_active_interfaces()
    with subtests.test("active_zero_thickness_rejected"):
        _check_active_zero_thickness_rejected()
    with subtests.test("unrepresentable_inactive_internal_gap_rejected"):
        _check_unrepresentable_inactive_internal_gap_rejected()


def _check_excluded_geometry_preserves_active_interfaces():
    """Repair excluded columns, end cells and internal gaps without changing live cells."""
    # Columns: entirely inactive, top excluded, bottom excluded, internal gap.
    original = np.array([
        [0, 5, 10, 10],
        [0, 5, 8, 8],
        [0, 3, 4, 9],
        [0, 0, 4, 4],
        [0, -1, 4, 0],
    ], dtype=float)[:, None, :]
    active = np.array([
        [0, 0, 1, 1],
        [0, 1, 1, 0],
        [0, 1, 0, 0],
        [0, 1, 0, 1],
    ], dtype=bool)[:, None, :]
    original_copy = original.copy()
    geometry = _prepare_interfaces(original, active)
    assert np.all(geometry[:-1] > geometry[1:])
    np.testing.assert_array_equal(geometry[:-1][active], original[:-1][active])
    np.testing.assert_array_equal(geometry[1:][active], original[1:][active])
    np.testing.assert_array_equal(original, original_copy)


def _check_active_zero_thickness_rejected():
    """A real active-cell pinch-out must not be silently changed."""
    interfaces = np.array([10., 10., 0.])[:, None, None]
    with pytest.raises(UnsupportedMF6Model, match="active cells"):
        _prepare_interfaces(interfaces, np.ones((2, 1, 1), dtype=bool))


def _check_unrepresentable_inactive_internal_gap_rejected():
    """Both bounding active elevations must remain fixed."""
    interfaces = np.array([10., 5., 5., 0.])[:, None, None]
    active = np.array([True, False, True])[:, None, None]
    with pytest.raises(UnsupportedMF6Model, match="inactive internal gap"):
        _prepare_interfaces(interfaces, active)


def _check_single_layer_excluded_geometry(tmp_path):
    """Read a native DIS with a completely excluded zero-thickness column."""
    sim = flopy.mf6.MFSimulation(sim_name="single", sim_ws=str(tmp_path))
    flopy.mf6.ModflowTdis(sim)
    gwf = flopy.mf6.ModflowGwf(sim, modelname="aquifer")
    flopy.mf6.ModflowIms(sim)
    flopy.mf6.ModflowGwfdis(gwf, nlay=1, nrow=1, ncol=3, delr=10,
                          delc=10, top=[[10., 0., 10.]],
                          botm=[[[0., 0., 0.]]], idomain=[[[1, 0, 1]]])
    flopy.mf6.ModflowGwfic(gwf, strt=5.)
    flopy.mf6.ModflowGwfnpf(gwf, k=1.)
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=[
        ((0, 0, 0), 5.), ((0, 0, 2), 5.)])
    sim.write_simulation(silent=True)
    loaded = flopy.mf6.MFSimulation.load(sim_ws=str(tmp_path), verbosity_level=0)
    model = import_simulation(loaded)
    assert model.active.sum() == 2
    assert np.all(model.interfaces[:-1] > model.interfaces[1:])
    np.testing.assert_array_equal(model.interfaces[:, 0, 0], [10., 0.])


def _check_excluded_geometry_native_parity(tmp_path, solver_device, pinned_mf6):
    """Import inactive zero-thickness cells and compare untouched native MF6."""
    workspace = tmp_path / "mf6"
    sim = make_simulation(workspace)
    dis = sim.get_model("aquifer").dis
    active = np.ones((2, 3, 5), dtype=int)
    active[0, 0, 1] = 0
    active[:, 0, 2] = 0
    top = np.full((3, 5), 10.)
    top[0, 1] = 5.
    top[0, 2] = 0.
    bottom = np.broadcast_to(np.array([5., 0.])[:, None, None], active.shape).copy()
    bottom[:, 0, 2] = 0.
    dis.idomain.set_data(active)
    dis.top.set_data(top)
    dis.botm.set_data(bottom)
    sim.write_simulation(silent=True)
    sim.exe_name = str(pinned_mf6)
    success, output = sim.run_simulation(silent=True, report=True)
    assert success, output
    report = run_mf6_model(workspace, tmp_path / "dw", device=solver_device,
                           reference_head_file=workspace / "aquifer.hds")
    assert len(report["head_comparison"]) == 4
    for comparison in report["head_comparison"]:
        assert comparison["max_abs"] < 1e-6, comparison


def test_import_precision(subtests, tmp_path_factory, solver_device):
    for configured_precision in [None, "float32", "float64"]:
        with subtests.test(
            "mf6_import_precision_independent",
            configured_precision=configured_precision,
        ):
            _check_mf6_import_precision_independent(
                tmp_path_factory.mktemp("model"),
                configured_precision,
            )
    with subtests.test("mf6_import_full_precision_override"):
        _check_mf6_import_full_precision_override(
            tmp_path_factory.mktemp("model"), solver_device
        )
    with subtests.test("uniform_fast_npf_in_fp32_process"):
        _check_uniform_fast_npf_in_fp32_process()


def _check_mf6_import_precision_independent(tmp_path, configured_precision):
    """Run an actual imported model after the process precision is initialised."""
    workspace = tmp_path / "mf6"
    make_simulation(workspace)
    env = os.environ.copy()
    if configured_precision is None:
        env.pop("DARCY_FLOAT", None)
    else:
        env["DARCY_FLOAT"] = configured_precision
    code = (
        "import os, sys, numpy as np\n"
        "from DARCY_WARP_PACKAGE.config import NP_FLOAT\n"
        "from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model\n"
        "configured = os.environ.get('DARCY_FLOAT')\n"
        "dtype = np.dtype(NP_FLOAT)\n"
        "report = run_mf6_model(sys.argv[1], sys.argv[2], device='cpu')\n"
        "assert report['accepted_steps'] == 4\n"
        "assert report['precision_profile'] == 'mixed_fast'\n"
        "assert all(s['head_precision'] == 'float64' and "
        "s['preconditioner_precision'] == 'float32' for s in report['steps'])\n"
        "assert os.environ.get('DARCY_FLOAT') == configured\n"
        "assert np.dtype(NP_FLOAT) == dtype\n"
    )
    subprocess.run([sys.executable, "-c", code, str(workspace),
                    str(tmp_path / "dw")], env=env, check=True)


def _check_mf6_import_full_precision_override(tmp_path, solver_device):
    """An explicit full-FP64 profile retains the same accepted physical solution."""
    workspace = tmp_path / "mf6"
    make_simulation(workspace)
    mixed = run_mf6_model(workspace, tmp_path / "mixed", device=solver_device)
    full = run_mf6_model(workspace, tmp_path / "full", device=solver_device,
                         precision="float64", reference_head_file=mixed["head_file"])
    assert full["precision_profile"] == "float64"
    assert all(step["preconditioner_precision"] == "float64" for step in full["steps"])
    assert all(step["head_precision"] == "float64" for step in full["steps"])
    assert all(row["max_abs"] < 1e-6 for row in full["head_comparison"])


def _check_uniform_fast_npf_in_fp32_process():
    """The direct confined fast path also owns its FP64 face and head fields."""
    env = dict(os.environ, DARCY_FLOAT="float32")
    code = (
        "import numpy as np\n"
        "from DARCY_WARP_PACKAGE.config import NP_FLOAT\n"
        "from DARCY_WARP_PACKAGE import WarpDarcySolver3D\n"
        "shape = (1, 3, 5)\n"
        "ones = np.ones(shape)\n"
        "fixed = np.zeros(shape, dtype=bool)\n"
        "fixed[:, :, 0] = fixed[:, :, -1] = True\n"
        "expected = np.broadcast_to(np.linspace(10., 6., 5), shape).copy()\n"
        "with WarpDarcySolver3D(nx=5, ny=3, nz=1, dx=10., dz=2., "
        "device='cpu', formulation='mf6_6_6_2_npf', implementation='fast') as model:\n"
        "    model.build_from_K_fields(kx_field=ones, ky_field=ones, kz_field=ones, "
        "active=ones, bc_mask=fixed, bc_values=expected, initial_head=ones*8.)\n"
        "    assert all(face.dtype == np.float64 for face in model._session.faces)\n"
        "    head, info = model.solve()\n"
        "    assert info['converged'], info\n"
        "    assert head.dtype == np.float64\n"
        "    np.testing.assert_allclose(head, expected, atol=1e-6, rtol=0)\n"
        "assert np.dtype(NP_FLOAT) == np.dtype(np.float32)\n"
    )
    subprocess.run([sys.executable, "-c", code], env=env, check=True)



def _check_chd_overlaps_native_parity(tmp_path, solver_device, pinned_mf6):
    """MF6 suppresses GHB, WEL, DRN and RIV on prescribed-head cells."""
    workspace = tmp_path / "mf6"
    sim = make_simulation(workspace)
    gwf = sim.get_model("aquifer")
    fixed = (0, 1, 0)
    ghb = gwf.get_package("ghb")
    ghb.maxbound.set_data(3)
    ghb.stress_period_data.set_data({
        0: [((0, 1, 4), 8., 2.), ((0, 1, 4), 9., 1.), (fixed, 4., 500.)],
        2: [],
    })
    wel = gwf.get_package("wel")
    wel.maxbound.set_data(3)
    wel.stress_period_data.set_data({
        0: [((1, 1, 3), -.25), ((1, 1, 3), .05), (fixed, -100.)],
        2: [],
    })
    drn = gwf.get_package("drn")
    drn.maxbound.set_data(2)
    drn.stress_period_data.set_data({0: [((0, 0, 3), 8.5, .1), (fixed, 6., 100.)]})
    riv = gwf.get_package("riv")
    riv.maxbound.set_data(2)
    riv.stress_period_data.set_data({0: [((0, 2, 3), 8.7, .2, 7.), (fixed, 7., 100., 6.)]})
    sim.write_simulation(silent=True)
    sim.exe_name = str(pinned_mf6)
    success, output = sim.run_simulation(silent=True, report=True)
    assert success, output
    report = run_mf6_model(workspace, tmp_path / "dw", device=solver_device,
                           reference_head_file=workspace / "aquifer.hds")
    assert len(report["head_comparison"]) == 4
    assert all(row["max_abs"] < 1e-6 for row in report["head_comparison"])
    periods = report["excluded_boundary_entries"]
    for kind in ("GHB", "WEL", "DRN", "RIV"):
        assert periods[0]["packages"][kind]["chd"]["count"] == 1
        assert periods[1]["packages"][kind]["chd"]["first_cell"] == list(fixed)
    assert "GHB" not in periods[2]["packages"]


def _check_inactive_list_entries_require_explicit_opt_in(tmp_path):
    """Never conflate native CHD suppression with invalid inactive list data."""
    sim = make_simulation(tmp_path)
    model = import_simulation(sim)
    model.active[0, 1, 4] = False
    schedules = _schedules(model)
    with pytest.raises(UnsupportedMF6Model, match="IDOMAIN=0"):
        _stress_period(model, schedules, 0)
    diagnostics = {}
    with pytest.warns(UserWarning, match="omitting list entries"):
        forcing = _stress_period(model, schedules, 0, ignore_inactive_boundaries=True,
                                 diagnostics=diagnostics)
    assert forcing["ghb_conductance"] is None
    assert diagnostics["GHB"]["inactive"]["count"] == 2
    assert diagnostics["GHB"]["inactive"]["first_cell"] == [0, 1, 4]


def test_output_ownership_and_diagnostics(
    subtests, tmp_path_factory, solver_device, capsys
):
    with subtests.test("overwrite_replaces_only_run_files"):
        _check_overwrite_replaces_only_run_files(
            tmp_path_factory.mktemp("model"), solver_device
        )
    with subtests.test("import_progress_and_effective_controls"):
        _check_import_progress_and_effective_controls(
            tmp_path_factory.mktemp("model"), solver_device, capsys
        )
    with subtests.test("failed_import_writes_solver_diagnostics"):
        _check_failed_import_writes_solver_diagnostics(
            tmp_path_factory.mktemp("model"), solver_device
        )


def _check_overwrite_replaces_only_run_files(tmp_path, solver_device):
    """Reuse a failed or completed output workspace without deleting unrelated files."""
    workspace = tmp_path / "mf6"
    make_simulation(workspace)
    output = tmp_path / "dw"
    output.mkdir()
    unrelated = output / "keep.txt"
    unrelated.write_text("retain")
    partial = output / "darcywarp.hds.partial"
    partial.write_bytes(b"incomplete")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        run_mf6_model(workspace, output, device=solver_device)
    assert partial.read_bytes() == b"incomplete"
    first = run_mf6_model(workspace, output, device=solver_device, overwrite=True)
    second = run_mf6_model(workspace, output, device=solver_device, overwrite=True)
    assert first["accepted_steps"] == second["accepted_steps"] == 4
    assert unrelated.read_text() == "retain"
    assert not partial.exists()
    with pytest.raises(ValueError, match="Reference head file"):
        _prepare_run_outputs(output, overwrite=True,
                             reference_head_file=output / "darcywarp.hds")
    assert (output / "darcywarp.hds").is_file()



def _check_import_benchmark_profile_and_overrides(tmp_path):
    """The importer must use the checked-in qualification settings, not ad hoc defaults."""
    import json
    from pathlib import Path
    from dataclasses import asdict

    model = import_simulation(make_simulation(tmp_path))
    profile, options = _import_solver_options(model=model, device="cuda:0",
                                             precision="mixed_fast", solver_options=None)
    assert profile == "npf_ghb_five_level_controls.json"
    root = Path(__file__).resolve().parents[1]
    expected = json.loads((root / "working_tests" / profile).read_text())
    for name, value in expected["solve"].items():
        assert options[name] == value
    for name, value in expected["newton"].items():
        assert asdict(options["npf_newton_controls"])[name] == value
    for name, value in expected["multigrid"].items():
        assert asdict(options["npf_kcycle_controls"])[name] == value
    _, overridden = _import_solver_options(
        model=model, device="cpu", precision="float64",
        solver_options={"max_outer": 100, "krylov_restart": 16, "sfr_cudss_first": True, "npf_cycle_kind": "v"})
    assert overridden["max_outer"] == 100
    assert overridden["krylov_restart"] == 16
    assert not overridden["npf_device_native"]
    assert overridden["npf_kcycle_controls"].preconditioner_precision == "float64"
    assert overridden["npf_kcycle_controls"].cycle_kind == "v"
    assert options["npf_kcycle_controls"].cycle_kind == "k"
    assert overridden["npf_kcycle_controls"].levels == options["npf_kcycle_controls"].levels
    assert not options["npf_newton_controls"].sfr_cudss_first
    assert overridden["npf_newton_controls"].sfr_cudss_first
    for name, value in expected["newton"].items():
        assert asdict(overridden["npf_newton_controls"])[name] == value


def _check_import_progress_and_effective_controls(tmp_path, solver_device, capsys):
    """Expose progress and actual native settings without altering acceptance."""
    workspace = tmp_path / "mf6"
    make_simulation(workspace)
    report = run_mf6_model(workspace, tmp_path / "dw", device=solver_device, verbose=True)
    output = capsys.readouterr().out
    for phrase in ("Reading MF6 workspace", "Imported model", "Benchmark profile",
                   "Operator ready", "Solving step", "Preparing Newton workspace",
                   "Preparing K-cycle hierarchy", "Solver setup complete",
                   "Final physical acceptance", "Step accepted", "Run complete"):
        assert phrase in output
    assert report["benchmark_profile"] == "npf_ghb_five_level_controls.json"
    assert report["resolved_solver_controls"]["max_outer"] == 240
    for step in report["steps"]:
        effective = step["effective_solver_settings"]
        assert effective["restart"] == 8
        assert effective["krylov_budget_per_outer"] == 4000
        assert effective["max_outer"] == 240
        assert effective["convergence"]["relative_cell_imbalance"] == 1e-7
        assert 0. <= step["operator_assembly_seconds"] <= step["numerical_setup_seconds"]
        assert step["numerical_solution_seconds"] == pytest.approx(
            step["numerical_setup_seconds"] + step["solve_seconds"] +
            step["solution_retrieval_seconds"])
        assert step["production_acceptance_seconds"] > 0.
        assert not step["independent_audit_performed"]
        assert step["independent_acceptance_seconds"] == 0.
    assert report["model_construction_seconds"] >= report["import_seconds"]
    assert report["head_output_seconds"] > 0.
    quiet = run_mf6_model(workspace, tmp_path / "quiet", device=solver_device,
                          verbose=False)
    assert quiet["accepted_steps"] == report["accepted_steps"]
    assert "[DarcyWarp MF6" not in capsys.readouterr().out



def _check_failed_import_writes_solver_diagnostics(tmp_path, solver_device):
    """A rejected solve leaves diagnostic JSON but no completed head history."""
    import json

    workspace = tmp_path / "mf6"
    make_simulation(workspace)
    output = tmp_path / "dw"
    with pytest.raises(RuntimeError, match="diagnostics"):
        run_mf6_model(workspace, output, device=solver_device,
                      solver_options={"max_outer": 0}, verbose=False)
    report = json.loads((output / "darcywarp_report.json").read_text())
    assert report["converged"] is False
    assert report["accepted_steps"] == 0
    assert report["failed_step"]["kper"] == 1
    assert "final_metrics" in report["failed_step"]
    assert not (output / "darcywarp.hds").exists()


def _check_short_uphill_fallback_preserves_accepted_state(solver_device):
    """Head-change closure must not commit a trial that worsens water balance."""
    from DARCY_WARP_PACKAGE.solvers.npf662_3d import case_from_model
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import (
        NPF662NewtonControls, NPF662Workspace, search_direction,
    )
    from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Reference
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    head = np.full((1, 1, 2), .003)
    active = np.ones_like(head, dtype=bool)
    interfaces = np.broadcast_to(np.array([1., 0.])[:, None, None], (2, 1, 2)).copy()
    conductivity = np.ones_like(head)
    with WarpDarcySolver3D(nx=2, ny=1, nz=1, dx=1., dy=1., device=solver_device,
                           formulation="mf6_6_6_2_npf", implementation="fast", solver="kcycle") as solver:
        solver.build_from_layers(z_interfaces=interfaces, kx_field=conductivity,
            ky_field=conductivity, kz_field=conductivity, active=active, initial_head=head,
            bc_mask=np.zeros_like(active), bc_values=np.zeros_like(head),
            ghb_conductance=conductivity, ghb_head=np.full_like(head, .001))
        case = case_from_model(model=solver, top=0., cell_type=1)
        reference = NPF662Reference(case=case)
        workspace = NPF662Workspace(model=solver, case=case, reference=reference,
                                    restart=2, krylov_budget=0)
        try:
            workspace.reuse_trial_state = True
            workspace.damp_drying = True
            workspace.backtracking = (20, 1.05, .1, .1)
            controls = NPF662NewtonControls(steady_initial_shift=1.)
            current = workspace.evaluate(trial=False, linearize=True)
            accepted_fields = {
                name: getattr(workspace, name).numpy().copy()
                for name in ("head", "q", "c", "dl", "dr", "rhs", "residual", "ghb_operator")
            }
            workspace.delta.assign(np.array([.009, .009]))
            trial = search_direction(workspace=workspace, current=current, controls=controls)
            assert not trial["accepted"]
            assert trial["trials"][-1]["metrics"]["physical_rms"] > 1.05 * current["physical_rms"]
            for name, values in accepted_fields.items():
                np.testing.assert_array_equal(getattr(workspace, name).numpy(), values)
        finally:
            workspace.close()


def test_newton_closure_and_wet_heads(
    subtests, tmp_path_factory, solver_device, monkeypatch
):
    with subtests.test("newton_only_import_reaches_supported_below_bottom_head"):
        _check_newton_only_import_reaches_supported_below_bottom_head(
            tmp_path_factory.mktemp("model"), solver_device
        )
    for transient in [False, True]:
        with subtests.test(
            "head_closure_respects_absolute_flow_allowance_on_unforced_rows",
            transient=transient,
        ):
            _check_head_closure_respects_absolute_flow_allowance_on_unforced_rows(
                solver_device, transient
            )
    with (
        subtests.test("disconnected_recharge_starts_at_imported_head"),
        monkeypatch.context() as patch,
    ):
        _check_disconnected_recharge_starts_at_imported_head(
            tmp_path_factory.mktemp("model"), solver_device, patch
        )
    for under_relaxation in [False, True]:
        with subtests.test(
            "recharge_trial_preserves_representable_wet_head",
            under_relaxation=under_relaxation,
        ):
            _check_recharge_trial_preserves_representable_wet_head(
                solver_device, under_relaxation
            )


def _check_newton_only_import_reaches_supported_below_bottom_head(tmp_path, solver_device):
    directory = tmp_path / "source"
    simulation = flopy.mf6.MFSimulation(sim_name="pumped", sim_ws=directory)
    flopy.mf6.ModflowTdis(simulation, time_units="DAYS", perioddata=[(1., 1, 1.)])
    gwf = flopy.mf6.ModflowGwf(simulation, modelname="aquifer", newtonoptions="NEWTON")
    flopy.mf6.ModflowIms(simulation)
    flopy.mf6.ModflowGwfdis(gwf, nlay=1, nrow=1, ncol=1, top=2., botm=0., length_units="METERS")
    flopy.mf6.ModflowGwfic(gwf, strt=1.)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=1, k=1.)
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=[((0, 0, 0), 1., 1.)])
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[((0, 0, 0), -2.)])
    simulation.write_simulation(silent=True)

    report = run_mf6_model(model_directory=directory, output_directory=tmp_path / "darcywarp",
                           device=solver_device, verbose=False)
    controls = report["resolved_solver_controls"]
    assert controls["npf_newton_controls"]["steady_initial_shift"] > 0.
    assert controls["mf6_newton_under_relaxation"] is False
    step = report["steps"][0]
    acceptance = step["physical_acceptance"]
    assert acceptance["production_accepted"]
    for thresholds in (step["effective_solver_settings"]["convergence"],
                       acceptance["final_acceptance_thresholds"]):
        assert thresholds["anchored_cell_head_error_m"] == 10e-6
        assert thresholds["head_equivalent_rms_m"] == 1e-6
        assert thresholds["relative_cell_imbalance"] == 1e-7
    with flopy.utils.HeadFile(report["head_file"], precision="double") as reader:
        assert reader.get_data().item() == pytest.approx(-1., abs=1e-8)


def _check_head_closure_respects_absolute_flow_allowance_on_unforced_rows(solver_device, transient):
    from DARCY_WARP_PACKAGE.solvers.npf662_3d import case_from_model
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662Workspace, device_accepted, residual_merit
    from DARCY_WARP_PACKAGE.validation.npf662_matrix_free import NPF662MatrixFreeReference
    from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Reference
    from DARCY_WARP_PACKAGE.validation.npf662_transient_reference import NPF662TransientReference
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    head = np.array([[[1.75, 1.25, 0., 1.75]], [[0.75, 0.25, 0., 0.]]])
    active = head > 0.
    interfaces = np.broadcast_to(np.array([2., 1., 0.])[:, None, None], (3, 1, 4)).copy()
    conductivity = np.full_like(head, 1e-15)
    ghb = np.zeros_like(head)
    ghb[0, 0, 0] = 1.
    with WarpDarcySolver3D(nx=4, ny=1, nz=2, dx=1., dy=1., device=solver_device,
                           formulation="mf6_6_6_2_npf", implementation="fast", solver="kcycle") as solver:
        solver.build_from_layers(z_interfaces=interfaces, kx_field=conductivity, ky_field=conductivity,
                                 kz_field=conductivity, active=active, initial_head=head,
                                 bc_mask=np.zeros_like(active), bc_values=np.zeros_like(head),
                                 ghb_conductance=ghb, ghb_head=head)
        case = case_from_model(model=solver, top=0., cell_type=1)
        if transient:
            reference = NPF662TransientReference(case=case, previous=head.copy(), dt=1.,
                                                  ss=ghb*.01, sy=np.zeros_like(head))
        else:
            reference = NPF662Reference(case=case)
        matrix_free = None if transient else NPF662MatrixFreeReference(case=case)
        workspace = NPF662Workspace(model=solver, case=case, reference=reference, restart=2, krylov_budget=0)
        try:
            def assess(*, candidate, expected):
                workspace.head.assign(candidate.ravel())
                device = workspace.evaluate(trial=False, linearize=True)
                cpu, _ = reference.evaluate(head=candidate)
                for key in ("physical_rms", "head_residual_rms", "acceptance_head_residual_rms"):
                    assert device[key] == pytest.approx(cpu[key], rel=1e-9, abs=1e-20)
                if matrix_free is not None:
                    matrix_free_metrics, _ = matrix_free.evaluate(head=candidate)
                    assert matrix_free_metrics["acceptance_head_residual_rms"] == pytest.approx(
                        cpu["acceptance_head_residual_rms"], rel=1e-9, abs=1e-20)
                assert device_accepted(metrics=device) == expected
                assert cpu["independent_accepted"] == expected
                return cpu

            weak = assess(candidate=head, expected=True)
            assert weak["head_residual_rms"] > 0.1
            assert weak["acceptance_head_residual_rms"] < 1e-12
            trial = dict(weak, finite=True, head_residual_rms=10. * weak["head_residual_rms"])
            assert residual_merit(candidate=trial, current=dict(weak, finite=True)) < 1.
            metrics, corrected = workspace.rebalance_drain_trial(current=weak, trial=trial,
                physical_tolerance=1.e-12, relative_tolerance=1.e-8)
            assert metrics is trial and not corrected
            material_head = head.copy()
            material_head[1, 0, 1] += 10_000.
            assert assess(candidate=material_head, expected=False)["acceptance_head_residual_rms"] > 1.
            case.source[0, 0, 3] = 5e-13
            workspace.source.assign(case.source.ravel())
            assessed = assess(candidate=head, expected=False)
            assert np.isinf(assessed["acceptance_head_residual_rms"])
            assert assessed["ungrounded_current_components"] == 1
        finally:
            workspace.close()


def _check_disconnected_recharge_starts_at_imported_head(tmp_path, solver_device, monkeypatch):
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662Workspace

    directory = tmp_path / "source"
    simulation = flopy.mf6.MFSimulation(sim_name="recharge", sim_ws=directory)
    flopy.mf6.ModflowTdis(simulation=simulation, time_units="DAYS", perioddata=[(1., 1, 1.)])
    gwf = flopy.mf6.ModflowGwf(simulation=simulation, modelname="aquifer", newtonoptions="NEWTON")
    flopy.mf6.ModflowIms(simulation=simulation)
    flopy.mf6.ModflowGwfdis(model=gwf, nlay=1, nrow=1, ncol=2, top=10., botm=0.,
                            length_units="METERS", delr=1., delc=1.)
    flopy.mf6.ModflowGwfic(model=gwf, strt=[[-1., 0.]])
    flopy.mf6.ModflowGwfnpf(model=gwf, icelltype=1, k=1.)
    flopy.mf6.ModflowGwfrcha(model=gwf, recharge=[[1., 0.]])
    flopy.mf6.ModflowGwfdrn(model=gwf, stress_period_data=[((0, 0, 0), 8., 10.)])
    flopy.mf6.ModflowGwfchd(model=gwf, stress_period_data=[((0, 0, 1), 0.)])
    simulation.write_simulation(silent=True)

    first_heads = []
    evaluate = NPF662Workspace.evaluate

    def record_initial(self, *, trial, linearize=False):
        if not first_heads and not trial:
            first_heads.append(self.head.numpy().copy())
        return evaluate(self, trial=trial, linearize=linearize)

    monkeypatch.setattr(NPF662Workspace, "evaluate", record_initial)
    report = run_mf6_model(model_directory=directory, output_directory=tmp_path / "darcywarp",
                           device=solver_device, verbose=False)
    np.testing.assert_array_equal(first_heads[0], [-1., 0.])
    assert report["steps"][0]["physical_acceptance"]["production_accepted"]
    with flopy.utils.HeadFile(filename=report["head_file"], precision="double") as reader:
        # The recharged cell passes its source to the fixed head through its wet face.
        # At unit K and unit spacing the face law gives h² = 1.
        assert reader.get_data()[0, 0, 0] == pytest.approx(1., abs=6.e-6)


def _check_recharge_trial_preserves_representable_wet_head(solver_device, under_relaxation):
    import warp as wp
    from DARCY_WARP_PACKAGE.solvers.npf662_kernels import candidate_head

    bottom = 10.
    wet = np.nextafter(bottom, np.inf)
    drier = np.nextafter(bottom, -np.inf)
    previous = np.array([wet, np.nextafter(wet, np.inf), wet])
    targets = np.array([bottom, wet, drier])
    head = wp.array(data=previous, dtype=wp.float64, device=solver_device)
    delta = wp.array(data=targets - previous, dtype=wp.float64, device=solver_device)
    free = wp.ones(shape=3, dtype=wp.int32, device=solver_device)
    bottoms = wp.full(shape=3, value=bottom, dtype=wp.float64, device=solver_device)
    neighbors = wp.full(shape=(3, 3), value=-1, dtype=wp.int32, device=solver_device)
    conductance = wp.zeros(shape=(3, 3), dtype=wp.float64, device=solver_device)
    source = wp.ones(shape=3, dtype=wp.float64, device=solver_device)
    trial = wp.empty_like(head)
    wp.launch(kernel=candidate_head, dim=3, device=solver_device,
              inputs=[head, delta, free, trial, 1., bottoms, free, int(under_relaxation),
                      neighbors, neighbors, conductance, source])
    np.testing.assert_array_equal(trial.numpy(), [wet, wet, wet if under_relaxation else drier])


def _check_multilayer_convertible_newton_matches_native_mf6(tmp_path, solver_device, pinned_mf6):
    """Verify the full 3D correction operator and the independent MF6 endpoint."""
    import json
    import warp as wp

    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
    from DARCY_WARP_PACKAGE.solvers.npf662_3d import case_from_model, independent_reference
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662Workspace
    from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleWorkspace
    from working_tests.benchmark_regional_mf6 import audit

    # A genuinely layered problem: nonparallel interfaces, anisotropic K,
    # two convertible layers, one confined layer, irregular active domain,
    # vertical exchange and head-dependent boundary conditions.
    shape = (3, 5, 9)
    nz, ny, nx = shape
    j, i = np.indices((ny, nx))
    top = 35. + 0.2 * i + 0.1 * j
    bottom = np.stack((top - 14. - 0.05 * j,
                       top - 28. - 0.1 * i,
                       top - 46. - 0.1 * j))
    active = np.ones(shape, dtype=int)
    active[:, 2, 4] = 0
    active[2, 0, 5] = 0
    types = np.ones(shape, dtype=int)
    types[2] = 0
    k = np.stack((2. + 0.7 * i + 0.1 * j,
                  1. + 0.4 * j + 0.2 * i,
                  5. + 0.3 * i + 0.2 * j))
    initial = np.stack((top - 5. - 0.3 * i,
                        top - 17. - 0.2 * j,
                        top - 23. - 0.1 * i))
    directory = tmp_path / "mf6_layered"
    sim = flopy.mf6.MFSimulation(sim_name="layered", sim_ws=str(directory),
                                 exe_name=str(pinned_mf6))
    flopy.mf6.ModflowTdis(sim, time_units="DAYS", nper=1, perioddata=[(1., 1, 1.)])
    gwf = flopy.mf6.ModflowGwf(sim, modelname="aquifer", save_flows=True,
                              newtonoptions="UNDER_RELAXATION")
    flopy.mf6.ModflowIms(sim, complexity="COMPLEX", outer_maximum=200,
        inner_maximum=500, outer_dvclose=1e-10, inner_dvclose=1e-12,
        rcloserecord=[1e-9, "STRICT"], linear_acceleration="BICGSTAB")
    flopy.mf6.ModflowGwfdis(gwf, nlay=nz, nrow=ny, ncol=nx,
        top=top, botm=bottom, idomain=active, delr=20., delc=15., length_units="METERS")
    flopy.mf6.ModflowGwfic(gwf, strt=initial)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=types, k=k, k22=0.6*k,
                            k33=0.05*k, save_flows=True, save_saturation=True)
    chd = [((layer, row, col), float(value))
           for layer, heads in enumerate(((30., 27.), (23., 19.), (20., 17.)))
           for row in range(ny) for col, value in zip((0, nx-1), heads)]
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=chd, save_flows=True)
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=[
        ((0, 1, 4), 26., 3.), ((2, 3, 6), 18., 5.)], save_flows=True)
    flopy.mf6.ModflowGwfdrn(gwf, stress_period_data=[
        ((0, 1, 3), 27., 1.), ((0, 3, 5), 28., 2.)], save_flows=True)
    irch = np.zeros((ny, nx), dtype=int)
    irch[1, 1] = 1
    flopy.mf6.ModflowGwfrcha(gwf, fixed_cell=True, irch=irch,
                            recharge=0.001, save_flows=True)
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="aquifer.hds",
        budget_filerecord="aquifer.cbc", saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")])
    sim.write_simulation(silent=True)
    success, messages = sim.run_simulation(silent=True, report=True)
    assert success, messages

    # Inspect the real correction operator at the original heads, where the
    # saturation derivative is nonzero, rather than at an already converged
    # or confined linear solution.
    model = import_simulation(simulation=load_mf6_workspace(directory=directory))
    assert model.newton_under_relaxation
    profile, options = _import_solver_options(model=model, device=solver_device,
                                              precision="mixed_fast", solver_options=None)
    shift = options["npf_newton_controls"].steady_initial_shift
    assert shift > 0.
    forcing = _stress_period(model=model, schedules=_schedules(model=model), kper=0)
    with WarpDarcySolver3D(nx=nx, ny=ny, nz=nz, dx=model.dx, dy=model.dy,
                           device=solver_device, formulation="mf6_6_6_2_npf",
                           implementation="fast", solver="kcycle") as solver:
        solver.build_from_layers(z_interfaces=model.interfaces, kx_field=model.kx,
            ky_field=model.ky, kz_field=model.kz, active=model.active,
            initial_head=model.initial, **forcing)
        case = case_from_model(model=solver, top=0., cell_type=model.cell_type)
        reference, unused = independent_reference(model=solver, case=case)
        state = NPF662Workspace(model=solver, case=case, restart=16,
                                krylov_budget=500, reference=reference)
        hierarchy = None
        try:
            start = state.head.numpy().reshape(shape).copy()
            jacobian = reference.jacobian(head=start)
            free = reference.free.ravel()
            diagonal = jacobian.diagonal()
            _, physical = reference.evaluate(head=start)
            # Prove the case exercises the missing Newton derivative.
            assert np.max(np.abs(diagonal[free] -
                          physical["principal_diagonal"].ravel()[free])) > 0.1
            original_residual = state.residual.numpy().copy()
            hierarchy = NPF662KCycleWorkspace(faces=solver._session.faces,
                active=case.active, fixed=case.fixed, device=solver_device,
                controls=options["npf_kcycle_controls"],
                storage_diag=state.operator_tangent.numpy().reshape(shape))
            direction = np.where(free, np.linspace(-0.4, 0.7, state.n), 0.)
            x = wp.array(direction, dtype=wp.float64, device=solver_device)
            y = wp.zeros_like(x)
            state.mode.fill_(1)
            # Check both the regularised correction and its removal.
            for value in (shift, 0.):
                state.set_linear_shift(value=value)
                hierarchy.refresh_current_operator(workspace=state, mode=1)
                actual = hierarchy.levels[0]["diag"].numpy().ravel()
                np.testing.assert_allclose(actual[free], diagonal[free]+value,
                                           rtol=1e-12, atol=1e-10)
                state.matvec(x, y, y, 1., 0.)
                expected = (jacobian @ direction + value*direction)/state.scale.numpy()
                np.testing.assert_allclose(y.numpy()[free], expected[free],
                                           rtol=1e-12, atol=1e-12)
                np.testing.assert_array_equal(state.residual.numpy(), original_residual)
            # An upper convertible cell may fall below its own bottom.
            cell = (0, 1, 2)
            delta = np.zeros(shape)
            target = case.bottoms[cell] - 1.
            delta[cell] = target - start[cell]
            state.delta.assign(delta.ravel())
            state.damp_drying = True
            state.candidate(alpha=1.)
            assert state.trial.numpy().reshape(shape)[cell] == pytest.approx(target)

            # MF6 follows the full downward connection, including confined
            # layers, and applies the rule at and below the column bottom.
            column_bottom = case.bottoms[-1, 1, 2]
            target = column_bottom - 2.
            for previous in (start[cell], column_bottom, column_bottom - 1.):
                head = start.copy()
                head[cell] = previous
                delta[cell] = target - previous
                state.head.assign(head.ravel())
                state.delta.assign(delta.ravel())
                state.candidate(alpha=1.)
                expected = column_bottom + 0.1 * (previous - column_bottom)
                assert state.trial.numpy().reshape(shape)[cell] == pytest.approx(expected)
        finally:
            if hierarchy is not None:
                hierarchy.close()
            state.close()

    output = tmp_path / "layered_dw"
    # Native equation parity must pass before attempting the DarcyWarp solve.
    tolerances = dict(head_gate=1e-6, head_rmse_gate=1e-7,
                      saturation_head_gate=1e-6, flow_atol=1e-6, write_maps=False)
    audit(archive=directory, directory=directory, output=output,
          device=solver_device, **tolerances)
    report = run_mf6_model(directory, output, device=solver_device,
                           reference_head_file=directory / "aquifer.hds", verbose=False)
    assert report["accepted_steps"] == 1
    assert report["head_comparison"][0]["max_abs"] < 1e-6
    audit(archive=directory, directory=directory, output=output,
          device=solver_device, use_darcywarp_heads=True, **tolerances)
    receipt = json.loads((output / "solution.json").read_text())
    assert receipt["gates_passed"] and receipt["cpu"]["independent_accepted"]


def _check_unknown_external_series_with_digits(tmp_path):
    """Keep a missing named well rate from becoming a numerical extraction rate.

    :param tmp_path: Isolated MF6 input directory.
    :return: None.
    """
    simulation = make_simulation(workspace=tmp_path)
    well = simulation.get_model().get_package("wel")
    well.ts.initialize(filename="pumping.ts", time_series_namerecord="rate_4k",
                       interpolation_methodrecord="STEPWISE", timeseries=[(0., -2.), (5., -1.)])
    simulation.write_simulation(silent=True)
    source = tmp_path / well.filename
    text = source.read_text()
    start = text.lower().index("begin period")
    source.write_text(text[:start] + "BEGIN PERIOD 1\n  OPEN/CLOSE well_rates.txt\nEND PERIOD\n")
    field = tmp_path / "well_rates.txt"
    field.write_text("2 2 4 rate_5k\n")
    with pytest.raises(UnsupportedMF6Model, match="undefined TS6 name 'rate_5k'"):
        load_mf6_workspace(directory=tmp_path)
    field.write_text("2 2 4 rate_4k\n")
    loaded = load_mf6_workspace(directory=tmp_path)
    records = loaded.get_model().get_package("wel").stress_period_data.get_data(key=0)
    assert records.q.tolist() == ["rate_4k"]


def _check_authored_outer_closure_prepared(tmp_path, solver_device, override):
    """Carry the model's head-change criterion through compilation and execution.

    :param tmp_path: Temporary model directory.
    :param solver_device: CPU or CUDA backend.
    :param override: Optional tighter stopping threshold in model units.
    :return: None.
    """
    from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup, prepare_mf6_setup

    workspace = tmp_path / "workspace"
    make_simulation(workspace=workspace, convertible=True)
    ims = next(workspace.glob("*.ims"))
    lines = ims.read_text().splitlines()
    ims.write_text("\n".join("  OUTER_HCLOSE 0.2" if line.strip().upper().startswith("OUTER_DVCLOSE ") else line
                             for line in lines) + "\n")
    setup = tmp_path / "model.dw"
    prepare_mf6_setup(model_directory=workspace, setup_file=setup)
    assert PreparedSetup(path=setup).outer_dvclose == .2
    report = run_mf6_model(model_directory=setup, output_directory=tmp_path/"output",
                           device=solver_device, closure="mf6", outer_head_change_limit=override, verbose=False)
    endpoints = [row["physical_acceptance"] for row in report["steps"]]
    assert len(endpoints) == 4
    assert report["resolved_solver_controls"]["authored_outer_dvclose"] == .2
    expected_limit = .2 if override is None else override
    assert all(row["accepted"] and row["ims_outer_dvclose"] == expected_limit for row in endpoints)
    assert any(row["ims_closed"] for row in endpoints)
    for row in endpoints:
        if row["ims_closed"]:
            assert row["ims_outer_head_change"] <= expected_limit
