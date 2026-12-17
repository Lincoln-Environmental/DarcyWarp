# SPDX-License-Identifier: AGPL-3.0-or-later
"""Analytic and single-layer reference checks for the native 2D SFR equation."""

from dataclasses import replace

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage
from DARCY_WARP_PACKAGE.warped_darcy import WarpDarcySolver
from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D


def test_steady_2d_streams_exchange_volumetric_rates(subtests, solver_device):
    for acceptance_mode in ["device", "independent"]:
        for routing_backend in ["device", "cpu"]:
            with subtests.test(
                acceptance_mode=acceptance_mode, routing_backend=routing_backend
            ):
                _check_steady_2d_streams_exchange_volumetric_rates(
                    solver_device=solver_device,
                    routing_backend=routing_backend,
                    acceptance_mode=acceptance_mode,
                )


def _check_steady_2d_streams_exchange_volumetric_rates(*, solver_device, routing_backend, acceptance_mode):
    """Apply one gaining reach and one supply-limited losing reach to one cell."""
    shape = (1, 2)
    gain = Reach(length=10., width=3., bed_top=7.9, bed_thickness=.5, bed_k=.01,
                 slope=.001, manning_n=.03, cell=(0, 0, 1))
    lose = Reach(length=10., width=3., bed_top=9.9, bed_thickness=.5, bed_k=.01,
                 slope=.001, manning_n=.03, cell=gain.cell)
    package = SFRPackage(network=SFRNetwork(reaches=[gain, lose], connections=[]),
                         inflow=[0., .05], lateral=[0., 0.], reach_status=[-1, -1],
                         constant_stage=[8., 10.], routing_backend=routing_backend)
    top = np.full(shape, 7.)
    fixed_head = np.full(shape, 9.)
    with WarpDarcySolver(nx=2, ny=1, dx=20., device=solver_device) as model:
        model.build_from_fields(T_field=top, R_field=np.array([[0., .000125]]), active=np.ones(shape, dtype=bool),
                                bc_mask=np.array([[True, False]]), bc_values=fixed_head,
                                wel_entries=[((0, 1), -.05)])
        model.update_sfr_packages(packages=[package])
        head, info = model.solve(formulation="unconfined", initial_head=fixed_head, K_field=np.ones(shape),
                                 zbot_field=np.zeros(shape), ztop_field=top, acceptance_mode=acceptance_mode,
                                 newton_residual_rms_tolerance=1e-9)
    assert info["converged"], info["newton_failure_reason"]
    bed_conductance = .6
    expected = (7. * 9. + bed_conductance * 8. + .05) / (7. + bed_conductance)
    assert head[0, 1] == pytest.approx(expected, abs=1e-9)
    result = info["sfr_results"][0]
    assert result.exchange[0] == pytest.approx(bed_conductance * (expected - 8.), abs=1e-9)
    assert result.exchange[1] == pytest.approx(-.05, abs=1e-12)
    assert result.outlet[1] == 0.
    assert result.groundwater_rhs.shape == shape
    assert result.groundwater_rhs[0, 1] == pytest.approx(-result.exchange.sum(), abs=1.e-12)
    assert info["budget_summary"]["in_minus_out"] == pytest.approx(0., abs=1e-9)
    assert info["budget_summary"]["rcha_in"] == pytest.approx(.05, abs=1e-12)
    assert info["budget_summary"]["wel_out"] == pytest.approx(.05, abs=1e-12)
    assert info["independent_audit_performed"] == (acceptance_mode == "independent")


def test_transient_2d_storage_restart_and_single_layer_parity(*, solver_device):
    """Compare matched confined transmissivity and storage above the layer top."""
    shape = (2, 2)
    fixed = np.array([[True, False], [True, False]])
    active = np.ones(shape, dtype=bool)
    initial = np.full(shape, 9.)
    top, bottom = np.full(shape, 7.), np.zeros(shape)
    conductivity = np.ones(shape)
    dx, ss = 20., .001
    reach = Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=.001,
                  slope=.001, manning_n=.03, cell=(0, 0, 1))
    network = SFRNetwork(reaches=[reach], connections=[])
    package = SFRPackage(network=network, inflow=[1.], lateral=[0.], storage_weight=1.,
                         depth_tolerance=1e-10, initial_stage=[10.])
    schedule = [(replace(package, inflow=[value]),) for value in (1., 2., .5)]
    durations = [30., 45., 60.]
    history = dict(k_field=conductivity, zbot_field=bottom, ztop_field=top, sy=0., ss=ss, active=active,
                   bc_mask=fixed, bc_values=initial, acceptance_mode="periodic", acceptance_interval=2,
                   solve_controls=dict(newton_residual_rms_tolerance=1e-9))
    with WarpDarcySolver(nx=2, ny=2, dx=dx, device=solver_device) as model:
        heads, report = model.solve_transient_2d_unconfined(
            initial_head=initial, recharge_rates=[0.]*3, dt=durations, sfr_packages_per_period=schedule, **history)
        records = report["experimental_timestep_records"]
        assert [record["independent_audit_performed"] for record in records] == [False, True, False]
        state = model.sfr_state()[0]
        trial, failure = model.solve(formulation="unconfined", initial_head=heads[-1], head_prev=heads[-1],
            K_field=conductivity, zbot_field=bottom, ztop_field=top, transient=True, sy=0., ss=ss, dt=30.,
            newton_residual_rms_tolerance=1e-12, newton_max_iterations=1, newton_max_head_change=1e-12)
        assert not failure["converged"]
        assert model.sfr_state()[0] is state
        np.testing.assert_array_equal(failure["accepted_head"], heads[-1])
    with WarpDarcySolver(nx=2, ny=2, dx=dx, device=solver_device) as restarted:
        restarted.update_sfr_packages(packages=schedule[2])
        restarted.restore_sfr_state(states=records[1]["sfr_state"])
        last_heads, last_report = restarted.solve_transient_2d_unconfined(
            initial_head=heads[1], recharge_rates=[0.], dt=durations[2], acceptance_step=3, **history)
        np.testing.assert_allclose(last_heads[0], heads[2], rtol=0., atol=1e-9)
        np.testing.assert_allclose(last_report["last_info"]["sfr_results"][0].outflow,
                                   records[2]["sfr_results"][0].outflow, rtol=0., atol=1e-9)
    with WarpDarcySolver3D(nx=2, ny=2, nz=1, dx=dx, dy=dx, device=solver_device,
                           formulation="mf6_6_6_2_npf", implementation="fast", solver="kcycle") as reference:
        reference.build_from_layers(z_interfaces=np.stack([top, bottom]), kx_field=conductivity[None],
            ky_field=conductivity[None], kz_field=conductivity[None], active=active[None],
            bc_mask=fixed[None], bc_values=initial[None], initial_head=initial[None], sfr_packages=schedule[0])
        previous = initial[None]
        for step, (dt, packages, record) in enumerate(zip(durations, schedule, records, strict=True)):
            reference.update_sfr_packages(packages=packages)
            reference.update_initial_head(initial_head=previous)
            previous, info = reference.solve(transient=True, head_prev=previous, dt=dt, ss=ss, sy=0.)
            assert info["converged"]
            np.testing.assert_allclose(heads[step], previous[0], rtol=0., atol=1e-8)
            for field in ("stage", "exchange", "outflow", "storage", "storage_volume"):
                np.testing.assert_allclose(getattr(record["sfr_results"][0], field),
                                           getattr(info["sfr_results"][0], field), rtol=0., atol=1e-8)
            assert abs(record["budget_summary"]["in_minus_out"]) <= 1e-9
            assert abs(record["sfr_physical_acceptance"][0]["network_residual"]) <= 1e-9
