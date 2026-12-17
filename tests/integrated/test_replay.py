# SPDX-License-Identifier: AGPL-3.0-only
"""Independent analytic, finite volume and native MODFLOW checks."""

from dataclasses import replace

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.integrated import Aquifer, Grid, RechargeMap
from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage
from examples.integrated_hydrology import experiment


def check_partial_overlap_and_invalid_receivers():
    soil = Grid([4.0, 14.0], [2.0, 12.0])
    gw = Grid([0.0, 10.0, 25.0], [0.0, 20.0])
    matrix = RechargeMap(soil, gw, [[True]], [[True, True]])
    result = matrix.volumes([[10.0]])
    np.testing.assert_allclose(result, [[6.0, 4.0]], rtol=0, atol=1e-13)
    np.testing.assert_allclose(result / gw.area, [[0.03, 4 / 300]])
    with pytest.raises(ValueError):
        RechargeMap(soil, gw, [[1]], [[1, 0]]).volumes([[1.0]])
    with pytest.raises(ValueError):
        RechargeMap(soil, Grid([5.0, 25.0], [0.0, 20.0]), [[1]], [[1]])
    with pytest.raises(ValueError):
        Grid([14.0, 4.0], [0.0, 1.0])
    with pytest.raises(ValueError):
        RechargeMap(soil, gw, [[0]], [[1, 1]]).volumes([[1.0]])


def check_six_hour_control():
    cell = (0, 0, 0)
    reach = Reach(100.0, 2.0, 11.0, 0.2, 0.0, 0.005, 0.03, cell)
    pkg = SFRPackage(SFRNetwork([reach], []), inflow=[0.0], lateral=[0.0], unit_conversion=86400.0)
    a = Aquifer(
        Grid([0, 100], [0, 100]),
        np.array([10.0, 0.0])[:, None, None],
        np.full((1, 1, 1), 12.0),
        1.0,
        0.001,
        sfr=pkg,
    )
    g = a.solve(
        head=a.initial_head,
        channel=None,
        seconds=21600,
        recharge=np.array([[10.0]]),
        pumping=np.array([40.0]),
        wells=[cell],
        lateral=np.array([8.0]),
    )
    np.testing.assert_allclose(
        [g.head.item(), g.aquifer_change, g.outlet.item(), g.pumping.item()],
        [11.7, -30.0, 8.0, 40.0],
        rtol=0,
        atol=1e-8,
    )
    assert abs(-8 - g.outlet.item() - (32 - 10 - 8 + g.aquifer_change)) < 1e-8


def check_unequal_cells_backward_euler_and_fixed_reaction():
    a = Aquifer(
        Grid([0, 10, 30], [0, 10]),
        np.array([5.0, 0.0])[:, None, None],
        np.array([[[8.0, 7.0]]]),
        3.0,
        0.01,
    )
    # C = K b width / centre separation = 10 m²/day.
    args = dict(
        head=a.initial_head,
        channel=None,
        seconds=43200,
        recharge=np.array([[2.0, 3.0]]),
        pumping=np.empty(0),
        wells=[],
        lateral=np.empty(0),
    )
    g = a.solve(**args)
    expected = np.linalg.solve([[20.0, -10.0], [-10.0, 30.0]], [84.0, 146.0])
    np.testing.assert_allclose(g.head.flatten(), expected, rtol=0, atol=1e-8)
    fixed = replace(a, fixed=[[[True, False]]])
    with pytest.raises(ValueError):
        fixed.solve(**args)
    args["recharge"][0, 0] = 0.0
    g = fixed.solve(**args)
    assert g.boundary_in > 0
    assert abs(g.aquifer_change - 3 - g.boundary_in) < 1e-8


def check_mf6_live_coupled_stress_replay(pinned_mf6, tmp_path, head):
    """Replay land-generated accepted stresses, preserving all changes of duration."""
    from flopy import mf6, utils

    sim = experiment(head=head)
    steps = list(sim.run())
    days = [s.seconds / 86400 for s in steps]
    m = mf6.MFSimulation(sim_name="control", sim_ws=str(tmp_path), exe_name=str(pinned_mf6))
    m.simulation_data.float_precision = 17
    m.simulation_data.float_characters = 25
    mf6.ModflowTdis(m, time_units="DAYS", nper=len(days), perioddata=[(d, 1, 1.0) for d in days])
    mf6.ModflowIms(
        m,
        outer_dvclose=1e-11,
        inner_dvclose=1e-12,
        rcloserecord=1e-10,
        outer_maximum=200,
        inner_maximum=200,
    )
    gw = mf6.ModflowGwf(m, modelname="gw", save_flows=True)
    mf6.ModflowGwfdis(gw, nlay=1, nrow=1, ncol=2, delr=200.0, delc=200.0, top=10.0, botm=0.0)
    mf6.ModflowGwfic(gw, strt=head)
    mf6.ModflowGwfnpf(gw, icelltype=0, k=10.0)
    mf6.ModflowGwfsto(gw, iconvert=0, ss=0.005, sy=0.0, transient={0: True})
    mf6.ModflowGwfrcha(
        gw, recharge={i: s.recharge / (40000 * days[i]) for i, s in enumerate(steps)}
    )
    mf6.ModflowGwfwel(
        gw,
        stress_period_data={
            i: [((0, 0, 0), -s.groundwater.pumping[0] / days[i])] for i, s in enumerate(steps)
        },
    )
    mf6.ModflowGwfsfr(
        gw,
        nreaches=1,
        packagedata=[(0, (0, 0, 1), 200.0, 2.0, 0.002, 11.5, 0.5, 0.02, 0.035, 0, 1.0, 0)],
        connectiondata=[(0,)],
        unit_conversion=86400.0,
        perioddata={
            i: [(0, "INFLOW", 100.0), (0, "RUNOFF", s.lateral[0] / days[i])]
            for i, s in enumerate(steps)
        },
        maximum_depth_change=1e-11,
        maximum_iterations=200,
        stage_filerecord="sfr.stg",
        budget_filerecord="sfr.cbc",
        save_flows=True,
    )
    mf6.ModflowGwfoc(
        gw,
        head_filerecord="gw.hds",
        budget_filerecord="gw.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )
    m.write_simulation(silent=True)
    ok, report = m.run_simulation(silent=True, report=True)
    assert ok, "\n".join(report)

    def compare(got, want, name):
        error = np.max(np.abs(np.array(got) - np.array(want)))
        print(name, "max absolute error", error)
        np.testing.assert_allclose(got, want, atol=1e-6, rtol=0)

    compare([s.groundwater.head for s in steps], gw.output.head().get_alldata(), "heads")
    stages = utils.HeadFile(tmp_path / "sfr.stg", text="STAGE", precision="double").get_alldata()
    compare([s.groundwater.stage[0] for s in steps], stages.ravel(), "stages")
    stream = utils.CellBudgetFile(tmp_path / "sfr.cbc", precision="double")
    for key, sign, attr in [("GWF", 1, "stream_gain"), ("EXT-OUTFLOW", -1, "outlet")]:
        compare(
            [getattr(s.groundwater, attr)[0] for s in steps],
            [sign * d * v["q"].sum() for d, v in zip(days, stream.get_data(text=key), strict=True)],
            key,
        )
    for key, volumes in [
        ("WEL", [-s.groundwater.pumping.sum() for s in steps]),
        ("RCHA", [s.recharge.sum() for s in steps]),
    ]:
        compare(
            volumes,
            [
                d * v["q"].sum()
                for d, v in zip(days, gw.output.budget().get_data(text=key), strict=True)
            ],
            key,
        )


def test_groundwater(subtests):
    with subtests.test(case="recharge_at_different_layers"):
        # Independent isolated columns so that any misplaced volume changes heads.
        aquifer = Aquifer(
            Grid([0, 10, 20], [0, 10]),
            np.array([10.0, 5.0, 0.0])[:, None, None],
            np.full((2, 1, 2), 12.0),
            1.0,
            0.01,
            active=np.array([[[1, 0]], [[0, 1]]]),
        )
        g = aquifer.solve(
            head=aquifer.initial_head,
            channel=None,
            seconds=86400,
            recharge=[[2.0, 4.0]],
            wells=(),
            pumping=[],
            lateral=[],
        )
        np.testing.assert_allclose(g.head[aquifer.active], [12.4, 12.8], rtol=0, atol=1e-8)
    with subtests.test(case="pass_through_link"):
        aq = Aquifer(
            Grid([0, 10], [0, 10]),
            np.array([10.0, 8.0, 5.0, 0.0])[:, None, None],
            np.full((3, 1, 1), 12.0),
            1.0,
            0.005,
            active=np.array([1, 0, 1])[:, None, None],
            pass_through=np.array([0, 1, 0])[:, None, None],
        )
        g = aq.solve(
            head=aq.initial_head,
            channel=None,
            seconds=21600,
            recharge=[[1.0]],
            wells=(),
            pumping=[],
            lateral=[],
        )
        assert g.head[0, 0, 0] > g.head[-1, 0, 0] > 12.0
        assert abs(g.aquifer_change - 1.0) < 1e-8
    with subtests.test(case="partial_overlap_and_invalid_receivers"):
        check_partial_overlap_and_invalid_receivers()
    with subtests.test(case="six_hour_control"):
        check_six_hour_control()
    with subtests.test(case="unequal_cells_backward_euler_and_fixed_reaction"):
        check_unequal_cells_backward_euler_and_fixed_reaction()


def test_matched_mf6(subtests, tmp_path, pinned_mf6):
    for head in (12.0, 10.5):
        with subtests.test(head=head):
            workspace = tmp_path / f"head-{head}"
            workspace.mkdir()
            check_mf6_live_coupled_stress_replay(pinned_mf6, workspace, head)


def test_spatial_convergence():
    from examples.integrated_refinement import cosine_error

    errors = [cosine_error(n) for n in (8, 16, 32)]
    assert all(3.8 < a / b < 4.2 for a, b in zip(errors, errors[1:]))
    assert errors[-1] < 2.0e-5
