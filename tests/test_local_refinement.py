# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local prototype checks independent of uniform-grid centre spacing."""

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import GridBuilder
from DARCY_WARP_PACKAGE.local_refinement import LocalConfinedSolver

pytest.importorskip("shapely")


@pytest.fixture(params=["quadtree", "blocks"])
def grid(request):
    builder = GridBuilder(extent=(0.0, 0.0, 12.0, 10.0), base_size=1.0)
    builder.refine_points([(5.1, 4.3)], cell_size=0.25, radius=1.0)
    return builder.build_local(method=request.param, block_size=2)


def test_balanced_faces_and_clipped_routing(grid):
    assert grid.areas.sum() == pytest.approx(120.0)
    assert grid.n < 120 * 16
    assert np.max(np.abs(grid.level[grid.left] - grid.level[grid.right])) == 1
    perimeter = np.bincount(np.r_[grid.left, grid.right], weights=np.tile(grid.span, 2), minlength=grid.n)
    assert (2 * grid.widths.sum(1) - perimeter).sum() == pytest.approx(44.0)
    assert grid.level[grid.world_to_cell(5.1, 4.3)] == 2
    for _, x, y in grid.disv()["vertices"]:
        if 0 < x < 12 and 0 < y < 10:
            assert grid.world_to_cell(x, y) == grid.world_to_cell(x + 1e-7, y - 1e-7)
    pieces = grid.intersect_line([(-1.0, 4.0), (6.0, 4.0), (13.0, 4.0)])
    assert sum(b - a for _, a, b in pieces) == pytest.approx(12.0)
    for i, a, b in pieces:
        assert grid.world_to_cell((a + b) / 2 - 1.0, 4.0) == i


def test_linear_patch_matches_xt3d(grid, pinned_mf6, tmp_path, solver_device):
    import flopy

    x, y = grid.centres.T
    target = 4 + 0.2 * x - 0.12 * y
    fixed = (x < 0.8) | (x > 11.2) | (y < 0.8) | (y > 9.2)
    solver = LocalConfinedSolver(grid, transmissivity=2.0, fixed=fixed, device=solver_device)
    sim = flopy.mf6.MFSimulation(sim_name="patch", sim_ws=tmp_path, exe_name=str(pinned_mf6))
    flopy.mf6.ModflowTdis(sim)
    model = flopy.mf6.ModflowGwf(sim, modelname="leaf", save_flows=True)
    flopy.mf6.ModflowIms(
        sim,
        outer_dvclose=1e-11,
        inner_dvclose=1e-12,
        rcloserecord=[1e-10, "STRICT"],
        linear_acceleration="BICGSTAB",
    )
    flopy.mf6.ModflowGwfdisv(model, nlay=1, top=1.0, botm=0.0, **grid.disv())
    flopy.mf6.ModflowGwfic(model, strt=4.0)
    flopy.mf6.ModflowGwfnpf(model, icelltype=0, k=2.0, xt3doptions=True)
    flopy.mf6.ModflowGwfchd(
        model, stress_period_data=[((0, int(i)), target[i]) for i in np.flatnonzero(fixed)]
    )
    flopy.mf6.ModflowGwfoc(model, head_filerecord="leaf.hds", saverecord=[("HEAD", "ALL")])
    sim.write_simulation(silent=True)
    ok, output = sim.run_simulation(silent=True, report=True)
    assert ok, output
    with model.output.head() as heads:
        native = heads.get_data().ravel()
    result = solver.solve(prescribed=target)
    np.testing.assert_allclose(result.head, native, atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(result.head, target, atol=1e-8, rtol=0.0)
    expected = -2 * grid.span * np.array([0.2, -0.12])[grid.axis]
    np.testing.assert_allclose(result.face_flow, expected, atol=1e-8, rtol=0.0)
    assert np.max(abs(result.residual[~fixed])) < 1e-8
    source = np.zeros(grid.n)
    source[grid.world_to_cell(5.1, 4.3)] = -1.0
    pumped = solver.solve(prescribed=target, source=source)
    assert pumped.residual[fixed].sum() == pytest.approx(-1.0, abs=1e-8)
    assert np.max(abs(pumped.residual[~fixed])) < 1e-8


def test_stream_and_well_layouts(solver_device):
    from examples.grid_refinement import layouts, run

    with pytest.warns(UserWarning, match="Full rows"):
        results = {name: run(g, solver_device) for name, g in layouts()}
    uniform = results["uniform fine"]
    for row in results.values():
        assert row["length_m"] == pytest.approx(uniform["length_m"])
        assert row["stream_loss_m3_day"] == pytest.approx(uniform["stream_loss_m3_day"], rel=0.005)
        assert row["drawdown_m"] == pytest.approx(uniform["drawdown_m"], rel=0.005)
    assert results["quadtree"]["cells"] < results["blocks"]["cells"] < results["rectilinear"]["cells"]
