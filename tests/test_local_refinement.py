# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local prototype checks independent of uniform-grid centre spacing."""

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import GridBuilder
from DARCY_WARP_PACKAGE.local_refinement import LocalConfinedSolver

pytest.importorskip("shapely")


def _grid(layout):
    builder = GridBuilder(extent=(0.0, 0.0, 12.0, 10.0), base_size=1.0)
    builder.refine_points([(5.1, 4.3)], cell_size=0.25, radius=1.0)
    return builder.build_local(method=layout, block_size=2)


def test_leaf_geometry_and_conservative_transfer(subtests):
    for layout in ("quadtree", "blocks"):
        grid = _grid(layout)
        with subtests.test("balanced_faces_and_clipped_routing", layout=layout):
            _check_balanced_faces_and_clipped_routing(grid)
        with subtests.test("local_overlay_and_recharge_transfer", layout=layout):
            _check_local_overlay_and_recharge_transfer(grid)


def _check_balanced_faces_and_clipped_routing(grid):
    assert grid.areas.sum() == pytest.approx(120.0)
    assert grid.n < 120 * 16
    assert np.max(np.abs(grid.level[grid.left] - grid.level[grid.right])) == 1
    perimeter = np.bincount(
        np.r_[grid.left, grid.right], weights=np.tile(grid.span, 2), minlength=grid.n
    )
    assert (2 * grid.widths.sum(1) - perimeter).sum() == pytest.approx(44.0)
    assert grid.level[grid.world_to_cell(5.1, 4.3)] == 2
    for _, x, y in grid.disv()["vertices"]:
        if 0 < x < 12 and 0 < y < 10:
            assert grid.world_to_cell(x, y) == grid.world_to_cell(x + 1e-7, y - 1e-7)
    pieces = grid.intersect_line([(-1.0, 4.0), (6.0, 4.0), (13.0, 4.0)])
    assert sum(b - a for _, a, b in pieces) == pytest.approx(12.0)
    for i, a, b in pieces:
        assert grid.world_to_cell((a + b) / 2 - 1.0, 4.0) == i


def test_linear_patch_matches_xt3d(subtests, pinned_mf6, tmp_path_factory, solver_device):
    for layout in ("quadtree", "blocks"):
        with subtests.test(layout=layout):
            _check_linear_patch(_grid(layout), pinned_mf6, tmp_path_factory.mktemp(layout), solver_device)


def _check_linear_patch(grid, pinned_mf6, tmp_path, solver_device):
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


def test_stream_and_well_workspace(subtests, solver_device):
    with subtests.test("stream and well layouts"):
        _check_stream_and_well_layouts(solver_device)
    for layout in ("quadtree", "blocks"):
        with subtests.test("workspace reuse", layout=layout):
            _check_reusable_stream_workspace_and_independent_results(_grid(layout), solver_device)


def _check_stream_and_well_layouts(solver_device):
    from examples.grid_refinement import layouts, run

    with pytest.warns(UserWarning, match="Full rows"):
        results = {name: run(g, solver_device) for name, g in layouts()}
    uniform = results["uniform fine"]
    for row in results.values():
        assert row["length_m"] == pytest.approx(uniform["length_m"])
        assert row["stream_loss_m3_day"] == pytest.approx(uniform["stream_loss_m3_day"], rel=0.005)
        assert row["drawdown_m"] == pytest.approx(uniform["drawdown_m"], rel=0.005)
    assert results["quadtree"]["cells"] < results["blocks"]["cells"] < results["rectilinear"]["cells"]


def _check_local_overlay_and_recharge_transfer(grid):
    from shapely.geometry import box

    from DARCY_WARP_PACKAGE import RectilinearGrid

    cells, overlap = grid.intersect_polygon(box(2.3, -0.8, 5.5, 6.2))
    assert overlap.sum() == pytest.approx(3.2 * 6.2)
    assert np.all(overlap <= grid.areas[cells] + 1.0e-12)
    assert grid.summary(layers=3)["cells"] == grid.n * 3
    assert grid.world_to_cell(*grid.cell_to_world(21)) == 21
    old = RectilinearGrid.uniform(nx=12, ny=10, dx=1.0)
    rates = np.arange(2 * 10 * 12, dtype=float).reshape(2, 10, 12) * 1.0e-5
    leaves = grid.remap(rates, source=old)
    np.testing.assert_allclose(old.remap(leaves, source=grid), rates)
    np.testing.assert_allclose(leaves * grid.areas, grid.remap(rates, source=old, extensive=True))
    # Unaligned base grids and local-to-local transfers preserve volume.
    other = (
        GridBuilder(extent=grid.extent, base_size=1.2)
        .refine_points([(5.8, 3.9)], radius=0.2, cell_size=0.3)
        .build(method="quadtree")
    )
    mapped = other.remap(leaves, source=grid)
    np.testing.assert_allclose((mapped * other.areas).sum(axis=1), rates.sum(axis=(1, 2)))
    np.testing.assert_allclose(
        other.remap(leaves * grid.areas, source=grid, extensive=True), mapped * other.areas
    )
    with pytest.raises(ValueError, match="extent"):
        grid.remap(1.0, source=RectilinearGrid.uniform(nx=1, ny=1, dx=1.0))


def test_recharge_and_state_dependent_anchors(subtests, solver_device):
    for layout in ("quadtree", "blocks"):
        grid = _grid(layout)
        with subtests.test("recharge_storage_and_component_checks", layout=layout):
            _check_recharge_storage_and_component_checks(grid, solver_device)
        with subtests.test("disconnected_state_dependent_anchors", layout=layout):
            _check_disconnected_state_dependent_anchors(grid, solver_device)


def _check_recharge_storage_and_component_checks(grid, solver_device):
    from DARCY_WARP_PACKAGE import LocalFlowSolver

    domain = np.ones((2, grid.n), dtype=int)
    domain[0, grid.centres[:, 0] < 2.0] = 0
    solver = LocalFlowSolver(
        grid, z_interfaces=[10.0, 5.0, 0.0], kx=2.0, idomain=domain, device=solver_device
    )
    with pytest.raises(ValueError, match="Ungrounded"):
        solver.solve()
    with pytest.raises(ValueError, match="free cell"):
        solver.solve(wel_entries=[((0, int(np.flatnonzero(domain[0] == 0)[0])), -1.0)])
    with pytest.raises(ValueError, match="head_prev"):
        solver.solve(dt=1.0)
    result = solver.solve(head_prev=7.0, dt=0.25, ss=0.001, recharge=0.002)
    upper = domain[0] == 1
    np.testing.assert_allclose(result.budget["RCH"][0], 0.002 * grid.areas * upper)
    np.testing.assert_allclose(result.budget["RCH"][1], 0.002 * grid.areas * ~upper)
    assert result.budget["STO-SS"].sum() == pytest.approx(-0.002 * grid.areas.sum(), abs=1.0e-8)
    assert not np.any(result.head[domain == 0])


def test_storage_only_leaf_and_failed_step(solver_device):
    from DARCY_WARP_PACKAGE import LocalFlowSolver

    grid = GridBuilder(extent=(0.0, 0.0, 2.0, 4.0), base_size=4.0).build(method="blocks")
    solver = LocalFlowSolver(grid, z_interfaces=[10.0, 0.0], kx=1.0, cell_type=1, device=solver_device)
    # No intercell connections. Specific yield is the only storage term.
    previous = np.array([[5.0]])
    step = solver.solve(head_prev=previous, dt=2.0, sy=0.1, recharge=0.01)
    assert step.head.item() == pytest.approx(5.0 + 0.2 * (1.0 - 1.0e-6), abs=1.0e-10)
    assert step.budget["STO-SY"].item() == pytest.approx(-0.08, abs=1.0e-10)
    with pytest.raises((ValueError, RuntimeError)):
        solver.solve(head_prev=previous, dt=2.0, sy=0.1, recharge=-2.0)
    np.testing.assert_array_equal(previous, [[5.0]])


def test_upstream_jacobian_and_replayed_forcing(subtests, solver_device):
    for layout in ("quadtree", "blocks"):
        grid = _grid(layout)
        with subtests.test(
            "warp_jacobian_tracks_changing_upstream_cells", layout=layout
        ):
            _check_warp_jacobian_tracks_changing_upstream_cells(grid, solver_device)
        for cell_type in [0, 1]:
            with subtests.test(
                "hybrid_layout_replays_with_changed_forcing",
                layout=layout,
                cell_type=cell_type,
            ):
                _check_hybrid_layout_replays_with_changed_forcing(
                    grid, solver_device, cell_type
                )


def _check_warp_jacobian_tracks_changing_upstream_cells(grid, solver_device):
    """Invert a centred finite-difference derivative, then reverse the head gradient."""
    from DARCY_WARP_PACKAGE import LocalFlowSolver

    x, y = grid.centres.T
    fixed = (x < 1.0) | (x > 11.0)
    solver = LocalFlowSolver(
        grid,
        z_interfaces=[10.0, 0.0],
        kx=1.0 + x / 10.0,
        ky=2.0,
        fixed=fixed,
        cell_type=1,
        device=solver_device,
    )
    free = ~fixed
    faces = solver.faces
    direction = np.where(free, np.cos(x) * np.sin(y), 0.0)
    diagonal = grid.areas * 0.5

    def rates(h):
        # All heads are in the linear portion of NPF's smoothed saturation.
        saturated = (h / 10.0 - 0.5e-6) / (1.0 - 1.0e-6)
        q, _ = faces.evaluate(h, saturated)
        return faces.incidence.T @ q + diagonal * h

    eps = 1.0e-5
    for sign in (1.0, -1.0):
        head = 5.0 + sign * (0.08 * x - 0.03 * y)
        derivative = (rates(head + eps * direction) - rates(head - eps * direction)) / (2 * eps)
        recovered, _ = solver.linear.solve(derivative[free], diagonal[free], head, 1.0e-10, 1000)
        np.testing.assert_allclose(recovered, direction[free], atol=1.0e-8, rtol=0.0)


def _check_hybrid_layout_replays_with_changed_forcing(grid, solver_device, cell_type):
    """Force the CUDA packing and bounded graph path on Warp CPU as well."""
    from DARCY_WARP_PACKAGE import LocalFlowSolver

    x, y = grid.centres.T
    options = {
        "z_interfaces": [10.0, 4.0, 0.0],
        "kx": 2.0 + x / 10.0,
        "ky": 3.0 + y / 10.0,
        "kz": 0.4,
        "fixed": x < 1.0,
        "cell_type": [[cell_type], [0]],
        "device": solver_device,
    }
    csr = LocalFlowSolver(grid, **options, matrix_layout="csr")
    packed = LocalFlowSolver(grid, **options, matrix_layout="hybrid")
    assert packed.matrix_layout == "hybrid"
    matrix = packed.linear.matrix
    assert 0 < matrix.width <= 8 and matrix.pitch % 32 == 0
    assert matrix.values.size <= 1.1 * packed.linear.nnz
    assert matrix.offsets.numpy()[-1] > matrix.pitch * matrix.width
    # Drivers without conditional graphs replay groups of iterations and
    # must still stop at the requested limit, even inside the first group.
    packed.linear.krylov.conditional = False
    pump = grid.well_entries([(5.1, 4.3, 1, -3.0)])
    with pytest.raises(RuntimeError, match="after 1 iterations"):
        packed.solve(prescribed=8.0, initial_head=8.0, wel_entries=pump, maxiter=1)
    graph = packed.linear.krylov.graph
    assert graph is not None
    stage = [((0, grid.world_to_cell(8.0, 4.0)), 2.0, 8.5)]
    old = None
    for period, boundary in enumerate((stage, (), stage + stage)):
        args = {
            "prescribed": 8.0,
            "head_prev": 8.0,
            "dt": 1.0 + period,
            "ss": 0.001,
            "sy": 0.1,
            "ghb_entries": boundary,
            "wel_entries": pump,
            "atol": 1.0e-9 / (period + 1),
        }
        expected = csr.solve(**args)
        actual = packed.solve(**args)
        assert packed.linear.krylov.graph is graph
        np.testing.assert_allclose(actual.head, expected.head, atol=1.0e-9, rtol=0.0)
        np.testing.assert_allclose(actual.face_flow, expected.face_flow, atol=1.0e-8, rtol=0.0)
        if old is None:
            old = actual
            saved = old.head.copy()
        np.testing.assert_array_equal(old.head, saved)


def _check_reusable_stream_workspace_and_independent_results(grid, solver_device):
    from dataclasses import replace

    from DARCY_WARP_PACKAGE import LocalFlowSolver
    from DARCY_WARP_PACKAGE.physics.sfr import SFRNetwork, SFRPackage

    model = LocalFlowSolver(
        grid, z_interfaces=[10.0, 0.0], kx=3.0, cell_type=1, device=solver_device, matrix_layout="hybrid"
    )
    network = grid.stream_network(
        [(3.2, 3.2), (7.0, 5.0), (3.3, 3.3)],
        layer=0,
        upstream_bed=8.5,
        slope=0.001,
        width=0.5,
        bed_k=0.06,
        bed_thickness=0.5,
        manning_n=0.035,
    )
    assert network.reaches[0].cell == network.reaches[-1].cell
    n = len(network.reaches)
    network = SFRNetwork(
        reaches=network.reaches,
        connections=[(i, i + 1, 1.0) for i in range(n - 1)],
        diversions=[(0, n - 1, "FRACTION")],
    )
    package = SFRPackage(
        network=network,
        inflow=np.r_[50.0, np.zeros(n - 1)],
        lateral=np.full(n, 0.03),
        rainfall=np.full(n, 0.02),
        evaporation=np.full(n, 0.001),
        diversion_values=[0.2],
        cross_sections=(((0.6, 0.0),),) * n,
        unit_conversion=86400.0,
        depth_tolerance=1.0e-10,
    )

    def solve(packages):
        return model.solve(head_prev=8.0, ss=0.001, sy=0.1, dt=0.5, sfr_packages=packages)

    initial = solve((package,))
    router = model._step.routers[0]
    reference = package.evaluate(
        head=initial.head, active=model.active, fixed=model.fixed, device=solver_device, linearize=True
    )
    for field in vars(reference):
        np.testing.assert_allclose(
            getattr(initial.sfr_results[0], field),
            getattr(reference, field),
            atol=1.0e-10,
            rtol=1.0e-10,
            err_msg=field,
        )
    original = initial.sfr_results[0].exchange.copy()
    repeat = solve((package,))
    assert model._step.routers[0] is router
    np.testing.assert_allclose(initial.head, repeat.head, rtol=0.0, atol=1.0e-10)
    changed = solve((replace(package, inflow=2.0 * package.inflow), package))
    assert len(changed.sfr_results) == 2
    assert model._step.routers[0] is not router
    assert changed.budget["SFR"].sum() > initial.budget["SFR"].sum()
    np.testing.assert_array_equal(initial.sfr_results[0].exchange, original)
    cleared = solve(())
    assert not model._step.routers and not cleared.budget["SFR"].any()


def _check_disconnected_state_dependent_anchors(grid, solver_device):
    """A drain below the water table on one island cannot anchor another."""
    from DARCY_WARP_PACKAGE import LocalFlowSolver

    x = grid.centres[:, 0]
    domain = (x < 3.0) | (x > 8.0)
    model = LocalFlowSolver(
        grid, z_interfaces=[10.0, 0.0], kx=3.0, idomain=domain, cell_type=1, device=solver_device
    )
    left = (0, grid.world_to_cell(1.5, 3.5))
    right = (0, grid.world_to_cell(10.5, 6.5))
    drains = [(left, 1.0, 6.0), (right, 1.0, 8.0)]
    with pytest.raises(ValueError, match="Ungrounded"):
        model.solve(initial_head=7.0, drn_entries=drains)
    # Storage on both islands also provides a positive derivative.
    step = model.solve(head_prev=7.0, dt=0.5, sy=0.2, drn_entries=drains)
    np.testing.assert_allclose(step.head[0, x > 8.0], 7.0, rtol=0.0, atol=1.0e-10)
    with pytest.raises(ValueError, match="Ungrounded"):
        model.solve(initial_head=7.0, drn_entries=drains)
