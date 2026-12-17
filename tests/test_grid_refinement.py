# SPDX-License-Identifier: AGPL-3.0-or-later
"""Manufactured, analytical and independent MODFLOW checks on stretched grids."""

import numpy as np
import pytest
from scipy.special import exp1

from DARCY_WARP_PACKAGE import GridBuilder, Model3DInputs, RectilinearGrid, WarpDarcySolver3D
from DARCY_WARP_PACKAGE.grid import spacing
from DARCY_WARP_PACKAGE.physics.npf662_layers import build_layered_dis_faces
from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662LayeredCase, NPF662Reference
from DARCY_WARP_PACKAGE.validation.npf662_matrix_free import NPF662MatrixFreeReference


def test_axes_features_and_remapping(subtests):
    with subtests.test("invalid_and_constant_axes"):
        _check_invalid_and_constant_axes()
    with subtests.test("feature_envelope_and_conservative_remap"):
        _check_feature_envelope_and_conservative_remap()


def _check_invalid_and_constant_axes():
    for value in ([1.0, 2.0], [1.0, 0.0, 2.0], [1.0, np.nan, 4.0], [[1.0, 3.0, 5.0]], -1.0):
        with pytest.raises(ValueError):
            spacing(value, 3, "dx")
    assert spacing([2.0, 2.0, 2.0], 3, "dx") == 2.0
    dx = np.array([2.0, 1.0, 3.0])
    grid = RectilinearGrid(delr=dx, delc=[1.0, 2.0])
    dx[:] = 0
    np.testing.assert_array_equal(grid.delr, [2.0, 1.0, 3.0])
    with pytest.raises(ValueError):
        grid.delr[0] = 0
    with pytest.raises(ValueError, match="build_from_layers"):
        WarpDarcySolver3D(**grid.solver_kwargs, nz=1, device="cpu", formulation="legacy")


def _check_feature_envelope_and_conservative_remap():
    sh = pytest.importorskip("shapely")
    origin = dict(x_origin=1500000.0, y_origin=5100000.0)
    old = RectilinearGrid.uniform(nx=50, ny=40, dx=100.0, **origin)
    west, south, east, north = old.extent
    well = (west + 2401.0, south + 1523.0)
    line = [(west + 1000.0, south + 2900.0), (east - 1100.0, south + 2900.0)]
    polygon = sh.box(west + 1600.0, south + 1400.0, west + 2450.0, south + 1800.0)
    builder = GridBuilder(extent=old.extent, base_size=100.0)
    builder.refine_points([well], cell_size=10.0, radius=125.0)
    builder.refine_lines([line], cell_size=50.0, buffer=20.0)
    builder.refine_polygons([polygon], cell_size=30.0)
    with pytest.warns(UserWarning, match="Full rows"):
        g = builder.build(max_growth_ratio=1.3)
    np.testing.assert_allclose(g.extent, old.extent, atol=1e-8, rtol=0.0)
    for d in (g.delr, g.delc):
        assert np.all(d > 0.0)
        assert d.max() <= 100.0 + 1e-8
        assert np.max(np.maximum(d[:-1] / d[1:], d[1:] / d[:-1])) <= 1.3 + 1e-8
    j, i = g.world_to_cell(*well)
    assert max(g.delr[i], g.delc[j]) <= 10.0 + 1e-8
    np.testing.assert_allclose(g.cell_to_world(j, i), well, rtol=0.0, atol=1e-8)
    assert g.world_to_cell(east, south) == (g.ny - 1, g.nx - 1)
    with pytest.raises(ValueError):
        g.world_to_cell(west - 1, north)
    rows, cols, areas = g.intersect_polygon(polygon)
    assert areas.sum() == pytest.approx(polygon.area)
    assert max(g.delr[cols].max(), g.delc[rows].max()) <= 30.0 + 1e-8
    field = np.random.default_rng(30).uniform(size=(2, old.ny, old.nx))
    np.testing.assert_allclose(
        (g.remap(field, source=old) * g.cell_areas).sum((1, 2)), (field * old.cell_areas).sum((1, 2))
    )
    np.testing.assert_allclose(g.remap(field, source=old, extensive=True).sum((1, 2)), field.sum((1, 2)))
    with pytest.raises(ValueError, match="limit"):
        builder.build(max_cells=10)


def test_line_and_particle_coordinates(subtests):
    with subtests.test("stream_reentry_corners_and_boundary_ties"):
        _check_stream_reentry_corners_and_boundary_ties()
    with subtests.test("heat_and_particle_geometry_preserve_row_order"):
        _check_heat_and_particle_geometry_preserve_row_order()


def _check_stream_reentry_corners_and_boundary_ties():
    g = RectilinearGrid(delr=[2.0, 3.0, 1.0], delc=[1.0, 3.0, 2.0])
    assert g.world_to_cell(2.0, 5.0) == (1, 1)
    assert g.well_entries([(2.0, 5.0, 0, -3.0), (2.0, 5.0, 0, 1.0)]) == [
        ((0, 1, 1), -3.0),
        ((0, 1, 1), 1.0),
    ]
    line = [(-1.0, 5.0), (1.0, 5.0), (6.0, 5.0)]
    assert g.intersect_line(line) == [(1, 0, 1.0, 3.0), (1, 1, 3.0, 6.0), (1, 2, 6.0, 7.0)]
    pieces = g.intersect_line([(0.0, 0.0), (6.0, 6.0), (0.0, 0.0)])
    assert [p[:2] for p in pieces] == [(2, 0), (1, 1), (0, 2), (1, 1), (2, 0)]
    entries = g.line_entries(
        line, layer=0, conductance_per_length=0.5, levels=lambda s: (20.0 - 0.1 * s, 10.0)
    )
    assert sum(entry[1] for entry in entries) == pytest.approx(3.0)
    channel = g.stream_network(
        line,
        layer=0,
        upstream_bed=20.0,
        slope=0.1,
        width=2.0,
        bed_k=1.0,
        bed_thickness=0.5,
        manning_n=0.035,
    )
    assert [r.length for r in channel.reaches] == [2.0, 3.0, 1.0]
    np.testing.assert_allclose([r.bed_top for r in channel.reaches], [19.8, 19.55, 19.35])


def test_face_flux_and_conductivity_updates(subtests, solver_device):
    for dx, dy in [
        (np.array([3.0, 1.0, 4.0]), 2.0),
        (3.0, np.array([4.0, 1.0])),
        (np.array([3.0, 1.0, 4.0]), np.array([4.0, 1.0])),
    ]:
        with subtests.test("heterogeneous_face_resistances", dx=dx, dy=dy):
            _check_heterogeneous_face_resistances(dx, dy)
    for layout in ["dense", "packed"]:
        with subtests.test("linear_field_with_k_update", layout=layout):
            _check_linear_field_with_k_update(solver_device, layout)


def _check_heterogeneous_face_resistances(dx, dy):
    shape = (2, 2, 3)
    dxv = np.broadcast_to(dx, 3)
    dyv = np.broadcast_to(dy, 2)
    k = np.arange(1.0, 13.0).reshape(shape)
    z = np.broadcast_to(np.array([8.0, 5.0, 0.0])[:, None, None], (3, 2, 3))
    active = np.ones(shape, dtype=int)
    zero = np.zeros(shape)
    faces, geometry = build_layered_dis_faces(
        z_interfaces=z, kx=k, ky=k, kz=k, active=active, dx=dx, dy=dy
    )
    case = NPF662LayeredCase(
        kx=k,
        ky=k,
        kz=k,
        active=active,
        fixed=zero,
        values=zero,
        source=zero,
        initial=zero,
        dx=dx,
        dy=dy,
        z_interfaces=z,
    )
    for cls in (NPF662Reference, NPF662MatrixFreeReference):
        ref = cls(case=case)
        np.testing.assert_allclose(ref.c0, np.concatenate([a[a > 0] for a in faces[::2]]))
    for cell in np.ndindex(shape):
        l, j, i = cell
        thick = [3.0, 5.0][l]
        assert geometry["volume"][cell] == dxv[i] * dyv[j] * thick
        for p, axis in enumerate((2, 1, 0)):
            if cell[axis] + 1 == shape[axis]:
                continue
            other = list(cell)
            other[axis] += 1
            other = tuple(other)
            if axis == 2:
                span, dl, dr = dyv[j] * thick, dxv[i], dxv[i + 1]
            elif axis == 1:
                span, dl, dr = dxv[i] * thick, dyv[j], dyv[j + 1]
            else:
                span, dl, dr = dxv[i] * dyv[j], 3.0, 5.0
            c = 2 * span / (dl / k[cell] + dr / k[other])
            assert faces[2 * p][cell] == pytest.approx(c)
            assert faces[2 * p][cell] == faces[2 * p + 1][other]


def _check_linear_field_with_k_update(solver_device, layout):
    g = RectilinearGrid(delr=[20.0, 10.0, 3.0, 1.0, 2.0, 8.0, 12.0], delc=[2.0, 6.0, 5.0, 3.0])
    shape = (2, g.ny, g.nx)
    one = np.ones(shape)
    fixed = np.zeros(shape)
    fixed[:, :, [0, -1]] = 1
    h = one * (17.0 - 0.1 * g.x_centres)
    inputs = Model3DInputs(
        kx=one,
        ky=one,
        kz=one,
        active=one,
        bc_mask=fixed,
        bc_values=h,
        initial_head=14.0 * one,
        dx=g.delr,
        dy=g.delc,
        z_interfaces=np.broadcast_to(np.array([10.0, 7.0, 0.0])[:, None, None], (3, *shape[1:])),
    )
    with inputs.build_solver(device=solver_device) as s:
        for factor in (1.0, 2.0):
            if factor != 1.0:
                s.update_K_fields(kx_field=one * factor, ky_field=one, kz_field=one)
            head, info = s.solve(npf_layout=layout, acceptance_mode="independent")
            assert info["converged"]
            np.testing.assert_allclose(head, h, atol=1.0e-7, rtol=0.0)
            flow = s._tx_p[:, :, :-1] * (head[:, :, :-1] - head[:, :, 1:])
            np.testing.assert_allclose(flow.sum((0, 1)), 0.1 * factor * 10.0 * g.delc.sum(), rtol=1.0e-6)


def test_theis_refinement(solver_device):
    """T=100 m²/day, S=.001, 200 m³/day pumping for half a day."""
    pytest.importorskip("shapely")
    from DARCY_WARP_PACKAGE import NPF662KCycleControls

    errors = []
    for fine in (50.0, 10.0):
        g = (
            GridBuilder(extent=(-3000, -3000, 3000, 3000), base_size=150)
            .refine_points([(0.0, 0.0)], radius=75.0, cell_size=fine)
            .build()
        )
        shape = (1, g.ny, g.nx)
        k = np.full(shape, 10.0)
        zero = np.zeros(shape)
        fixed = np.zeros(shape, dtype=bool)
        fixed[:, [0, -1]] = True
        fixed[:, :, [0, -1]] = True
        j, i = g.world_to_cell(0.0, 0.0)
        with WarpDarcySolver3D(
            **g.solver_kwargs,
            nz=1,
            device=solver_device,
            formulation="mf6_6_6_2_npf",
            implementation="fast",
        ) as s:
            s.build_from_layers(
                z_interfaces=np.stack([zero[0] + 10, zero[0]]),
                kx_field=k,
                ky_field=k,
                kz_field=k,
                initial_head=zero,
                bc_mask=fixed,
                bc_values=zero,
                active=np.ones(shape),
                wel_entries=g.well_entries([(0.0, 0.0, 0, -200.0)]),
            )
            h, info = s.solve_transient_npf(
                dt=[0.025] * 20,
                head_prev=zero,
                ss=0.0001,
                sy=0.0,
                npf_kcycle_controls=NPF662KCycleControls(
                    cached_line_factors=True, preconditioner_precision="float32"
                ),
            )
            assert info["accepted_steps"] == 20
            obs = np.argmin(abs(g.x_centres - 50))
            r = g.x_centres[obs] - g.x_centres[i]
            exact = 200 / (4 * np.pi * 100) * exp1(r * r * 0.001 / (4 * 100 * 0.5))
            errors.append(abs(-h[-1, 0, j, obs] / exact - 1.0))
    assert errors[1] < 0.01 and errors[1] < errors[0]


def _check_heat_and_particle_geometry_preserve_row_order():
    from DARCY_WARP_PACKAGE.heat import DarcyHeat, HeatProperties
    from test_transport_receipts import model_3d

    g = RectilinearGrid(delr=[1.0, 0.75, 0.5, 1.25, 2.0], delc=[3.0, 1.0])
    shape = (2, g.ny, g.nx)
    initial = np.broadcast_to(2.0 - 0.25 * g.x_centres, shape).copy()
    fixed = np.zeros(shape, dtype=bool)
    fixed[:, :, [0, -1]] = True
    z = np.broadcast_to(np.array([6.0, 3.0, 0.0])[:, None, None], (3, g.ny, g.nx))
    with model_3d(
        shape=shape,
        dx=g.delr,
        dy=g.delc,
        interfaces=z,
        bc_mask=fixed,
        bc_values=initial,
        initial_head=initial,
    ) as solver:
        head, info = solver.solve()
        receipt = solver.accepted_water_receipt(head=head, info=info)
        bridge = DarcyHeat(
            receipt, HeatProperties(0.3), 12.0, time_unit_seconds=86400.0, row_order="decreasing_y"
        )
        np.testing.assert_array_equal(bridge.heat.grid.dx, g.delr)
        np.testing.assert_array_equal(bridge.heat.grid.dy, g.delc[::-1])
        budget = bridge.advance(receipt, duration_s=900.0, package_temperatures={"chd": 12.0})
        assert budget.advective_in_w == pytest.approx(0.25 * 6.0 * 4.0 * 4.18e6 * 12.0 / 86400.0)
        np.testing.assert_allclose(bridge.heat.temperature, 12.0, atol=1.0e-7)
