"""Independent coordinate, unit and physical-capacity checks of DarcyWarp receipts."""

import math
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.random_walk import RandomWalkTransportSolver
from DARCY_WARP_PACKAGE.transport import (
    LayeredParticleGrid,
    ParticleStatus,
    ParticleTracker,
    StructuredGrid3D,
)
from DARCY_WARP_PACKAGE.transport.native import (
    DARCYWARP_SOURCE_REVISION,
    darcywarp_capture_candidates,
    darcywarp_particle_interval,
    darcywarp_particle_positions,
    darcywarp_transport_grid,
    darcywarp_transport_interval,
)


@dataclass(frozen=True)
class _Receipt:
    """Immutable synthetic accepted native rates; no solver implementation is used."""

    dimension: int
    shape: tuple[int, ...]
    dx: float
    dy: float
    z_interfaces: object
    active: object
    qx_rate: object
    qy_rate: object
    qz_rate: object
    injection_rate: object
    extraction_rate: object
    storage_uptake_rate: object
    dt: float | None = None
    api_version: int = 1
    source_revision: str = DARCYWARP_SOURCE_REVISION
    cell_type: object = 0
    cell_bottom: object = None
    cell_top: object = None
    saturated_thickness_start: object = None
    saturated_thickness_end: object = None
    pass_through: object = 0
    link_from_cell: object = ()
    link_to_cell: object = ()
    link_rate: object = ()
    package_entries: object = field(default_factory=dict)

    def __post_init__(self):
        for name in (
            "z_interfaces",
            "active",
            "qx_rate",
            "qy_rate",
            "qz_rate",
            "injection_rate",
            "extraction_rate",
            "storage_uptake_rate",
            "cell_type",
            "cell_bottom",
            "cell_top",
            "saturated_thickness_start",
            "saturated_thickness_end",
            "pass_through",
            "link_from_cell",
            "link_to_cell",
            "link_rate",
        ):
            value = getattr(self, name)
            if value is not None:
                copied = np.asarray(value).copy()
                copied.flags.writeable = False
                object.__setattr__(self, name, copied)


def _three_dimensional():
    qx = np.zeros((2, 2, 3))
    qy = np.zeros((2, 3, 2))
    qz = np.zeros((3, 2, 2))
    qx[:, :, 1] = [[0.2, 0.3], [0.4, -0.5]]
    qy[:, 1, :] = [[0.7, 0.8], [-0.9, 1.0]]
    qz[1] = [[0.11, -0.12], [0.13, 0.14]]
    divergence = np.diff(qx, axis=2) + np.diff(qy, axis=1) + np.diff(qz, axis=0)
    return _Receipt(
        3,
        (2, 2, 2),
        2.0,
        3.0,
        np.array([5.0, 2.0, 0.0]),
        np.ones((2, 2, 2), dtype=bool),
        qx,
        qy,
        qz,
        np.maximum(divergence, 0),
        np.maximum(-divergence, 0),
        np.zeros((2, 2, 2)),
        dt=0.25,
    )


def _horizontal():
    return _Receipt(
        2,
        (1, 2),
        10.0,
        5.0,
        None,
        np.ones((1, 2), dtype=bool),
        np.array([[0.0, 8.0, 0.0]]),
        np.zeros((2, 2)),
        None,
        np.array([[8.0, 0.0]]),
        np.array([[0.0, 8.0]]),
        np.zeros((1, 2)),
    )


def test_transport_geometry_and_units(subtests):
    with subtests.test("3d_coordinate_signs_units_and_physical_tensor_components"):
        _check_3d_coordinate_signs_units_and_physical_tensor_components()
    with subtests.test(
        "2d_mobile_volume_uses_real_thickness_and_heterogeneous_porosity"
    ):
        _check_2d_mobile_volume_uses_real_thickness_and_heterogeneous_porosity()


def _check_3d_coordinate_signs_units_and_physical_tensor_components():
    receipt = _three_dimensional()
    porosity = np.arange(1, 9, dtype=float).reshape(2, 2, 2) / 10
    grid = darcywarp_transport_grid(
        receipt, row_order="decreasing_y", horizontal_origin=(123, 456)
    )
    np.testing.assert_array_equal(grid.x_faces, [123, 125, 127])
    np.testing.assert_array_equal(grid.y_faces, [456, 459, 462])
    np.testing.assert_array_equal(grid.z_faces, [0, 2, 5])
    packet = darcywarp_particle_interval(
        grid,
        receipt,
        effective_porosity=porosity,
        start_time=100,
        time_unit_seconds=86400,
        row_order="decreasing_y",
    )
    assert packet.end_time == 21700
    np.testing.assert_array_equal(
        packet.water_volume_start, porosity[::-1, ::-1] * grid.cell_volumes
    )
    np.testing.assert_array_equal(packet.qx_volume, 0.25 * receipt.qx_rate[::-1, ::-1])
    np.testing.assert_array_equal(packet.qy_volume, -0.25 * receipt.qy_rate[::-1, ::-1])
    np.testing.assert_array_equal(packet.qz_volume, -0.25 * receipt.qz_rate[::-1, ::-1])
    np.testing.assert_allclose(
        packet.qz_volume / (packet.end_time - packet.start_time),
        -receipt.qz_rate[::-1, ::-1] / 86400,
        rtol=2e-16,
        atol=0,
    )
    np.testing.assert_array_equal(
        packet.injection_volume, 0.25 * receipt.injection_rate[::-1, ::-1]
    )
    tensor = np.array(
        [[0.03, -0.007, 0.001], [-0.007, 0.02, -0.003], [0.001, -0.003, 0.01]]
    )
    field = porosity[..., None, None] * tensor
    transport = darcywarp_transport_interval(
        grid,
        replace(receipt, dt=None),
        effective_porosity=porosity,
        start_time=0,
        time_unit_seconds=86400,
        steady_duration=21600,
        row_order="decreasing_y",
        dispersion=field,
    )
    np.testing.assert_array_equal(transport.dispersion, field[::-1, ::-1])
    assert transport.prepare(grid).water_balance_error < 1e-16


def _check_2d_mobile_volume_uses_real_thickness_and_heterogeneous_porosity():
    receipt = _horizontal()
    grid = darcywarp_transport_grid(receipt)
    porosity = np.array([[0.2, 0.4]])
    thickness = np.array([[2.0, 4.0]])
    packet = darcywarp_particle_interval(
        grid,
        receipt,
        effective_porosity=porosity,
        saturated_thickness=thickness,
        start_time=0,
        time_unit_seconds=86400,
        steady_duration=86400,
    )
    np.testing.assert_array_equal(grid.z_faces, [0, 1])
    np.testing.assert_array_equal(packet.water_volume_start, [[[20.0, 80.0]]])
    initial = np.array([[2.5, 2.5, 0.5], [12.5, 2.5, 0.5]])
    tracker = ParticleTracker(grid, sink_policy="pass")
    tracker.reset(initial, start_time=0)
    tracker.advance(packet)
    # Cell 0 has linearly increasing flux 0→8 m3/day, cell 1 decreasing 8→0.
    expected = np.array(
        [2.5 * math.exp(8 / 20), 10 + 10 * (1 - 0.75 * math.exp(-8 / 80))]
    )
    np.testing.assert_allclose(
        tracker.snapshot().positions[:, 0], expected, rtol=0, atol=5e-14
    )
    np.testing.assert_array_equal(tracker.snapshot().positions[:, 1:], initial[:, 1:])
    reverse = ParticleTracker(grid, direction="backward", sink_policy="pass")
    reverse.reset(tracker.snapshot().positions, start_time=86400)
    reverse.advance(packet)
    np.testing.assert_allclose(
        reverse.snapshot().positions, initial, rtol=0, atol=5e-14
    )
    with pytest.raises(ValueError, match="saturated_thickness"):
        darcywarp_particle_interval(
            grid,
            receipt,
            effective_porosity=porosity,
            start_time=0,
            time_unit_seconds=86400,
            steady_duration=86400,
        )


def test_gross_packages_evaporation_steady_rwpt_and_elastic_storage_rejection():
    receipt = replace(
        _horizontal(),
        injection_rate=np.array([[9.0, 1.0]]),
        extraction_rate=np.array([[1.0, 9.0]]),
    )
    grid = darcywarp_transport_grid(receipt)
    common = dict(
        effective_porosity=np.array([[0.2, 0.4]]),
        saturated_thickness=np.array([[2.0, 4.0]]),
        start_time=0,
        time_unit_seconds=86400,
        steady_duration=600,
        evaporation_fraction=np.array([[0.25, 0.5]]),
    )
    path = darcywarp_particle_interval(grid, receipt, **common)
    ratio = 600 / 86400
    np.testing.assert_allclose(
        path.injection_volume, [[[9 * ratio, ratio]]], rtol=0, atol=1e-17
    )
    np.testing.assert_allclose(
        path.extraction_volume, [[[0.75 * ratio, 4.5 * ratio]]], rtol=0, atol=1e-17
    )
    np.testing.assert_allclose(
        path.evaporation_volume, [[[0.25 * ratio, 4.5 * ratio]]], rtol=0, atol=1e-17
    )
    stopped = ParticleTracker(grid)
    stopped.reset([[2.5, 2.5, 0.5], [12.5, 2.5, 0.5]], start_time=0)
    stopped.advance(path)
    assert np.all(stopped.snapshot().status == ParticleStatus.SINK)
    transport = darcywarp_transport_interval(
        grid, receipt, dispersion=0.001, injection_concentration=1.0, **common
    )
    np.testing.assert_array_equal(transport.dispersion[..., 2, :], 0)
    np.testing.assert_array_equal(transport.dispersion[..., :, 2], 0)
    np.testing.assert_array_equal(transport.dispersion[..., 0, 0], 0.001)
    solver = RandomWalkTransportSolver(
        grid, maximum_time_step=600, particles_per_source=4, seed=5
    )
    solver.reset(
        [[2.5, 2.5, 0.5], [12.5, 2.5, 0.5]],
        [0.1, 0.2],
        water_volume=transport.water_volume_start,
    )
    solver.advance(transport)
    assert abs(solver.last_budget.mass_error) < 2e-15
    assert solver.last_budget.injection == pytest.approx(10 * ratio, abs=2e-17)
    np.testing.assert_array_equal(solver.snapshot().positions[:2, 2], [0.5, 0.5])
    with pytest.raises(ValueError, match="vertical dispersion"):
        darcywarp_transport_interval(
            grid, receipt, dispersion=(0.001, 0.001, 0.001), **common
        )
    transient = replace(
        receipt,
        dt=1.0,
        qx_rate=np.zeros((1, 3)),
        injection_rate=np.ones((1, 2)),
        extraction_rate=np.zeros((1, 2)),
        storage_uptake_rate=np.ones((1, 2)),
    )
    transient_options = dict(common)
    transient_options.pop("steady_duration")
    valid_path = darcywarp_particle_interval(grid, transient, **transient_options)
    np.testing.assert_array_equal(valid_path.hydraulic_storage_change, [[[1.0, 1.0]]])
    np.testing.assert_array_equal(
        valid_path.water_volume_start, valid_path.water_volume_end
    )
    with pytest.raises(ValueError, match="elastic-storage"):
        darcywarp_transport_interval(grid, transient, **transient_options)


def test_receipt_versions_and_identity(subtests):
    with subtests.test("native_receipt_geometry_mask_and_version_validation"):
        _check_native_receipt_geometry_mask_and_version_validation()
    with subtests.test(
        "v2_moving_geometry_pass_through_mapping_and_package_capture_identity"
    ):
        _check_v2_moving_geometry_pass_through_mapping_and_package_capture_identity()


def _check_native_receipt_geometry_mask_and_version_validation():
    receipt = _three_dimensional()
    grid = darcywarp_transport_grid(receipt)
    with pytest.raises(ValueError, match="version"):
        darcywarp_transport_grid(replace(receipt, api_version=3))
    # Native compatibility follows the versioned schema, not a historical git pin.
    darcywarp_transport_grid(
        replace(receipt, source_revision="new-development-revision")
    )
    with pytest.raises(ValueError, match="mask"):
        darcywarp_transport_grid(replace(receipt, active=np.full(receipt.shape, 0.5)))
    interfaces = (
        np.broadcast_to(np.array([5, 2, 0])[:, None, None], (3, 2, 2))
        .astype(float)
        .copy()
    )
    interfaces[1, 1, 1] += 0.1
    layered = darcywarp_transport_grid(replace(receipt, z_interfaces=interfaces))
    assert isinstance(layered, LayeredParticleGrid)
    np.testing.assert_array_equal(layered.cell_bottom, interfaces[1:][::-1])
    wrong_geometry = StructuredGrid3D(
        2, 2, 2, x_faces=[0, 3, 6], y_faces=grid.y_faces, z_faces=grid.z_faces
    )
    with pytest.raises(ValueError, match="geometry differ"):
        darcywarp_particle_interval(
            wrong_geometry,
            receipt,
            effective_porosity=0.3,
            start_time=0,
            time_unit_seconds=86400,
        )
    mask = np.ones(receipt.shape, dtype=bool)
    mask[0, 0, 0] = False
    masked_receipt = replace(receipt, active=mask)
    masked_grid = darcywarp_transport_grid(masked_receipt)
    with pytest.raises(ValueError, match="inactive"):
        darcywarp_particle_interval(
            masked_grid,
            masked_receipt,
            effective_porosity=0.3,
            start_time=0,
            time_unit_seconds=86400,
        )


def _check_v2_moving_geometry_pass_through_mapping_and_package_capture_identity():
    shape = (3, 1, 2)
    interfaces = np.broadcast_to(
        np.array([6.0, 4.0, 2.0, 0.0])[:, None, None], (4, 1, 2)
    ).copy()
    active = np.ones(shape, dtype=bool)
    active[1, 0, 0] = False
    passed = np.zeros(shape, dtype=bool)
    passed[1, 0, 0] = True
    start = np.full(shape, 2.0)
    start[0] = 1.0
    start[~active] = 0.0
    end = start.copy()
    end[0, 0, 0] = 1.5
    storage = np.zeros(shape)
    storage[0, 0, 0] = 0.1
    injection = np.zeros(shape)
    injection[0, 0, 0] = 0.5
    extraction = np.zeros(shape)
    extraction[2, 0, 0] = 0.4
    types = np.zeros(shape, dtype=int)
    types[0] = 1
    entries = {
        "sfr": SimpleNamespace(
            cells=np.array([4, 0]),
            rates=np.array([-0.3, 0.5]),
            identifiers=("stream:reach:7", "stream:reach:8"),
            metadata=({"reach_index": 7}, {"reach_index": 8}),
        ),
        "reducing_wel": SimpleNamespace(
            cells=np.array([4]),
            rates=np.array([-0.1]),
            identifiers=("well:0",),
            metadata=(),
        ),
    }
    receipt = _Receipt(
        3,
        shape,
        1.0,
        1.0,
        interfaces,
        active,
        np.zeros((3, 1, 3)),
        np.zeros((3, 2, 2)),
        np.zeros((4, 1, 2)),
        injection,
        extraction,
        storage,
        dt=1.0,
        api_version=2,
        cell_type=types,
        cell_bottom=interfaces[1:],
        cell_top=interfaces[:-1],
        saturated_thickness_start=start,
        saturated_thickness_end=end,
        pass_through=passed,
        link_from_cell=np.array([0]),
        link_to_cell=np.array([4]),
        link_rate=np.array([0.4]),
        package_entries=entries,
    )
    grid = darcywarp_transport_grid(receipt)
    packet = darcywarp_particle_interval(
        grid,
        receipt,
        effective_porosity=0.3,
        start_time=0.0,
        time_unit_seconds=2.0,
    )
    np.testing.assert_array_equal(packet.link_from_cell, [4])
    np.testing.assert_array_equal(packet.link_to_cell, [0])
    np.testing.assert_array_equal(packet.link_volume, [0.4])
    np.testing.assert_array_equal(
        packet.geometry_start.cell_top, (interfaces[1:] + start)[::-1]
    )
    release = darcywarp_particle_positions(receipt, [(0, 0, 0)], (0.5, 0.5, 0.5))
    np.testing.assert_array_equal(release, [[0.5, 0.5, 4.5]])
    tracker = ParticleTracker(grid, sink_policy="pass")
    tracker.reset(release, start_time=0.0)
    tracker.advance(packet)
    final = tracker.snapshot()
    assert final.cells[0] == 0
    assert final.crossing_counts[0] == 1
    # Independent Pollock residence: upper lower-only outflow has
    # t_exit = W/Q log(1/(1-zeta)); lower-cell upper-only inflow decays
    # fractional height exponentially for the remaining model time.
    native_exit = 0.45 / 0.4 * math.log(2.0)
    expected_z = 2.0 * math.exp(-0.4 / 0.6 * (1.0 - native_exit))
    assert final.positions[0, 2] == pytest.approx(expected_z, abs=2e-15)
    reverse = ParticleTracker(grid, direction="backward", sink_policy="pass")
    reverse.reset(final.positions, cell_indices=final.cells, start_time=2.0)
    reverse.advance(packet)
    np.testing.assert_allclose(
        reverse.snapshot().positions, release, rtol=0, atol=2e-15
    )
    forward_entries = darcywarp_capture_candidates(
        receipt, final.cells, time_unit_seconds=2.0
    )
    assert [entry.package for entry in forward_entries[0]] == ["sfr", "reducing_wel"]
    assert [entry.rate for entry in forward_entries[0]] == [-0.15, -0.05]
    assert forward_entries[0][0].metadata["reach_index"] == 7
    backward_entries = darcywarp_capture_candidates(
        receipt,
        np.array([4]),
        direction="backward",
        time_unit_seconds=2.0,
    )
    assert backward_entries[0][0].identifier == "stream:reach:8"
    with pytest.raises(ValueError, match="inactive"):
        darcywarp_particle_positions(receipt, [(1, 0, 0)])
