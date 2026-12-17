"""Resident FP64 heat solve, changing graph inputs and failed-step recovery."""

import numpy as np
import pytest
import warp as wp
from DARCY_WARP_PACKAGE.heat import HeatProperties, HeatSolver
from DARCY_WARP_PACKAGE.transport import StructuredGrid3D


def history(scheme, device, method, graph):
    # Cross a reduction block boundary, leaving a partial tail. Force restarts.
    g = StructuredGrid3D(
        17, 13, 5, x_faces=np.arange(18), y_faces=np.arange(14), z_faces=np.arange(6)
    )
    initial = np.random.default_rng(825).uniform(-3.0, 17.0, g.shape)
    model = HeatSolver(
        g,
        HeatProperties(0.32),
        initial,
        advection=scheme,
        device=device,
        linear_solver=method,
        use_graph=graph,
        restart=3,
    )
    water = 0.24
    results = []
    for i, (dt, q, end) in enumerate(
        (
            (15000.0, 1.2e-5, 0.26),
            (7000.0, -1.7e-5, 0.19),
            (9000.0, 9.0e-6, 0.19),
            (11000.0, -1.4e-5, 0.30),
        )
    ):
        # Alternate freshly allocated face fields with cached scalar fills.
        flow = np.full(g.nx + 1, q) if i % 2 == 0 else q
        step = model.advance(
            dt,
            qx=flow,
            qy=-4.0e-6,
            water_start=water,
            water_end=end,
            theta_end=end,
            injection=max(end - water, 0.0) / dt,
            extraction=max(water - end, 0.0) / dt,
            injection_temperature=8.0 + i,
            inflow_temperatures={"xmin": 21.0, "xmax": -2.0, "ymax": 8.0},
            temperature_boundaries={"zmax": 15.0 - i},
        )
        assert step.iterations > 3
        assert abs(step.error_w) < 2.0e-6
        results.append(model.temperature)
        water = end
    return model, np.stack(results)


def test_resident_eager_and_graph_match_reference(subtests):
    for device in ["cpu", "cuda"]:
        for scheme in ["upwind", "tvd", "mf6_tvd"]:
            with subtests.test(device=device, scheme=scheme):
                _check_resident_eager_and_graph_match_reference(scheme, device)


def _check_resident_eager_and_graph_match_reference(scheme, device):
    if device == "cuda" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    cpu, expected = history(scheme, "cpu", "auto", False)
    assert cpu.linear_solver == "reference"
    for graph in (False, True):
        method = "auto" if device == "cuda" else "resident"
        model, actual = history(scheme, device, method, graph)
        assert model.linear_solver == "resident"
        if not graph:
            assert model.graph_status == "disabled"
        elif device == "cpu" or wp.is_conditional_graph_supported():
            assert model.graph_status == "captured"
        np.testing.assert_allclose(actual, expected, atol=1.0e-8, rtol=0)


def test_solver_failure_and_masked_cells(subtests):
    with subtests.test("iteration_limit_rollback_and_replay"):
        _check_iteration_limit_rollback_and_replay()
    with subtests.test("one_cell_breakdown_and_masked_scalar_rates"):
        _check_one_cell_breakdown_and_masked_scalar_rates()


def _check_iteration_limit_rollback_and_replay():
    grid = StructuredGrid3D(13, 1, 1, x_faces=np.arange(14))
    properties = HeatProperties(0.3)
    with pytest.raises(ValueError, match="linear_solver"):
        HeatSolver(grid, properties, 0.0, linear_solver="bad")
    model = HeatSolver(grid, properties, 0.0, linear_solver="resident", restart=4)
    assert model.advance(2.0).iterations == 0
    saved = model.checkpoint()
    kwargs = {"qx": 4.0e-5, "inflow_temperatures": {"xmin": 17.0}}
    model.maximum_iterations = 5
    with pytest.raises(RuntimeError, match="5 iterations"):
        model.advance(10000.0, **kwargs)
    assert model.time_s == 2.0 and model.last_budget is saved[-1]
    np.testing.assert_array_equal(model.temperature, 0.0)
    model.maximum_iterations = 500
    model.advance(10000.0, **kwargs)
    expected = model.temperature
    model.restore(saved)
    model.advance(10000.0, **kwargs)
    np.testing.assert_array_equal(model.temperature, expected)


def _check_one_cell_breakdown_and_masked_scalar_rates():
    grid = StructuredGrid3D(1, 1, 1)
    props = HeatProperties(0.3)
    model = HeatSolver(grid, props, 0.0, linear_solver="resident")
    step = model.advance(100.0, power_w=5.0)
    assert step.iterations == 1
    np.testing.assert_allclose(model.temperature, 500.0 / (0.7 * 2.2e6 + 0.3 * 4.18e6))
    masked = StructuredGrid3D(2, 1, 1, active=np.array([[[True, False]]]))
    model = HeatSolver(masked, props, 0.0, linear_solver="resident")
    with pytest.raises(ValueError, match="masked face"):
        model.advance(1.0, qx=1.0e-6)
    with pytest.raises(ValueError, match="masked cell"):
        model.advance(1.0, injection=1.0e-6)
    assert model.advance(1.0).iterations == 0
