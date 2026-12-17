"""Physical and transactional checks for the implicit heat flux limiters."""

import shutil

import numpy as np
import pytest
from DARCY_WARP_PACKAGE.heat import HeatProperties, HeatSolver
from DARCY_WARP_PACKAGE.transport import StructuredGrid3D
from examples.verify_heat_tvd import oblique, square


def test_limiter_convergence_and_bounds(subtests):
    with subtests.test("directional_tvd_converges_on_oblique_flow"):
        _check_directional_tvd_converges_on_oblique_flow()
    with subtests.test("sharp_reversing_pulse_preserves_bounds_and_energy"):
        _check_sharp_reversing_pulse_preserves_bounds_and_energy()
    with subtests.test("nonuniform_masked_fluxes_with_changing_storage"):
        _check_nonuniform_masked_fluxes_with_changing_storage()


def _check_directional_tvd_converges_on_oblique_flow():
    coarse = oblique(5, "tvd")
    fine = oblique(10, "tvd")
    assert fine["rms_K"] < 0.27 * coarse["rms_K"]
    assert fine["max_K"] < 0.1
    assert fine["budget_W"] < 1.0e-7


def _check_sharp_reversing_pulse_preserves_bounds_and_energy():
    result = square(courant=1.5)
    assert result["overshoot_K"] < 1.0e-8
    assert result["max_tv_increase_K"] < 1.0e-8
    assert result["energy_J"] < 0.01


def _check_nonuniform_masked_fluxes_with_changing_storage():
    # Independent finite-volume reconstruction from the accepted temperature.
    widths = np.array([0.4, 0.8, 1.3, 0.2, 0.6, 1.0, 0.5])
    active = np.array([False, True, True, True, True, True, False])
    grid = StructuredGrid3D(
        7, 1, 1, x_faces=np.r_[0.0, np.cumsum(widths)], active=active[None, None]
    )
    props = HeatProperties(0.3, dry_conductivity=2.2)
    solver = HeatSolver(
        grid, props, [0.0, -5.0, -3.0, 3.0, 5.0, 9.0, 0.0], advection="tvd"
    )
    water = 0.18 * widths * active
    matrix = 0.7 * widths * 2.2e6
    dt = 1000.0
    for direction in (1, -1):
        face_q = direction * 1.0e-5 * np.array([0.0, 0.0, 0.1, 1.0, 1.4, 0.4, 0.0, 0.0])
        new_water = water - dt * np.diff(face_q)
        old = solver.temperature.ravel()
        solver.advance(dt, water_start=water, water_end=new_water, qx=face_q)
        t = solver.temperature.ravel()
        assert np.all(t[~active] == 0.0)
        flux = np.zeros(8)
        for face in range(2, 6):
            donor = face - 1 if direction == 1 else face
            up = donor - direction
            down = donor + direction
            increment = 0.0
            if active[up]:
                left = t[donor] - t[up]
                right = t[down] - t[donor]
                if left * right > 0:
                    slope_l = 2.0 * left / (widths[donor] + widths[up])
                    slope_r = 2.0 * right / (widths[donor] + widths[down])
                    jump = widths[donor] / (1.0 / slope_l + 1.0 / slope_r)
                    limit = abs(left) * min(
                        1.0, face_q[face - direction] / face_q[face]
                    )
                    increment = np.sign(jump) * min(abs(jump), abs(right), limit)
            flux[face] = 4.18e6 * face_q[face] * (t[donor] + increment)
            flux[face] -= (
                2.2
                * (t[face] - t[face - 1])
                / (0.5 * (widths[face] + widths[face - 1]))
            )
        storage = (
            (matrix + 4.18e6 * new_water) * t - (matrix + 4.18e6 * water) * old
        ) / dt
        np.testing.assert_allclose(storage + np.diff(flux), 0.0, atol=1.0e-7)
        water = new_water


def test_bad_scheme_and_unconverged_step_leave_state_intact():
    grid = StructuredGrid3D(10, 1, 1)
    props = HeatProperties(0.3)
    with pytest.raises(ValueError, match="advection"):
        HeatSolver(grid, props, 10.0, advection="unknown")
    assert HeatSolver(grid, props, 10.0).advection == "upwind"
    limited = HeatSolver(
        grid, props, 10.0, advection="tvd", maximum_nonlinear_iterations=1
    )
    with pytest.raises(RuntimeError, match="TVD heat"):
        limited.advance(10000.0, qx=1.0e-5, inflow_temperatures={"xmin": 25.0})
    assert limited.time_s == 0.0 and limited.last_budget is None
    np.testing.assert_array_equal(limited.temperature, 10.0)
    limited.advance(10000.0, qx=1.0e-5, inflow_temperatures={"xmin": 10.0})
    np.testing.assert_allclose(limited.temperature, 10.0, rtol=0.0, atol=1.0e-12)


@pytest.mark.skipif(shutil.which("mf6") is None, reason="requires MODFLOW 6 GWE")
def test_native_tvd_against_gwe():
    pytest.importorskip("flopy", minversion="3.9")
    from examples.heat_mf6_matrix import check_front, front

    gaussian = front("mf6", "gaussian", "tvd")
    check_front(gaussian)
    assert 5.86 < gaussian["coupled_peak_rise_K"] < 5.88
    check_front(front("mf6", "oblique", "mf6_tvd"))


@pytest.mark.parametrize("scheme", ["tvd", "mf6_tvd"])
def test_heat_limiter_cuda_matches_cpu_when_available(scheme):
    import warp as wp

    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    grid = StructuredGrid3D(9, 7, 5)
    z, y, x = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_centres, indexing="ij")
    initial = 5.0 + 12.0 * np.exp(
        -30.0 * ((x - 0.6) ** 2 + (y - 0.3) ** 2 + (z - 0.4) ** 2)
    )
    solutions = []
    for device in ("cpu", "cuda"):
        solver = HeatSolver(
            grid, HeatProperties(0.3), initial, advection=scheme, device=device
        )
        history = []
        for sign in (1.0, 1.0, -1.0, -1.0):
            step = solver.advance(
                1200.0,
                qx=sign * 3.0e-7,
                qy=-sign * 2.0e-7,
                qz=sign * 1.0e-7,
                inflow_temperatures={
                    axis + end: 5.0 for axis in "xyz" for end in ("min", "max")
                },
            )
            assert abs(step.error_w) < 1.0e-6
            history.append(solver.temperature)
        solutions.append(history)
    np.testing.assert_allclose(solutions[0], solutions[1], atol=1.0e-8, rtol=0.0)
