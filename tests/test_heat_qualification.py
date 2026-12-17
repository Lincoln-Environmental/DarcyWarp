"""Small CPU regressions. The full refinement sweeps live in examples."""

import shutil

import pytest
from examples import heat_analytical as analytical


def test_heat_reference_equations(subtests):
    with subtests.test("sine_mode_and_layer_resistances"):
        _check_sine_mode_and_layer_resistances()
    with subtests.test("accumulating_and_fixed_inventory"):
        _check_accumulating_and_fixed_inventory()
    with subtests.test("gaussian_transport_moments"):
        _check_gaussian_transport_moments()


def _check_sine_mode_and_layer_resistances():
    coarse = analytical.spatial(6)
    fine = analytical.spatial(12)
    assert analytical.rates([coarse, fine])[0] > 1.9
    assert fine["stencil_max_K"] < 1.0e-8
    result = analytical.interface()
    assert result["max_K"] < 1.0e-9
    assert result["face_flux_error_W_m2"] < 1.0e-9


def _check_accumulating_and_fixed_inventory():
    for run in (analytical.wetting, analytical.temporal):
        coarse = run(10)
        fine = run(20)
        assert analytical.rates([coarse, fine])[0] > 0.9
        assert fine["independent_energy_J"] < 1.0e-5


def _check_gaussian_transport_moments():
    pulse = analytical.plume(80)
    assert pulse["relative_energy_change"] < 1.0e-7
    assert pulse["centroid_error_m"] < 1.0e-6
    assert pulse["discrete_variance_error_m2"] < 1.0e-5


@pytest.mark.skipif(shutil.which("mf6") is None, reason="requires MODFLOW 6 GWE")
def test_live_gwe_reversal_and_storage():
    pytest.importorskip("flopy", minversion="3.9")
    from examples import heat_mf6_matrix as matrix

    matrix.check_front(matrix.front("mf6", "oblique"))
    for sy in (0.3, 0.15, 0.0):
        row = matrix.storage_case("mf6", sy, 20)
        matrix.check_storage(row)
