# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare native SFR2 compartment algorithms without requiring a Fortran build."""

import json
from pathlib import Path

import numpy as np

from DARCY_WARP_PACKAGE.physics.sfr2_wave_routing import (
    SFR2WaveState, initialize_wave_columns, route_wave_columns,
)
from DARCY_WARP_PACKAGE.physics.sfr2_eight_point import (
    EightPointSoil, eight_point_compartments, route_eight_point_compartments,
)


def test_unsaturated_wave_storage(subtests, solver_device, tmp_path_factory):
    with subtests.test("native_sfr2_column_wave_interactions"):
        _check_native_sfr2_column_wave_interactions(
            solver_device=solver_device,
            tmp_path=tmp_path_factory.mktemp("model"),
        )
    with subtests.test("sfr2_rising_water_table_releases_stored_water"):
        _check_sfr2_rising_water_table_releases_stored_water(
            solver_device=solver_device
        )
    with subtests.test("sfr2_tabulated_section_allocates_legacy_infiltration"):
        _check_sfr2_tabulated_section_allocates_legacy_infiltration(
            solver_device=solver_device
        )


def _check_native_sfr2_column_wave_interactions(*, solver_device, tmp_path):
    """Use the NWT UZFLOW oracle across wetting, recession and wave merging."""
    receipt_path = (Path(__file__).resolve().parents[1] / "benchmark_results/sfr_mf662_audit"
                    / "sfr2_native_wave_columns.json")
    report = json.loads(receipt_path.read_text())
    settings = report["settings"]
    previous = initialize_wave_columns(depth=[1.], residual=settings["residual"], capacity=200)
    for index, ((dt, flux, depth), expected) in enumerate(zip(report["forcing"], report["native"], strict=True)):
        trial, budget = route_wave_columns(previous=previous, depth=depth, infiltration_flux=flux,
                                          dt=dt, device=solver_device, **settings)
        count = expected["count"]
        np.testing.assert_array_equal(trial.counts, [count])
        np.testing.assert_array_equal(trial.flags[0, 1:count + 1], expected["flags"])
        np.testing.assert_allclose(trial.waves[0, 1:count + 1], expected["waves"], rtol=0., atol=1e-13)
        np.testing.assert_allclose(budget.recharge, [expected["recharge"]], rtol=0., atol=1e-14)
        np.testing.assert_allclose(budget.storage, [expected["storage"]], rtol=0., atol=1e-14)
        if index == 0:
            assert not previous.waves.flags.writeable
            np.testing.assert_array_equal(previous.counts, [1])
            np.testing.assert_array_equal(budget.recharge, [0.])
            np.testing.assert_allclose(budget.residual, [0.], rtol=0., atol=1e-15)
        if index == 3:
            checkpoint = tmp_path / "waves.npz"
            trial.save(path=checkpoint)
            trial = SFR2WaveState.load(path=checkpoint)
        previous = trial


def _check_sfr2_rising_water_table_releases_stored_water(*, solver_device):
    """Confirm the moving-water-table term with an initially uniform wet profile."""
    settings = dict(residual=.1, saturated=.3, conductivity=.015625, exponent=3.5, trailing=10, area=2.)
    previous = initialize_wave_columns(depth=[1.], residual=.1, capacity=40)
    flux = .004
    saturated_column, wet = route_wave_columns(previous=previous, depth=1., infiltration_flux=flux,
                                               dt=1000., device=solver_device, **settings)
    connected, drained = route_wave_columns(previous=saturated_column, depth=0., infiltration_flux=flux,
                                            dt=20., device=solver_device, **settings)
    np.testing.assert_allclose(drained.recharge, wet.storage / 20. + 2. * flux, rtol=0., atol=1e-14)
    np.testing.assert_allclose(drained.residual, [0.], rtol=0., atol=1e-14)
    np.testing.assert_array_equal(connected.storage, [0.])


def _check_sfr2_tabulated_section_allocates_legacy_infiltration(*, solver_device):
    """Use the Sfr2weltab cross section and unchanged native compartment routines."""
    widths = eight_point_compartments(stations=[0., 2., 4., 6., 8., 10., 12., 14.],
        elevations=[6., 4.5, 3.5, 0., .3, 3.5, 4.5, 6.], compartments=5, device=solver_device)
    expected = [5.597647666931152, 2.0889296531677246, 4.366624355316162,
                4.768404006958008, 2.4776268005371094]
    np.testing.assert_allclose(widths[0], expected, rtol=0., atol=4e-6)
    initial = initialize_wave_columns(depth=np.ones(5), residual=.1, capacity=200)
    soil = EightPointSoil(residual=.1, saturated=.3, exponent=3.5, air_entry_head=-.1, trailing=10)
    trial, budget = route_eight_point_compartments(previous=initial, widths=widths, water_table_depth=1.,
        stream_depth=.2, bottom_flow=.0006, streamflow=.3, length=200., bed_k=3.5e-7,
        bed_thickness=.5, soil_k=6e-6, soil=soil, dt=10., device=solver_device)
    np.testing.assert_allclose(budget.infiltration, [.0006, 0., 0., 0., 0.], rtol=0., atol=1e-15)
    np.testing.assert_array_equal(budget.recharge, np.zeros(5))
    np.testing.assert_allclose(trial.storage, [.006, 0., 0., 0., 0.], rtol=0., atol=1e-14)
