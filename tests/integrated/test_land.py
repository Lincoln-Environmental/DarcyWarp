# SPDX-License-Identifier: AGPL-3.0-only
"""Check kinematic transport, physical acceptance and independent storage limits."""

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.integrated import Land, Outlet, RegionalSoilConfig


def plane(*, factor=1, capacity=0.0, flat=False, outlets=None, delay=2.0, initial=0.0, mask=None):
    z = np.tile([21.0, 20.5, 20.0, 19.5], (2, 1))
    if flat:
        z.fill(21.0)
    if outlets is None:
        outlets = tuple(Outlet("east", i, 0) for i in range(2 // factor))
    return Land(
        elevation_m=z,
        spacing_m=100.0,
        manning_n=0.04,
        paw_mm=100.0,
        raw_mm=40.0,
        initial_smd_mm=initial,
        maximum_dt=300.0,
        active=mask,
        factor=factor,
        soil_config=RegionalSoilConfig(
            conductivity_mm_day=capacity, recharge_delay_days=delay, recharge_mm_day=100.0
        ),
        outlets=outlets,
    )


def check_manning_unit_discharge_and_plane_flux():
    land = plane()
    h = np.full((2, 4), 0.012)
    x, y, _ = land.surface.fluxes(h)
    expected = 0.012 ** (5 / 3) * np.sqrt(0.005) / 0.04
    np.testing.assert_allclose(x[:, 1:], expected, rtol=2e-12)
    assert not y.any()
    land.surface.depth[:] = h
    step = land.advance(water_mm=0.0, pet_mm_day=0.0, seconds=30, soil_seconds=30)
    assert abs(step.outlets.sum() - 30 * 200 * expected) < 1e-9
    assert abs(step.outlets.sum() + step.surface_change) < 1e-9


def check_runon_and_flat_negative_control(factor):
    water = np.tile([40.0, 40.0, 0.0, 0.0], (2, 1))
    for flat in (False, True):
        land = plane(factor=factor, capacity=[[0.0, 0.0, 150.0, 150.0]], flat=flat)
        step = land.advance(water_mm=water, pet_mm_day=0.0, seconds=3600, soil_seconds=1800)
        assert not step.infiltration[:, :2].any()
        assert (step.infiltration[:, 2:].sum() > 0) == (not flat)
        # The dry half of the plane can only be supplied by the interface flux.
        incoming = step.face_x[:, 2 // factor].sum()
        remaining = land.surface.depth[:, 2 // factor :].sum() * land.surface.dx**2
        assert (
            abs(incoming - step.infiltration[:, 2:].sum() - remaining - step.outlets.sum()) < 1e-9
        )
        assert not step.face_y.any()
        assert step.worst.component in {"surface", "soil"}
        assert step.worst_cell_error < 1e-8
        assert (
            abs(
                1600
                - step.surface_change
                - step.soil_change
                - step.recharge.sum()
                - step.outlets.sum()
            )
            < 1e-9
        )
        if factor == 1 and not flat:
            # Independent upstream CPU run, pinned revisions in THIRD_PARTY_NOTICES.
            assert abs(step.outlets.sum() - 242.85612584) < 1e-8
            assert abs(step.infiltration.sum() - 196.02575648) < 1e-7


def check_daily_et_and_delayed_recession():
    land = plane(flat=True, delay=0.25 / np.log(2.0))
    land.soil.vadose_mm[:] = 2.0
    step = land.advance(water_mm=0.0, pet_mm_day=4.0, seconds=21600, soil_seconds=3600)
    np.testing.assert_allclose(step.recharge, 10.0, atol=1e-11)
    assert step.root_et.sum() == 0.0
    day = land.advance(water_mm=1.0, pet_mm_day=4.0, seconds=64800, soil_seconds=3600)
    np.testing.assert_allclose(day.direct_et, 10.0, atol=1e-11)
    np.testing.assert_allclose(day.root_et, 30.0, atol=1e-11)
    np.testing.assert_allclose(land.soil.smd_mm, 3.0, atol=1e-12)


def check_saturation_no_second_store_or_inactive_source():
    mask = np.ones((2, 4), bool)
    mask[:, -1] = False
    land = plane(flat=True, capacity=1e5, outlets=(), mask=mask)
    with pytest.raises(ValueError):
        land.advance(water_mm=5.0, pet_mm_day=0.0, seconds=3600, soil_seconds=3600)
    step = land.advance(water_mm=50.0 * mask, pet_mm_day=0.0, seconds=3600, soil_seconds=3600)
    np.testing.assert_allclose(step.infiltration, 300 * mask, atol=1e-10)
    assert abs(step.surface_change - 1200) < 1e-9


def check_native_patch_under_partial_ponding():
    # One depressed native patch only. The other soil stores must stay dry.
    z = np.array([[0.0, 1.0], [1.0, 1.0]])
    land = Land(
        elevation_m=z,
        spacing_m=10.0,
        manning_n=0.03,
        paw_mm=100.0,
        raw_mm=50.0,
        initial_smd_mm=50.0,
        soil_config=RegionalSoilConfig(conductivity_mm_day=100.0),
        factor=2,
        maximum_dt=60.0,
    )
    land.surface.depth[:] = 0.001
    wet = land.surface.native_depth(land.surface.depth) > 0
    step = land.advance(water_mm=0.0, pet_mm_day=0.0, seconds=60, soil_seconds=60)
    assert wet.any() and not wet.all()
    assert step.infiltration[wet].sum() > 0
    assert step.infiltration[~wet].sum() == 0.0


def test_routing(subtests):
    with subtests.test(case="manning_unit_discharge_and_plane_flux"):
        check_manning_unit_discharge_and_plane_flux()
    for factor in (1, 2):
        with subtests.test(case="run-on", factor=factor):
            check_runon_and_flat_negative_control(factor)


def test_soil(subtests):
    with subtests.test(case="daily_et_and_delayed_recession"):
        check_daily_et_and_delayed_recession()
    with subtests.test(case="saturation_no_second_store_or_inactive_source"):
        check_saturation_no_second_store_or_inactive_source()
    with subtests.test(case="native_patch_under_partial_ponding"):
        check_native_patch_under_partial_ponding()
