# SPDX-License-Identifier: AGPL-3.0-or-later
"""Accepted production transfers for nonlinear, layered and package-driven flow."""

import numpy as np
import pytest
from test_transport_receipts import model_3d


def test_saturation_and_storage_laws(subtests):
    with subtests.test(
        "npf_receipt_uses_accepted_upstream_saturation_and_not_saturated_faces"
    ):
        _check_npf_receipt_uses_accepted_upstream_saturation_and_not_saturated_faces()
    with subtests.test("npf_variable_column_geometry_and_nonlinear_storage_history"):
        _check_npf_variable_column_geometry_and_nonlinear_storage_history()
    for mode in ["secant_sy", "phreatic_sy", "confined_volume"]:
        with subtests.test(
            "legacy_unconfined_receipt_preserves_the_selected_storage_law", mode=mode
        ):
            _check_legacy_unconfined_receipt_preserves_the_selected_storage_law(mode)


def _check_npf_receipt_uses_accepted_upstream_saturation_and_not_saturated_faces():
    shape = (1, 1, 3)
    fixed = np.array([[[1, 0, 1]]], dtype=np.int32)
    initial = np.array([[[0.8, 0.5, 0.2]]])
    with model_3d(
        shape=shape, bc_mask=fixed, bc_values=initial, initial_head=initial
    ) as model:
        head, info = model.solve(unconfined=True, top_elevation=1.0)
        receipt = model.accepted_water_receipt(head=head, info=info)
        assert info["converged"]
        np.testing.assert_allclose(receipt.saturated_thickness_end, head, atol=0.0)
        expected = receipt.hydraulic_thickness_end[:, :, :-1] * (
            head[:, :, :-1] - head[:, :, 1:]
        )
        np.testing.assert_allclose(receipt.qx_rate[:, :, 1:-1], expected, atol=2e-15)
        saturated = head[:, :, :-1] - head[:, :, 1:]
        assert np.max(np.abs(receipt.qx_rate[:, :, 1:-1] - saturated)) > 0.05
        np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=1e-10)
        model.update_initial_head(initial_head=np.ones(shape))
        np.testing.assert_array_equal(
            model.accepted_water_receipt(head=head, info=info).qx_rate, receipt.qx_rate
        )


def _check_npf_variable_column_geometry_and_nonlinear_storage_history():
    interfaces = np.array([[[2.1, 2.0, 1.8]], [[1.0, 0.8, 0.7]], [[0.0, -0.2, -0.3]]])
    shape = (2, 1, 3)
    fixed = np.zeros(shape, dtype=np.int32)
    fixed[:, :, 0] = fixed[:, :, -1] = 1
    initial = np.array([[[1.8, 1.3, 1.0]], [[0.8, 0.6, 0.4]]])
    with model_3d(
        shape=shape,
        interfaces=interfaces,
        bc_mask=fixed,
        bc_values=initial,
        initial_head=initial,
        rhs=np.full(shape, 0.01),
    ) as model:
        head, info = model.solve(unconfined=True)
        assert info["converged"]
        heads, history = model.solve_transient_npf(
            head_prev=head,
            dt=[0.1, 0.2],
            ss=0.01,
            sy=0.2,
            unconfined=True,
            source_factors=[2.0, -1.0],
        )
        assert history["accepted_steps"] == 2
        for index, period in enumerate(history["periods"]):
            receipt = model.accepted_water_receipt(head=heads[index], info=period)
            np.testing.assert_array_equal(receipt.z_interfaces, interfaces)
            np.testing.assert_array_equal(receipt.cell_bottom, interfaces[1:])
            np.testing.assert_array_equal(receipt.cell_top, interfaces[:-1])
            previous = head if index == 0 else heads[index - 1]
            physical = np.clip(
                previous - interfaces[1:], 0.0, interfaces[:-1] - interfaces[1:]
            )
            np.testing.assert_allclose(
                receipt.saturated_thickness_start, physical, atol=2e-15
            )
            np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=2e-8)
            np.testing.assert_array_equal(receipt.storage_uptake_rate[fixed != 0], 0.0)


def test_vertical_connections_and_activation(subtests):
    with subtests.test(
        "pass_through_connection_is_recorded_once_and_keeps_its_endpoints"
    ):
        _check_pass_through_connection_is_recorded_once_and_keeps_its_endpoints()
    with subtests.test(
        "npf_dry_activation_and_changed_chd_keep_physical_start_geometry"
    ):
        _check_npf_dry_activation_and_changed_chd_keep_physical_start_geometry()


def _check_pass_through_connection_is_recorded_once_and_keeps_its_endpoints():
    shape = (3, 1, 1)
    interfaces = np.array([3.0, 2.0, 1.0, 0.0])[:, None, None]
    active = np.array([1, 0, 1], dtype=np.int32).reshape(shape)
    passing = np.array([0, 1, 0], dtype=bool).reshape(shape)
    head = np.array([2.8, 0.0, 0.2]).reshape(shape)
    with model_3d(
        shape=shape,
        interfaces=interfaces,
        active=active,
        pass_through=passing,
        bc_mask=active,
        bc_values=head,
        initial_head=head,
    ) as model:
        accepted, info = model.solve(unconfined=True)
        receipt = model.accepted_water_receipt(head=accepted, info=info)
        np.testing.assert_array_equal(receipt.pass_through, passing)
        np.testing.assert_array_equal(receipt.link_from_cell, [0])
        np.testing.assert_array_equal(receipt.link_to_cell, [2])
        np.testing.assert_allclose(receipt.link_rate, [2.6], atol=1e-12)
        np.testing.assert_array_equal(receipt.qz_rate, 0.0)
        np.testing.assert_allclose(
            receipt.injection_rate.ravel(), [2.6, 0.0, 0.0], atol=1e-12
        )
        np.testing.assert_allclose(
            receipt.extraction_rate.ravel(), [0.0, 0.0, 2.6], atol=1e-12
        )
        np.testing.assert_array_equal(receipt.cell_residual_rate, 0.0)


def _check_legacy_unconfined_receipt_preserves_the_selected_storage_law(mode):
    shape = (1, 2, 3)
    initial = np.full(shape, 0.3)
    storage = (
        {"storage_coeff": 0.2} if mode == "confined_volume" else {"sy": 0.2, "ss": 0.1}
    )
    with model_3d(
        shape=shape,
        formulation="legacy",
        initial_head=initial,
        rhs=np.full(shape, 0.01),
    ) as model:
        head, info = model.solve(
            unconfined=True,
            zbot_field=np.zeros(shape),
            ztop_field=np.ones(shape),
            transient=True,
            head_prev=initial,
            dt=1.0,
            unconfined_storage_mode=mode,
            unconfined_min_sat=0.0,
            unconfined_head_tol=1e-10,
            final_head_residual_tol=1e-10,
            **storage,
        )
        assert info["converged"]
        receipt = model.accepted_water_receipt(head=head, info=info)
        if mode == "secant_sy":
            expected = 0.2 * (head - initial) + 0.05 * (head**2 - initial**2)
        elif mode == "phreatic_sy":
            expected = (0.2 + 0.1 * head) * (head - initial)
        else:
            expected = 0.2 * (head - initial)
        np.testing.assert_allclose(receipt.storage_uptake_rate, expected, atol=2e-13)
        np.testing.assert_allclose(receipt.storage_uptake_rate, 0.01, atol=2e-8)
        np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=2e-8)
        np.testing.assert_allclose(receipt.saturated_thickness_start, initial, atol=0.0)
        np.testing.assert_allclose(receipt.saturated_thickness_end, head, atol=0.0)


def test_applied_rates_and_stream_history(subtests):
    with subtests.test("reduced_pump_evt_drain_and_river_use_applied_entry_rates"):
        _check_reduced_pump_evt_drain_and_river_use_applied_entry_rates()
    with subtests.test("sfr_preserves_opposing_reaches_and_channel_capture_metadata"):
        _check_sfr_preserves_opposing_reaches_and_channel_capture_metadata()
    with subtests.test("sfr_history_receipts_keep_each_periods_applied_reach_exchange"):
        _check_sfr_history_receipts_keep_each_periods_applied_reach_exchange()


def _check_reduced_pump_evt_drain_and_river_use_applied_entry_rates():
    cell = (0, 0, 0)
    interfaces = np.array([1.0, 0.0])[:, None, None]
    with model_3d(
        interfaces=interfaces,
        initial_head=np.full((1, 1, 1), 0.5),
        rhs=np.full((1, 1, 1), 0.605),
        ghb_conductance=1.0,
        ghb_head=0.5,
        reducing_wel_entries=[(cell, 1.0, 1.0, 0.0)],
        evt_entries=[(cell, 0.2, 1.0, 1.0, (), (), 1.0)],
        drn_entries=[(cell, 0.1, 0.25)],
        riv_entries=[(cell, 0.2, 0.6, 0.0)],
    ) as model:
        head, info = model.solve(unconfined=True)
        receipt = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_allclose(head, 0.5, atol=1e-8)
        for name, expected in (
            ("reducing_wel", -0.5),
            ("evt", -0.1),
            ("drn", -0.025),
            ("riv", 0.02),
        ):
            entries = receipt.package_entries[name]
            np.testing.assert_allclose(entries.rates, [expected], atol=1e-9)
            assert entries.identifiers == (f"{name}:0",)
        np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=2e-9)


def _check_sfr_preserves_opposing_reaches_and_channel_capture_metadata():
    from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage

    reaches = tuple(
        Reach(
            length=1.0,
            width=1.0,
            bed_top=0.0,
            bed_thickness=0.1,
            bed_k=0.1,
            slope=0.01,
            manning_n=0.03,
            cell=(0, 0, 0),
        )
        for index in range(2)
    )
    network = SFRNetwork(reaches=reaches, connections=())
    package = SFRPackage(
        network=network,
        inflow=np.ones(2),
        lateral=np.zeros(2),
        reach_status=np.array([-1, -1]),
        constant_stage=np.array([0.75, 0.25]),
    )
    with model_3d(
        interfaces=np.array([1.0, 0.0])[:, None, None],
        ghb_conductance=1.0,
        ghb_head=0.5,
        initial_head=np.full((1, 1, 1), 0.5),
        sfr_packages=(package,),
    ) as model:
        head, info = model.solve(unconfined=True)
        receipt = model.accepted_water_receipt(head=head, info=info)
        entries = receipt.package_entries["sfr"]
        np.testing.assert_allclose(
            entries.rates, -info["sfr_results"][0].exchange, atol=0.0
        )
        assert entries.rates[0] > 0.0 and entries.rates[1] < 0.0
        assert receipt.source_components["sfr"].injection_rate.item() > 0.0
        assert receipt.source_components["sfr"].extraction_rate.item() > 0.0
        assert len(set(entries.identifiers)) == 2
        assert entries.metadata[0]["network_id"] == network.fingerprint
        assert entries.metadata[0]["stage"] == pytest.approx(0.75)
        np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=2e-9)


def _check_npf_dry_activation_and_changed_chd_keep_physical_start_geometry():
    shape = (1, 1, 2)
    fixed = np.array([[[1, 0]]], dtype=np.int32)
    initial = np.zeros(shape)
    boundary = np.array([[[0.5, 0.0]]])
    with model_3d(
        shape=shape,
        bc_mask=fixed,
        bc_values=boundary,
        initial_head=initial,
        rhs=np.array([[[0.0, 0.02]]]),
    ) as model:
        head, info = model.solve(
            unconfined=True,
            top_elevation=1.0,
            transient=True,
            head_prev=initial,
            dt=0.1,
            ss=0.01,
            sy=0.2,
        )
        receipt = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_array_equal(receipt.saturated_thickness_start, 0.0)
        np.testing.assert_array_equal(receipt.head_start, initial)
        assert np.all(receipt.saturated_thickness_end > 0.0)
        assert receipt.storage_uptake_rate[0, 0, 0] == 0.0
        np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=2e-8)


def _check_sfr_history_receipts_keep_each_periods_applied_reach_exchange():
    from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage

    reach = Reach(
        length=1.0,
        width=1.0,
        bed_top=0.0,
        bed_thickness=0.1,
        bed_k=0.1,
        slope=0.01,
        manning_n=0.03,
        cell=(0, 0, 0),
    )
    network = SFRNetwork(reaches=(reach,), connections=())
    packages = tuple(
        SFRPackage(
            network=network,
            inflow=np.ones(1),
            lateral=np.zeros(1),
            reach_status=np.array([-1]),
            constant_stage=np.array([stage]),
        )
        for stage in (0.75, 0.25)
    )
    initial = np.full((1, 1, 1), 0.5)
    with model_3d(
        interfaces=np.array([1.0, 0.0])[:, None, None],
        ghb_conductance=1.0,
        ghb_head=0.5,
        initial_head=initial,
        sfr_packages=(packages[0],),
    ) as model:
        heads, history = model.solve_transient_npf(
            unconfined=True,
            head_prev=initial,
            dt=[0.1, 0.1],
            ss=0.01,
            sy=0.2,
            sfr_forcing=[(packages[0],), (packages[1],)],
        )
        assert history["accepted_steps"] == 2
        receipts = [
            model.accepted_water_receipt(head=heads[index], info=period)
            for index, period in enumerate(history["periods"])
        ]
        assert receipts[0].package_entries["sfr"].rates[0] > 0.0
        assert receipts[1].package_entries["sfr"].rates[0] < 0.0
        for index, receipt in enumerate(receipts):
            entries = receipt.package_entries["sfr"]
            np.testing.assert_allclose(
                entries.rates,
                -history["periods"][index]["sfr_results"][0].exchange,
                atol=0.0,
            )
            assert entries.metadata[0]["stage"] == pytest.approx((0.75, 0.25)[index])
            np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=2e-8)
