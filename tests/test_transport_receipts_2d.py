# SPDX-License-Identifier: AGPL-3.0-or-later
"""Accepted nonlinear 2D geometry, package flows and chronological histories."""

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import WarpDarcySolver


def _model(*, shape=(4, 5), initial=5.0, recharge=0.0, fixed=False, **boundaries):
    head = np.full(shape, initial)
    model = WarpDarcySolver(
        nx=shape[1],
        ny=shape[0],
        dx=2.0,
        device="cpu",
        solver_type="kcycle",
        use_riv="riv_mask" in boundaries,
    )
    model.build_from_fields(
        T_field=np.full(shape, max(initial, 0.1)),
        R_field=recharge,
        active=np.ones(shape, dtype=np.int32),
        bc_mask=np.full(shape, int(fixed), dtype=np.int32),
        bc_values=head,
        **boundaries,
    )
    model.enable_water_receipts()
    return model, head


def _options(head):
    return {
        "formulation": "unconfined",
        "solver": "unconfined_semismooth_newton_kcycle",
        "initial_head": head,
        "K_field": np.ones(head.shape),
        "zbot_field": np.zeros(head.shape),
        "ztop_field": np.full(head.shape, 10.0),
    }


def test_mobile_geometry_and_transmissivity(subtests):
    with subtests.test(
        "newton_receipt_has_physical_geometry_exact_storage_and_owned_river_exchange"
    ):
        _check_newton_receipt_has_physical_geometry_exact_storage_and_owned_river_exchange()
    with subtests.test(
        "dry_geometry_does_not_use_positive_flow_regularisation_as_mobile_water"
    ):
        _check_dry_geometry_does_not_use_positive_flow_regularisation_as_mobile_water()
    with subtests.test(
        "unconfined_receipt_uses_accepted_transmissivity_for_face_transfers"
    ):
        _check_unconfined_receipt_uses_accepted_transmissivity_for_face_transfers()


def _check_newton_receipt_has_physical_geometry_exact_storage_and_owned_river_exchange():
    shape = (4, 5)
    boundaries = {
        "riv_mask": np.ones(shape, dtype=np.int32),
        "riv_stage": np.full(shape, 5.5),
        "riv_rbot": np.full(shape, 4.5),
        "riv_cond": np.full(shape, 0.4),
    }
    model, initial = _model(recharge=0.305, **boundaries)
    with model:
        head, info = model.solve(
            **_options(initial),
            transient=True,
            dt=1.0,
            head_prev=initial,
            sy=0.2,
            ss=0.01,
        )
        assert info["converged"]
        receipt = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_allclose(head, 6.0, atol=2e-8)
        np.testing.assert_array_equal(receipt.saturated_thickness_start, initial)
        np.testing.assert_allclose(receipt.saturated_thickness_end, 6.0, atol=2e-8)
        np.testing.assert_allclose(receipt.storage_uptake_rate, 1.02, atol=2e-8)
        np.testing.assert_allclose(
            receipt.source_components["riv"].extraction_rate, 0.2, atol=2e-8
        )
        np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=2e-8)
        model.update_R_in_place(0.0)
        model.update_riv_boundary_2d(
            mask=np.ones(shape), stage=9.0, bottom=4.5, conductance=2.0
        )
        retained = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_array_equal(retained.extraction_rate, receipt.extraction_rate)
        assert not retained.saturated_thickness_end.flags.writeable


def _check_dry_geometry_does_not_use_positive_flow_regularisation_as_mobile_water():
    model, initial = _model(initial=-1.0, fixed=True)
    with model:
        options = _options(initial)
        options.pop("ztop_field")
        head, info = model.solve(**options, min_saturated_thickness=0.25)
        assert info["converged"]
        receipt = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_array_equal(receipt.saturated_thickness_end, 0.0)
        np.testing.assert_array_equal(receipt.hydraulic_thickness_end, 0.25)
        assert receipt.cell_top is None


def _check_unconfined_receipt_uses_accepted_transmissivity_for_face_transfers():
    shape = (4, 5)
    expected = np.broadcast_to(np.linspace(4.0, 2.0, shape[1]), shape).copy()
    fixed = np.zeros(shape, dtype=np.int32)
    fixed[:, 0] = fixed[:, -1] = 1
    model, _initial = _model(initial=4.0)
    with model:
        model.build_from_fields(
            T_field=np.full(shape, 7.0),
            R_field=0.0,
            active=np.ones(shape, dtype=np.int32),
            bc_mask=fixed,
            bc_values=expected,
        )
        options = _options(expected)
        options["K_field"] = 2.0 / expected
        head, info = model.solve(
            **options,
            newton_residual_rms_tolerance=1e-11,
            newton_head_equivalent_rms_tolerance=1e-11,
        )
        assert info["converged"]
        receipt = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_allclose(head, expected, atol=1e-9)
        np.testing.assert_allclose(receipt.qx_rate[:, 1:-1], 1.0, atol=1e-9)
        np.testing.assert_allclose(receipt.qy_rate, 0.0, atol=1e-9)
        np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=1e-9)


def test_substep_storage_and_rollback(subtests):
    for storage_reference in ["current_picard", "previous_period"]:
        with subtests.test(
            "picard_receipt_retains_its_selected_storage_equation",
            storage_reference=storage_reference,
        ):
            _check_picard_receipt_retains_its_selected_storage_equation(
                storage_reference
            )
    for mode in ["picard", "adaptive_picard", "newton", "fas"]:
        with subtests.test(
            "history_receipts_follow_accepted_substeps_and_scheduled_sources", mode=mode
        ):
            _check_history_receipts_follow_accepted_substeps_and_scheduled_sources(mode)
    for device_history in [False, True]:
        with subtests.test(
            "rejected_picard_period_has_no_particle_receipt",
            device_history=device_history,
        ):
            _check_rejected_picard_period_has_no_particle_receipt(device_history)


def _check_picard_receipt_retains_its_selected_storage_equation(storage_reference):
    model, initial = _model(recharge=0.025)
    with model:
        options = _options(initial)
        options["solver"] = "unconfined_picard_kcycle"
        head, info = model.solve(
            **options,
            transient=True,
            head_prev=initial,
            dt=1.0,
            sy=0.2,
            ss=0.01,
            storage_reference=storage_reference,
            unconfined_storage_mode_2d="mf6_convertible_secant_sy",
            unconfined_head_tol=1e-10,
            unconfined_relax=1.0,
            omega=1.0,
            omega_max=1.0,
        )
        assert info["converged"]
        receipt = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_allclose(receipt.storage_uptake_rate, 0.1, atol=1e-8)
        np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=1e-8)
        if storage_reference == "previous_period":
            np.testing.assert_allclose(head, 5.1, atol=1e-8)
        else:
            assert np.all(head < 5.1)


def _check_history_receipts_follow_accepted_substeps_and_scheduled_sources(mode):
    model, initial = _model(initial=4.0)
    with model:
        controls = {
            "unconfined_head_tol": 1e-10,
            "strict_head_residual_tol": 1e-10,
            "unconfined_relax": 1.0,
            "omega": 1.0,
            "omega_max": 1.0,
        }
        backend = "unconfined_picard_kcycle"
        if mode == "adaptive_picard":
            controls.update(
                use_device_transient_fast_path=True,
                transient_face_operator_enabled=True,
                adaptive_dt_enabled=True,
                adaptive_dt_strict_max_outer=1,
                adaptive_dt_min_fraction=0.25,
                adaptive_dt_max_growth_steps=0,
                adaptive_dt_extension_enabled=False,
            )
        elif mode in ("newton", "fas"):
            backend = (
                "unconfined_semismooth_newton_kcycle"
                if mode == "newton"
                else "unconfined_fas"
            )
            controls["experimental_max_dt"] = 0.5
            if mode == "fas":
                controls.update(
                    fas_residual_rms_tolerance=1e-11,
                    fas_head_equivalent_rms_tolerance=1e-11,
                )
        heads, info = model.solve_transient_2d_unconfined(
            solver=backend,
            initial_head=initial,
            recharge_rates=[0.02, -0.01],
            k_field=np.ones(initial.shape),
            zbot_field=np.zeros(initial.shape),
            ztop_field=np.full(initial.shape, 10.0),
            sy=0.2,
            ss=0.0,
            dt=2.0,
            active=np.ones(initial.shape, dtype=np.int32),
            bc_mask=np.zeros(initial.shape, dtype=np.int32),
            bc_values=initial,
            solve_controls=controls,
        )
        steps = info["water_receipt_steps"]
        assert len(steps) > 2 if mode != "picard" else len(steps) == 2
        previous = initial
        elapsed = 0.0
        for step in steps:
            assert step["start_time"] == pytest.approx(elapsed)
            receipt = model.accepted_water_receipt(head=step["head"], info=step)
            np.testing.assert_array_equal(receipt.head_start, previous)
            rate = 0.02 if elapsed < 2.0 - 1e-10 else -0.01
            np.testing.assert_allclose(
                receipt.storage_uptake_rate, 4.0 * rate, atol=1e-8
            )
            np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=1e-8)
            previous = step["head"]
            elapsed = step["end_time"]
        assert elapsed == pytest.approx(4.0)
        np.testing.assert_allclose(heads[-1], 4.1, atol=2e-8)


def test_prescribed_and_stream_exchange(subtests):
    for unconfined in [False, True]:
        with subtests.test(
            "changing_prescribed_head_retains_previous_physical_geometry",
            unconfined=unconfined,
        ):
            _check_changing_prescribed_head_retains_previous_physical_geometry(
                unconfined
            )
    with subtests.test(
        "sfr_receipt_retains_opposed_reaches_in_the_same_groundwater_cell"
    ):
        _check_sfr_receipt_retains_opposed_reaches_in_the_same_groundwater_cell()


def _check_changing_prescribed_head_retains_previous_physical_geometry(unconfined):
    model, initial = _model(initial=4.0, fixed=True)
    with model:
        changed = np.full(initial.shape, 6.0)
        model.update_bc_in_place(changed)
        if unconfined:
            head, info = model.solve(
                **_options(initial),
                transient=True,
                head_prev=initial,
                dt=2.0,
                sy=0.2,
                ss=0.01,
            )
        else:
            head, info = model.solve(
                formulation="confined",
                initial_head=initial,
                transient=True,
                head_prev=initial,
                dt=2.0,
                storage_coeff=0.2,
            )
        assert info["converged"]
        receipt = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_array_equal(receipt.head_start, initial)
        if unconfined:
            np.testing.assert_array_equal(receipt.saturated_thickness_start, initial)
            np.testing.assert_array_equal(receipt.saturated_thickness_end, changed)
        np.testing.assert_array_equal(receipt.storage_uptake_rate, 0.0)


def _check_rejected_picard_period_has_no_particle_receipt(device_history):
    model, initial = _model(initial=4.0)
    with model:
        heads, info = model.solve_transient_2d_unconfined(
            solver="unconfined_picard_kcycle",
            initial_head=initial,
            recharge_rates=[0.0, 0.2],
            k_field=np.ones(initial.shape),
            zbot_field=np.zeros(initial.shape),
            ztop_field=np.full(initial.shape, 10.0),
            sy=0.2,
            ss=0.1,
            dt=2.0,
            active=np.ones(initial.shape, dtype=np.int32),
            bc_mask=np.zeros(initial.shape, dtype=np.int32),
            bc_values=initial,
            solve_controls={
                "use_device_transient_fast_path": device_history,
                "unconfined_max_picard_iter": 1,
                "unconfined_head_tol": 1e-12,
                "strict_head_residual_tol": 1e-12,
                "unconfined_relax": 1.0,
                "omega": 1.0,
                "omega_max": 1.0,
                "allow_unaccepted_transient_period": True,
            },
        )
        assert info["period_infos"][0]["converged"]
        assert not info["period_infos"][1]["converged"]
        assert len(info["water_receipt_steps"]) == 1
        accepted = info["water_receipt_steps"][0]
        receipt = model.accepted_water_receipt(head=accepted["head"], info=accepted)
        np.testing.assert_allclose(receipt.storage_uptake_rate, 0.0, atol=1e-13)
        assert "water_receipt_id" not in info["period_infos"][1]
        with pytest.raises(RuntimeError, match="accepted"):
            model.accepted_water_receipt(head=heads[1], info=info["period_infos"][1])


def _check_sfr_receipt_retains_opposed_reaches_in_the_same_groundwater_cell():
    from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage

    reaches = [
        Reach(
            length=1.0,
            width=1.0,
            bed_top=0.0,
            bed_thickness=1.0,
            bed_k=1.0,
            slope=0.01,
            manning_n=0.03,
            cell=(0, 1, 2),
        )
        for unused in range(2)
    ]
    package = SFRPackage(
        network=SFRNetwork(reaches, []),
        inflow=np.array([100.0, 100.0]),
        lateral=np.zeros(2),
        reach_status=np.array([-1, -1]),
        constant_stage=np.array([6.0, 4.0]),
    )
    model, initial = _model()
    with model:
        model.update_sfr_packages(packages=[package])
        head, info = model.solve(**_options(initial))
        assert info["converged"]
        receipt = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_allclose(
            receipt.package_entries["sfr"].rates, [1.0, -1.0], atol=2e-8
        )
        assert receipt.source_components["sfr"].injection_rate.sum() == pytest.approx(
            1.0, abs=2e-8
        )
        assert receipt.source_components["sfr"].extraction_rate.sum() == pytest.approx(
            1.0, abs=2e-8
        )
        np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=2e-8)
        model.update_sfr_packages(packages=[])
        retained = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_array_equal(
            retained.package_entries["sfr"].rates, receipt.package_entries["sfr"].rates
        )
