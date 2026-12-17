# SPDX-License-Identifier: AGPL-3.0-or-later
"""Real Warp CPU checks for immutable confined finite-volume receipts."""

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import WarpDarcySolver, WarpDarcySolver3D

NPF = "mf6_6_6_2_npf"


def model_3d(
    *,
    shape=(1, 1, 1),
    formulation=NPF,
    dx=1.0,
    dy=1.0,
    dz=1.0,
    interfaces=None,
    **inputs,
):
    model = WarpDarcySolver3D(
        nx=shape[2],
        ny=shape[1],
        nz=shape[0],
        dx=dx,
        dy=dy,
        dz=dz,
        device="cpu",
        implementation="fast",
        formulation=formulation,
    )
    fields = {
        "kx_field": np.ones(shape),
        "ky_field": np.ones(shape),
        "kz_field": np.ones(shape),
        "active": np.ones(shape, dtype=np.int32),
        "bc_mask": np.zeros(shape, dtype=np.int32),
        "bc_values": np.zeros(shape),
        "initial_head": np.zeros(shape),
    }
    fields.update(inputs)
    if interfaces is None:
        model.build_from_K_fields(**fields)
    else:
        model.build_from_layers(z_interfaces=interfaces, **fields)
    model.enable_water_receipts()
    return model


def test_three_dimensional_storage_and_interfaces(subtests):
    for formulation in ["legacy", NPF]:
        with subtests.test(
            "3d_steady_and_transient_receipts_follow_the_actual_equation",
            formulation=formulation,
        ):
            _check_3d_steady_and_transient_receipts_follow_the_actual_equation(
                formulation
            )
    with subtests.test("horizontal_layer_interfaces_and_downward_flux_are_retained"):
        _check_horizontal_layer_interfaces_and_downward_flux_are_retained()
    with subtests.test(
        "recording_includes_convertible_geometry_without_changing_the_solver"
    ):
        _check_recording_includes_convertible_geometry_without_changing_the_solver()


def _check_3d_steady_and_transient_receipts_follow_the_actual_equation(formulation):
    shape = (2, 2, 5)
    initial = np.broadcast_to(np.linspace(2.0, 1.0, 5), shape).copy()
    fixed = np.zeros(shape, dtype=np.int32)
    fixed[:, :, 0] = fixed[:, :, -1] = 1
    with model_3d(
        shape=shape,
        formulation=formulation,
        dx=1.0,
        dy=2.0,
        dz=3.0,
        bc_mask=fixed,
        bc_values=initial,
        initial_head=initial,
    ) as model:
        head, info = model.solve()
        receipt = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_allclose(
            receipt.qx_rate[:, :, 1:-1], 1.5, atol=1e-11, rtol=0.0
        )
        np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=1e-11)
        assert receipt.dt is None and receipt.qz_rate.shape == (3, 2, 5)
        model.update_rhs(np.full(shape, 0.01))
        storage = (
            {"storage_coeff": 0.1}
            if formulation == "legacy"
            else {"ss": 0.1, "sy": 0.0}
        )
        next_head, next_info = model.solve(
            transient=True, head_prev=head, dt=0.5, **storage
        )
        transient = model.accepted_water_receipt(head=next_head, info=next_info)
        expected = np.where(fixed == 0, 1.2 * (next_head - head), 0.0)
        np.testing.assert_allclose(
            transient.storage_uptake_rate, expected, atol=2e-15, rtol=1e-13
        )
        np.testing.assert_allclose(transient.cell_residual_rate, 0.0, atol=2e-8)
        assert transient.dt == 0.5
        np.testing.assert_array_equal(
            receipt.qx_rate, model.accepted_water_receipt(head=head, info=info).qx_rate
        )


def test_gross_boundary_entries(subtests):
    with subtests.test(
        "3d_receipt_keeps_gross_sources_at_fixed_heads_and_owns_its_arrays"
    ):
        _check_3d_receipt_keeps_gross_sources_at_fixed_heads_and_owns_its_arrays()
    with subtests.test(
        "2d_transient_and_gross_coincident_wells_are_distinct_from_storage"
    ):
        _check_2d_transient_and_gross_coincident_wells_are_distinct_from_storage()
    with subtests.test("npf_sparse_rivers_preserve_opposing_entry_throughput"):
        _check_npf_sparse_rivers_preserve_opposing_entry_throughput()


def _check_3d_receipt_keeps_gross_sources_at_fixed_heads_and_owns_its_arrays():
    shape = (1, 1, 3)
    fixed = np.array([[[1, 0, 1]]], dtype=np.int32)
    raw = np.array([[[2.0, 0.0, 0.0]]])
    wells = [((0, 0, 0), -1.0), ((0, 0, 2), 1.0)]
    with model_3d(shape=shape, bc_mask=fixed, rhs=raw, wel_entries=wells) as model:
        head, info = model.solve()
        receipt = model.accepted_water_receipt(head=head, info=info)
        assert receipt.injection_rate.sum() == pytest.approx(3.0)
        assert receipt.extraction_rate.sum() == pytest.approx(3.0)
        np.testing.assert_array_equal(
            receipt.source_components["chd"].extraction_rate, [[[1.0, 0.0, 1.0]]]
        )
        with pytest.raises(ValueError):
            receipt.qx_rate[:] = 0.0
        # Even deliberately making a returned copy writable cannot alter history.
        receipt.head_end.setflags(write=True)
        receipt.head_end[:] = 123.0
        model.update_rhs(np.zeros(shape))
        model.update_wel(None)
        preserved = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_array_equal(preserved.head_end, head)
        assert preserved.injection_rate.sum() == pytest.approx(3.0)
        with pytest.raises(ValueError, match="head"):
            model.accepted_water_receipt(head=head + 1.0, info=info)
        with pytest.raises(RuntimeError, match="accepted"):
            model.accepted_water_receipt(head=head, info=dict(info, converged=False))
        with (
            model_3d(shape=shape, bc_mask=fixed) as unrelated,
            pytest.raises(RuntimeError, match="belongs"),
        ):
            unrelated.accepted_water_receipt(head=head, info=info)


def _check_2d_transient_and_gross_coincident_wells_are_distinct_from_storage():
    shape = (2, 5)
    initial = np.broadcast_to(np.linspace(2.0, 1.0, 5), shape).copy()
    fixed = np.zeros(shape, dtype=np.int32)
    fixed[:, 0] = fixed[:, -1] = 1
    with WarpDarcySolver(
        nx=5, ny=2, dx=2.0, device="cpu", solver_type="kcycle"
    ) as model:
        model.build_from_fields(
            T_field=np.full(shape, 3.0),
            R_field=0.0,
            active=np.ones(shape, dtype=np.int32),
            bc_mask=fixed,
            bc_values=initial,
            wel_entries=[((0, 2), 0.4), ((0, 2), -0.4)],
        )
        model.enable_water_receipts()
        head, info = model.solve(initial_head=initial, rel_tol=1e-11, abs_tol_min=1e-11)
        receipt = model.accepted_water_receipt(head=head, info=info)
        assert (
            receipt.dimension == 2
            and receipt.z_interfaces is None
            and receipt.qz_rate is None
        )
        np.testing.assert_allclose(receipt.qx_rate[:, 1:-1], 0.75, atol=1e-10)
        assert receipt.source_components["wel"].injection_rate.sum() == pytest.approx(
            0.4
        )
        assert receipt.source_components["wel"].extraction_rate.sum() == pytest.approx(
            0.4
        )
        model.update_R_in_place(0.01)
        changed, changed_info = model.solve(
            initial_head=head,
            transient=True,
            storage_coeff=0.2,
            head_prev=head,
            dt=0.5,
            rel_tol=1e-11,
            abs_tol_min=1e-11,
        )
        transient = model.accepted_water_receipt(head=changed, info=changed_info)
        expected = np.where(fixed == 0, 1.6 * (changed - head), 0.0)
        np.testing.assert_allclose(transient.storage_uptake_rate, expected, atol=2e-15)
        np.testing.assert_allclose(transient.cell_residual_rate, 0.0, atol=1e-8)


def test_accepted_and_rejected_histories(subtests):
    with subtests.test(
        "npf_history_records_scheduled_sources_before_restoring_the_model"
    ):
        _check_npf_history_records_scheduled_sources_before_restoring_the_model()
    with subtests.test("rejected_history_candidate_does_not_get_a_water_receipt"):
        _check_rejected_history_candidate_does_not_get_a_water_receipt()


def _check_npf_history_records_scheduled_sources_before_restoring_the_model():
    with model_3d(
        dx=2.0,
        dy=3.0,
        dz=4.0,
        rhs=np.ones((1, 1, 1)),
        R_field=0.5,
        wel_entries=[((0, 0, 0), -4.0)],
    ) as model:
        heads, info = model.solve_transient_npf(
            head_prev=np.zeros((1, 1, 1)),
            dt=[1.0, 2.0, 0.5],
            ss=0.125,
            sy=0.0,
            source_factors=[2.0, 0.0, -1.0],
            recharge_rates=[0.5, -0.5, 1.0],
            wel_rates=[[((0, 0, 0), -2.0)], [((0, 0, 0), 6.0)], None],
        )
        assert info["accepted_steps"] == 3
        np.testing.assert_allclose(
            heads.ravel(), [1.0, 3.0, 3.0 + 2.5 / 3.0], atol=1e-8
        )
        for index, (incoming, outgoing) in enumerate(
            ((5.0, 2.0), (6.0, 3.0), (6.0, 1.0))
        ):
            receipt = model.accepted_water_receipt(
                head=heads[index], info=info["periods"][index]
            )
            assert receipt.injection_rate.sum() == pytest.approx(incoming)
            assert receipt.extraction_rate.sum() == pytest.approx(outgoing)
            np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=2e-8)
        assert model.wel_budget()["net"] == -4.0


def _check_npf_sparse_rivers_preserve_opposing_entry_throughput():
    with model_3d(
        riv_entries=[((0, 0, 0), 1.0, 4.0, -2.0), ((0, 0, 0), 1.0, 0.0, -2.0)]
    ) as model:
        head, info = model.solve()
        receipt = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_allclose(head, 2.0, atol=1e-8)
        np.testing.assert_allclose(
            receipt.source_components["riv"].injection_rate, 2.0, atol=1e-8
        )
        np.testing.assert_allclose(
            receipt.source_components["riv"].extraction_rate, 2.0, atol=1e-8
        )
        np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=2e-8)


def _check_horizontal_layer_interfaces_and_downward_flux_are_retained():
    interfaces = np.array([10.0, 8.0, 4.0, 0.0])[:, None, None]
    fixed = np.array([1, 0, 1])[:, None, None]
    expected = np.array([3.0, 15.0 / 7.0, 1.0])[:, None, None]
    with model_3d(
        shape=(3, 1, 1),
        interfaces=interfaces,
        bc_mask=fixed,
        bc_values=expected,
        initial_head=expected,
    ) as model:
        head, info = model.solve()
        receipt = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_array_equal(receipt.z_interfaces, interfaces)
        np.testing.assert_allclose(receipt.qz_rate[1:-1], 2.0 / 7.0, atol=1e-10)
        np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=1e-10)


def _check_recording_includes_convertible_geometry_without_changing_the_solver():
    with model_3d(ghb_conductance=1.0, ghb_head=0.5) as model:
        head, info = model.solve(unconfined=True, top_elevation=1.0)
        receipt = model.accepted_water_receipt(head=head, info=info)
        assert receipt.api_version == 2
        np.testing.assert_allclose(receipt.saturated_thickness_end, 0.5, atol=1e-9)
        np.testing.assert_array_equal(receipt.cell_type, 1)


def _check_rejected_history_candidate_does_not_get_a_water_receipt():
    with model_3d(rhs=np.ones((1, 1, 1))) as model:
        heads, info = model.solve_transient_npf(
            head_prev=np.zeros((1, 1, 1)),
            dt=[1.0, 1.0],
            ss=1.0,
            sy=0.0,
            source_factors=[0.0, 1.0],
            max_outer=0,
        )
        assert not info["converged"]
        assert info["accepted_steps"] == 1
        assert len(info["periods"]) == 2
        accepted = model.accepted_water_receipt(head=heads[0], info=info["periods"][0])
        np.testing.assert_array_equal(accepted.storage_uptake_rate, 0.0)
        assert "water_receipt_id" not in info["periods"][1]
        with pytest.raises(RuntimeError, match="accepted"):
            model.accepted_water_receipt(head=heads[1], info=info["periods"][1])
