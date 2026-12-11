"""Actual accepted SFR routing and labelled groundwater/channel endpoints."""

import pytest


def test_actual_transient_sfr_diversion_merge_and_physical_cross_section(tmp_path):
    warp = pytest.importorskip("warp")
    if warp.__version__ != "1.17.0":
        pytest.skip(
            "The pinned native DarcyWarp transient solver requires Warp 1.17.0."
        )
    import DARCY_WARP_PACKAGE as native

    assert callable(getattr(native.WarpDarcySolver3D, "enable_water_receipts", None))
    from examples.run_native_sfr_channels import run

    summary = run(tmp_path, particle_count=512)
    assert summary["receipt_api_version"] == 2
    assert summary["channel_metadata_version"] == 1
    assert summary["accepted_transient_steps"] == 2
    assert summary["connections"] == 6
    assert summary["diversions"] == 1
    assert summary["junction_crossings"] >= 512
    assert summary["merge_marker_final_reaches"] == [4, 4, 4]
    assert summary["merge_marker_final_status"] == [1, 1, 1]
    assert summary["maximum_allocation_residual_m3_per_s"] < 2e-12
    assert summary["numpy_warp_distance_difference_m"] < 2e-12
    assert summary["numpy_warp_reach_ids_equal"]
    assert max(summary["output_subdivision_error_m"].values()) < 2e-12
    assert summary["sfr_external_inflow_first_reach"] == [4.0, 6.0]
    assert summary["actual_connection_rates_changed"]
    assert summary["numerical_channel_storage_nonzero"]
    assert summary["tabular_wetted_area_m2"] != pytest.approx(
        summary["tabular_native_storage_volume_per_length_m2"]
    )
    assert summary["groundwater_to_channel_candidates"]
    assert any(summary["channel_to_groundwater_candidates"])
    assert summary["inactive_reach_is_dry"]
