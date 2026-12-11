# SPDX-License-Identifier: AGPL-3.0-or-later
"""Frozen actual SFR edge allocations, section area and surface source metadata."""

import numpy as np
import pytest
from test_transport_receipts import model_3d

from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage


def test_sfr_channel_metadata_preserves_actual_diversion_surface_and_tabular_area():
    reaches = tuple(
        Reach(
            length=2.0,
            width=2.0,
            bed_top=0.0,
            bed_thickness=0.1,
            bed_k=0.0,
            slope=0.01,
            manning_n=0.03,
            cross_section=(
                (0.0, 1.0, 1.0),
                (1.0, 0.0, 1.0),
                (2.0, 1.0, 1.0),
            )
            if index == 2
            else (),
        )
        for index in range(4)
    )
    network = SFRNetwork(
        reaches,
        [(0, 1, 1.0)],
        diversions=[(0, 2, "FRACTION")],
    )
    package = SFRPackage(
        network=network,
        inflow=np.array([4.0, 0.0, 0.0, 9.0]),
        lateral=np.array([0.0, 0.3, -0.1, 0.0]),
        rainfall=np.array([0.2, 0.0, 0.0, 0.0]),
        evaporation=np.array([0.0, 0.01, 0.0, 0.0]),
        diversion_values=np.array([0.25]),
        reach_status=np.array([-1, -1, -1, 0]),
        constant_stage=np.array([0.5, 0.5, 0.5, 0.0]),
    )
    with model_3d(
        interfaces=np.array([1.0, 0.0])[:, None, None],
        initial_head=np.full((1, 1, 1), 0.5),
        ghb_conductance=1.0,
        ghb_head=0.5,
        sfr_packages=(package,),
    ) as model:
        head, info = model.solve(unconfined=True)
        assert info["converged"]
        receipt = model.accepted_water_receipt(head=head, info=info)
        entries = receipt.package_entries["sfr"]
        result = info["sfr_results"][0]
        for reach, metadata in enumerate(entries.metadata):
            assert metadata["channel_tracking_metadata_version"] == 1
            outgoing = np.asarray(metadata["connection_indices"], dtype=np.int64)
            np.testing.assert_array_equal(
                metadata["connection_rates"], result.connection_flows[outgoing]
            )
            assert metadata["rainfall_rate"] == result.rainfall[reach]
            assert metadata["runoff_rate"] == result.runoff[reach]
            assert metadata["evaporation_rate"] == result.evaporation[reach]
            incoming = np.sum(
                result.connection_flows[network.connection_targets == reach]
            )
            assert metadata["upstream_rate"] == pytest.approx(
                incoming + metadata["external_inflow_rate"]
            )
            assert metadata["downstream_rate"] == pytest.approx(
                sum(metadata["connection_rates"]) + metadata["outlet_rate"]
            )
        assert entries.metadata[0]["connection_kinds"] == (
            "ordinary",
            "diversion:fraction",
        )
        np.testing.assert_allclose(
            entries.metadata[0]["connection_rates"], [3.15, 1.05], atol=1e-15
        )
        triangle = entries.metadata[2]
        assert triangle["wetted_area"] == pytest.approx(0.25)
        assert triangle["storage_volume"] / triangle["length"] == pytest.approx(0.5)
        assert entries.metadata[3]["reach_status"] == 0
        assert entries.metadata[3]["external_inflow_rate"] == 0.0
        assert entries.metadata[3]["wetted_area"] == 0.0
        with pytest.raises(TypeError):
            entries.metadata[0]["connection_rates"] = (9.0, 9.0)
        expected_connections = entries.metadata[0]["connection_rates"]
        result.connection_flows[:] = 999.0
        retained = model.accepted_water_receipt(head=head, info=info)
        assert (
            retained.package_entries["sfr"].metadata[0]["connection_rates"]
            == expected_connections
        )
