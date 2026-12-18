# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare 2D storage with a known signed MF6 volumetric budget."""

import hashlib
import json

import numpy as np

from working_tests.run_transient_unconfined_replay_analysis import (
    compare_storage_budgets,
)


def test_storage_sign_and_plan_area(tmp_path):
    # A fall of 1 m releases 0.25 m of storage over 2 days. The first
    # 10 m by 10 m cell therefore supplies 12.5 m3/day. The second is CHD.
    reference = tmp_path / "mf6_storage_budget_terms.npz"
    values = np.array([[[12.5, 0.0]], [[-12.5, 0.0]], [[0.0, 0.0]]])
    np.savez(reference, storage_total_per_period=values)
    artifact = {
        "native_output_sha256": json.dumps(
            {reference.name: hashlib.sha256(reference.read_bytes()).hexdigest()}
        ),
        "active": [[1, 1]],
        "bc_mask": [[0, 1]],
        "top": [[10.0, 10.0]],
        "dx": 10.0,
    }

    def run(sign):
        old = np.array([[[5.0, 1.0]], [[4.0, 2.0]], [[5.0, 3.0]]])
        new = np.array([[[4.0, 2.0]], [[5.0, 3.0]], [[5.0, 4.0]]])
        terms = sign * 0.25 * (new - old) / 2.0
        np.savez(
            tmp_path / "warp_storage_budget_terms.npz",
            heads_old_per_period=old,
            heads_new_per_period=new,
            storage_terms_per_period=terms,
            sy_storage_terms_per_period=0.75 * terms,
            ss_storage_terms_per_period=0.25 * terms,
        )
        return compare_storage_budgets(
            artifact=artifact, artifact_path=tmp_path / "heads.npz", workspace=tmp_path
        )

    result = run(1)
    assert result["storage_relative_l2"] == 0
    assert result["rows"][-1]["storage_relative_l2"] is None
    assert result["worst_period_storage_max_abs"] == 0
    assert result["worst_cells"][0]["warp_sy_storage"] == 9.375
    assert result["worst_cells"][0]["warp_ss_storage"] == 3.125
    # A sign error must remain observable even if reversing it would fit.
    assert run(-1)["storage_relative_l2"] == 2
