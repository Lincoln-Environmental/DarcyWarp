# SPDX-License-Identifier: AGPL-3.0-only
"""Regression tests for the independent physical balance checks."""

import math

import numpy as np

from DARCY_WARP_PACKAGE.physics.ghb_3d import (
    _component_anchor_from_labels,
    npf_ghb_component_anchor,
)
from DARCY_WARP_PACKAGE.validation.npf662_metrics import stable_sum


def test_budget_sum_preserves_scaled_fsum():
    for values in (
        np.array([]),
        np.zeros(3),
        np.array([1e30, 1.25, -1e30, -0.5]),
        np.array([1e308, -1e308, 1e308]),
        np.arange(32, dtype=">f8").reshape(4, 8)[:, ::-2],
        np.array([1e-312, 2e-312, -1e-312]),
    ):
        flat = np.asarray(values, dtype=float).ravel()
        scale = float(np.max(np.abs(flat), initial=0.0))
        expected = scale * math.fsum(flat / scale) if scale else 0.0
        assert stable_sum(values=values).hex() == float(expected).hex()
    for bad in (np.inf, -np.inf, np.nan):
        assert math.isnan(stable_sum(values=[0.0, bad]))


def test_current_face_labels_keep_zero_component_and_isolate_dry_faces():
    # The first component has only a GHB. A dry face separates the CHD.
    active = np.array([[[1, 1, 1, 1, 0, 1]]], dtype=bool)
    fixed = np.array([[[0, 0, 0, 1, 0, 0]]], dtype=bool)
    ghb = np.array([[[8.0, 0.0, 3.0, 0.0, 0.0, 2.0]]])
    anchor, labels, weights = npf_ghb_component_anchor(
        conductance=ghb,
        active=active,
        fixed=fixed,
        left=np.arange(3),
        right=np.arange(1, 4),
        face_conductance=[1.0, 0.0, 1.0],
        return_layout=True,
    )
    np.testing.assert_array_equal(weights.ravel(), [0.5, 0.5, 0.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(anchor.ravel(), [4.0, 4.0, 0.0, 0.0, 0.0, 2.0])
    reused = _component_anchor_from_labels(
        conductance=ghb,
        active_grid=active,
        fixed_grid=fixed,
        labels=labels,
        component_count=int(labels.max()) + 1,
    )
    np.testing.assert_array_equal(reused, anchor)
