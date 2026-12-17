# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared head-dependent boundary rows for DIS and locally refined flow."""

import numpy as np
import warp as wp


@wp.func
def boundary_rate(b: wp.vec4d, h: wp.float64) -> wp.vec2d:
    # (conductance, stage, lower cutoff, code). A negative code encodes
    # the extinction depth. The second return value is -dQ/dh.
    zero = wp.float64(0.0)
    if b[3] != zero and h <= b[2]:
        return wp.vec2d(b[0] * (b[1] - b[2]), zero)
    if b[3] < zero and h >= b[2] - b[3]:
        return wp.vec2d(b[0] * b[3], zero)
    return wp.vec2d(b[0] * (b[1] - h), b[0])


def boundary_rows(ghb, rivers, drains, evt):
    g, gc, stage = ghb
    r, rc, river, bed = rivers
    d, dc, elev = drains
    e, rate, surface, depth = evt
    extinction = surface - depth
    rows = np.r_[g, r, d, e]
    values = np.column_stack(
        (
            np.r_[gc, rc, dc, rate / depth],
            np.r_[stage, river, elev, extinction],
            np.r_[np.zeros(len(g)), bed, elev, extinction],
            np.r_[np.zeros(len(g)), np.ones(len(r) + len(d)), -depth],
        )
    )
    return rows, values


def indexed_entries(entries, shape, width):
    cells = np.array([np.ravel_multi_index(t[0], shape) for t in entries], dtype=int)
    values = np.asarray([t[1:] for t in entries], float).reshape(-1, width)
    return cells, *values.T
