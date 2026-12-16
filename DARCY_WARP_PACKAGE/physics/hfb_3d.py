# SPDX-License-Identifier: AGPL-3.0-or-later
"""Structured DIS barriers from MF6 6.6.2 ``gwf-hfb.f90:condsat_modify`` (CC0-1.0)."""

import numpy as np

from DARCY_WARP_PACKAGE.physics.drn_riv_3d import _entry_cell_index


def validate_hfb_entries(*, entries, active):
    """Own the ordered HFB inputs and check adjacency and active endpoints.

    :param entries: ``(cell1, cell2, hydraulic_characteristic)`` records.
    :param active: Structured active-cell array.
    :return: Canonically oriented records in the supplied order, or None.
    :raises ValueError: If either endpoint or the hydraulic characteristic is invalid.
    """
    if entries is None:
        return None
    mask = np.asarray(active, dtype=bool)
    validated = []
    for first, second, value in entries:
        left, right = sorted((_entry_cell_index(first, mask.shape), _entry_cell_index(second, mask.shape)))
        if left[0] != right[0] or abs(right[1] - left[1]) + abs(right[2] - left[2]) != 1:
            raise ValueError('HFB requires horizontally adjacent cells in one layer')
        if not mask[left] or not mask[right]:
            raise ValueError('HFB endpoints must both be active')
        characteristic = float(value)
        if not np.isfinite(characteristic):
            raise ValueError('HFB hydraulic characteristic must be finite')
        validated.append((left, right, characteristic))
    return tuple(validated) or None


def modify_saturated_faces(*, faces, entries, thickness, dx, dy):
    """Apply barriers to the saturated face operator before NPF wetting.

    :param faces: Reciprocal base conductances in x+, x-, y+, y-, z+, z- order.
    :param entries: Validated HFB records in cell order.
    :param thickness: Full geometric cell thicknesses.
    :param dx: Structured column spacing.
    :param dy: Structured row spacing.
    :return: Base face arrays with owned copies for changed orientations.
    :raises ValueError: If the adjusted conductance is unrepresentable.
    """
    if entries is None:
        return faces
    result = list(faces)
    copied = set()
    for left, right, characteristic in entries:
        y_face = left[1] != right[1]
        direction = 2 if y_face else 0
        width = dx if y_face else dy
        if np.ndim(width):
            width = width[left[2] if y_face else left[1]]
        if direction not in copied:
            result[direction] = faces[direction].copy()
            result[direction + 1] = faces[direction + 1].copy()
            copied.add(direction)
        base = np.longdouble(result[direction][left])
        if characteristic > 0. and base > 0.:
            height = (np.longdouble(thickness[left]) + thickness[right]) * 0.5
            barrier = np.longdouble(characteristic) * width * height
            coefficient = float(1. / (1. / base + 1. / barrier))
        else:
            coefficient = float(-characteristic * base) if characteristic <= 0. else 0.
        if not np.isfinite(coefficient):
            raise ValueError('HFB-adjusted conductance is not representable')
        result[direction][left] = coefficient
        result[direction + 1][right] = coefficient
    return tuple(result)


def audit_barrier_faces(*, entries, thickness, axis, left, right, width, coefficients):
    """Independently apply archived HFB resistance to ordered reference faces.

    :param entries: Validated HFB records.
    :param thickness: Grid of full layer thicknesses.
    :param axis: Array coordinate axis of the ordered face list.
    :param left: Flat owner indices in sorted order.
    :param right: Flat neighbour index aligned to each owner.
    :param width: Physical horizontal width perpendicular to the connection.
    :param coefficients: Reference unmodified saturated conductances.
    :return: Conductances including the barriers on this axis.
    :raises ValueError: If a barrier has no corresponding reference face.
    """
    if entries is None or axis == 0:
        return coefficients
    for cell, neighbour, characteristic in entries:
        if cell[axis] == neighbour[axis]:
            continue
        first, second = np.ravel_multi_index((np.asarray((cell, neighbour)).T), thickness.shape)
        index = np.searchsorted(left, first)
        if index >= len(left) or left[index] != first or right[index] != second:
            raise ValueError('HFB face missing from the independent reference geometry')
        base = np.longdouble(coefficients[index])
        if characteristic > 0.:
            height = np.mean([thickness[cell], thickness[neighbour]], dtype=np.longdouble)
            wall = np.longdouble(characteristic) * (width[index] if np.ndim(width) else width) * height
            coefficients[index] = float(base * wall / (base + wall))
        else:
            coefficients[index] = float(abs(characteristic) * base)
    return coefficients
