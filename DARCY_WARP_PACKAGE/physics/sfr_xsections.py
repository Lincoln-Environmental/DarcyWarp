# SPDX-License-Identifier: AGPL-3.0-or-later
"""MF6 6.6.2 SfrCrossSectionUtils geometry and conveyance in FP64."""

import warp as wp


@wp.struct
class ReachHydraulics:
    """Reach geometry with a view into packed MF6 cross-section stations."""

    width: wp.float64
    top: wp.float64
    thickness: wp.float64
    bed_factor: wp.float64
    manning: wp.float64
    points: wp.array(dtype=wp.vec3d)
    first: int
    last: int


@wp.struct
class PackedSections:
    """CSR indexing of variable-length cross-section tables by reach."""

    offsets: wp.array(dtype=wp.int32)
    points: wp.array(dtype=wp.vec3d)


@wp.func
def wide_manning_power(value: wp.float64, exponent: wp.float64) -> wp.float64:
    """Evaluate the wide-channel Manning power entirely in FP64.

    :param value: Nonnegative depth or normalized discharge.
    :param exponent: Positive native Manning exponent.
    :return: Powered value, with zero retained for a dry reach.
    """
    if value == wp.float64(0.0):
        return value
    # The input domain only needs the positive-base branch of libdevice pow.
    return wp.exp(exponent * wp.log(value))


@wp.func
def section_terms(depth: wp.float64, reach: ReachHydraulics, include_conveyance: bool = False) -> wp.vec4d:
    """Evaluate the native wetted area, perimeter, width and conveyance.

    :param depth: Water depth relative to the bottom of the cross section.
    :param reach: Hydraulic geometry and optional station intervals.
    :param include_conveyance: Also calculate the unsmoothed Manning discharge.
    :return: Area, perimeter, top width and discharge, with zero for unrequested discharge.
    """
    zero = wp.float64(0.0)
    two_thirds = wp.float64(2.0) / wp.float64(3.0)
    if reach.last - reach.first < 2:
        wetted = wp.max(depth, zero)
        width = wp.float64(reach.width)
        discharge = zero
        if include_conveyance:
            discharge = wp.float64(reach.manning) * width * wide_manning_power(wetted, wp.float64(1.0) + two_thirds)
        return wp.vec4d(width * wetted, width, width, discharge)

    area = wp.float64(0.0)
    perimeter = wp.float64(0.0)
    width = wp.float64(0.0)
    conveyance = wp.float64(0.0)
    for index in range(reach.first, reach.last - 1):
        left = reach.points[index]
        right = reach.points[index + 1]
        bottom = wp.min(left[1], right[1])
        top = wp.max(left[1], right[1])
        wet_length = right[0] - left[0]
        if depth <= bottom:
            wet_length = zero
        elif depth < top:
            wet_length *= (depth - bottom) / (top - bottom)
        submerged = wp.max(wp.min(depth, top) - bottom, zero)
        face = wp.sqrt(wet_length * wet_length + submerged * submerged)
        # Perimeter of a sloping or horizontal segment includes adjacent walls.
        if index > reach.first:
            previous = reach.points[index - 1]
            if previous[0] == left[0] and previous[1] > left[1]:
                face += wp.min(depth, previous[1]) - left[1]
        if index < reach.last - 2:
            next_point = reach.points[index + 2]
            if next_point[0] == right[0] and next_point[1] > right[1]:
                face += wp.min(depth, next_point[1]) - right[1]
        slice_area = wet_length * (wp.max(depth - top, zero) + wp.float64(0.5) * submerged)
        area += slice_area
        perimeter += face
        width += wet_length
        if include_conveyance and face > zero and slice_area > zero:
            conveyance += slice_area * (slice_area / face) ** two_thirds / left[2]
    discharge = wp.float64(0.0)
    if include_conveyance and perimeter > zero:
        discharge = reach.manning * conveyance
    return wp.vec4d(area, perimeter, width, discharge)
