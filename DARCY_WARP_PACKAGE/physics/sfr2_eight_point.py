# SPDX-License-Identifier: AGPL-3.0-or-later
"""USGS MODFLOW-NWT 1.3.0 SFR2 eight-point infiltration compartments.

CHANNELAREA and the ICALC=2 branch of CALC_UNSAT_INFIL in gwf2sfr7_NWT.f
are from MODFLOW-ORG/mfnwt commit d21872ae899b2401680a7213211f774443521853.
"""

from dataclasses import dataclass

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.physics.sfr2_wave_routing import SFR2WaveState, route_wave_columns


_CROSS_SECTION_POINTS = 8


@wp.kernel(enable_backward=False)
def _channel_perimeters(x: wp.array2d(dtype=wp.float32), elevation: wp.array2d(dtype=wp.float32),
                        compartments: int, widths: wp.array2d(dtype=wp.float64)):
    reach = wp.tid()
    low = elevation[reach, 0]
    high = low
    for j in range(1, _CROSS_SECTION_POINTS):
        low = wp.min(low, elevation[reach, j])
        high = wp.max(high, elevation[reach, j])
    increment = (high - low) / wp.float32(compartments)
    previous = wp.float32(0.)
    for slot in range(compartments):
        stage = wp.float32(slot + 1) * increment
        wetted = wp.float32(0.)
        for j in range(1, _CROSS_SECTION_POINTS):
            first = elevation[reach, j - 1]
            last = elevation[reach, j]
            if (first < stage or last < stage) and wp.abs(last - first) >= wp.float32(1.e-30):
                x_first = x[reach, j - 1]
                x_last = x[reach, j]
                slope = wp.float32(10.)
                if wp.abs(x_last - x_first) >= wp.float32(1.e-30):
                    slope = (last - first) / (x_last - x_first)
                minimum = wp.min(first, last)
                maximum = wp.max(first, last)
                wetted_x = x_first
                if stage <= maximum:
                    maximum = stage
                    if first > last:
                        intercept = first - slope * x_first
                        wetted_x = (stage - intercept) / slope
                horizontal = wp.abs(wetted_x - x_last)
                vertical = wp.abs(maximum - minimum)
                wetted += wp.sqrt(horizontal * horizontal + vertical * vertical)
        widths[reach, slot] = wp.float64(wetted - previous)
        previous = wetted


@dataclass(frozen=True)
class EightPointSoil:
    """Common native soil parameters for one group of stream reaches."""

    residual: float
    saturated: float
    exponent: float
    air_entry_head: float
    trailing: int


@wp.struct
class InfiltrationInputs:
    depth: wp.array(dtype=wp.float64)
    bottom_flow: wp.array(dtype=wp.float64)
    streamflow: wp.array(dtype=wp.float64)
    length: wp.array(dtype=wp.float64)
    bed_k: wp.array(dtype=wp.float64)
    bed_thickness: wp.array(dtype=wp.float64)
    soil_k: wp.array(dtype=wp.float64)
    residual: wp.float64
    saturated: wp.float64
    exponent: wp.float64
    air_entry_head: wp.float64


@wp.kernel(enable_backward=False)
def _allocate_infiltration(inputs: InfiltrationInputs, width: wp.array2d(dtype=wp.float64),
                           counts: wp.array(dtype=wp.int32), waves: wp.array2d(dtype=wp.vec4d),
                           compartments: int, flux: wp.array(dtype=wp.float64)):
    reach = wp.tid()
    first = reach * compartments
    remaining = inputs.bottom_flow[reach]
    if remaining <= wp.float64(0.) or inputs.streamflow[reach] <= wp.float64(0.):
        return
    moisture = wp.max(waves[first, counts[first]][0], inputs.residual)
    if moisture <= inputs.residual:
        moisture = inputs.residual + wp.float64(.01)
    relative = (moisture - inputs.residual) / (inputs.saturated - inputs.residual)
    pressure = wp.float32(inputs.air_entry_head * relative ** (-wp.float64(1.) / inputs.exponent))
    capacity = inputs.bed_k[reach] * (wp.float64(1.) + (inputs.depth[reach] - wp.float64(pressure))
                                     / inputs.bed_thickness[reach])
    capacity = wp.min(capacity, inputs.soil_k[reach])
    for slot in range(compartments):
        area = width[reach, slot] * inputs.length[reach]
        if remaining > wp.float64(0.) and area > wp.float64(0.):
            allocated = wp.float64(wp.float32(capacity * area))
            if remaining > allocated:
                flux[first + slot] = capacity
                remaining -= allocated
            else:
                flux[first + slot] = remaining / area
                remaining = wp.float64(0.)


def eight_point_compartments(*, stations, elevations, compartments, device="cpu"):
    """Return native CHANNELAREA perimeter increments in compartment order.

    :param stations: Array of eight horizontal coordinates per reach [L].
    :param elevations: Corresponding heights above the bottom of the section [L].
    :param compartments: Native ISUZN per reach.
    :param device: Warp CPU or CUDA device.
    :return: Wetted perimeter increment for each reach and compartment [L].
    """
    stations = np.atleast_2d(np.asarray(stations, dtype=np.float32))
    elevations = np.atleast_2d(np.asarray(elevations, dtype=np.float32))
    if (stations.shape != elevations.shape or stations.shape[1] != _CROSS_SECTION_POINTS
            or not np.all(np.isfinite(stations)) or not np.all(np.isfinite(elevations))
            or np.any(np.diff(stations, axis=1) < 0.) or np.any(np.min(elevations, axis=1) != 0.)
            or not isinstance(compartments, int) or compartments < 1):
        raise ValueError("Invalid eight-point SFR2 cross section")
    from_device = wp.empty((len(stations), compartments), dtype=wp.float64, device=device)
    wp.launch(kernel=_channel_perimeters, dim=len(stations), device=device,
              inputs=[wp.array(data=stations, dtype=wp.float32, device=device),
                      wp.array(data=elevations, dtype=wp.float32, device=device), compartments, from_device])
    widths = from_device.numpy()
    if not np.all(np.isfinite(widths) & (widths >= 0.)):
        raise ValueError("Native section has an invalid compartment perimeter")
    return widths


def route_eight_point_compartments(*, previous, widths, water_table_depth, stream_depth, bottom_flow,
                                   streamflow, length, bed_k, bed_thickness, soil_k, soil, dt, device="cpu"):
    """Allocate streambed loss then route each legacy ICALC=2 wave compartment.

    :param previous: Immutable preceding state in reach-major compartment order.
    :param widths: Native CHANNELAREA incremental wetted perimeters [L].
    :param water_table_depth: Depth below the streambed base [L] per reach.
    :param stream_depth: Routed stream depth [L] per reach.
    :param bottom_flow: Legacy available streambed leakage [L³/T] per reach.
    :param streamflow: Available stream discharge [L³/T] per reach.
    :param length: Reach length [L].
    :param bed_k: Effective streambed conductivity [L/T].
    :param bed_thickness: Streambed layer thickness [L].
    :param soil_k: Saturated vertical conductivity below the stream [L/T].
    :param soil: Native common unsaturated soil parameters.
    :param dt: Physical timestep [T].
    :param device: Warp CPU or CUDA device.
    :return: Trial wave state and volumetric budgets in compartment order.
    """
    widths = np.asarray(widths, dtype=np.float64)
    if (widths.ndim != 2 or widths.size != previous.counts.size
            or not np.all(np.isfinite(widths) & (widths >= 0.))):
        raise ValueError("Cross sections and SFR2 checkpoint have different compartments")
    reaches, compartments = widths.shape
    options = InfiltrationInputs()
    values = {}
    arrays = dict(depth=stream_depth, bottom_flow=bottom_flow, streamflow=streamflow, length=length,
                  bed_k=bed_k, bed_thickness=bed_thickness, soil_k=soil_k)
    for name, field in arrays.items():
        value = np.broadcast_to(np.asarray(field, dtype=np.float64), (reaches,))
        valid = value > 0. if name in ("length", "bed_thickness", "soil_k") else value >= 0.
        if not np.all(valid & np.isfinite(value)):
            raise ValueError(f"Invalid SFR2 infiltration parameter {name}")
        if name in ("length", "bed_k", "soil_k"):
            value = value.astype(np.float32).astype(np.float64)
        values[name] = value
        setattr(options, name, wp.array(data=value, dtype=wp.float64, device=device))
    if (not 0. <= soil.residual < soil.saturated <= 1. or soil.exponent <= 1.
            or not np.isfinite(soil.exponent) or not np.isfinite(soil.air_entry_head)
            or np.any(values["bottom_flow"] > values["streamflow"])):
        raise ValueError("Invalid compartment soil parameters or available stream flow")
    options.residual = soil.residual
    options.saturated = soil.saturated
    options.exponent = soil.exponent
    options.air_entry_head = float(np.float32(soil.air_entry_head))
    flux = wp.zeros(widths.size, dtype=wp.float64, device=device)
    wp.launch(kernel=_allocate_infiltration, dim=reaches, device=device, inputs=[
        options, wp.array(data=widths, dtype=wp.float64, device=device),
        wp.array(data=previous.counts, dtype=wp.int32, device=device),
        wp.array(data=previous.waves, dtype=wp.vec4d, device=device), compartments, flux])
    depth = np.broadcast_to(np.asarray(water_table_depth, dtype=np.float64), (reaches,))
    return route_wave_columns(previous=previous, depth=np.repeat(depth, compartments),
        infiltration_flux=flux.numpy(), conductivity=np.repeat(values["soil_k"], compartments),
        area=(widths * values["length"][:, None]).ravel(), residual=soil.residual,
        saturated=soil.saturated, exponent=soil.exponent, trailing=soil.trailing, dt=dt, device=device)
