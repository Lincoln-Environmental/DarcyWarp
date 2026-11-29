# SPDX-License-Identifier: AGPL-3.0-or-later
"""USGS MODFLOW-NWT 1.3.0 legacy SFR2 unsaturated wave primitives.

The source routines are in gwf2sfr7_NWT.f at d21872ae899b2401680a7213211f774443521853.
Wave initialization and streambed infiltration are separate from propagation.
"""

import numpy as np
import warp as wp


@wp.func
def unsaturated_conductivity(theta: wp.float64, residual: wp.float64, saturated: wp.float64,
                             vertical_k: wp.float64, epsilon: wp.float64) -> wp.float64:
    """Evaluate the SFR2 moisture-dependent kinematic-wave conductivity.

    :param theta: Volumetric water content.
    :param residual: Residual volumetric water content.
    :param saturated: Saturated volumetric water content.
    :param vertical_k: Saturated vertical hydraulic conductivity.
    :param epsilon: Native Brooks–Corey exponent.
    :return: Conductivity at the given moisture content [L/T].
    """
    relative = (theta - residual) / (saturated - residual)
    return vertical_k * relative ** epsilon


@wp.func
def _water_content(flux: wp.float64, residual: wp.float64, saturated: wp.float64,
                   vertical_k: wp.float64, epsilon: wp.float64) -> wp.float64:
    """Invert the native conductivity law for a kinematic-wave flux.

    :param flux: Volumetric infiltration flux per area [L/T].
    :param residual: Residual volumetric water content.
    :param saturated: Saturated volumetric water content.
    :param vertical_k: Saturated vertical hydraulic conductivity.
    :param epsilon: Native Brooks–Corey exponent.
    :return: Moisture content carrying the specified flux.
    """
    return residual + (saturated - residual) * (flux / vertical_k) ** (wp.float64(1.0) / epsilon)


@wp.kernel
def _initialize_trailing(
    previous_theta: wp.array(dtype=wp.float64), new_flux: wp.array(dtype=wp.float64),
    residual: wp.float64, saturated: wp.float64, vertical_k: wp.float64, epsilon: wp.float64,
    ntrail: int, near_zero: wp.float64, counts: wp.array(dtype=wp.int32),
    waves: wp.array2d(dtype=wp.vec4d), flags: wp.array2d(dtype=wp.vec2i),
):
    """Initialize one TRAILWAVE family per compartment in parallel.

    :param previous_theta: Moisture content in the immediately preceding wave.
    :param new_flux: Decreased surface flux per area for each compartment.
    :param residual: Residual moisture content.
    :param saturated: Saturated moisture content.
    :param vertical_k: Saturated vertical hydraulic conductivity.
    :param epsilon: Native kinematic-wave conductivity exponent.
    :param ntrail: Number of native trailing-wave increments.
    :param near_zero: Native NEARZERO threshold.
    :param counts: Number of new records per compartment.
    :param waves: Output records containing theta, flux, speed and depth.
    :param flags: Output ITRWAVE group length and LTRAIL leading flag.
    :return: None.
    """
    i = wp.tid()
    zero = wp.float64(0.0)
    flux = new_flux[i]
    if flux < near_zero:
        flux = zero
    target_theta = _water_content(flux, residual, saturated, vertical_k, epsilon)
    theta = previous_theta[i]
    count = int(1)
    increment = wp.float64(0.0)
    if theta - target_theta > wp.float64(1.0e-6):
        count = ntrail
        if count > 1:
            denominator = wp.float64(ntrail * (ntrail + 1)) * wp.float64(0.5) - wp.float64(1.0)
            increment = (theta - target_theta) / denominator
        theta -= wp.float64(1.0e-8)
    counts[i] = count
    for j in range(count):
        if count > 1:
            if j > 0:
                theta -= wp.float64(j + 1) * increment
            theta = wp.max(theta, residual + wp.float64(1.0e-6))
        speed = wp.float64(0.0)
        if j == 0:
            relative = (theta - residual) / (saturated - residual)
            if relative < near_zero:
                relative = zero
            speed = epsilon * vertical_k / (saturated - residual) * relative ** (epsilon - wp.float64(1.0))
        waves[i, j] = wp.vec4d(theta, unsaturated_conductivity(theta, residual, saturated, vertical_k, epsilon), speed, zero)
        flags[i, j] = wp.vec2i(count - 1 if j == 1 else 0, int(j == 0))


def initialize_trailing_waves(*, previous_theta, new_flux, residual, saturated, vertical_k,
                              epsilon, ntrail, near_zero=1.0e-30, device='cpu'):
    """Translate the NWT ``TRAILWAVE`` initialization for a batch of columns.

    :param previous_theta: Water content at the old surface flux per column.
    :param new_flux: Decreased surface flux per column [L/T].
    :param residual: Residual moisture content.
    :param saturated: Saturated moisture content.
    :param vertical_k: Saturated vertical hydraulic conductivity [L/T].
    :param epsilon: Native kinematic-wave conductivity exponent.
    :param ntrail: Native NSTRAIL per wave family.
    :param near_zero: Native NEARZERO cutoff.
    :param device: Warp CPU or CUDA device.
    :return: Array of valid record counts, wave arrays and native wave flags.
    :raises ValueError: If moisture, flow or allocation inputs are invalid.
    """
    moisture = np.asarray(previous_theta, dtype=np.float64)
    flux = np.asarray(new_flux, dtype=np.float64)
    if (moisture.ndim != 1 or not moisture.size or flux.shape != moisture.shape
            or not np.all(np.isfinite([residual, saturated, vertical_k, epsilon, near_zero]))
            or not 0.0 <= residual < saturated <= 1.0 or vertical_k <= 0.0 or epsilon <= 1.0
            or near_zero <= 0.0 or not isinstance(ntrail, int) or ntrail < 2
            or not np.all(np.isfinite(moisture) & (moisture >= residual) & (moisture <= saturated))
            or not np.all(np.isfinite(flux) & (flux >= 0.0) & (flux <= vertical_k))):
        raise ValueError('Invalid SFR2 trailing-wave input')
    old_flux = vertical_k * ((moisture - residual) / (saturated - residual)) ** epsilon
    if np.any(flux > old_flux):
        raise ValueError('TRAILWAVE requires a decrease in surface flux')
    count = wp.empty(shape=len(flux), dtype=wp.int32, device=device)
    waves = wp.zeros(shape=(len(flux), ntrail), dtype=wp.vec4d, device=device)
    flags = wp.zeros(shape=(len(flux), ntrail), dtype=wp.vec2i, device=device)
    wp.launch(kernel=_initialize_trailing, dim=len(flux), device=device,
        inputs=[wp.array(data=moisture, dtype=wp.float64, device=device), wp.array(data=flux, dtype=wp.float64, device=device),
                residual, saturated, vertical_k, epsilon, ntrail, near_zero], outputs=[count, waves, flags])
    return count.numpy(), waves.numpy(), flags.numpy()
