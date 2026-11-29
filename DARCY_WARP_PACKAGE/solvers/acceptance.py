# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared scheduling of optional independent verification."""

from numbers import Integral


def verification_due(*, mode, interval, step):
    """Select whether this physical timestep requires independent verification.

    :param mode: Device, independent, or periodic acceptance mode.
    :param interval: Positive step interval for periodic verification, otherwise None.
    :param step: One-based physical timestep number.
    :return: Whether verification is scheduled.
    :raises ValueError: If the mode, interval or step is invalid.
    """
    if mode not in ('device', 'independent', 'periodic'):
        raise ValueError('acceptance_mode must be device, independent or periodic')
    if isinstance(step, bool) or not isinstance(step, Integral) or step < 1:
        raise ValueError('acceptance_step must be a positive integer')
    if mode == 'periodic':
        if isinstance(interval, bool) or not isinstance(interval, Integral) or interval < 1:
            raise ValueError('Periodic acceptance requires a positive acceptance_interval')
        return step % interval == 0
    if interval is not None:
        raise ValueError('acceptance_interval requires acceptance_mode="periodic"')
    return mode == 'independent'
