# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared scheduling of optional independent verification."""

from numbers import Integral


class GroundwaterConvergenceError(RuntimeError):
    """A head-only groundwater solve failed physical acceptance."""


def accepted_head_result(*, head, info, return_info):
    """Return diagnostics or require an accepted head-only solution.

    :param head: Candidate groundwater head field.
    :param info: Solver diagnostics carrying the physical convergence status.
    :param return_info: Return the candidate together with diagnostics.
    :return: Heads and diagnostics, or a physically accepted head field.
    :raises GroundwaterConvergenceError: If a head-only candidate was rejected.
    """
    if return_info:
        return head, info
    if not info['converged']:
        raise GroundwaterConvergenceError(
            f"Groundwater solve failed: {info.get('stop_reason', 'physical acceptance failed')}. "
            "Use return_info=True to inspect the rejected candidate."
        )
    return head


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
