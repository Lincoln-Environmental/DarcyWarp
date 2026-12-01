# SPDX-License-Identifier: AGPL-3.0-or-later
"""Accepted-state delta-bar-delta recovery for the NPF Newton line search."""

import warp as wp


@wp.func
def sign_reversal(previous: wp.float64, current: wp.float64, threshold: wp.float64):
    return ((previous > threshold and current < -threshold)
            or (previous < -threshold and current > threshold))


@wp.kernel
def record_accepted_correction(
    free: wp.array(dtype=wp.int32), types: wp.array(dtype=wp.int32),
    bottom: wp.array(dtype=wp.float64), thickness: wp.array(dtype=wp.float64),
    head: wp.array(dtype=wp.float64), trial: wp.array(dtype=wp.float64),
    boundary: wp.array(dtype=wp.float64), trial_boundary: wp.array(dtype=wp.float64),
    previous: wp.array(dtype=wp.float64), factor: wp.array(dtype=wp.float64),
    reversing: wp.array(dtype=wp.int32), threshold: wp.float64,
    decrease: wp.float64, increase: wp.float64, floor: wp.float64,
):
    cell = wp.tid()
    if free[cell] == 0:
        return
    old, new = head[cell], trial[cell]
    crosses_saturation = False
    if types[cell] != 0:
        base = bottom[cell]
        top = base + thickness[cell]
        crosses_saturation = ((old <= base) != (new <= base)) or ((old >= top) != (new >= top))
    if crosses_saturation or boundary[cell] != trial_boundary[cell]:
        previous[cell] = wp.float64(0.)
        factor[cell] = wp.float64(1.)
        reversing[cell] = 0
        return
    change = new - old
    if wp.abs(change) <= threshold:
        return
    if sign_reversal(previous[cell], change, threshold):
        if reversing[cell] != 0:
            factor[cell] = wp.max(floor, decrease * factor[cell])
        reversing[cell] = 1
    else:
        factor[cell] = wp.min(wp.float64(1.), factor[cell] + increase)
        reversing[cell] = 0
    previous[cell] = change


@wp.kernel
def relax_oscillating_correction(
    delta: wp.array(dtype=wp.float64), previous: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64), reversing: wp.array(dtype=wp.int32),
    changed: wp.array(dtype=wp.int32), threshold: wp.float64,
    decrease: wp.float64, floor: wp.float64,
):
    cell = wp.tid()
    step = delta[cell]
    if (reversing[cell] != 0 and sign_reversal(previous[cell], step, threshold)):
        delta[cell] = step * wp.max(floor, factor[cell] * decrease)
        wp.atomic_max(changed, 0, 1)


class DeltaBarDelta:
    """Relax persistent local sign reversals in an experimental recovery search.

    :param workspace: NPF workspace owning the accepted and trial states.
    :param threshold: Magnitude below which a head change supplies no sign history.
    :param decrease: Multiplicative reduction for persistent reversals.
    :param increase: Additive factor recovery after a consistent accepted change.
    :param floor: Minimum local relaxation factor.

    The multiplicative decrease and additive recovery follow the MF6 6.6.2
    IMS delta-bar-delta method. The history uses committed displacements and
    is reset at hydraulic branch changes. Momentum is omitted so a trial does
    not introduce a component in the opposite direction to its Newton step.
    """

    def __init__(self, *, workspace, threshold, decrease, increase, floor):
        self.threshold, self.decrease = threshold, decrease
        self.increase, self.floor = increase, floor
        self.previous = wp.zeros_like(src=workspace.head)
        self.factor = wp.empty_like(src=workspace.head)
        self.reversing = wp.zeros_like(src=workspace.free)
        self.changed = wp.zeros(shape=1, dtype=wp.int32, device=workspace.device)
        self.factor.fill_(1.)

    def reset(self):
        """Clear the history after a numerical reseed."""
        self.previous.zero_()
        self.reversing.zero_()
        self.factor.fill_(1.)

    def commit(self, *, workspace):
        """Observe an evaluated trial immediately before it becomes accepted."""
        boundary = workspace.boundary_tangent if workspace.has_head_dependent_boundary else workspace.zero
        trial_boundary = workspace.trial_boundary_tangent if workspace.has_head_dependent_boundary else workspace.zero
        wp.launch(kernel=record_accepted_correction, dim=workspace.n, device=workspace.device,
            inputs=[workspace.free, workspace.types, workspace.bottom, workspace.thickness,
                    workspace.head, workspace.trial, boundary, trial_boundary, self.previous,
                    self.factor, self.reversing, self.threshold, self.decrease, self.increase, self.floor])

    def apply(self, *, workspace):
        """Damp the numerical direction and report whether any cell changed."""
        self.changed.zero_()
        wp.launch(kernel=relax_oscillating_correction, dim=workspace.n, device=workspace.device,
            inputs=[workspace.delta, self.previous, self.factor, self.reversing, self.changed,
                    self.threshold, self.decrease, self.floor])
        return bool(self.changed.numpy()[0])
