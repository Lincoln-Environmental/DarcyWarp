# SPDX-License-Identifier: AGPL-3.0-or-later
"""Device connectivity and common-head restraint weights for wet NPF faces."""

import warp as wp


@wp.kernel(enable_backward=False)
def _update_face_mask(conductance: wp.array2d(dtype=wp.float64), right: wp.array2d(dtype=wp.int32),
                      mask: wp.array2d(dtype=wp.int32), flags: wp.array(dtype=wp.int32)):
    cell, axis = wp.tid()
    connected = 0
    if right[cell, axis] >= 0:
        value = conductance[cell, axis]
        if not wp.isfinite(value) or value < wp.float64(0.):
            wp.atomic_max(flags, 1, 1)
        elif value > wp.float64(0.):
            connected = 1
    if mask[cell, axis] != connected:
        mask[cell, axis] = connected
        wp.atomic_max(flags, 0, 1)


@wp.kernel(enable_backward=False)
def _init_components(parent: wp.array(dtype=wp.int32), size: wp.array(dtype=wp.int32),
                     prescribed: wp.array(dtype=wp.int32)):
    cell = wp.tid()
    parent[cell] = cell
    size[cell] = 0
    prescribed[cell] = 0


@wp.func
def _atomic_root(cell: int, parent: wp.array(dtype=wp.int32)) -> int:
    # All parent indices decrease. Atomic min with the cell itself is an
    # atomic read, and path halving can only shorten an existing connection.
    previous = wp.atomic_min(parent, cell, cell)
    while previous != cell:
        ancestor = wp.atomic_min(parent, previous, previous)
        wp.atomic_min(parent, cell, ancestor)
        cell = previous
        previous = ancestor
    return cell


@wp.kernel(enable_backward=False)
def _join_wet_faces(right: wp.array2d(dtype=wp.int32), mask: wp.array2d(dtype=wp.int32),
                    parent: wp.array(dtype=wp.int32)):
    cell, axis = wp.tid()
    if mask[cell, axis] == 0:
        return
    other = right[cell, axis]
    a = _atomic_root(cell, parent)
    b = _atomic_root(other, parent)
    while a != b:
        upper = wp.max(a, b)
        lower = wp.min(a, b)
        if wp.atomic_cas(parent, upper, upper, lower) == upper:
            return
        a = _atomic_root(upper, parent)
        b = _atomic_root(lower, parent)


@wp.kernel(enable_backward=False)
def _count_components(parent: wp.array(dtype=wp.int32), free: wp.array(dtype=wp.int32),
                      fixed: wp.array(dtype=wp.int32), labels: wp.array(dtype=wp.int32),
                      size: wp.array(dtype=wp.int32), prescribed: wp.array(dtype=wp.int32)):
    cell = wp.tid()
    root = cell
    if free[cell] != 0 or fixed[cell] != 0:
        while parent[root] != root:
            root = parent[root]
        wp.atomic_add(size, root, 1)
        if fixed[cell] != 0:
            wp.atomic_max(prescribed, root, 1)
    labels[cell] = root


@wp.kernel(enable_backward=False)
def _write_weights(labels: wp.array(dtype=wp.int32), size: wp.array(dtype=wp.int32),
                   prescribed: wp.array(dtype=wp.int32), weights: wp.array(dtype=wp.float64)):
    cell = wp.tid()
    root = labels[cell]
    weights[cell] = wp.float64(0.)
    if size[root] > 0 and prescribed[root] == 0:
        weights[cell] = wp.float64(1.) / wp.float64(size[root])


class DeviceHydraulicComponents:
    """Own scratch buffers for labeling current positive-face components."""

    def __init__(self, *, count, device):
        self.count = count
        self.device = device
        self.flags = wp.zeros(2, dtype=wp.int32, device=device)
        self.parent = wp.empty(count, dtype=wp.int32, device=device)
        self.size = wp.empty_like(self.parent)
        self.prescribed = wp.empty_like(self.parent)

    def refresh(self, *, conductance, right, mask, free, fixed, labels, weights):
        """Rebuild labels and restraint weights when the wet edge set changes.

        :param conductance: Current physical conductance of each positive face.
        :param right: Neighbor IDs, including skipped-layer connections.
        :param mask: Persistent conducting-face mask, initially filled with -1.
        :param free: Active free cells.
        :param fixed: Prescribed-head cells.
        :param labels: Device destination for the component root of each cell.
        :param weights: Device destination for inverse active component sizes.
        :return: Whether the physical connectivity was rebuilt.
        """
        self.flags.zero_()
        wp.launch(kernel=_update_face_mask, dim=(self.count, 3), device=self.device,
                  inputs=[conductance, right, mask, self.flags])
        changed, invalid = self.flags.numpy()
        if invalid:
            raise ValueError('Current face conductances must be finite and nonnegative')
        if not changed:
            return False
        wp.launch(kernel=_init_components, dim=self.count, device=self.device,
                  inputs=[self.parent, self.size, self.prescribed])
        wp.launch(kernel=_join_wet_faces, dim=(self.count, 3), device=self.device,
                  inputs=[right, mask, self.parent])
        wp.launch(kernel=_count_components, dim=self.count, device=self.device,
                  inputs=[self.parent, free, fixed, labels, self.size, self.prescribed])
        wp.launch(kernel=_write_weights, dim=self.count, device=self.device,
                  inputs=[labels, self.size, self.prescribed, weights])
        return True
