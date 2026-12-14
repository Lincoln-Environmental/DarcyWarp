"""Heat conduction on the native transport face geometry."""

import numpy as np
import warp as wp

from ._transport_core.transport.model import TransportProblem


@wp.kernel
def _bulk(
    end: wp.array(dtype=wp.float64),
    volume: wp.array(dtype=wp.float64),
    retention: wp.array(dtype=wp.float64),
    explicit_theta: int,
    porosity: wp.array(dtype=wp.float64),
    dry: wp.array(dtype=wp.float64),
    slope: wp.array(dtype=wp.float64),
    k: wp.array(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    theta = end[i] / volume[i]
    if explicit_theta != 0:
        theta = retention[i]
    if (
        theta < wp.float64(0.0)
        or theta > porosity[i] + wp.float64(1.0e-12)
        or not wp.isfinite(theta)
    ):
        wp.atomic_or(status, 0, 2)
    k[i] = dry[i] + slope[i] * theta


@wp.kernel
def _harmonic(
    left: wp.array(dtype=wp.int32),
    right: wp.array(dtype=wp.int32),
    area: wp.array(dtype=wp.float64),
    widths: wp.array2d(dtype=wp.float64),
    axis: wp.array(dtype=wp.int32),
    pointers: wp.array(dtype=wp.int32),
    k: wp.array(dtype=wp.float64),
    fixed: wp.array(dtype=wp.float64),
    coefficients: wp.array(dtype=wp.float64),
    offset: wp.array(dtype=wp.float64),
):
    f = wp.tid()
    start, stop = pointers[f], pointers[f + 1]
    offset[f] = wp.float64(0.0)
    if start == stop:
        return
    a, b, d = left[f], right[f], axis[f]
    if a >= 0 and b >= 0:
        g = wp.float64(2.0) * area[f] / (widths[a, d] / k[a] + widths[b, d] / k[b])
        coefficients[start] = g
        coefficients[start + 1] = -g
    else:
        coefficients[start] = wp.float64(0.0)
        if wp.isfinite(fixed[f]):
            i = wp.max(a, b)
            g = wp.float64(2.0) * area[f] * k[i] / widths[i, d]
            if a < 0:
                g = -g
            coefficients[start] = g
            offset[f] = -g * fixed[f]


class Conduction:
    """Orthogonal half-cell resistances, with a fixed sparse face stencil."""

    def __init__(self, grid, device):
        self.device = device
        model = TransportProblem(
            grid, grid.active * grid.cell_volumes, 0.0, 0.0, 0.0, allow_dry=True
        )
        self.model = model
        self.area = wp.array(model.face_area, dtype=wp.float64, device=device)
        self.widths = wp.array(model.cell_widths, dtype=wp.float64, device=device)
        self.axis = wp.array(model.axis, dtype=wp.int32, device=device)
        adjacent = np.column_stack((model.left, model.right))
        used = model._open_face[:, None] & (adjacent >= 0)
        pointers = np.r_[0, np.cumsum(used.sum(axis=1))]
        self.pointers = wp.array(pointers, dtype=wp.int32, device=device)
        self.indices = wp.array(adjacent[used], dtype=wp.int32, device=device)
        self.coefficients = wp.empty(self.indices.size, dtype=wp.float64, device=device)
        self.offsets = wp.empty(model.n_faces, dtype=wp.float64, device=device)
        self.k = wp.empty(grid.size, dtype=wp.float64, device=device)

    def prepare(self, eq, fixed, theta, porosity, dry, slope, flags):
        eq.pointers, eq.indices = self.pointers, self.indices
        eq.coefficients, eq.offsets = self.coefficients, self.offsets
        wp.launch(
            _bulk,
            self.k.size,
            inputs=[
                eq.end,
                eq.volume,
                eq.end if theta is None else theta,
                int(theta is not None),
                porosity,
                dry,
                slope,
                self.k,
                flags,
            ],
            device=self.device,
        )
        wp.launch(
            _harmonic,
            self.model.n_faces,
            inputs=[
                eq.left,
                eq.right,
                self.area,
                self.widths,
                self.axis,
                self.pointers,
                self.k,
                fixed,
                eq.coefficients,
                eq.offsets,
            ],
            device=self.device,
        )
