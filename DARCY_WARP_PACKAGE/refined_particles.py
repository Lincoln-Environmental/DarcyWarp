# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pollock tracking for extruded local cells, with subface lookup on exit."""

from dataclasses import dataclass

import numpy as np
import warp as wp

from .local_water import LocalWaterReceipt
from .physics.inputs_3d import positive_integer


@dataclass(frozen=True)
class TrackResult:
    position: np.ndarray
    cell: np.ndarray
    time: np.ndarray
    status: np.ndarray


@wp.kernel(enable_backward=False)
def _track(
    lo: wp.array(dtype=wp.vec3d),
    hi: wp.array(dtype=wp.vec3d),
    v0: wp.array(dtype=wp.vec3d),
    v1: wp.array(dtype=wp.vec3d),
    offsets: wp.array(dtype=wp.int32),
    neighbours: wp.array(dtype=wp.int32),
    sides: wp.array(dtype=wp.int32),
    outgoing: wp.array(dtype=wp.float64),
    sinks: wp.array(dtype=wp.int32),
    direction: wp.float64,
    duration: wp.float64,
    maximum: int,
    positions: wp.array(dtype=wp.vec3d),
    cells: wp.array(dtype=wp.int32),
    elapsed: wp.array(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    p = wp.tid()
    i = cells[p]
    x = positions[p]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    t = wp.float64(0.0)
    # Warp requires mutable loop variables rather than compile-time literals.
    code = int(3)  # noqa: RUF046, UP018
    for step in range(maximum):
        if sinks[i] != 0:
            code = 1
            break
        a = lo[i]
        b = hi[i]
        v = direction * v0[i]
        u = direction * v1[i]
        dt = duration - t
        hit = int(-1)  # noqa: RUF046, UP018
        slope = wp.vec3d()
        start = wp.vec3d()
        for j in range(3):
            slope[j] = (u[j] - v[j]) / (b[j] - a[j])
            start[j] = v[j] + slope[j] * (x[j] - a[j])
            front = b[j]
            end = u[j]
            side = 2 * j + 1
            if start[j] < zero:
                front = a[j]
                end = v[j]
                side = 2 * j
            if start[j] * end > zero:
                tau = (front - x[j]) / start[j]
                if wp.abs(slope[j] * tau) > wp.float64(1.0e-7):
                    tau = wp.log(end / start[j]) / slope[j]
                if tau >= zero and tau < dt:
                    dt = tau
                    hit = side
        for j in range(3):
            h = slope[j] * dt
            jump = dt * start[j] * (one + h * wp.float64(0.5))
            if wp.abs(h) > wp.float64(1.0e-7):
                jump = start[j] * (wp.exp(h) - one) / slope[j]
            x[j] = wp.clamp(x[j] + jump, a[j], b[j])
        t += dt
        if hit < 0:
            code = 0
            break
        target = int(-1)  # noqa: RUF046, UP018
        for e in range(offsets[i], offsets[i + 1]):
            if sides[e] == hit and direction * outgoing[e] > zero:
                k = neighbours[e]
                inside = bool(True)  # noqa: UP018
                for j in range(2):
                    if hit // 2 != j and (x[j] < lo[k][j] or x[j] > hi[k][j]):
                        inside = False
                if inside and hi[k][2] > lo[k][2]:
                    target = k
                    break
        if target < 0:
            code = 2
            break
        # A pass-through skips cells with no pore volume or travel time.
        # Preserve relative saturated depth between different thicknesses.
        zfrac = (x[2] - a[2]) / (b[2] - a[2])
        i = target
        x[2] = lo[i][2] + zfrac * (hi[i][2] - lo[i][2])
        axis = hit // 2
        if hit % 2 == 0:
            x[axis] = hi[i][axis]
        else:
            x[axis] = lo[i][axis]
    positions[p] = x
    cells[p] = i
    elapsed[p] = t
    status[p] = code


class LocalParticleTracker:
    """Track particles through a single accepted local velocity field.

    Supply physical xyz and duration in the flow model's time units. Opposite
    face velocities are area averages. The exit point selects a subface.
    Status is 'active', 'sink', 'blocked' or 'limit'. Stop at strong or weak
    sinks on entry when stop_at_sinks=True. A blocked trajectory may indicate
    flow reversal across subfaces of the same cell side.
    """

    def __init__(self, grid, water, porosity, *, device="cpu"):
        if not isinstance(water, LocalWaterReceipt):
            raise TypeError("Require a local water receipt")
        mesh = water.mesh
        if not np.array_equal(grid.centres, mesh.plan.centres) or not np.array_equal(
            grid.widths, mesh.plan.widths
        ):
            raise ValueError("Particle grid differs from hydraulic grid")
        self.grid, self.water, self.device = grid, water, wp.get_device(device)
        phi = np.broadcast_to(np.asarray(porosity, float), water.shape)
        if not np.isfinite(phi).all() or np.any((phi <= 0.0) | (phi > 1.0)):
            raise ValueError("Invalid particle porosity")
        height = water.saturated_thickness_end
        widths = np.column_stack([np.tile(grid.widths, (len(height), 1)), height.ravel()])
        self.lo = np.column_stack(
            [np.tile(grid.centres - grid.widths / 2, (len(height), 1)), mesh.bottom.ravel()]
        )
        self.hi = self.lo + widths
        left, right = mesh.left, mesh.right
        q = water.face_rate
        n = height.size
        flow = np.zeros((n, 6))
        side = 2 * mesh.axis + (mesh.axis != 2)
        opposite = side ^ 1
        np.add.at(flow, (left, side), q)
        np.add.at(flow, (right, opposite), -q)
        volume = (phi * height * grid.areas).ravel()
        factor = np.divide(
            widths, volume[:, None], where=volume[:, None] > 0.0, out=np.zeros_like(widths)
        )
        order = np.argsort(np.r_[left, right], kind="stable")
        ptr = np.r_[0, np.cumsum(np.bincount(np.r_[left, right], minlength=n))]
        self.geometry = [
            wp.array(x, dtype=wp.vec3d, device=device)
            for x in (self.lo, self.hi, -flow[:, ::2] * factor, flow[:, 1::2] * factor)
        ]
        self.geometry.extend(
            wp.array(x, dtype=wp.int32, device=device)
            for x in (ptr, np.r_[right, left][order], np.r_[side, opposite][order])
        )
        self.geometry.append(wp.array(np.r_[q, -q][order], dtype=wp.float64, device=device))

    def track(self, position, duration, *, backward=False, stop_at_sinks=True, max_crossings=10000):
        p = np.array(position, float, copy=True)
        if p.ndim != 2 or p.shape[1] != 3 or not p.size or not np.isfinite(p).all():
            raise ValueError("Expected finite (n,3) release coordinates")
        if (
            not np.isfinite(duration)
            or duration <= 0.0
            or (self.water.dt is not None and duration > self.water.dt)
        ):
            raise ValueError("Choose a positive duration within the accepted interval")
        indices = []
        for x, y, z in p:
            leaf = self.grid.world_to_cell(x, y)
            col = np.arange(leaf, len(self.lo), self.grid.n)
            wet = col[
                (self.hi[col, 2] > self.lo[col, 2])
                & (self.lo[col, 2] <= z)
                & (z <= self.hi[col, 2])
            ]
            if not len(wet):
                raise ValueError("Release outside a wet cell")
            indices.append(wet[0])
        flow = self.water.injection_rate if backward else self.water.extraction_rate
        sinks = wp.array(
            ((flow > 0) & bool(stop_at_sinks)).ravel(), dtype=wp.int32, device=self.device
        )
        args = [
            wp.array(p, dtype=wp.vec3d, device=self.device),
            wp.array(indices, dtype=wp.int32, device=self.device),
            wp.empty(len(p), dtype=wp.float64, device=self.device),
            wp.empty(len(p), dtype=wp.int32, device=self.device),
        ]
        wp.launch(
            _track,
            dim=len(p),
            inputs=[
                *self.geometry,
                sinks,
                -1.0 if backward else 1.0,
                float(duration),
                positive_integer(value=max_crossings, name="max_crossings"),
                *args,
            ],
            device=self.device,
        )
        xyz, cells, t, code = [a.numpy().copy() for a in args]
        return TrackResult(
            xyz,
            np.column_stack(np.divmod(cells, self.grid.n)),
            t,
            np.array(["active", "sink", "blocked", "limit"])[code],
        )
