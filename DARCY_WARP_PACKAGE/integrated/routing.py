# SPDX-License-Identifier: AGPL-3.0-only
"""FP64 global CPU subset of Overlander kinematic SGS and Rushton's surface actuator.

Storage is volume per plan area. Face transfers are accepted cubic metres.
The caller owns coupled rollback. Only local trial arrays change on a CFL retry.
"""

import numpy as np

from ._vendor.overland_flow.kinematic_geometry import (
    inclined_slopes,
    kinematic_fluxes,
    prepare_kinematic_faces,
)
from ._vendor.overland_flow.kinematic_reconstruction import (
    build_inclined_reconstruction,
)
from ._vendor.overland_flow.subgrid_geometry import (
    build_subgrid_geometry,
    stage_from_storage,
)


class RoutingError(RuntimeError):
    """The hydraulic substep could not satisfy its stability bounds."""


class Surface:
    def __init__(
        self, *, native, spacing, factor, active, roughness, bx, by, maximum_dt, cfl, reconstruction
    ):
        self.dx = spacing * factor
        self.factor = factor
        self.maximum_dt = maximum_dt
        self.cfl = cfl
        self.depth = np.zeros(active.shape)
        self.active = active
        self.bx, self.by = bx, by
        self.roughness = np.broadcast_to(roughness, active.shape).astype(float)
        if (
            not np.isfinite(self.roughness).all()
            or np.any(self.roughness <= 0)
            or not 0 < cfl <= 0.4
            or not np.isfinite(maximum_dt)
            or maximum_dt <= 0
        ):
            raise ValueError("positive Manning n, maximum_dt and 0 < cfl <= 0.4 required")
        ny, nx = active.shape
        self.geometry = build_subgrid_geometry(
            ny=ny,
            nx=nx,
            dx=self.dx,
            subgrid_bed_elevation=native,
            subgrid_resolution_m=spacing,
            active_mask=active,
        )
        self.reconstruction = None
        if reconstruction == "inclined":
            self.reconstruction = build_inclined_reconstruction(
                native=native, geometry=self.geometry, active=active, spacing=self.dx
            )
            self.slopes = inclined_slopes(
                reconstruction=self.reconstruction, factor=factor, spacing=self.dx
            )
            self.storage_geometry = self.reconstruction.storage_geometry
            self.relief = self.reconstruction.residual
        else:
            raise ValueError("unknown surface reconstruction")
        self.prepared = prepare_kinematic_faces(
            geometry=self.geometry,
            slopes=self.slopes,
            boundary_x=bx,
            boundary_y=by,
            coarse_manning=self.roughness,
        )

    def _mean(self, a):
        ny, nx = self.depth.shape
        return a.reshape(ny, self.factor, nx, self.factor).mean(axis=(1, 3))

    def native_depth(self, depth):
        stage = stage_from_storage(geometry=self.storage_geometry, storage=depth)
        water = np.maximum(stage[..., None, None] - self.relief, 0)
        ny, nx = self.depth.shape
        return water.transpose(0, 2, 1, 3).reshape(ny * self.factor, nx * self.factor)

    def fluxes(self, depth, wet_area=None):
        return kinematic_fluxes(
            geometry=self.geometry,
            slopes=self.slopes,
            storage=depth,
            boundary_x=self.bx,
            boundary_y=self.by,
            spacing=self.dx,
            coarse_manning=self.roughness,
            minimum_wet_area=wet_area,
            prepared=self.prepared,
            reconstruction=self.reconstruction,
        )

    def stable_dt(self, rain, left):
        dt = min(left, self.maximum_dt)
        stage = stage_from_storage(geometry=self.storage_geometry, storage=self.depth)
        count = (stage[..., None] > self.storage_geometry.cell_z).sum(axis=2)
        area = np.maximum(count, 1) * self.dx**2 / self.factor**2
        predicted = self.depth + dt * rain
        x, y, _ = self.fluxes(predicted, area)
        incoming = (
            np.maximum(x[:, :-1], 0)
            + np.maximum(-x[:, 1:], 0)
            + np.maximum(y[:-1], 0)
            + np.maximum(-y[1:], 0)
        )
        _, _, rate = self.fluxes(predicted + dt * incoming / self.dx, area)
        speed = np.max(rate[self.active])
        return min(dt, self.cfl / speed) if speed > 0 else dt

    def _route(self, h, dt):
        x, y, rate = self.fluxes(h)
        if np.any(rate[self.active] * dt > self.cfl * (1 + 1e-12)):
            return None
        # One common multiplier per donor includes simultaneous external discharges.
        x *= self.dx * dt
        y *= self.dx * dt
        outgoing = (
            np.maximum(x[:, 1:], 0)
            + np.maximum(-x[:, :-1], 0)
            + np.maximum(y[1:], 0)
            + np.maximum(-y[:-1], 0)
        )
        alpha = np.minimum(1.0, h * self.dx**2 / (outgoing + 1e-12))
        ax = np.pad(alpha, ((0, 0), (1, 1)), mode="edge")
        ay = np.pad(alpha, ((1, 1), (0, 0)), mode="edge")
        x *= np.where(x > 0, ax[:, :-1], ax[:, 1:])
        y *= np.where(y > 0, ay[:-1], ay[1:])
        new = h - (np.diff(x, axis=1) + np.diff(y, axis=0)) / self.dx**2
        if not np.isfinite(new).all() or new.min() < -1e-13:
            raise RoutingError("invalid surface continuity update")
        return np.maximum(new, 0), x, y

    def advance(self, rain_mm, demand_mm, offer):
        seconds = offer.timestep_seconds
        rate = rain_mm / (1000 * seconds)
        coarse_rate = self._mean(rate)
        demand = demand_mm / 1000
        used = np.zeros_like(demand)
        direct = np.zeros_like(demand)
        xsum = np.zeros(self.bx.shape)
        ysum = np.zeros(self.by.shape)
        elapsed = correction = 0.0
        steps = 0
        while elapsed < seconds and (self.depth.any() or coarse_rate.any()):
            left = seconds - elapsed
            dt = self.stable_dt(coarse_rate, left)
            for _ in range(24):
                if not dt > 0 or elapsed + dt == elapsed:
                    raise RoutingError("hydraulic timestep underflow")
                gross = rate * dt
                # Match the native-patch and coincident-grid ET order of the reference.
                if self.factor == 1:
                    rain_et = np.minimum(gross, demand)
                    pond_et = np.minimum(demand - rain_et, self.depth)
                else:
                    pond_et = np.minimum(self.native_depth(self.depth), demand)
                    rain_et = np.minimum(gross, np.maximum(demand - pond_et, 0))
                after_et = np.maximum(self.depth - self._mean(pond_et), 0)
                capacity = offer.capacity_m_per_s * dt
                room = np.maximum(offer.receiving_depth_m - used, 0)
                net = gross - rain_et
                fresh = np.minimum(np.minimum(net, capacity), room)
                pond = after_et
                if self.factor > 1:
                    transition = (rain_et > 0) & (rate > offer.capacity_m_per_s) & (net > 0)
                    fresh[transition] = np.minimum(
                        fresh[transition],
                        offer.capacity_m_per_s[transition] * net[transition] / rate[transition],
                    )
                    pond = self.native_depth(after_et)
                uptake = fresh + np.minimum(pond, np.minimum(capacity - fresh, room - fresh))
                trial = after_et + self._mean(net - uptake)
                if trial.min() < -1e-13:
                    raise RoutingError("infiltration exceeds actual supply")
                accepted = self._route(np.maximum(trial, 0), dt)
                if accepted is not None:
                    break
                dt /= 2
            else:
                raise RoutingError("post-source CFL retry limit")
            self.depth, x, y = accepted
            xsum += x
            ysum += y
            used += uptake
            direct += rain_et + pond_et
            demand = np.maximum(demand - rain_et - pond_et, 0)
            inc = dt - correction
            following = elapsed + inc
            correction = (following - elapsed) - inc
            elapsed = seconds if dt == left else following
            steps += 1
        return used, direct, xsum, ysum, steps
