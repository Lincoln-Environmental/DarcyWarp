# SPDX-License-Identifier: AGPL-3.0-only
"""One surface store with native-grid finite soil acceptance."""

from dataclasses import dataclass

import numpy as np

from ._vendor.rushton_recharge.data import GriddedRushtonParameters
from ._vendor.rushton_recharge.surface_soil import SurfaceSoilSession
from .balance import BalanceError, Residual, check, paired
from .mapping import Grid
from .routing import Surface


@dataclass(frozen=True)
class Outlet:
    """External hydraulic face. A missing reach denotes export out of the domain."""

    side: str
    index: int
    reach: int | None = None


@dataclass(frozen=True)
class LandStep:
    recharge: np.ndarray
    infiltration: np.ndarray
    percolation: np.ndarray
    direct_et: np.ndarray
    root_et: np.ndarray
    outlets: np.ndarray
    surface_change: float
    soil_change: float
    hydraulic_steps: int
    worst: Residual
    face_x: np.ndarray
    face_y: np.ndarray

    @property
    def worst_cell_error(self):
        return self.worst.magnitude


class Land:
    """CPU FP64 kinematic routing coupled to one soil profile per DEM pixel."""

    def __init__(
        self,
        *,
        elevation_m,
        spacing_m,
        manning_n,
        paw_mm,
        raw_mm,
        initial_smd_mm,
        soil_config,
        outlets=(),
        origin=(0.0, 0.0),
        active=None,
        factor=1,
        maximum_dt=60.0,
        cfl=0.4,
        reconstruction="inclined",
        local_runoff=False,
    ):
        z = np.array(elevation_m, float, copy=True)
        ny, nx = z.shape
        if (
            not np.isfinite(z).all()
            or not isinstance(factor, int)
            or factor < 1
            or ny % factor
            or nx % factor
        ):
            raise ValueError("finite DEM and integer hydraulic aggregation factor required")
        if (
            not np.isfinite(spacing_m)
            or spacing_m <= 0
            or np.any(np.asarray(soil_config.pet_factor) != 1.0)
        ):
            raise ValueError("positive spacing and unit soil pet_factor required")
        self.grid = Grid(
            origin[0] + np.arange(nx + 1) * spacing_m, origin[1] + np.arange(ny + 1) * spacing_m
        )
        if active is not None and not np.isin(active, [0, 1]).all():
            raise ValueError("invalid soil mask")
        self.active = (
            np.ones(z.shape, bool) if active is None else np.array(active, bool, copy=True)
        )
        if self.active.shape != z.shape:
            raise ValueError("soil mask shape")
        self.factor = factor
        self.elevation = z
        self.outlets = tuple(outlets)
        self.local_runoff = local_runoff
        if local_runoff and len(self.outlets) != 1:
            raise ValueError("instantaneous runoff requires a single declared destination")
        shape = (ny // factor, nx // factor)
        count = self._sum(self.active)
        if np.any((count != 0) & (count != factor**2)):
            raise ValueError("mixed mask within a hydraulic cell")
        parameters = GriddedRushtonParameters(
            paw_mm=np.broadcast_to(paw_mm, z.shape),
            raw_mm=np.broadcast_to(raw_mm, z.shape),
            kc=np.ones(z.shape),
            active_mask=self.active,
        )
        soil = SurfaceSoilSession(
            parameters, cell_area_m2=spacing_m**2, config=soil_config, initial_smd_mm=initial_smd_mm
        )
        wet = count > 0
        bx = np.ones((shape[0], shape[1] + 1), int)
        by = np.ones((shape[0] + 1, shape[1]), int)
        bx[:, 1:-1] = ~(wet[:, :-1] & wet[:, 1:])
        by[1:-1] = ~(wet[:-1] & wet[1:])
        edges = dict(
            west=(bx[:, 0], count[:, 0]),
            east=(bx[:, -1], count[:, -1]),
            north=(by[0], count[0]),
            south=(by[-1], count[-1]),
        )
        seen = set()
        for o in self.outlets:
            if o.side not in edges or (o.side, o.index) in seen:
                raise ValueError("invalid or duplicate outlet")
            face, live = edges[o.side]
            if not isinstance(o.index, int) or not 0 <= o.index < len(face) or not live[o.index]:
                raise ValueError("inactive or missing outlet")
            face[o.index] = 2
            seen.add((o.side, o.index))
        self.soil = soil
        self.soil_area = spacing_m**2
        self.surface = Surface(
            native=z,
            spacing=spacing_m,
            factor=factor,
            active=wet,
            roughness=manning_n,
            bx=bx,
            by=by,
            maximum_dt=maximum_dt,
            cfl=cfl,
            reconstruction=reconstruction,
        )

    def outlet_elevation(self, outlet):
        """Lowest native sill on a hydraulic edge, in the DEM vertical datum."""
        g = self.surface.geometry
        return {
            "west": g.face_z_min_x[:, 0],
            "east": g.face_z_min_x[:, -1],
            "north": g.face_z_min_y[0, :],
            "south": g.face_z_min_y[-1, :],
        }[outlet.side][outlet.index]

    def _sum(self, field):
        f = self.factor
        y, x = self.grid.shape
        return field.reshape(y // f, f, x // f, f).sum(axis=(1, 3))

    def _soil_volume(self):
        s = self.soil
        return np.where(s.active, s.paw - s.smd_mm + s.mobile_mm + s.vadose_mm, 0.0).reshape(
            s.shape
        ) * (self.soil_area / 1000)

    def advance(self, *, water_mm, pet_mm_day, seconds, soil_seconds):
        """Advance from a caller-owned checkpoint. Input depths are integrated."""
        surface, soil = self.surface, self.soil
        if seconds <= 0 or soil_seconds <= 0:
            raise ValueError("time steps must be positive")
        root = np.zeros(self.grid.shape)
        recharge, infiltrated, direct = (np.zeros_like(root) for _ in range(3))
        outlets = np.zeros(len(self.outlets))
        percolation = np.zeros_like(root)
        steps = 0
        ds = dw = 0.0
        worst = Residual()
        face_x = np.zeros_like(surface.bx, dtype=float)
        face_y = np.zeros_like(surface.by, dtype=float)
        left = seconds
        while left:
            dt = min(left, soil_seconds)
            prev = surface.depth.copy()
            old = self._soil_volume()
            supply = np.broadcast_to(water_mm, self.grid.shape) * (dt / seconds)
            if not np.isfinite(supply).all() or np.any(supply < 0) or np.any(supply[~self.active]):
                raise ValueError("invalid water supply")
            offer = soil.begin_interval(timestep_seconds=dt, pet_mm_day=pet_mm_day)
            if self.local_runoff:
                if np.any(prev):
                    raise ValueError("instantaneous runoff cannot start ponded")
                et = np.minimum(supply, soil.direct_et_remaining_mm()) / 1000
                available = np.maximum(supply / 1000 - et, 0)
                uptake = np.minimum(
                    available, np.minimum(offer.receiving_depth_m, offer.capacity_m_per_s * dt)
                )
                divergence = self._sum(available - uptake) * self.soil_area
                outlets[0] += divergence.sum()
                n = 0
            else:
                uptake, et, x, y, n = surface.advance(supply, soil.direct_et_remaining_mm(), offer)
                outward = dict(west=-x[:, 0], east=x[:, -1], north=-y[0], south=y[-1])
                flux = np.array([outward[o.side][o.index] for o in self.outlets])
                if np.any(flux < 0):
                    raise BalanceError("inflow at a one-way outlet")
                paired("outlet faces", flux.sum(), sum(v.sum() for v in outward.values()))
                outlets += flux
                face_x += x
                face_y += y
                divergence = np.diff(x, axis=1) + np.diff(y, axis=0)
            accepted = soil.commit_interval(accepted_infiltration_m=uptake, direct_et_m=et)
            drain = accepted.recharge_mm * (self.soil_area / 1000)
            actual_et = accepted.direct_et_mm * (self.soil_area / 1000)
            depth = surface.depth
            if any(
                np.any(v < 0)
                for v in (
                    depth,
                    soil.smd_mm,
                    soil.mobile_mm,
                    soil.vadose_mm,
                    soil.paw - soil.smd_mm,
                )
            ):
                raise BalanceError("negative land store")
            d_surface = (depth - prev) * surface.dx**2
            d_soil = self._soil_volume() - old
            root_loss = accepted.root_et_mm * (self.soil_area / 1000)
            water = supply * (self.soil_area / 1000)
            infil = uptake * self.soil_area
            paired(
                "accepted infiltration", infil, accepted.accepted_infiltration_m * self.soil_area
            )
            soil_net = infil - root_loss - drain
            surface_net = self._sum(water - actual_et - infil)
            worst = max(
                worst,
                check("soil", soil_net - d_soil, infil + root_loss + drain + abs(d_soil)),
                check(
                    "surface",
                    surface_net - divergence - d_surface,
                    self._sum(water + actual_et + infil) + abs(divergence) + abs(d_surface),
                ),
            )
            ds += d_surface.sum()
            dw += d_soil.sum()
            recharge += drain
            percolation += accepted.percolation_mm * (self.soil_area / 1000)
            infiltrated += infil
            direct += actual_et
            root += root_loss
            steps += n
            left -= dt
        return LandStep(
            recharge,
            infiltrated,
            percolation,
            direct,
            root,
            outlets,
            float(ds),
            float(dw),
            steps,
            worst,
            face_x,
            face_y,
        )
