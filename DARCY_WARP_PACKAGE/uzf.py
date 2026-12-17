# SPDX-License-Identifier: AGPL-3.0-or-later
"""Map UZF1 land forcing onto the DIS or refined groundwater mesh."""

from dataclasses import dataclass

import numpy as np
import warp as wp

from .physics import sfr2_routing as hydraulic
from .physics import uzf
from .physics.sfr2_wave_routing import WaveColumn


@dataclass(frozen=True)
class UZFBudget:
    """Column volumes and rates, positive in the named direction. Cells are flat groundwater indices."""

    cell: np.ndarray
    destination: np.ndarray
    applied: np.ndarray
    infiltration: np.ndarray
    rejected: np.ndarray
    seepage: np.ndarray
    soil_et: np.ndarray
    groundwater_et: np.ndarray
    recharge: np.ndarray
    storage: np.ndarray
    storage_rate: np.ndarray
    depth: np.ndarray

    @property
    def residual(self):
        return self.infiltration - self.recharge - self.soil_et - self.storage_rate

    @property
    def runoff(self):
        return self.seepage + self.rejected


def wave_states(stream, waves, storage):
    """Double-buffer moisture history. Only the scratch event arrays are shared."""
    device = stream.device
    shape = waves.shape[:2]
    arrivals = wp.empty(shape, dtype=wp.float64, device=device)
    intercepts = wp.empty(shape, dtype=wp.int32, device=device)

    def state():
        s = hydraulic.State()
        col = WaveColumn()
        col.waves = stream.upload(waves, wp.vec4d)
        col.flags = wp.zeros(shape, dtype=wp.vec2i, device=device)
        col.arrivals, col.intercepts = arrivals, intercepts
        s.columns = col
        s.storage = stream.upload(storage)
        s.counts = wp.ones(shape[0], dtype=wp.int32, device=device)
        s.loss = wp.zeros(len(stream.cells), dtype=wp.float64, device=device)
        return s

    return state(), state()


class UnsaturatedZone:
    def __init__(self, stream, package):
        self.package = u = package
        mapping = stream.mapping
        a = mapping.a
        if any(getattr(u, opt, False) for opt in ("capillaryuzet", "etsquare")):
            raise NotImplementedError("Require the linear UZF evapotranspiration law")
        if u.iuzfopt not in (-2, -1, 0, 1, 2) or u.nuztop not in (1, 2, 3):
            raise ValueError("Invalid IUZFOPT or NUZTOP")
        mask = u.iuzfbnd.array.ravel()[mapping.parent]
        if np.any(mask < 0):
            raise NotImplementedError(
                "Negative IUZFBND is unsupported. Use NUZTOP=3 and a positive lake-bed mask"
            )
        layers = np.zeros_like(mask)
        if u.nuztop == 2:
            layers = np.maximum(mask - 1, 0)
        elif u.nuztop == 3:
            layers = (a.active[mapping.owners] != 0).argmax(axis=0)
        if np.any(layers >= mapping.shape[0]):
            raise ValueError("IUZFBND layer outside the aquifer")
        all_cells = np.arange(len(mask)) + layers * len(mask)
        ids = np.flatnonzero((mask > 0) & (a.active[mapping.owners.ravel()[all_cells]] > 0))
        if not len(ids):
            raise ValueError("No active UZF columns")
        self.cells = cells = all_cells[ids]
        self.under = np.full(len(ids), -1, int)
        source = mapping.owners.ravel()[cells]
        self.parent = mapping.parent[ids]
        n = len(ids)
        self.offset = len(stream.cells)

        def field(key, default=0.0):
            data = getattr(u, key, None)
            return np.full(n, default) if data is None else data.array.astype(float).ravel()[self.parent]

        self.destination = field("irunbnd").astype(int) if u.irunflg else np.zeros(n, int)
        targets = {s: i for i, s in enumerate(stream.order)}
        if set(self.destination) - {0} - targets.keys():
            raise ValueError("IRUNBND refers to an unknown segment or lake")
        receiver = np.array([targets.get(i, -1) for i in self.destination])
        routed = np.flatnonzero(receiver >= 0)
        self.base = None
        if len(routed):
            self.base = wp.clone(stream.network.supply)
            self.starts = stream.upload(
                np.r_[0, np.bincount(receiver[routed], minlength=len(targets)).cumsum()],
                wp.int32,
            )
            self.rows = stream.upload(
                self.offset + routed[np.argsort(receiver[routed], kind="stable")],
                wp.int32,
            )
        land = self.land = uzf.Land()
        land.cell = stream.upload(cells, wp.int32)
        land.lake_row = stream.upload(self.under, wp.int32)
        land.delayed = int(u.iuzfopt > 0)
        land.trailing = int(u.ntrail2 or 0) if land.delayed else 0
        land.capacity = land.trailing * int(u.nsets) if land.delayed else 1
        if land.delayed and (land.trailing < 2 or land.capacity < 2 * land.trailing + 3):
            raise ValueError("Insufficient NTRAIL2 or NSETS2")
        dis = stream.model.dis
        land.threshold = (
            1e-9
            * {1: 1 / 86400, 2: 1 / 1440, 3: 1 / 24, 5: 365}.get(dis.itmuni, 1)
            * {1: 1 / 0.3048, 3: 100}.get(dis.lenuni, 1)
        )
        land.depression = max(1e-6, float(u.surfdep))
        top = (
            a.bottom[source] + a.dz[source]
            if u.nuztop != 1
            else dis.top.array.ravel()[self.parent].astype(float)
        )
        top = top - 0.5 * land.depression
        if stream.lak is not None:
            below = stream.lak.shore[ids] > 0
            top[below] = a.bottom[source[below]] + a.dz[source[below]] - 0.5 * land.depression
        area = mapping.plan.areas[ids]
        k = field("vks") if abs(u.iuzfopt) <= 1 else a.kz[source]
        intake = k
        seep = k
        if getattr(u, "rejectsurfk", False):
            intake = field("surfk")
        if getattr(u, "seepsurfk", False):
            seep = field("surfk")
        coeff = np.zeros(n) if u.nosurfleak else 2.0 * area * seep / a.dz[source]
        geometry = np.column_stack((top, coeff, intake, seep))
        if not np.isfinite(geometry).all() or np.any(k <= 0) or np.any(intake < 0) or np.any(seep < 0):
            raise ValueError("Invalid UZF geometry or conductivity")
        land.geometry = stream.upload(geometry, wp.vec4d)
        self.trial = t = hydraulic.Trial()
        t.area = stream.upload(area)
        t.conductivity = stream.upload(k)
        t.flux = wp.empty_like(t.area)
        t.depth = wp.empty_like(t.area)
        t.budget = wp.empty(n, dtype=wp.vec4d, device=stream.device)
        waves = np.zeros((n, land.capacity + 3, 4))
        storage = np.zeros(n)
        if land.delayed:
            sat = field("thts")
            res = field("thtr") if u.specifythtr else np.maximum(0.0, sat - a.sy[source])
            if dis.steady.array.all() and not u.specifythtr:
                res = np.zeros(n)
            initial = np.maximum(res, field("thti")) if not dis.steady.array[0] else res
            exponent = field("eps")
            if not np.isfinite([sat, res, initial, exponent]).all() or np.any(
                (initial > sat) | (sat <= res) | (sat > 1) | (res < 0) | (exponent <= 1)
            ):
                raise ValueError("Invalid UZF water content or Brooks-Corey exponent")
            land.soil = stream.upload(np.column_stack((res, sat, exponent, initial)), wp.vec4d)
            depth = np.maximum(0.0, top - a.initial[source])
            initial = np.where(depth > 0, initial, res)
            storage = area * depth * (initial - res)
            waves[:, 1, 0] = initial
            waves[:, 1, 1] = k * ((initial - res) / (sat - res)) ** exponent
            waves[:, 1, 3] = depth
        else:
            land.soil = wp.zeros(n, dtype=wp.vec4d, device=stream.device)
        self.old, self.new = wave_states(stream, waves, storage)
        land.forcing = wp.empty(n, dtype=wp.vec4d, device=stream.device)

    def period(self, p, stream):
        if self.base is not None:
            # The device field includes the previous step's runoff. Always
            # start from the original SFR stress even if ITMP reuses it.
            self.baseline = stream.upload(stream.values["lateral"], wp.vec3d)
        u = self.package

        def get(field):
            return getattr(u, field)[p].array.ravel()[self.parent].astype(float)

        f = np.zeros((len(self.cells), 4))
        f[:, 0] = get("finf")
        if u.ietflg:
            f[:, 1] = get("pet")
            f[:, 2] = get("extdp")
            if self.land.delayed:
                f[:, 3] = get("extwc")
        if np.any(f < 0) or not np.isfinite(f).all():
            raise ValueError("Invalid UZF period forcing")
        self.land.forcing.assign(f)

    def route(self, stream, head, under=False):
        wp.launch(
            uzf.route_land,
            len(self.cells),
            device=stream.device,
            inputs=[
                self.land,
                self.old,
                self.new,
                self.trial,
                head,
                stream.dt,
                int(stream.steady),
                self.offset,
                int(under),
                stream.result,
            ],
        )
        if self.base is not None and not under:
            wp.launch(
                uzf.runoff,
                len(stream.order),
                device=stream.device,
                inputs=[
                    self.base,
                    self.starts,
                    self.rows,
                    stream.result,
                    stream.network.supply,
                    stream.network.bounds,
                    stream.r.method,
                    stream.r.length,
                    self.baseline,
                    stream.r.lateral,
                ],
            )

    def read(self, rows):
        v = rows[self.offset : self.offset + len(self.cells)]
        if (v[:, 0] < 0).any():
            raise RuntimeError("UZF wave capacity exhausted. Increase NSETS2")
        return UZFBudget(
            self.cells.copy(),
            self.destination.copy(),
            *v[:, [0, 13, 7, 4, 9, 5, 2, 11, 12, 3]].T,
        )

    def accept(self):
        self.old, self.new = self.new, self.old
