"""Pathline flow packets separating hydraulic storage from mobile pore volume."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from typing import Any

import numpy as np

from ..mesh.structured3d import StructuredGrid3D
from ..transport.model import TransportProblem, _field
from .geometry import (
    LayeredParticleGrid,
    ParticleCellGeometry,
    copy_particle_grid,
    particle_geometry,
)
from .model import readonly


@dataclass(frozen=True, slots=True)
class ParticleFlowInterval:
    """Accepted hydraulic transfers and independent mobile-water capacities.

    Hydraulic accumulation is signed actual water storage, which can differ
    from mobile pore-water-volume change in compressible/confined flow. The
    hydraulic budget is ``storage_change + div(face_volume) = injection -
    extraction - evaporation``. Particle velocity uses the supplied mobile
    volumes; hydraulic storage is never converted into a source or a sink.

    Supplying both geometry states selects an endpoint-BE reconstruction:
    traversal holds the accepted endpoint geometry and mobile volume fixed.
    Actual water endpoints still validate history continuity. Forward paths
    preserve local coordinates in the start-to-end geometry jump before
    tracing; backward paths apply its inverse after completing the packet.
    Without geometry metadata, mobile water remains affine in physical time.

    This is a path-marker packet, not a conservative solute-transport packet.
    Supply chronological intervals through actual flow reversals.

    :param start_time: Finite accepted interval start, seconds.
    :param end_time: Strictly later finite interval end, seconds.
    :param water_volume_start: Initial mobile pore-water volume per cell, m3.
    :param water_volume_end: Final mobile pore-water volume per cell, m3.
    :param qx_volume: Actual signed x-face volume, positive along increasing x, m3.
    :param qy_volume: Actual signed y-face volume, positive along increasing y, m3.
    :param qz_volume: Actual signed z-face volume, positive along increasing z, m3.
    :param hydraulic_storage_change: Signed hydraulic accumulation per cell, m3.
    :param injection_volume: Actual nonnegative external injected water, m3.
    :param extraction_volume: Actual nonnegative external extracted water, m3.
    :param evaporation_volume: Actual nonnegative solute-free water removal, m3.
    :param absolute_face_volumes: Optional gross absolute x/y/z volumes for reversal checks.
    :param geometry_start: Optional actual saturated bounds at the original packet start.
    :param geometry_end: Optional endpoint saturated bounds for BE path reconstruction.
    :param link_from_cell: Flat origin cell IDs of explicit nonadjacent vertical connections.
    :param link_to_cell: Flat destination cell IDs of those connections.
    :param link_volume: Signed water volume, positive from origin to destination, m3.
    :param absolute_link_volume: Optional gross absolute connection volumes, m3.
    :param label: Optional diagnostic label.
    """

    start_time: float
    end_time: float
    water_volume_start: Any
    water_volume_end: Any
    qx_volume: Any
    qy_volume: Any
    qz_volume: Any
    _: KW_ONLY
    hydraulic_storage_change: Any
    injection_volume: Any = 0.0
    extraction_volume: Any = 0.0
    evaporation_volume: Any = 0.0
    absolute_face_volumes: tuple[Any, Any, Any] | None = None
    geometry_start: ParticleCellGeometry | None = None
    geometry_end: ParticleCellGeometry | None = None
    link_from_cell: Any | None = None
    link_to_cell: Any | None = None
    link_volume: Any | None = None
    absolute_link_volume: Any | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        start, end = float(self.start_time), float(self.end_time)
        duration = end - start
        if not np.isfinite(start) or not np.isfinite(end) or not np.isfinite(duration):
            raise ValueError("Particle-flow times and duration must be finite.")
        if duration <= 0:
            raise ValueError("Particle-flow end_time must be later than start_time.")
        object.__setattr__(self, "start_time", start)
        object.__setattr__(self, "end_time", end)
        for name in (
            "water_volume_start",
            "water_volume_end",
            "qx_volume",
            "qy_volume",
            "qz_volume",
            "hydraulic_storage_change",
            "injection_volume",
            "extraction_volume",
            "evaporation_volume",
        ):
            array = np.asarray(getattr(self, name), dtype=np.float64)
            if np.any(~np.isfinite(array)):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, readonly(array))
        if self.absolute_face_volumes is not None:
            if len(self.absolute_face_volumes) != 3:
                raise ValueError(
                    "absolute_face_volumes must contain x, y and z arrays."
                )
            absolute = []
            for values in self.absolute_face_volumes:
                array = np.asarray(values, dtype=np.float64)
                if np.any(~np.isfinite(array)) or np.any(array < 0):
                    raise ValueError(
                        "Absolute face volumes must be finite and nonnegative."
                    )
                absolute.append(readonly(array))
            object.__setattr__(self, "absolute_face_volumes", tuple(absolute))
        if (self.geometry_start is None) != (self.geometry_end is None):
            raise ValueError(
                "geometry_start and geometry_end must be supplied together."
            )
        for name in ("geometry_start", "geometry_end"):
            values = getattr(self, name)
            if values is not None and not isinstance(values, ParticleCellGeometry):
                raise TypeError(f"{name} must be ParticleCellGeometry.")
        links = (self.link_from_cell, self.link_to_cell, self.link_volume)
        if any(value is not None for value in links):
            if any(value is None for value in links):
                raise ValueError(
                    "All three link_from_cell/link_to_cell/link_volume arrays are required."
                )
            for name in ("link_from_cell", "link_to_cell"):
                values = np.asarray(getattr(self, name))
                if (
                    values.ndim != 1
                    or not np.issubdtype(values.dtype, np.integer)
                    or np.any(values < 0)
                    or np.any(values >= np.iinfo(np.int32).max)
                ):
                    raise ValueError(f"{name} must contain nonnegative int32 cell IDs.")
                object.__setattr__(self, name, readonly(values.astype(np.int32)))
            values = np.asarray(self.link_volume, dtype=np.float64)
            if (
                values.ndim != 1
                or values.shape != self.link_from_cell.shape
                or values.shape != self.link_to_cell.shape
                or np.any(~np.isfinite(values))
            ):
                raise ValueError(
                    "link_volume must be a finite matching one-dimensional array."
                )
            object.__setattr__(self, "link_volume", readonly(values))
        if self.absolute_link_volume is not None:
            values = np.asarray(self.absolute_link_volume, dtype=np.float64)
            if (
                self.link_volume is None
                or values.shape != self.link_volume.shape
                or np.any(~np.isfinite(values))
                or np.any(values < 0)
            ):
                raise ValueError(
                    "absolute_link_volume must be finite, nonnegative and match link_volume."
                )
            object.__setattr__(self, "absolute_link_volume", readonly(values))
        if self.label is not None and not isinstance(self.label, str):
            raise TypeError("label must be a string or None.")

    def prepare(
        self,
        grid: StructuredGrid3D | LayeredParticleGrid,
        *,
        water_balance_atol=1e-12,
        water_balance_rtol=1e-10,
    ):
        """Validate independent hydraulic storage and mobile capacities.

        :param grid: Matching orthogonal geometry.
        :param water_balance_atol: Absolute hydraulic rate tolerance, m3/s.
        :param water_balance_rtol: Relative hydraulic rate tolerance.
        """
        return _PreparedParticleFlowInterval(
            self, grid, water_balance_atol, water_balance_rtol
        )


class _PreparedParticleFlowInterval:
    """Private immutable-array path preparation with no solute problem interface."""

    def __init__(self, interval, grid, atol, rtol):
        if not isinstance(grid, (StructuredGrid3D, LayeredParticleGrid)):
            raise TypeError(
                "ParticleFlowInterval requires StructuredGrid3D or LayeredParticleGrid."
            )
        if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0 or rtol < 0:
            raise ValueError("Water-balance tolerances must be finite and nonnegative.")
        self.interval = interval
        self.grid = copy_particle_grid(grid)
        self.shape = grid.shape
        self.active = readonly(grid.active.reshape(-1))
        self.start_time, self.end_time = interval.start_time, interval.end_time
        self.duration = self.end_time - self.start_time
        self.label = interval.label
        self.water_start = readonly(
            _field(
                interval.water_volume_start, self.shape, "water_volume_start"
            ).reshape(-1)
        )
        self.water_end = readonly(
            _field(interval.water_volume_end, self.shape, "water_volume_end").reshape(
                -1
            )
        )
        self.water_rate = readonly((self.water_end - self.water_start) / self.duration)
        if np.any(~np.isfinite(self.water_rate)):
            raise ValueError(
                "Mobile water-volume rates overflow at the requested scale."
            )
        for name in ("water_start", "water_end"):
            if np.any(getattr(self, name)[~self.active] != 0):
                raise ValueError(
                    "Mobile water inventory must vanish in inactive cells."
                )
        for name in (
            "hydraulic_storage_change",
            "injection_volume",
            "extraction_volume",
            "evaporation_volume",
        ):
            values = _field(
                getattr(interval, name),
                self.shape,
                name,
                signed=name == "hydraulic_storage_change",
            ).reshape(-1)
            if np.any(values[~self.active] != 0):
                raise ValueError(f"{name} must vanish in inactive cells.")
            setattr(self, name, readonly(values))
        shapes = (
            (grid.nz, grid.ny, grid.nx + 1),
            (grid.nz, grid.ny + 1, grid.nx),
            (grid.nz + 1, grid.ny, grid.nx),
        )
        face_volumes = []
        for name, shape in zip(("qx_volume", "qy_volume", "qz_volume"), shapes):
            values = readonly(_field(getattr(interval, name), shape, name, signed=True))
            setattr(self, name, values)
            face_volumes.append(values)
        self.absolute_face_volumes = None
        if interval.absolute_face_volumes is not None:
            absolute = []
            for axis, values in enumerate(interval.absolute_face_volumes):
                actual = _field(values, shapes[axis], f"absolute_face_volumes[{axis}]")
                net = np.abs(face_volumes[axis])
                tolerance = atol * self.duration + rtol * np.maximum(actual, net)
                if np.any(actual < net - tolerance):
                    raise ValueError(
                        "Absolute face volumes cannot be smaller than net magnitudes."
                    )
                if np.any(actual > net + tolerance):
                    raise ValueError(
                        "Unresolved face-flow reversal: provide chronological intervals."
                    )
                absolute.append(readonly(actual))
            self.absolute_face_volumes = tuple(absolute)
        self.cell_lower, self.cell_width, self.neighbours = particle_geometry(self.grid)
        self.geometry_start_lower = None
        self.geometry_start_width = None
        if interval.geometry_start is not None:
            self.geometry_start_lower, self.geometry_start_width = (
                interval.geometry_start.prepare(self.grid)
            )
            self.cell_lower, self.cell_width = interval.geometry_end.prepare(self.grid)
            if np.any(
                (self.water_start > 0) & (self.geometry_start_width[:, 2] == 0)
            ) or np.any((self.water_end > 0) & (self.cell_width[:, 2] == 0)):
                raise ValueError(
                    "Positive mobile water requires positive saturated cell thickness."
                )
        self.layer_following = (
            isinstance(grid, LayeredParticleGrid) or interval.geometry_start is not None
        )
        self.face_volumes = np.stack(
            (
                self.qx_volume[..., :-1],
                self.qx_volume[..., 1:],
                self.qy_volume[:, :-1, :],
                self.qy_volume[:, 1:, :],
                self.qz_volume[:-1, ...],
                self.qz_volume[1:, ...],
            ),
            axis=-1,
        ).reshape(-1, 6)
        if (
            isinstance(grid, LayeredParticleGrid)
            or interval.geometry_start is not None
            or interval.link_volume is not None
        ):
            self._validate_general_hydraulics(atol, rtol)
            self.face_volumes = readonly(self.face_volumes)
            self.face_rates = readonly(self.face_volumes / self.duration)
            return
        problem = TransportProblem(
            self.grid,
            self.water_start,
            self.qx_volume / self.duration,
            self.qy_volume / self.duration,
            self.qz_volume / self.duration,
            water_volume_rate=self.hydraulic_storage_change / self.duration,
            injection_rate=self.injection_volume / self.duration,
            extraction_rate=self.extraction_volume / self.duration,
            water_loss_rate=self.evaporation_volume / self.duration,
            inflow_concentrations={
                side: 0.0 for side in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
            },
            allow_dry=True,
            water_balance_atol=atol,
            water_balance_rtol=rtol,
        )
        dry = self.active & (self.water_start == 0) & (self.water_end == 0)
        transferred = np.any(problem.face_flow[problem.cell_faces] != 0, axis=1)
        transferred |= (
            (self.injection_volume > 0)
            | (self.extraction_volume > 0)
            | (self.evaporation_volume > 0)
        )
        transferred |= self.hydraulic_storage_change != 0
        if np.any(dry & transferred):
            raise ValueError(
                "A cell dry throughout the interval cannot carry water transfers; supply chronological wetting/drying intervals."
            )
        self.water_balance_error = problem.water_balance_error
        self.face_volumes = readonly(self.face_volumes)
        self.face_rates = readonly(self.face_volumes / self.duration)

    def _validate_general_hydraulics(self, atol, rtol):
        """Validate actual shared flows, independent storage and optional links."""
        grid = self.grid
        active = grid.active
        if not np.any(active):
            raise ValueError("Particle flow requires at least one active cell.")
        open_x = np.zeros(self.qx_volume.shape, dtype=bool)
        open_y = np.zeros(self.qy_volume.shape, dtype=bool)
        open_z = np.zeros(self.qz_volume.shape, dtype=bool)
        open_x[..., 0], open_x[..., -1] = active[..., 0], active[..., -1]
        open_x[..., 1:-1] = active[..., :-1] & active[..., 1:]
        open_y[:, 0, :], open_y[:, -1, :] = active[:, 0, :], active[:, -1, :]
        open_y[:, 1:-1, :] = active[:, :-1, :] & active[:, 1:, :]
        open_z[0], open_z[-1] = active[0], active[-1]
        open_z[1:-1] = active[:-1] & active[1:]
        for values, opened in zip(
            (self.qx_volume, self.qy_volume, self.qz_volume), (open_x, open_y, open_z)
        ):
            if np.any(values[~opened] != 0):
                raise ValueError(
                    "Ordinary face flow touching an inactive cell must be zero; use explicit pass-through links."
                )
        interval = self.interval
        if interval.link_volume is not None:
            if not isinstance(grid, LayeredParticleGrid):
                raise ValueError(
                    "Nonadjacent vertical links require LayeredParticleGrid."
                )
            if interval.absolute_link_volume is not None:
                gross, net = interval.absolute_link_volume, np.abs(interval.link_volume)
                tolerance = atol * self.duration + rtol * np.maximum(gross, net)
                if np.any(gross < net - tolerance):
                    raise ValueError(
                        "Absolute link volumes cannot be smaller than net magnitudes."
                    )
                if np.any(gross > net + tolerance):
                    raise ValueError(
                        "Unresolved link-flow reversal: provide chronological intervals."
                    )
            seen = set()
            plane = grid.nx * grid.ny
            for origin, target, volume in zip(
                interval.link_from_cell, interval.link_to_cell, interval.link_volume
            ):
                origin, target = int(origin), int(target)
                if origin >= grid.size or target >= grid.size or origin == target:
                    raise ValueError(
                        "Vertical link cell IDs must be distinct cells inside the grid."
                    )
                if not self.active[origin] or not self.active[target]:
                    raise ValueError("Vertical links require active endpoint cells.")
                if origin % plane != target % plane or abs(target - origin) <= plane:
                    raise ValueError(
                        "Explicit links must join nonadjacent vertical cells in the same column."
                    )
                pair = (min(origin, target), max(origin, target))
                if pair in seen:
                    raise ValueError(
                        "A vertical connection must be represented by one shared link."
                    )
                seen.add(pair)
                face = 5 if target > origin else 4
                opposite = face ^ 1
                if (
                    self.neighbours[origin, face] != target
                    or self.neighbours[target, opposite] != origin
                ):
                    raise ValueError(
                        "Vertical links must match reciprocal pass-through neighbours."
                    )
                if (
                    self.face_volumes[origin, face] != 0
                    or self.face_volumes[target, opposite] != 0
                ):
                    raise ValueError(
                        "Vertical links cannot duplicate ordinary vertical face volumes."
                    )
                signed = float(volume) if face == 5 else -float(volume)
                self.face_volumes[origin, face] = signed
                self.face_volumes[target, opposite] = signed
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            rates = self.face_volumes / self.duration
            storage = self.hydraulic_storage_change / self.duration
            injection = self.injection_volume / self.duration
            extraction = self.extraction_volume / self.duration
            evaporation = self.evaporation_volume / self.duration
            defect = (
                storage
                + np.sum(rates * np.array([-1, 1, -1, 1, -1, 1]), axis=1)
                - injection
                + extraction
                + evaporation
            )
            scale = (
                np.abs(storage)
                + np.sum(np.abs(rates), axis=1)
                + injection
                + extraction
                + evaporation
            )
        if (
            np.any(~np.isfinite(rates))
            or np.any(~np.isfinite(defect[self.active]))
            or np.any(~np.isfinite(scale[self.active]))
        ):
            raise ValueError(
                "Water-balance rates overflow at the requested physical scale."
            )
        self.water_balance_error = float(np.max(np.abs(defect[self.active]), initial=0))
        invalid = self.active & (np.abs(defect) > atol + rtol * scale)
        if np.any(invalid):
            cell = int(np.flatnonzero(invalid)[0])
            raise ValueError(
                f"Prescribed water discharges and sources do not balance water storage: cell {cell} has defect {defect[cell]:.6g} m3/s."
            )
        # Geometry-aware native packets can contain the donor's numerical dry
        # flux floor. Hydraulic accounting remains authoritative, but physical
        # markers terminate at zero capacity instead of using that floor.
        if interval.geometry_start is None:
            dry = self.active & (self.water_start == 0) & (self.water_end == 0)
            transferred = np.any(self.face_volumes != 0, axis=1)
            transferred |= (
                self.injection_volume + self.extraction_volume + self.evaporation_volume
            ) > 0
            transferred |= self.hydraulic_storage_change != 0
            if np.any(dry & transferred):
                raise ValueError(
                    "A cell dry throughout the interval cannot carry water transfers; supply chronological wetting/drying intervals."
                )
