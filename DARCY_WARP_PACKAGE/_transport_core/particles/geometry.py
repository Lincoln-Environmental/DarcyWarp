"""Immutable layer-following geometry for ordinary advective path markers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..mesh.structured3d import StructuredGrid3D, _axis_faces
from .model import readonly


def _cell_field(values, shape, name):
    array = np.asarray(values, dtype=np.float64)
    try:
        array = np.broadcast_to(array, shape)
    except ValueError as error:
        raise ValueError(f"{name} must broadcast to {shape}.") from error
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")
    return readonly(array)


def _mask(values, shape, name, default):
    if values is None:
        return readonly(np.full(shape, default, dtype=bool))
    array = np.asarray(values)
    if array.shape != shape or np.any((array != 0) & (array != 1)):
        raise ValueError(f"{name} must be a boolean array of shape {shape}.")
    return readonly(array.astype(bool))


@dataclass(frozen=True, slots=True)
class ParticleCellGeometry:
    """Copied physical bottom/top bounds for one saturated geometry state.

    Zero thickness is permitted and represents physically dry material. No
    artificial vertical thickness or water capacity is introduced.

    :param cell_bottom: Physical lower elevation, scalar or cell-shaped, metres.
    :param cell_top: Physical upper elevation, scalar or cell-shaped, metres.
    """

    cell_bottom: Any
    cell_top: Any

    def __post_init__(self):
        for name in ("cell_bottom", "cell_top"):
            values = np.asarray(getattr(self, name), dtype=np.float64)
            if np.any(~np.isfinite(values)):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, readonly(values))

    def prepare(self, grid):
        """Return independent flat lower/width arrays inside the geological grid.

        :param grid: Structured or layered particle grid owning these cells.
        """
        bottom = _cell_field(self.cell_bottom, grid.shape, "cell_bottom")
        top = _cell_field(self.cell_top, grid.shape, "cell_top")
        if np.any((top < bottom) & grid.active):
            raise ValueError("Particle cell_top cannot lie below cell_bottom.")
        lower, width, _ = particle_geometry(grid)
        geological_bottom = lower[:, 2].reshape(grid.shape)
        geological_top = (lower[:, 2] + width[:, 2]).reshape(grid.shape)
        if np.any((bottom < geological_bottom) & grid.active) or np.any(
            (top > geological_top) & grid.active
        ):
            raise ValueError(
                "Saturated geometry must lie inside its geological cell bounds."
            )
        lower = lower.copy()
        width = width.copy()
        lower[:, 2] = bottom.reshape(-1)
        width[:, 2] = np.where(grid.active, top - bottom, 0).reshape(-1)
        if np.any(~np.isfinite(width)):
            raise ValueError("Particle cell widths overflow at the supplied scale.")
        return readonly(lower), readonly(width)


@dataclass(frozen=True, slots=True, init=False)
class LayeredParticleGrid:
    """Structured horizontal cells with independent physical layer elevations.

    Logical layers increase upwards. Lateral traversal follows the same layer
    and preserves fractional saturated height. Vertical connections skip only
    explicitly excluded pass-through cells, with zero residence in them.
    Excluded geological thickness can be zero or negative; excluded particle
    volume is zero. Overlapping active boxes require explicit release cell IDs.
    This geometry is for ordinary path markers, not Eulerian or random-walk
    solute transport.

    :param nx: Number of horizontal x cells.
    :param ny: Number of horizontal y cells.
    :param nz: Number of logical layers, ordered from bottom to top.
    :param x_faces: Strictly increasing physical x faces, metres.
    :param y_faces: Strictly increasing physical y faces, metres.
    :param cell_bottom: Geological bottom per cell, metres.
    :param cell_top: Geological top per cell, metres.
    :param active: Boolean cell mask; false cells cannot contain markers.
    :param pass_through: Inactive cells omitted from vertical connectivity.
    """

    nx: int
    ny: int
    nz: int
    x_faces: np.ndarray
    y_faces: np.ndarray
    cell_bottom: np.ndarray
    cell_top: np.ndarray
    active: np.ndarray
    pass_through: np.ndarray

    def __init__(
        self,
        nx,
        ny,
        nz,
        *,
        cell_bottom,
        cell_top,
        x_faces=None,
        y_faces=None,
        active=None,
        pass_through=None,
    ):
        for name, count in zip(("nx", "ny", "nz"), (nx, ny, nz)):
            if isinstance(count, (bool, np.bool_)) or int(count) != count or count <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        shape = (int(nz), int(ny), int(nx))
        if int(nx) * int(ny) * int(nz) >= np.iinfo(np.int32).max:
            raise ValueError("The grid exceeds the supported int32 cell-index range.")
        bottom = _cell_field(cell_bottom, shape, "cell_bottom")
        top = _cell_field(cell_top, shape, "cell_top")
        usable = _mask(active, shape, "active", True)
        skipped = _mask(pass_through, shape, "pass_through", False)
        if np.any(usable & skipped):
            raise ValueError("Pass-through cells must be inactive.")
        if np.any((top <= bottom) & usable):
            raise ValueError(
                "Active geological cell thickness must be strictly positive."
            )
        for name, value in (
            ("nx", int(nx)),
            ("ny", int(ny)),
            ("nz", int(nz)),
            ("x_faces", readonly(_axis_faces(int(nx), x_faces, "x_faces"))),
            ("y_faces", readonly(_axis_faces(int(ny), y_faces, "y_faces"))),
            ("cell_bottom", bottom),
            ("cell_top", top),
            ("active", usable),
            ("pass_through", skipped),
        ):
            object.__setattr__(self, name, value)
        with np.errstate(over="ignore", invalid="ignore"):
            volumes = self.cell_volumes
        if np.any(~np.isfinite(volumes)) or np.any(volumes[self.active] <= 0):
            raise ValueError(
                "Active geological cell volumes must be finite and positive."
            )

    @property
    def shape(self):
        """Cell-array shape in ascending layer, row, column order."""
        return self.nz, self.ny, self.nx

    @property
    def size(self):
        """Number of logical cells, including excluded cells."""
        return self.nx * self.ny * self.nz

    @property
    def dx(self):
        """Physical column widths, metres."""
        return np.diff(self.x_faces)

    @property
    def dy(self):
        """Physical row widths, metres."""
        return np.diff(self.y_faces)

    @property
    def cell_volumes(self):
        """Full geological volumes, cubic metres."""
        thickness = np.where(self.active, self.cell_top - self.cell_bottom, 0)
        return thickness * self.dy[None, :, None] * self.dx[None, None, :]


def copy_particle_grid(grid):
    """Copy supported geometry without sharing mutable caller arrays."""
    if isinstance(grid, LayeredParticleGrid):
        return LayeredParticleGrid(
            grid.nx,
            grid.ny,
            grid.nz,
            x_faces=grid.x_faces,
            y_faces=grid.y_faces,
            cell_bottom=grid.cell_bottom,
            cell_top=grid.cell_top,
            active=grid.active,
            pass_through=grid.pass_through,
        )
    if not isinstance(grid, StructuredGrid3D):
        raise TypeError(
            "Particle geometry requires StructuredGrid3D or LayeredParticleGrid."
        )
    copied = StructuredGrid3D(
        grid.nx,
        grid.ny,
        grid.nz,
        x_faces=grid.x_faces,
        y_faces=grid.y_faces,
        z_faces=grid.z_faces,
        active=grid.active,
    )
    for name in ("x_faces", "y_faces", "z_faces", "active"):
        getattr(copied, name).flags.writeable = False
    return copied


def particle_geometry(grid):
    """Build flat cell boxes and reciprocal six-face logical connections."""
    zz, yy, xx = np.indices(grid.shape)
    lower = np.stack(
        (grid.x_faces[xx], grid.y_faces[yy], np.zeros(grid.shape)),
        axis=-1,
    ).reshape(-1, 3)
    width = np.stack(
        (grid.dx[xx], grid.dy[yy], np.zeros(grid.shape)),
        axis=-1,
    ).reshape(-1, 3)
    if isinstance(grid, LayeredParticleGrid):
        lower[:, 2] = grid.cell_bottom.reshape(-1)
        width[:, 2] = np.where(
            grid.active, grid.cell_top - grid.cell_bottom, 0
        ).reshape(-1)
    else:
        lower[:, 2] = grid.z_faces[zz].reshape(-1)
        width[:, 2] = grid.dz[zz].reshape(-1)
    indices = np.arange(grid.size, dtype=np.int32).reshape(grid.shape)
    neighbours = np.full(grid.shape + (6,), -1, dtype=np.int32)
    neighbours[:, :, 1:, 0] = indices[:, :, :-1]
    neighbours[:, :, :-1, 1] = indices[:, :, 1:]
    neighbours[:, 1:, :, 2] = indices[:, :-1, :]
    neighbours[:, :-1, :, 3] = indices[:, 1:, :]
    neighbours[1:, :, :, 4] = indices[:-1, :, :]
    neighbours[:-1, :, :, 5] = indices[1:, :, :]
    if isinstance(grid, LayeredParticleGrid) and np.any(grid.pass_through):
        for layer, row, column in np.argwhere(~grid.pass_through):
            for offset, face in ((-1, 4), (1, 5)):
                adjacent = int(layer) + offset
                while (
                    0 <= adjacent < grid.nz and grid.pass_through[adjacent, row, column]
                ):
                    adjacent += offset
                neighbours[layer, row, column, face] = (
                    indices[adjacent, row, column] if 0 <= adjacent < grid.nz else -1
                )
    return readonly(lower), readonly(width), readonly(neighbours.reshape(-1, 6))
