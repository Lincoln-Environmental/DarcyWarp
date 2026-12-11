"""Three-dimensional orthogonal cell geometry for conservative transport."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _axis_faces(count: int, values: Any | None, name: str) -> np.ndarray:
    result = (
        np.linspace(0.0, 1.0, count + 1)
        if values is None
        else np.asarray(values, dtype=np.float64)
    )
    if result.shape != (count + 1,):
        raise ValueError(f"{name} must have shape {(count + 1,)}.")
    widths = np.diff(result)
    if (
        not np.all(np.isfinite(result))
        or not np.all(np.isfinite(widths))
        or np.any(widths <= 0.0)
    ):
        raise ValueError(
            f"{name} must contain finite, strictly increasing coordinates."
        )
    return result.copy()


@dataclass(frozen=True, slots=True)
class StructuredGrid3D:
    """An orthogonal Cartesian grid whose arrays use ``(nz, ny, nx)`` order.

    Coordinates and cell widths are measured in metres, and ``cell_volumes``
    contains physical volumes in cubic metres. A one-layer problem therefore
    retains an explicit physical layer thickness.

    :param nx: Positive integer number of x cells.
    :param ny: Positive integer number of y cells.
    :param nz: Positive integer number of z cells.
    :param x_faces: Optional x face coordinates; defaults to the unit interval.
    :param y_faces: Optional y face coordinates; defaults to the unit interval.
    :param z_faces: Optional z face coordinates; defaults to the unit interval.
    :param active: Optional boolean cell mask; false cells are impermeable.
    """

    nx: int
    ny: int
    nz: int
    x_faces: np.ndarray
    y_faces: np.ndarray
    z_faces: np.ndarray
    active: np.ndarray

    def __init__(
        self,
        nx: int,
        ny: int,
        nz: int,
        *,
        x_faces: Any | None = None,
        y_faces: Any | None = None,
        z_faces: Any | None = None,
        active: Any | None = None,
    ) -> None:
        counts = (nx, ny, nz)
        for name, count in zip(("nx", "ny", "nz"), counts):
            if (
                isinstance(count, (bool, np.bool_))
                or int(count) != count
                or int(count) <= 0
            ):
                raise ValueError(f"{name} must be a positive integer.")
        nx_i, ny_i, nz_i = (int(count) for count in counts)
        if nx_i * ny_i * nz_i >= np.iinfo(np.int32).max:
            raise ValueError("The grid exceeds the supported int32 cell-index range.")
        shape = (nz_i, ny_i, nx_i)
        active_array = (
            np.ones(shape, dtype=bool)
            if active is None
            else np.asarray(active, dtype=bool)
        )
        if active_array.shape != shape:
            raise ValueError(f"active must have shape {shape}.")
        object.__setattr__(self, "nx", nx_i)
        object.__setattr__(self, "ny", ny_i)
        object.__setattr__(self, "nz", nz_i)
        object.__setattr__(self, "x_faces", _axis_faces(nx_i, x_faces, "x_faces"))
        object.__setattr__(self, "y_faces", _axis_faces(ny_i, y_faces, "y_faces"))
        object.__setattr__(self, "z_faces", _axis_faces(nz_i, z_faces, "z_faces"))
        object.__setattr__(self, "active", active_array.copy())
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            volumes = self.cell_volumes
        if not np.all(np.isfinite(volumes)) or np.any(volumes <= 0.0):
            raise ValueError("Cell volumes must be finite and strictly positive.")

    def transport_payload(self) -> dict[str, Any]:
        """Return independent versioned data for native package interchange."""
        from ..interchange import export_transport_payload

        return export_transport_payload(self, "structured_grid3d")

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return the field shape in z, y, x order."""
        return self.nz, self.ny, self.nx

    @property
    def size(self) -> int:
        """Return the total number of cells, including inactive cells."""
        return self.nx * self.ny * self.nz

    @property
    def x_centres(self) -> np.ndarray:
        """Return x coordinates of cell centres."""
        return 0.5 * (self.x_faces[:-1] + self.x_faces[1:])

    @property
    def y_centres(self) -> np.ndarray:
        """Return y coordinates of cell centres."""
        return 0.5 * (self.y_faces[:-1] + self.y_faces[1:])

    @property
    def z_centres(self) -> np.ndarray:
        """Return z coordinates of cell centres."""
        return 0.5 * (self.z_faces[:-1] + self.z_faces[1:])

    @property
    def dx(self) -> np.ndarray:
        """Return x cell widths."""
        return np.diff(self.x_faces)

    @property
    def dy(self) -> np.ndarray:
        """Return y cell widths."""
        return np.diff(self.y_faces)

    @property
    def dz(self) -> np.ndarray:
        """Return z cell widths."""
        return np.diff(self.z_faces)

    @property
    def cell_volumes(self) -> np.ndarray:
        """Return positive physical cell volumes in cubic metres."""
        return self.dz[:, None, None] * self.dy[None, :, None] * self.dx[None, None, :]

    @property
    def n_active(self) -> int:
        """Return the number of active cells."""
        return int(np.count_nonzero(self.active))

    def boundary_slice(self, side: str) -> tuple:
        """Return an indexing tuple for cells adjoining an outer side.

        :param side: One of xmin, xmax, ymin, ymax, zmin, zmax.
        """
        slices = {
            "xmin": (slice(None), slice(None), 0),
            "xmax": (slice(None), slice(None), -1),
            "ymin": (slice(None), 0, slice(None)),
            "ymax": (slice(None), -1, slice(None)),
            "zmin": (0, slice(None), slice(None)),
            "zmax": (-1, slice(None), slice(None)),
        }
        if side not in slices:
            raise ValueError("side must be xmin, xmax, ymin, ymax, zmin or zmax.")
        return slices[side]
