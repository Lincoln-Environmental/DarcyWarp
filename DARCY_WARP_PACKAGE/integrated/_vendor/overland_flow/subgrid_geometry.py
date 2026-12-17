"""Subgrid storage and face geometry for integrated kinematic routing.

For one coarse cell with native elevations z_k (k = 0..K-1, K = factor**2)
and water-surface elevation eta::

    s(eta) = (1/K) * sum_k max(eta - z_k, 0)

With z sorted ascending and cumulative sums C_m = sum_{k<=m} z_k, the
storage breakpoints are ``s_bp[m] = (m * z_m - C_{m-1}) / K`` (the storage
at eta = z_m).  The inverse walks the piecewise-linear segments: on the
segment above z_m there are m+1 wet subcells so ds/deta = (m+1)/K, and
above the top breakpoint ds/deta = 1.  A flat subgrid (all z_k equal to
the coarse bed) collapses the inversion to ``eta = z + s`` and the face
quantities below to the coarse model exactly.

"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def resolve_subgrid_factor(
    ny: int,
    nx: int,
    native_shape: tuple[int, int],
) -> int:
    """Validate native alignment and return the integer subgrid factor.

    :param ny: Coarse-grid row count (solver orientation).
    :param nx: Coarse-grid column count.
    :param native_shape: ``(rows, cols)`` of the native-resolution raster in
        the same orientation.
    :return: The integer factor with ``native_shape == (ny*factor, nx*factor)``.
    :raises ValueError: On non-integer ratios or mismatched dimensions.
    """
    if ny < 1 or nx < 1:
        raise ValueError("coarse-grid dimensions must be positive")
    native_rows, native_cols = (int(value) for value in native_shape)
    factor_y = native_rows / ny
    factor_x = native_cols / nx
    if (
        abs(factor_y - round(factor_y)) > 1e-9
        or abs(factor_x - round(factor_x)) > 1e-9
        or int(round(factor_y)) != int(round(factor_x))
    ):
        raise ValueError(
            f"subgrid terrain shape {native_shape} must be an exact common "
            f"integer multiple of the model grid {(ny, nx)} in both axes "
            f"(got {factor_y} x {factor_x}); non-integer ratios are not "
            "supported"
        )
    factor = int(round(factor_y))
    if native_rows != ny * factor or native_cols != nx * factor:
        raise ValueError(
            f"subgrid terrain shape {native_shape} is inconsistent with the "
            f"model grid {(ny, nx)} at factor {factor}"
        )
    if factor < 1:
        raise ValueError(f"subgrid factor must be at least 1, got {factor}")
    return factor


@dataclass(frozen=True)
class SubgridGeometry:
    """Static subgrid geometry precomputed on the host with NumPy.

    Array orientations match the solver convention (row 0 = southernmost
    row); the caller must supply the native raster already converted.  All
    arrays are float64 host arrays ready for ``wp.array`` upload.
    """

    ny: int
    nx: int
    factor: int
    subgrid_resolution_m: float

    #: (ny, nx, K) sorted-ascending native elevations per coarse cell.
    cell_z: np.ndarray
    #: (ny, nx, K) storage-equivalent depth at eta = cell_z[..., m].
    cell_storage_breakpoints: np.ndarray
    #: (ny, nx+1, factor) x-face native segment elevations.
    face_z_x: np.ndarray
    #: (ny, nx+1) x-face minimum segment elevation.
    face_z_min_x: np.ndarray
    #: (ny+1, nx, factor) y-face native segment elevations.
    face_z_y: np.ndarray
    #: (ny+1, nx) y-face minimum segment elevation.
    face_z_min_y: np.ndarray

    @property
    def subgrid_cell_count(self) -> int:
        """Native subcells K per coarse cell (``factor**2``)."""
        return int(self.factor) * int(self.factor)


def build_subgrid_geometry(
    ny: int,
    nx: int,
    dx: float,
    subgrid_bed_elevation: np.ndarray,
    subgrid_resolution_m: float,
    active_mask: np.ndarray | None = None,
    dy: float | None = None,
) -> SubgridGeometry:
    """Precompute cell hypsometry and face segments from the native raster.

    :param ny: Coarse-grid row count.
    :param nx: Coarse-grid column count.
    :param dx: Coarse cell size (metres); must be an exact integer multiple
        of ``subgrid_resolution_m``.
    :param subgrid_bed_elevation: Native-resolution raster ``(ny*f, nx*f)``
        in array order, fully finite.
    :param dy: Optional coarse y size; must equal dx. Omission means square cells.
    :param subgrid_resolution_m: Native square pixel size (metres).
    :param active_mask: Optional coarse active-cell mask. At an active/inactive
        face, only the active cell's native edge defines the hydraulic sill.
    :return: The immutable :class:`SubgridGeometry`.
    :raises ValueError: On non-integer ratios, malformed dimensions,
        or non-finite native terrain.
    """
    coarse_dx = float(dx)
    coarse_dy = coarse_dx if dy is None else float(dy)
    if not np.isfinite(coarse_dx) or coarse_dx <= 0.0:
        raise ValueError("subgrid dx must be finite and positive")
    if not np.isfinite(coarse_dy) or coarse_dy <= 0.0:
        raise ValueError("subgrid dy must be finite and positive")
    if coarse_dx != coarse_dy:
        raise ValueError("subgrid mode requires square coarse cells (dx == dy)")
    resolution = float(subgrid_resolution_m)
    if not np.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("subgrid_resolution_m must be finite and positive")
    factor = coarse_dx / resolution
    if not np.isfinite(factor) or factor < 1.0 or abs(factor - round(factor)) > 1e-9:
        raise ValueError(
            "subgrid mode requires dx to be an exact integer multiple of "
            f"subgrid_resolution_m (got {float(dx)} / {resolution} = {factor})"
        )
    native = np.asarray(subgrid_bed_elevation, dtype=np.float64)
    if native.ndim != 2:
        raise ValueError(f"subgrid_bed_elevation must be two-dimensional, got {native.shape}")
    declared_factor = int(round(factor))
    factor = resolve_subgrid_factor(ny=ny, nx=nx, native_shape=native.shape)
    if factor != declared_factor:
        raise ValueError(
            f"native raster shape {native.shape} implies factor {factor}, but "
            f"dx={coarse_dx}, dy={coarse_dy} and subgrid_resolution_m={resolution} "
            f"require factor {declared_factor} and shape "
            f"{(ny * declared_factor, nx * declared_factor)}"
        )
    active = None
    if active_mask is not None:
        active = np.asarray(active_mask, dtype=bool)
        if active.shape != (ny, nx):
            raise ValueError("active_mask shape must match the coarse grid")
    if not np.all(np.isfinite(native)):
        raise ValueError(
            "subgrid_bed_elevation must be finite everywhere; resolve native "
            "gaps before constructing a subgrid solver"
        )

    # ---- per-cell hypsometry ------------------------------------------------
    subgrid_cell_count = factor * factor
    cell_z = (
        native.reshape(ny, factor, nx, factor)
        .transpose(0, 2, 1, 3)
        .reshape(ny, nx, subgrid_cell_count)
        .copy()  # Sorting must never alias or reorder the caller's DEM.
    )
    cell_z.sort(axis=2)
    cumulative = np.cumsum(cell_z, axis=2)
    previous_cumulative = np.concatenate([np.zeros((ny, nx, 1)), cumulative[:, :, :-1]], axis=2)
    segment_index = np.arange(subgrid_cell_count, dtype=np.float64)
    storage_breakpoints = (segment_index * cell_z - previous_cumulative) / subgrid_cell_count

    # ---- x faces (normal in x, segments along y) ---------------------------
    # Internal x face (j, i) sits between native columns i*f-1 and i*f; each
    # native-width segment takes the maximum of the two adjoining cells.
    left = native[:, np.arange(1, nx) * factor - 1]
    right = native[:, np.arange(1, nx) * factor]
    left_x = left.reshape(ny, factor, nx - 1).transpose(0, 2, 1)
    right_x = right.reshape(ny, factor, nx - 1).transpose(0, 2, 1)
    internal_x = np.maximum(left_x, right_x)
    if active is not None:
        internal_x = np.where(
            (active[:, :-1] & ~active[:, 1:])[..., None],
            left_x,
            np.where((~active[:, :-1] & active[:, 1:])[..., None], right_x, internal_x),
        )
    west = native[:, 0].reshape(ny, factor)[:, np.newaxis, :]
    east = native[:, -1].reshape(ny, factor)[:, np.newaxis, :]
    face_z_x = np.concatenate([west, internal_x, east], axis=1)

    # ---- y faces (normal in y, segments along x) ---------------------------
    # Internal y face (j, i) sits between native rows j*f-1 (top of coarse
    # row j-1) and j*f (bottom of coarse row j).  A native row is laid out
    # column-major in coarse cells (column = i*f + c), so each row reshapes
    # directly to (nx, factor) segments.
    below = native[np.arange(1, ny) * factor - 1, :]
    above = native[np.arange(1, ny) * factor, :]
    below_y = below.reshape(ny - 1, nx, factor)
    above_y = above.reshape(ny - 1, nx, factor)
    internal_y = np.maximum(below_y, above_y)
    if active is not None:
        internal_y = np.where(
            (active[:-1, :] & ~active[1:, :])[..., None],
            below_y,
            np.where((~active[:-1, :] & active[1:, :])[..., None], above_y, internal_y),
        )
    first = native[0, :].reshape(nx, factor)[np.newaxis, :, :]
    last = native[-1, :].reshape(nx, factor)[np.newaxis, :, :]
    face_z_y = np.concatenate([first, internal_y, last], axis=0)

    return SubgridGeometry(
        ny=ny,
        nx=nx,
        factor=factor,
        subgrid_resolution_m=resolution,
        cell_z=np.ascontiguousarray(cell_z),
        cell_storage_breakpoints=np.ascontiguousarray(storage_breakpoints),
        face_z_x=np.ascontiguousarray(face_z_x),
        face_z_min_x=np.ascontiguousarray(face_z_x.min(axis=2)),
        face_z_y=np.ascontiguousarray(face_z_y),
        face_z_min_y=np.ascontiguousarray(face_z_y.min(axis=2)),
    )


def stage_from_storage(
    geometry: SubgridGeometry,
    storage: np.ndarray,
) -> np.ndarray:
    """Inverse hypsometry ``eta = S^-1(s)`` per coarse cell (host reference).

    Mirrors the device inversion exactly: scan the piecewise-linear segments
    in ascending storage, then fall through to the unit-slope top branch.

    :param geometry: Precomputed subgrid geometry.
    :param storage: Storage-equivalent depths ``(ny, nx)``.
    :return: Water-surface elevations ``(ny, nx)``.
    """
    s = np.asarray(storage, dtype=np.float64)
    if s.shape != (geometry.ny, geometry.nx):
        raise ValueError(f"storage must have shape {(geometry.ny, geometry.nx)}")
    cell_z = geometry.cell_z
    breakpoints = geometry.cell_storage_breakpoints
    subgrid_cell_count = geometry.subgrid_cell_count
    if subgrid_cell_count == 1:
        # The native-resolution control has no interior hypsometric knots.
        return cell_z[:, :, 0] + s
    qualifies = s[:, :, np.newaxis] <= breakpoints[:, :, 1:]
    any_hit = qualifies.any(axis=2)
    first = np.argmax(qualifies, axis=2)  # first qualifying segment per cell
    rows = np.arange(geometry.ny)[:, np.newaxis]
    cols = np.arange(geometry.nx)[np.newaxis, :]
    candidate = cell_z[rows, cols, first] + (
        (s - breakpoints[rows, cols, first]) * (subgrid_cell_count / (first + 1))
    )
    top = cell_z[:, :, -1] + (s - breakpoints[:, :, -1])
    return np.where(any_hit, candidate, top)
