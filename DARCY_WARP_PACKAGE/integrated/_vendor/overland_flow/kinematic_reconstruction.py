"""Inclined water surfaces for shallow kinematic flow; the DEM is unchanged.

One scalar H per cell defines eta(x,y) = P(x,y) + H.  P is a limited affine
reconstruction of resolved terrain. Native residual relief r = z - P retains
storage, barriers and partial soil contact. Storage is mean(max(H-r, 0)).
"""

from dataclasses import dataclass, replace

import numpy as np

from .subgrid_geometry import SubgridGeometry


def limited_gradient(
    *, elevation: np.ndarray, active: np.ndarray, spacing: float, axis: int, fallback: np.ndarray
) -> np.ndarray:
    """Minmod resolved bed derivative, one-sided at active domain boundaries."""
    lower = np.roll(active, 1, axis=axis) & active
    upper = np.roll(active, -1, axis=axis) & active
    first = [slice(None)] * active.ndim
    last = first.copy()
    first[axis], last[axis] = 0, -1
    lower[tuple(first)], upper[tuple(last)] = False, False
    backward = (elevation - np.roll(elevation, 1, axis=axis)) / spacing
    forward = (np.roll(elevation, -1, axis=axis) - elevation) / spacing
    common = np.where(
        backward * forward > 0, np.sign(backward) * np.minimum(abs(backward), abs(forward)), 0
    )
    return np.where(
        active,
        np.where(
            lower & upper, common, np.where(lower, backward, np.where(upper, forward, fallback))
        ),
        0,
    )


@dataclass(frozen=True)
class InclinedReconstruction:
    storage_geometry: SubgridGeometry
    plane: np.ndarray
    residual: np.ndarray
    centre: np.ndarray
    gradient_x: np.ndarray
    gradient_y: np.ndarray
    left_x: np.ndarray
    right_x: np.ndarray
    lower_y: np.ndarray
    upper_y: np.ndarray


def build_inclined_reconstruction(
    *, native: np.ndarray, geometry: SubgridGeometry, active: np.ndarray, spacing: float
) -> InclinedReconstruction:
    """Separate resolved tilt from unresolved relief without changing terrain.

    Native-centre face traces deliberately match traditional SGS's pixel-edge
    convention. Thus an affine DEM has face depth H at every resolution,
    including factor one, rather than an extra half-native-pixel drop.
    """
    ny, nx, factor = geometry.ny, geometry.nx, geometry.factor
    blocks = native.reshape(ny, factor, nx, factor).transpose(0, 2, 1, 3)
    centre = blocks.mean(axis=(2, 3))
    offset = (np.arange(factor) + 0.5 - factor / 2) * spacing / factor
    local_x, local_y = np.zeros_like(centre), np.zeros_like(centre)
    if factor > 1:
        local_x = np.sum(blocks.mean(axis=2) * offset, axis=2) / np.sum(offset**2)
        local_y = np.sum(blocks.mean(axis=3) * offset, axis=2) / np.sum(offset**2)
    gx = limited_gradient(
        elevation=centre, active=active, spacing=spacing, axis=1, fallback=local_x
    )
    gy = limited_gradient(
        elevation=centre, active=active, spacing=spacing, axis=0, fallback=local_y
    )
    plane = centre[..., None, None] + gx[..., None, None] * offset[None, :]
    plane = plane + gy[..., None, None] * offset[:, None]
    residual = blocks - plane
    # Remove only subtraction-level floating point noise, never physical relief.
    noise = 32 * np.finfo(float).eps * np.maximum(1, np.max(abs(blocks), axis=(2, 3)))
    residual = np.where(abs(residual) <= noise[..., None, None], 0, residual)
    cell_z = np.sort(residual.reshape(ny, nx, factor**2), axis=2)
    cumulative = np.cumsum(cell_z, axis=2)
    previous = np.concatenate((np.zeros((ny, nx, 1)), cumulative[..., :-1]), axis=2)
    breakpoints = (np.arange(factor**2) * cell_z - previous) / factor**2
    storage_geometry = replace(geometry, cell_z=cell_z, cell_storage_breakpoints=breakpoints)
    left_x = np.pad(plane[..., -1], ((0, 0), (1, 0), (0, 0)), mode="edge")
    right_x = np.pad(plane[..., 0], ((0, 0), (0, 1), (0, 0)), mode="edge")
    lower_y = np.pad(plane[:, :, -1, :], ((1, 0), (0, 0), (0, 0)), mode="edge")
    upper_y = np.pad(plane[:, :, 0, :], ((0, 1), (0, 0), (0, 0)), mode="edge")
    # At exterior faces the donor edge is the physical outer native edge.
    left_x[:, 0], right_x[:, -1] = plane[:, 0, :, 0], plane[:, -1, :, -1]
    lower_y[0], upper_y[-1] = plane[0, :, 0, :], plane[-1, :, -1, :]
    return InclinedReconstruction(
        storage_geometry, plane, residual, centre, gx, gy, left_x, right_x, lower_y, upper_y
    )
