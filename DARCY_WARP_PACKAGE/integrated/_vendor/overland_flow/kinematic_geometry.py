"""CPU terrain slopes and Manning fluxes on existing traditional SGS geometry.

No water state, soil model, channel network or depression conditioning lives
here. Positive qx/qy follow increasing solver column/row, respectively.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .subgrid_geometry import SubgridGeometry, stage_from_storage


@dataclass(frozen=True)
class KinematicSlopes:
    """Signed downslope vector components on native face segments."""

    normal_x: np.ndarray
    transverse_x: np.ndarray
    normal_y: np.ndarray
    transverse_y: np.ndarray


def inclined_slopes(*, reconstruction, factor: int, spacing: float) -> KinematicSlopes:
    """Resolved gravity slope; residual relief is a hydrostatic cross-section.

    Native residual cross-slopes must not introduce extra transverse Manning
    drag in a level swale. Native sills and roughness still gate each lane.
    """
    centre = reconstruction.centre
    gx, gy = -reconstruction.gradient_x, -reconstruction.gradient_y
    ny, nx = centre.shape
    sx = np.empty((ny, nx + 1))
    sy = np.empty((ny + 1, nx))
    sx[:, 1:-1] = (centre[:, :-1] - centre[:, 1:]) / spacing
    sy[1:-1] = (centre[:-1] - centre[1:]) / spacing
    sx[:, 0], sx[:, -1] = gx[:, 0], gx[:, -1]
    sy[0], sy[-1] = gy[0], gy[-1]
    tx = (np.pad(gy, ((0, 0), (1, 0)), mode="edge") + np.pad(gy, ((0, 0), (0, 1)), mode="edge")) / 2
    ty = (np.pad(gx, ((1, 0), (0, 0)), mode="edge") + np.pad(gx, ((0, 1), (0, 0)), mode="edge")) / 2
    fields = []
    for value in (sx, tx, sy, ty):
        fields.append(np.repeat(value[..., None], factor, axis=2))
    return KinematicSlopes(*fields)


def allowed_directions(*, boundary_x: np.ndarray, boundary_y: np.ndarray) -> tuple[np.ndarray, ...]:
    """Interior, blocked and one-way exterior faces."""
    if np.any(~np.isin(boundary_x, [0, 1, 2])) or np.any(~np.isin(boundary_y, [0, 1, 2])):
        raise ValueError("unsupported kinematic boundary")
    positive_x, negative_x = boundary_x == 0, boundary_x == 0
    positive_y, negative_y = boundary_y == 0, boundary_y == 0
    negative_x[:, 0] |= boundary_x[:, 0] == 2
    positive_x[:, -1] |= boundary_x[:, -1] == 2
    negative_y[0] |= boundary_y[0] == 2
    positive_y[-1] |= boundary_y[-1] == 2
    return positive_x, negative_x, positive_y, negative_y


def segment_flux(
    *,
    stage_left,
    stage_right,
    sill,
    normal,
    transverse,
    roughness,
    positive,
    negative,
    left_offset=0,
    right_offset=0,
):
    """Manning normal flux and positive/negative stage derivatives per lane."""
    donor = np.where(
        normal >= 0, stage_left[..., None] + left_offset, stage_right[..., None] + right_offset
    )
    depth = np.maximum(donor - sill, 0)
    magnitude = np.hypot(normal, transverse)
    direction = np.divide(
        normal, np.sqrt(magnitude), out=np.zeros_like(normal), where=magnitude > 0
    )
    direction = np.where(
        ((normal > 0) & positive[..., None]) | ((normal < 0) & negative[..., None]),
        direction,
        0,
    )
    coefficient = direction / roughness
    flux = depth ** (5 / 3) * coefficient
    derivative = (5 / 3) * depth ** (2 / 3) * abs(coefficient)
    return flux, np.where(direction > 0, derivative, 0), np.where(direction < 0, derivative, 0)


def prepare_kinematic_faces(
    *,
    geometry: SubgridGeometry,
    slopes: KinematicSlopes,
    boundary_x: np.ndarray,
    boundary_y: np.ndarray,
    coarse_manning: np.ndarray,
) -> dict:
    """Cache only static terrain, boundary and Manning face reductions."""
    positive_x, negative_x, positive_y, negative_y = allowed_directions(
        boundary_x=boundary_x, boundary_y=boundary_y
    )
    sx, sy = slopes.normal_x.copy(), slopes.normal_y.copy()
    tx, ty = slopes.transverse_x.copy(), slopes.transverse_y.copy()
    rough_x = np.maximum(
        np.pad(coarse_manning, ((0, 0), (1, 0)), mode="edge"),
        np.pad(coarse_manning, ((0, 0), (0, 1)), mode="edge"),
    )[..., None]
    rough_y = np.maximum(
        np.pad(coarse_manning, ((1, 0), (0, 0)), mode="edge"),
        np.pad(coarse_manning, ((0, 1), (0, 0)), mode="edge"),
    )[..., None]
    return dict(
        sx=sx,
        sy=sy,
        tx=tx,
        ty=ty,
        rough_x=rough_x,
        rough_y=rough_y,
        positive_x=positive_x,
        negative_x=negative_x,
        positive_y=positive_y,
        negative_y=negative_y,
    )


def kinematic_fluxes(
    *,
    geometry: SubgridGeometry,
    slopes: KinematicSlopes,
    storage: np.ndarray,
    boundary_x: np.ndarray,
    boundary_y: np.ndarray,
    spacing: float,
    coarse_manning: np.ndarray,
    minimum_wet_area: np.ndarray | None = None,
    prepared: dict | None = None,
    reconstruction=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return qx/qy [m²/s] and outgoing dQ/dV [1/s].

    Uses donor stage, fixed terrain gradients and original SGS sills. Static
    face packing may be reused without changing any arithmetic. Omitting it
    retains an uncached reference calculation. A smaller supplied wetted area
    gives a conservative source-predicted CFL bound.
    """
    storage_geometry = geometry if reconstruction is None else reconstruction.storage_geometry
    stage = stage_from_storage(geometry=storage_geometry, storage=storage)
    if prepared is None:
        prepared = prepare_kinematic_faces(
            geometry=geometry,
            slopes=slopes,
            boundary_x=boundary_x,
            boundary_y=boundary_y,
            coarse_manning=coarse_manning,
        )
    sx, sy, tx, ty = (prepared[name] for name in ("sx", "sy", "tx", "ty"))
    rough_x, rough_y = prepared["rough_x"], prepared["rough_y"]
    positive_x, negative_x = prepared["positive_x"], prepared["negative_x"]
    positive_y, negative_y = prepared["positive_y"], prepared["negative_y"]
    if reconstruction is not None:
        # A zero-volume donor cannot convey water, including subtraction-level
        # plane/DEM roundoff. No physical thin-film cutoff is introduced.
        wet = storage > 0
        positive_x = positive_x & np.pad(wet, ((0, 0), (1, 0)), mode="edge")
        negative_x = negative_x & np.pad(wet, ((0, 0), (0, 1)), mode="edge")
        positive_y = positive_y & np.pad(wet, ((1, 0), (0, 0)), mode="edge")
        negative_y = negative_y & np.pad(wet, ((0, 1), (0, 0)), mode="edge")
    qx, xp, xn = segment_flux(
        stage_left=np.pad(stage, ((0, 0), (1, 0)), mode="edge"),
        stage_right=np.pad(stage, ((0, 0), (0, 1)), mode="edge"),
        sill=geometry.face_z_x,
        normal=sx,
        transverse=tx,
        roughness=rough_x,
        positive=positive_x,
        negative=negative_x,
        left_offset=0 if reconstruction is None else reconstruction.left_x,
        right_offset=0 if reconstruction is None else reconstruction.right_x,
    )
    qy, yp, yn = segment_flux(
        stage_left=np.pad(stage, ((1, 0), (0, 0)), mode="edge"),
        stage_right=np.pad(stage, ((0, 1), (0, 0)), mode="edge"),
        sill=geometry.face_z_y,
        normal=sy,
        transverse=ty,
        roughness=rough_y,
        positive=positive_y,
        negative=negative_y,
        left_offset=0 if reconstruction is None else reconstruction.lower_y,
        right_offset=0 if reconstruction is None else reconstruction.upper_y,
    )
    wetted_area = (
        np.maximum(np.count_nonzero(stage[..., None] > storage_geometry.cell_z, axis=2), 1)
        * spacing**2
        / geometry.subgrid_cell_count
    )
    if minimum_wet_area is not None:
        wetted_area = np.minimum(wetted_area, minimum_wet_area)
    derivative = (
        spacing
        * (
            xp[:, 1:].mean(axis=2)
            + xn[:, :-1].mean(axis=2)
            + yp[1:].mean(axis=2)
            + yn[:-1].mean(axis=2)
        )
        / wetted_area
    )
    return qx.mean(axis=2), qy.mean(axis=2), derivative
