"""Velocity and hydrodynamic dispersion helpers using physical water volumes."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..mesh.structured3d import StructuredGrid3D


def _nonnegative_array(values: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    try:
        result = np.broadcast_to(np.asarray(values, dtype=np.float64), shape).copy()
    except ValueError as error:
        raise ValueError(f"{name} must be scalar or broadcast to {shape}.") from error
    if not np.all(np.isfinite(result)) or np.any(result < 0.0):
        raise ValueError(f"{name} must contain finite nonnegative values.")
    return result


def hydrodynamic_dispersion(
    velocity: Any,
    longitudinal_dispersivity: Any,
    transverse_dispersivity: Any,
    molecular_diffusion: Any = 0.0,
) -> np.ndarray:
    """Construct the symmetric longitudinal/transverse dispersion tensor.

    The velocity is pore-water velocity, not Darcy flux. At zero speed the
    mechanical dispersion vanishes and only molecular diffusion remains.

    :param velocity: Finite velocity array ending in x, y, z components, m/s.
    :param longitudinal_dispersivity: Nonnegative longitudinal dispersivity, m.
    :param transverse_dispersivity: Nonnegative transverse dispersivity, m.
    :param molecular_diffusion: Nonnegative effective molecular diffusion, m2/s.
    :returns: Float64 tensor array with shape ``velocity.shape[:-1] + (3, 3)``.
    """
    vector = np.asarray(velocity, dtype=np.float64)
    if vector.ndim < 1 or vector.shape[-1] != 3 or not np.all(np.isfinite(vector)):
        raise ValueError(
            "velocity must be finite and have a final dimension of length three."
        )
    shape = vector.shape[:-1]
    alpha_long = _nonnegative_array(
        longitudinal_dispersivity, shape, "longitudinal_dispersivity"
    )
    alpha_trans = _nonnegative_array(
        transverse_dispersivity, shape, "transverse_dispersivity"
    )
    molecular = _nonnegative_array(molecular_diffusion, shape, "molecular_diffusion")
    speed = np.linalg.norm(vector, axis=-1)
    inverse_speed = np.zeros(shape, dtype=np.float64)
    np.divide(1.0, speed, out=inverse_speed, where=speed > 0.0)
    coefficient = (alpha_long - alpha_trans) * inverse_speed
    result = coefficient[..., None, None] * vector[..., :, None] * vector[..., None, :]
    diagonal = molecular + alpha_trans * speed
    for axis in range(3):
        result[..., axis, axis] += diagonal
    if not np.all(np.isfinite(result)):
        raise ValueError(
            "The requested velocity and dispersivities overflow the dispersion tensor."
        )
    return result


def pore_velocity(
    grid: StructuredGrid3D,
    water_volume: Any,
    qx: Any,
    qy: Any,
    qz: Any,
) -> np.ndarray:
    """Reconstruct cell pore-water velocity from signed physical face discharges.

    This helper is for constructing dispersion tensors. Advective transport
    continues to use the original shared face discharges.

    :param grid: Three-dimensional orthogonal grid with physical coordinates.
    :param water_volume: Fixed cell water volumes, m3; positive in active cells.
    :param qx: Face discharges in increasing x, shape ``(nz, ny, nx + 1)``, m3/s.
    :param qy: Face discharges in increasing y, shape ``(nz, ny + 1, nx)``, m3/s.
    :param qz: Face discharges in increasing z, shape ``(nz + 1, ny, nx)``, m3/s.
    :returns: Velocity in m/s with shape ``grid.shape + (3,)``; zero in inactive cells.
    """
    water = _nonnegative_array(water_volume, grid.shape, "water_volume")
    if np.any(water[grid.active] <= 0.0):
        raise ValueError("water_volume must be positive in every active cell.")
    shapes = (
        (grid.nz, grid.ny, grid.nx + 1),
        (grid.nz, grid.ny + 1, grid.nx),
        (grid.nz + 1, grid.ny, grid.nx),
    )
    flows = []
    for name, values, shape in zip(("qx", "qy", "qz"), (qx, qy, qz), shapes):
        try:
            array = np.broadcast_to(np.asarray(values, dtype=np.float64), shape)
        except ValueError as error:
            raise ValueError(f"{name} must be scalar or have shape {shape}.") from error
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be finite.")
        flows.append(array)
    result = np.zeros(grid.shape + (3,), dtype=np.float64)
    result[..., 0] = (
        0.5 * (flows[0][..., :-1] + flows[0][..., 1:]) * grid.dx[None, None, :]
    )
    result[..., 1] = (
        0.5 * (flows[1][:, :-1, :] + flows[1][:, 1:, :]) * grid.dy[None, :, None]
    )
    result[..., 2] = (
        0.5 * (flows[2][:-1, ...] + flows[2][1:, ...]) * grid.dz[:, None, None]
    )
    for axis in range(3):
        np.divide(result[..., axis], water, out=result[..., axis], where=grid.active)
    result[~grid.active] = 0.0
    return result
