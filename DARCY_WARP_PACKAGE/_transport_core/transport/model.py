"""Prepared conservative finite-volume solute transport on a physical 3D grid."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..backend.precision import PrecisionPolicy
from ..mesh.structured3d import StructuredGrid3D
from .dispersion import hydrodynamic_dispersion, pore_velocity


__all__ = ["TransportProblem", "hydrodynamic_dispersion", "pore_velocity"]

_SIDES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
_SIGNS = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)


def _field(
    values: Any, shape: tuple[int, ...], name: str, *, signed: bool = False
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1 and array.size == int(np.prod(shape)):
        array = array.reshape(shape)
    try:
        result = np.broadcast_to(array, shape).copy()
    except ValueError as error:
        raise ValueError(f"{name} must be scalar or have shape {shape}.") from error
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite values.")
    if not signed and np.any(result < 0.0):
        raise ValueError(f"{name} must be nonnegative.")
    return result


def _dispersion_tensor(values: Any, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    tensor = np.zeros(shape + (3, 3), dtype=np.float64)
    if array.ndim == 0 or array.shape == shape:
        coefficient = _field(array, shape, "dispersion")
        for axis in range(3):
            tensor[..., axis, axis] = coefficient
    elif array.shape == (3,) or array.shape == shape + (3,):
        diagonal = _field(array, shape + (3,), "dispersion")
        for axis in range(3):
            tensor[..., axis, axis] = diagonal[..., axis]
    elif array.shape == (3, 3) or array.shape == shape + (3, 3):
        tensor = _field(array, shape + (3, 3), "dispersion", signed=True)
    else:
        raise ValueError(
            "dispersion must be isotropic, diagonal (..., 3), or a tensor (..., 3, 3)."
        )
    scale = np.maximum(np.max(np.abs(tensor), axis=(-2, -1)), np.finfo(np.float64).tiny)
    asymmetry = np.max(np.abs(tensor - np.swapaxes(tensor, -1, -2)), axis=(-2, -1))
    if np.any(asymmetry > 64.0 * np.finfo(np.float64).eps * scale):
        raise ValueError("dispersion tensors must be symmetric.")
    tensor = 0.5 * (tensor + np.swapaxes(tensor, -1, -2))
    minimum_eigenvalue = np.linalg.eigvalsh(tensor)[..., 0]
    if np.any(minimum_eigenvalue < -256.0 * np.finfo(np.float64).eps * scale):
        raise ValueError("dispersion tensors must be positive semidefinite.")
    return tensor


class TransportProblem:
    """A prepared passive-solute stage with shared physical face fluxes.

    Every internal face owns one signed water discharge and one dispersive
    solute-flux expression. The same flux enters adjacent cells with opposite
    signs. Concentration is mass per water volume; cell storage is ``W * c``.
    Dispersive flux uses ``K = (W / cell_volume) * D``. Full symmetric tensors
    retain cross terms; their centred discretisation is not universally monotone.

    Boundary concentration mappings use xmin/xmax/ymin/ymax/zmin/zmax keys.
    Side-shaped arrays use the remaining grid axes in z, y, x order. Advective
    inflow concentrations and dispersive Dirichlet concentrations are separate;
    an omitted dispersive boundary means zero normal solute flux.

    Prepared arrays are fixed after construction and must not be modified.
    Build a new ``TransportProblem`` when flow fields, water storage, dispersion
    or boundary data change. Changing storage and dry cells require the transient
    transport solver; the legacy solver accepts fixed, positive storage only.

    :param grid: Three-dimensional orthogonal grid, coordinates in metres.
    :param water_volume: Stage water volumes in m3, positive unless allow_dry is true.
    :param qx: Signed x-face water discharge, shape ``(nz, ny, nx+1)``, m3/s.
    :param qy: Signed y-face water discharge, shape ``(nz, ny+1, nx)``, m3/s.
    :param qz: Signed z-face water discharge, shape ``(nz+1, ny, nx)``, m3/s.
    :param dispersion: Scalar, diagonal or symmetric positive-semidefinite tensor, m2/s.
    :param inflow_concentrations: Prescribed concentrations wherever boundary water enters.
    :param dispersion_boundaries: Independently prescribed dispersive boundary concentrations.
    :param injection_rate: Nonnegative injected water rate per cell, m3/s.
    :param injection_concentration: Injected solute concentration per cell.
    :param extraction_rate: Nonnegative extracted water rate per cell, m3/s.
    :param mass_loading_rate: Nonnegative external solute mass rate per cell, mass/s.
    :param water_volume_rate: Signed prescribed change of cell water volume, m3/s.
    :param water_loss_rate: Nonnegative solute-free water loss per cell, m3/s.
    :param allow_dry: Permit zero water volume in active cells for transient stages.
    :param precision_policy: FP32/FP64 concentration storage with FP64 reductions.
    :param water_balance_atol: Absolute permitted stage water defect, m3/s.
    :param water_balance_rtol: Relative permitted water defect against cell throughput.
    """

    def __init__(
        self,
        grid: StructuredGrid3D,
        water_volume: Any,
        qx: Any,
        qy: Any,
        qz: Any,
        *,
        dispersion: Any = 0.0,
        inflow_concentrations: Mapping[str, Any] | None = None,
        dispersion_boundaries: Mapping[str, Any] | None = None,
        injection_rate: Any = 0.0,
        injection_concentration: Any = 0.0,
        extraction_rate: Any = 0.0,
        mass_loading_rate: Any = 0.0,
        water_volume_rate: Any = 0.0,
        water_loss_rate: Any = 0.0,
        allow_dry: bool = False,
        precision_policy: PrecisionPolicy | None = None,
        water_balance_atol: float = 1.0e-12,
        water_balance_rtol: float = 1.0e-10,
    ) -> None:
        if not isinstance(grid, StructuredGrid3D):
            raise TypeError("grid must be a StructuredGrid3D.")
        self.grid = grid
        self.shape = grid.shape
        self.size = grid.size
        self.active = grid.active.reshape(-1).copy()
        if not np.any(self.active):
            raise ValueError("TransportProblem requires at least one active cell.")
        self.precision_policy = precision_policy or PrecisionPolicy()
        if not isinstance(self.precision_policy, PrecisionPolicy):
            raise TypeError("precision_policy must be a PrecisionPolicy.")
        if self.precision_policy.reduction_dtype != np.dtype(np.float64):
            raise ValueError(
                "Transport requires FP64 reductions for both FP32 and FP64 storage."
            )
        self.storage_dtype = self.precision_policy.storage_dtype
        if not isinstance(allow_dry, (bool, np.bool_)):
            raise TypeError("allow_dry must be boolean.")
        self.allow_dry = bool(allow_dry)
        self.water_volume = _field(water_volume, self.shape, "water_volume").reshape(-1)
        if not self.allow_dry and np.any(self.water_volume[self.active] <= 0.0):
            raise ValueError("water_volume must be strictly positive in active cells.")
        if self.allow_dry and np.any(self.water_volume[~self.active] != 0.0):
            raise ValueError("water_volume must vanish in inactive cells.")
        self.water_volume[~self.active] = 0.0
        self.water_volume_rate = _field(
            water_volume_rate, self.shape, "water_volume_rate", signed=True
        ).reshape(-1)
        self.water_loss_rate = _field(
            water_loss_rate, self.shape, "water_loss_rate"
        ).reshape(-1)
        self.injection_rate = _field(
            injection_rate, self.shape, "injection_rate"
        ).reshape(-1)
        self.injection_concentration = _field(
            injection_concentration, self.shape, "injection_concentration"
        ).reshape(-1)
        self.extraction_rate = _field(
            extraction_rate, self.shape, "extraction_rate"
        ).reshape(-1)
        self.mass_loading_rate = _field(
            mass_loading_rate, self.shape, "mass_loading_rate"
        ).reshape(-1)
        for name in (
            "injection_rate",
            "extraction_rate",
            "mass_loading_rate",
            "water_volume_rate",
            "water_loss_rate",
        ):
            if np.any(getattr(self, name)[~self.active] != 0.0):
                raise ValueError(f"{name} must vanish in inactive cells.")
        self.qx = _field(qx, (grid.nz, grid.ny, grid.nx + 1), "qx", signed=True)
        self.qy = _field(qy, (grid.nz, grid.ny + 1, grid.nx), "qy", signed=True)
        self.qz = _field(qz, (grid.nz + 1, grid.ny, grid.nx), "qz", signed=True)
        z, y, x = np.meshgrid(
            grid.z_centres, grid.y_centres, grid.x_centres, indexing="ij"
        )
        self.centres = np.column_stack((x.reshape(-1), y.reshape(-1), z.reshape(-1)))
        dz, dy, dx = np.meshgrid(grid.dz, grid.dy, grid.dx, indexing="ij")
        self.cell_widths = np.column_stack(
            (dx.reshape(-1), dy.reshape(-1), dz.reshape(-1))
        )
        self._prepare_faces()
        self._check_water_balance(water_balance_atol, water_balance_rtol)
        inflow_data = self._boundary_data(
            inflow_concentrations, "inflow_concentrations"
        )
        dispersion_data = self._boundary_data(
            dispersion_boundaries, "dispersion_boundaries"
        )
        self.inflow = np.zeros(self.n_faces, dtype=np.float64)
        self._dispersive_boundary = np.full(self.n_faces, np.nan, dtype=np.float64)
        for side, indices in self._side_face_indices.items():
            incoming = (
                self.face_flow[indices] > 0.0
                if side.endswith("min")
                else self.face_flow[indices] < 0.0
            )
            if np.any(incoming) and side not in inflow_data:
                raise ValueError(
                    f"Incoming water on {side} needs an explicit inflow concentration."
                )
            if side in inflow_data:
                self.inflow[indices] = inflow_data[side]
            if side in dispersion_data:
                self._dispersive_boundary[indices] = dispersion_data[side]
        self.dispersion = _dispersion_tensor(dispersion, self.shape)
        theta = self.water_volume / grid.cell_volumes.reshape(-1)
        self.volumetric_water_content = theta.reshape(self.shape)
        conductivity = theta[:, None, None] * self.dispersion.reshape(self.size, 3, 3)
        self._prepare_dispersion(conductivity, dispersion_data)
        self._prepare_diagonal_and_rate()

    def _prepare_faces(self) -> None:
        grid = self.grid
        cells = np.arange(self.size, dtype=np.int32).reshape(self.shape)
        left_parts = []
        right_parts = []
        area_parts = []
        face_indices = []
        offset = 0
        shapes = (self.qx.shape, self.qy.shape, self.qz.shape)
        for axis, shape in enumerate(shapes):
            left = np.full(shape, -1, dtype=np.int32)
            right = np.full(shape, -1, dtype=np.int32)
            if axis == 0:
                left[..., 1:] = cells
                right[..., :-1] = cells
                area = np.broadcast_to(
                    grid.dz[:, None, None] * grid.dy[None, :, None], shape
                )
            elif axis == 1:
                left[:, 1:, :] = cells
                right[:, :-1, :] = cells
                area = np.broadcast_to(
                    grid.dz[:, None, None] * grid.dx[None, None, :], shape
                )
            else:
                left[1:, ...] = cells
                right[:-1, ...] = cells
                area = np.broadcast_to(
                    grid.dy[None, :, None] * grid.dx[None, None, :], shape
                )
            count = int(np.prod(shape))
            if offset + count >= np.iinfo(np.int32).max:
                raise ValueError(
                    "The grid exceeds the supported int32 face-index range."
                )
            face_indices.append(
                np.arange(offset, offset + count, dtype=np.int32).reshape(shape)
            )
            offset += count
            left_parts.append(left.reshape(-1))
            right_parts.append(right.reshape(-1))
            area_parts.append(area.reshape(-1))
        self.n_faces = offset
        self.left = np.concatenate(left_parts)
        self.right = np.concatenate(right_parts)
        self.face_area = np.concatenate(area_parts)
        self.axis = np.concatenate(
            [
                np.full(part.size, axis, dtype=np.int32)
                for axis, part in enumerate(left_parts)
            ]
        )
        self.face_flow = np.concatenate(
            (self.qx.reshape(-1), self.qy.reshape(-1), self.qz.reshape(-1))
        )
        fx, fy, fz = face_indices
        self.cell_faces = np.column_stack(
            (
                fx[..., :-1].reshape(-1),
                fx[..., 1:].reshape(-1),
                fy[:, :-1, :].reshape(-1),
                fy[:, 1:, :].reshape(-1),
                fz[:-1, ...].reshape(-1),
                fz[1:, ...].reshape(-1),
            )
        ).astype(np.int32, copy=False)
        self._side_face_indices = {
            "xmin": fx[..., 0],
            "xmax": fx[..., -1],
            "ymin": fy[:, 0, :],
            "ymax": fy[:, -1, :],
            "zmin": fz[0, ...],
            "zmax": fz[-1, ...],
        }
        left_exists = self.left >= 0
        right_exists = self.right >= 0
        left_active = left_exists & self.active[np.maximum(self.left, 0)]
        right_active = right_exists & self.active[np.maximum(self.right, 0)]
        self._open_face = (
            (left_active & right_active)
            | (~left_exists & right_active)
            | (left_active & ~right_exists)
        )
        if np.any(self.face_flow[~self._open_face] != 0.0):
            raise ValueError("Water discharge touching an inactive cell must be zero.")
        self.neighbours = np.full((self.size, 6), -1, dtype=np.int32)
        for side in range(6):
            adjacent = (
                self.left[self.cell_faces[:, side]]
                if side % 2 == 0
                else self.right[self.cell_faces[:, side]]
            )
            usable = (
                self.active & (adjacent >= 0) & self.active[np.maximum(adjacent, 0)]
            )
            self.neighbours[usable, side] = adjacent[usable]

    def _check_water_balance(self, atol: float, rtol: float) -> None:
        if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0.0 or rtol < 0.0:
            raise ValueError("Water-balance tolerances must be finite and nonnegative.")
        rates = self.face_flow[self.cell_faces]
        divergence = np.sum(rates * np.asarray(_SIGNS), axis=1)
        defect = (
            self.water_volume_rate
            + divergence
            - self.injection_rate
            + self.extraction_rate
            + self.water_loss_rate
        )
        scale = (
            np.abs(self.water_volume_rate)
            + np.sum(np.abs(rates), axis=1)
            + self.injection_rate
            + self.extraction_rate
            + self.water_loss_rate
        )
        if not np.all(np.isfinite(defect[self.active])) or not np.all(
            np.isfinite(scale[self.active])
        ):
            raise ValueError(
                "Water-balance rates overflow at the requested physical scale."
            )
        self.water_balance_error = float(
            np.max(np.abs(defect[self.active]), initial=0.0)
        )
        invalid = self.active & (np.abs(defect) > float(atol) + float(rtol) * scale)
        if np.any(invalid):
            first = int(np.flatnonzero(invalid)[0])
            raise ValueError(
                "Prescribed water discharges and sources do not balance water storage: "
                f"cell {first} has defect {defect[first]:.6g} m3/s."
            )

    def _boundary_data(
        self, supplied: Mapping[str, Any] | None, name: str
    ) -> dict[str, np.ndarray]:
        if supplied is None:
            return {}
        if not isinstance(supplied, Mapping):
            raise TypeError(f"{name} must be a side-to-concentration mapping.")
        if any(side not in _SIDES for side in supplied):
            raise ValueError(f"{name} keys must be drawn from {_SIDES}.")
        result = {}
        for side, values in supplied.items():
            result[side] = _field(
                values, self._side_face_indices[side].shape, f"{name}[{side}]"
            )
        return result

    def _gradient_stencils(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        indices = np.full((self.size, 3, 3), -1, dtype=np.int32)
        weights = np.zeros((self.size, 3, 3), dtype=np.float64)
        offsets = np.zeros((self.size, 3), dtype=np.float64)
        for cell in np.flatnonzero(self.active):
            for axis in range(3):
                points = []
                for orientation in range(2):
                    side = 2 * axis + orientation
                    neighbour = int(self.neighbours[cell, side])
                    if neighbour >= 0:
                        if self.water_volume[neighbour] == 0.0:
                            points.append(None)
                            continue
                        distance = abs(
                            self.centres[neighbour, axis] - self.centres[cell, axis]
                        )
                        points.append((neighbour, distance, 0.0))
                        continue
                    face = self.cell_faces[cell, side]
                    boundary_value = self._dispersive_boundary[face]
                    exterior = self.left[face] < 0 or self.right[face] < 0
                    if exterior and np.isfinite(boundary_value):
                        points.append(
                            (-1, 0.5 * self.cell_widths[cell, axis], boundary_value)
                        )
                    else:
                        points.append(None)
                lower, upper = points
                row: dict[int, float] = {}
                if lower is not None and upper is not None:
                    dl, dr = lower[1], upper[1]
                    contributions = (
                        (lower, -dr / (dl * (dl + dr))),
                        ((int(cell), 0.0, 0.0), (dr - dl) / (dl * dr)),
                        (upper, dl / (dr * (dl + dr))),
                    )
                elif lower is not None:
                    contributions = (
                        (lower, -1.0 / lower[1]),
                        ((int(cell), 0.0, 0.0), 1.0 / lower[1]),
                    )
                elif upper is not None:
                    contributions = (
                        ((int(cell), 0.0, 0.0), -1.0 / upper[1]),
                        (upper, 1.0 / upper[1]),
                    )
                else:
                    contributions = ()
                for point, weight in contributions:
                    if point[0] < 0:
                        offsets[cell, axis] += weight * point[2]
                    elif weight != 0.0:
                        row[point[0]] = row.get(point[0], 0.0) + weight
                for entry, (index, weight) in enumerate(row.items()):
                    indices[cell, axis, entry] = index
                    weights[cell, axis, entry] = weight
        return indices, weights, offsets

    def _boundary_gradients(self, data: dict[str, np.ndarray]) -> np.ndarray:
        gradients = np.zeros((self.n_faces, 3), dtype=np.float64)
        coordinates = (self.grid.x_centres, self.grid.y_centres, self.grid.z_centres)
        for side, values in data.items():
            normal_axis = "xyz".index(side[0])
            tangential_axes = [axis for axis in (2, 1, 0) if axis != normal_axis]
            for array_axis, physical_axis in enumerate(tangential_axes):
                count = values.shape[array_axis]
                if count <= 1:
                    continue
                derivative = np.gradient(
                    values,
                    coordinates[physical_axis],
                    axis=array_axis,
                    edge_order=2 if count >= 3 else 1,
                )
                gradients[self._side_face_indices[side], physical_axis] = derivative
        return gradients

    def _prepare_dispersion(
        self, conductivity: np.ndarray, boundary_data: dict[str, np.ndarray]
    ) -> None:
        has_cross = any(
            np.any(conductivity[:, first, second] != 0.0)
            for first, second in ((0, 1), (0, 2), (1, 2))
        )
        gradient_indices = gradient_weights = gradient_offsets = None
        if has_cross:
            gradient_indices, gradient_weights, gradient_offsets = (
                self._gradient_stencils()
            )
        boundary_gradients = (
            self._boundary_gradients(boundary_data) if has_cross else None
        )
        indptr = [0]
        indices: list[int] = []
        data: list[float] = []
        offsets = np.zeros(self.n_faces, dtype=np.float64)
        for face in range(self.n_faces):
            row: dict[int, float] = {}
            if not self._open_face[face]:
                indptr.append(len(indices))
                continue
            left, right, axis = (
                int(self.left[face]),
                int(self.right[face]),
                int(self.axis[face]),
            )
            area = self.face_area[face]
            if left >= 0 and right >= 0:
                kl = conductivity[left, axis, axis]
                kr = conductivity[right, axis, axis]
                if kl <= 0.0 or kr <= 0.0:
                    indptr.append(len(indices))
                    continue
                dl = 0.5 * self.cell_widths[left, axis]
                dr = 0.5 * self.cell_widths[right, axis]
                resistance = dl / kl + dr / kr
                conductance = area / resistance
                row[left] = conductance
                row[right] = -conductance
                if has_cross:
                    assert gradient_indices is not None
                    assert gradient_weights is not None
                    assert gradient_offsets is not None
                    for transverse in range(3):
                        if transverse == axis:
                            continue
                        cross = (
                            dl * conductivity[left, axis, transverse] / kl
                            + dr * conductivity[right, axis, transverse] / kr
                        ) / resistance
                        interpolation_weights = (
                            (left, dr / (dl + dr)),
                            (right, dl / (dl + dr)),
                        )
                        for cell, interpolation in interpolation_weights:
                            factor = -area * cross * interpolation
                            if factor == 0.0:
                                continue
                            for slot in range(3):
                                index = int(gradient_indices[cell, transverse, slot])
                                if index >= 0:
                                    value = (
                                        factor
                                        * gradient_weights[cell, transverse, slot]
                                    )
                                    row[index] = row.get(index, 0.0) + value
                            offsets[face] += factor * gradient_offsets[cell, transverse]
            else:
                prescribed = self._dispersive_boundary[face]
                if not np.isfinite(prescribed):
                    indptr.append(len(indices))
                    continue
                cell = left if left >= 0 else right
                distance = 0.5 * self.cell_widths[cell, axis]
                conductance = area * conductivity[cell, axis, axis] / distance
                orientation = 1.0 if left >= 0 else -1.0
                row[cell] = orientation * conductance
                offsets[face] = -orientation * conductance * prescribed
                if has_cross:
                    assert boundary_gradients is not None
                    for transverse in range(3):
                        if transverse != axis:
                            offsets[face] -= (
                                area
                                * conductivity[cell, axis, transverse]
                                * boundary_gradients[face, transverse]
                            )
            for index in sorted(row):
                if row[index] != 0.0:
                    indices.append(index)
                    data.append(row[index])
            indptr.append(len(indices))
        if len(indices) >= np.iinfo(np.int32).max:
            raise ValueError(
                "Dispersive stencil exceeds the supported int32 index range."
            )
        self.dispersion_indptr = np.asarray(indptr, dtype=np.int32)
        self.dispersion_indices = np.asarray(indices, dtype=np.int32)
        self.dispersion_data = np.asarray(data, dtype=np.float64)
        self.dispersion_offset = offsets
        if not np.all(np.isfinite(self.dispersion_data)) or not np.all(
            np.isfinite(offsets)
        ):
            raise ValueError(
                "Dispersion coefficients overflow at the requested geometry and scale."
            )

    def _prepare_diagonal_and_rate(self) -> None:
        self.linear_diagonal = np.zeros(self.size, dtype=np.float64)
        self.explicit_rate = np.zeros(self.size, dtype=np.float64)
        for cell in np.flatnonzero(self.active):
            row: dict[int, float] = {}
            outward_water = 0.0
            for side, sign in enumerate(_SIGNS):
                face = self.cell_faces[cell, side]
                outward_water += max(sign * self.face_flow[face], 0.0)
                for entry in range(
                    self.dispersion_indptr[face], self.dispersion_indptr[face + 1]
                ):
                    index = int(self.dispersion_indices[entry])
                    row[index] = (
                        row.get(index, 0.0) + sign * self.dispersion_data[entry]
                    )
            self.linear_diagonal[cell] = (
                outward_water + self.extraction_rate[cell] + row.get(int(cell), 0.0)
            )
            demand = (
                outward_water
                + self.extraction_rate[cell]
                + sum(abs(value) for value in row.values())
            )
            if self.water_volume[cell] > 0.0:
                self.explicit_rate[cell] = demand / self.water_volume[cell]
            elif demand > 0.0:
                self.explicit_rate[cell] = np.inf
        if not np.all(np.isfinite(self.linear_diagonal)) or not np.all(
            np.isfinite(self.explicit_rate[self.water_volume > 0.0])
        ):
            raise ValueError(
                "Transport rates overflow at the requested storage and flux scales."
            )
