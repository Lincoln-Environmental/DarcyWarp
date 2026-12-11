"""Restricted Cartesian array bridges to accepted hydraulic water inventories.

The adapters have no dependency on the donor packages and do not advance them.
They were written against these inspected source revisions:

* FloodWarp ``5d1410dd4d3a2985ca587dcd7e5bcb051dcbaf6f``:
  ``src/floodwarp/full_swe_solver.py`` and ``fv2_kernels.py`` expose accepted
  HLL discharge in m2/s and cumulative signed face volumes in m3. The local
  inertial solver has opt-in cumulative face-volume diagnostics. Its separate
  structure links and enhanced geometry are outside this array bridge.
* RichardsWarp ``0e355b6196c5cc99f8086cd8d25278c1455e736a``:
  ``richardswarp/fv3d/grid.py`` orders layers from top to bottom;
  ``nmpfa_temporal.py`` and ``nmpfa_session.py`` integrate accepted BDF2 flux
  histories. ``physics/storage.py`` distinguishes retention theta from the
  hydraulic storage potential containing specific storage.
* SHANZ ``ce0c6398dce0992e958d8f1b27614eafe2da96d2``:
  ``shanz/coupling/surface_richards3d/scheduler.py`` provides the accepted
  transaction and separate gross exchange design. Live joint exchange and
  multiresolution/terrain coupling are not implemented by these functions.

Only actual integrated water volumes are accepted. Native discharge rates,
including RichardsWarp end-of-step rates under BDF2, must not be substituted.
Chronological intervals must preserve changes in direction and wetting events.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..mesh.structured3d import StructuredGrid3D
from .flow import FlowInterval
from .model import _dispersion_tensor, _field


def _grid(grid: StructuredGrid3D) -> None:
    if not isinstance(grid, StructuredGrid3D):
        raise TypeError(
            "grid must be a StructuredGrid3D in increasing physical coordinates."
        )
    if grid.n_active == 0:
        raise ValueError("A hydraulic adapter requires at least one active cell.")


def _dense_field(
    values: Any, shape: tuple[int, ...], name: str, *, signed: bool = False
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    flattened = array.ndim == 1 and array.size == int(np.prod(shape))
    if array.ndim != 0 and array.shape != shape and not flattened:
        raise ValueError(
            f"{name} must be scalar or a dense field of shape {shape}; "
            "compact native arrays and implicit axis broadcasting are unsupported."
        )
    return _field(array, shape, name, signed=signed)


def _surface_field(
    values: Any, grid: StructuredGrid3D, name: str, *, signed: bool = False
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape == grid.shape:
        array = array[0]
    return _dense_field(array, (grid.ny, grid.nx), name, signed=signed)[None, ...]


def _surface_dispersion(values: Any, grid: StructuredGrid3D) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    horizontal = (grid.ny, grid.nx)
    # Constant vectors and tensors retain the model's x/y/z component convention.
    if array.shape not in ((3,), (3, 3)) and array.shape in (
        horizontal,
        horizontal + (3,),
        horizontal + (3, 3),
    ):
        array = array[None, ...]
    return _dispersion_tensor(array, grid.shape)


def _surface_faces(
    values: Mapping[str, Any], *, absolute: bool = False
) -> tuple[Any, Any]:
    if not isinstance(values, Mapping):
        raise TypeError(
            "Cumulative face volumes must be a mapping with qx and qy fields."
        )
    result = []
    prefix = "cumulative_abs_" if absolute else "cumulative_net_"
    for axis in ("qx", "qy"):
        native = prefix + axis + "_volume_m3"
        if axis in values:
            result.append(values[axis])
        elif native in values:
            result.append(values[native])
        else:
            raise ValueError(
                f"Cumulative face-volume mapping requires {axis} or {native}."
            )
        if result[-1] is None:
            raise ValueError(
                "Requested cumulative face-volume diagnostics were not enabled."
            )
    return result[0], result[1]


def _surface_face_array(
    values: Any, shape: tuple[int, int], name: str, *, signed: bool = True
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape == (1,) + shape:
        array = array[0]
    return _dense_field(array, shape, name, signed=signed)[None, ...]


def _has_structures(structures: Any) -> bool:
    if structures is None:
        return False
    if isinstance(structures, (bool, np.bool_)):
        return bool(structures)
    try:
        return len(structures) != 0
    except TypeError as error:
        raise TypeError(
            "structures must be an empty collection, False or None."
        ) from error


def floodwarp_interval(
    grid: StructuredGrid3D,
    *,
    start_time: float,
    end_time: float,
    water_depth_start: Any,
    water_depth_end: Any,
    qx_volume: Any | None = None,
    qy_volume: Any | None = None,
    cumulative_face_volumes_start: Mapping[str, Any] | None = None,
    cumulative_face_volumes_end: Mapping[str, Any] | None = None,
    injection_depth: Any = 0.0,
    injection_concentration: Any = 0.0,
    extraction_depth: Any = 0.0,
    evaporation_depth: Any = 0.0,
    mass_loading: Any = 0.0,
    dispersion: Any = 0.0,
    inflow_concentrations: Mapping[str, Any] | None = None,
    dispersion_boundaries: Mapping[str, Any] | None = None,
    absolute_face_volumes: Any | None = None,
    hydraulic_geometry: str = "coarse",
    structures: Any = None,
    label: str | None = None,
    water_balance_atol: float = 1.0e-12,
    water_balance_rtol: float = 1.0e-10,
) -> FlowInterval:
    """Convert accepted coarse FloodWarp arrays into a one-layer flow packet.

    Rows must already run south to north, with positive x/y volume toward
    increasing target coordinates. Choose either explicit interval face volumes
    or two cumulative face-volume mappings. Both contain m3, never native m2/s
    discharge. Storage is actual depth times plan area; no hydraulic dry-depth
    threshold removes inventory. Source depths are actual applied receipts,
    after native availability caps. Reversal detection requires interval
    absolute-volume increments, not cumulative totals from the start of a run.

    :param grid: One-layer grid with uniform horizontal spacing and physical cell area.
    :param start_time: Accepted interval start, seconds.
    :param end_time: Accepted interval end, seconds.
    :param water_depth_start: Initial native cell depths, metres, shape (ny, nx).
    :param water_depth_end: Final native cell depths, metres, shape (ny, nx).
    :param qx_volume: Explicit signed interval x-face volumes, m3.
    :param qy_volume: Explicit signed interval y-face volumes, m3.
    :param cumulative_face_volumes_start: Initial cumulative qx/qy volume mapping.
    :param cumulative_face_volumes_end: Final cumulative qx/qy volume mapping.
    :param injection_depth: Actual injected depth per cell over the interval, metres.
    :param injection_concentration: Concentration carried by injected water.
    :param extraction_depth: Actual extracted depth carrying local solute, metres.
    :param evaporation_depth: Actual solute-free evaporated depth, metres.
    :param mass_loading: Direct solute mass per cell over the interval.
    :param dispersion: Physical scalar/diagonal/tensor coefficient, m2/s; target x/y/z basis.
    :param inflow_concentrations: Advective concentrations on target physical sides.
    :param dispersion_boundaries: Independent concentrations on target physical sides.
    :param absolute_face_volumes: Optional x/y interval absolute volumes or native mapping.
    :param hydraulic_geometry: Must be 'coarse'; enhanced/subgrid geometry is unsupported.
    :param structures: Must be empty; extra culvert/weir transfers need explicit link support.
    :param label: Optional diagnostic label.
    :param water_balance_atol: Permitted absolute water-balance rate defect, m3/s.
    :param water_balance_rtol: Relative water-balance rate tolerance.
    """
    _grid(grid)
    if grid.nz != 1:
        raise ValueError(
            "FloodWarp Cartesian transport requires a one-layer grid (nz=1)."
        )
    if hydraulic_geometry != "coarse":
        raise ValueError("Only coarse Cartesian FloodWarp geometry is supported.")
    if _has_structures(structures):
        raise ValueError(
            "FloodWarp structures require additional accepted transfer links."
        )
    for widths in (grid.dx, grid.dy):
        if not np.allclose(widths, widths[0], rtol=1.0e-12, atol=0.0):
            raise ValueError(
                "The coarse FloodWarp grid must have uniform horizontal spacing."
            )
    explicit = qx_volume is not None or qy_volume is not None
    cumulative = (
        cumulative_face_volumes_start is not None
        or cumulative_face_volumes_end is not None
    )
    if explicit == cumulative:
        raise ValueError(
            "Choose explicit face volumes or a pair of cumulative face mappings."
        )
    x_shape, y_shape = (grid.ny, grid.nx + 1), (grid.ny + 1, grid.nx)
    if explicit:
        if qx_volume is None or qy_volume is None:
            raise ValueError("Both explicit qx_volume and qy_volume are required.")
        x_volume = _surface_face_array(qx_volume, x_shape, "qx_volume")
        y_volume = _surface_face_array(qy_volume, y_shape, "qy_volume")
    else:
        if cumulative_face_volumes_start is None or cumulative_face_volumes_end is None:
            raise ValueError(
                "Both cumulative face-volume endpoint mappings are required."
            )
        x0, y0 = _surface_faces(cumulative_face_volumes_start)
        x1, y1 = _surface_faces(cumulative_face_volumes_end)
        x_volume = _surface_face_array(
            x1, x_shape, "cumulative qx end"
        ) - _surface_face_array(x0, x_shape, "cumulative qx start")
        y_volume = _surface_face_array(
            y1, y_shape, "cumulative qy end"
        ) - _surface_face_array(y0, y_shape, "cumulative qy start")
    absolute = None
    if absolute_face_volumes is not None:
        if isinstance(absolute_face_volumes, Mapping):
            ax, ay = _surface_faces(absolute_face_volumes, absolute=True)
        else:
            if len(absolute_face_volumes) not in (2, 3):
                raise ValueError(
                    "Surface absolute_face_volumes requires x and y arrays."
                )
            ax, ay = absolute_face_volumes[:2]
            if len(absolute_face_volumes) == 3:
                az = _field(
                    absolute_face_volumes[2], (2, grid.ny, grid.nx), "absolute qz"
                )
                if np.any(az != 0.0):
                    raise ValueError(
                        "A FloodWarp surface packet cannot have vertical face volumes."
                    )
        absolute = (
            _surface_face_array(ax, x_shape, "absolute qx", signed=False),
            _surface_face_array(ay, y_shape, "absolute qy", signed=False),
            0.0,
        )
    area = grid.dy[None, :, None] * grid.dx[None, None, :]
    start = _surface_field(water_depth_start, grid, "water_depth_start") * area
    end = _surface_field(water_depth_end, grid, "water_depth_end") * area
    packet = FlowInterval(
        start_time,
        end_time,
        start,
        end,
        x_volume,
        y_volume,
        0.0,
        dispersion=_surface_dispersion(dispersion, grid),
        inflow_concentrations=inflow_concentrations,
        dispersion_boundaries=dispersion_boundaries,
        injection_volume=_surface_field(injection_depth, grid, "injection_depth")
        * area,
        injection_concentration=_surface_field(
            injection_concentration, grid, "injection_concentration"
        ),
        extraction_volume=_surface_field(extraction_depth, grid, "extraction_depth")
        * area,
        evaporation_volume=_surface_field(evaporation_depth, grid, "evaporation_depth")
        * area,
        mass_loading=_surface_field(mass_loading, grid, "mass_loading"),
        absolute_face_volumes=absolute,
        label=label,
    )
    packet.prepare(
        grid,
        water_balance_atol=water_balance_atol,
        water_balance_rtol=water_balance_rtol,
    )
    return packet


def richardswarp_interval(
    grid: StructuredGrid3D,
    *,
    start_time: float,
    end_time: float,
    theta_start: Any,
    theta_end: Any,
    qx_volume: Any,
    qy_volume: Any,
    qz_volume: Any,
    specific_storage: Any = 0.0,
    native_top_down: bool = True,
    dispersion: Any = 0.0,
    dispersion_coordinates: str = "physical",
    injection_volume: Any = 0.0,
    injection_concentration: Any = 0.0,
    extraction_volume: Any = 0.0,
    evaporation_volume: Any = 0.0,
    mass_loading: Any = 0.0,
    inflow_concentrations: Mapping[str, Any] | None = None,
    dispersion_boundaries: Mapping[str, Any] | None = None,
    absolute_face_volumes: tuple[Any, Any, Any] | None = None,
    grid_geometry: str = "orthogonal",
    label: str | None = None,
    water_balance_atol: float = 1.0e-12,
    water_balance_rtol: float = 1.0e-10,
) -> FlowInterval:
    """Convert dense orthogonal RichardsWarp water data into physical ordering.

    Supply retention theta, not the hydraulic storage-potential diagnostic.
    Specific storage must be zero in this first mobile-water bridge. All face
    inputs are actual accepted integrated m3, including BDF2 history if that
    native time scheme was used. Final rates multiplied by the requested duration
    are not an equivalent substitute. Terrain/compact/exception grids and live
    surface exchange require a different geometry/transaction adapter.

    With native_top_down, all cell and x/y face arrays are reversed in k; z-face
    arrays are reversed and negated because native positive z goes downward.
    Physical tensor components need only the layer reversal. A tensor expressed
    in a downward vertical basis additionally changes the signs of xz and yz.
    Boundary concentration mappings are always supplied in the TARGET physical
    orientation (xmin/xmax/ymin/ymax/zmin/zmax), including their layer ordering.

    :param grid: Dense physical orthogonal target grid with increasing z faces.
    :param start_time: Accepted interval start, seconds.
    :param end_time: Accepted interval end, seconds.
    :param theta_start: Initial aqueous volumetric water content in native cell order.
    :param theta_end: Final aqueous volumetric water content in native cell order.
    :param qx_volume: Native signed accepted x-face water volumes, m3.
    :param qy_volume: Native signed accepted y-face water volumes, m3.
    :param qz_volume: Native signed accepted z-face water volumes, m3.
    :param specific_storage: Native specific-storage field; must be identically zero.
    :param native_top_down: Whether native layer indices and z-face direction run downward.
    :param dispersion: Scalar, diagonal or symmetric tensor, m2/s, in native cell order.
    :param dispersion_coordinates: 'physical' or 'native_downward' tensor component basis.
    :param injection_volume: Actual injected water per cell, m3, in native order.
    :param injection_concentration: Injected concentration, in native order.
    :param extraction_volume: Actual water extracted with solute, m3, in native order.
    :param evaporation_volume: Actual solute-free water loss, m3, in native order.
    :param mass_loading: Direct interval solute mass per cell, in native order.
    :param inflow_concentrations: Advective data on target physical sides.
    :param dispersion_boundaries: Independent dispersive data on target physical sides.
    :param absolute_face_volumes: Optional native x/y/z absolute interval water volumes.
    :param grid_geometry: Must be 'orthogonal'; terrain and compact topology are unsupported.
    :param label: Optional diagnostic name.
    :param water_balance_atol: Permitted absolute water-balance rate defect, m3/s.
    :param water_balance_rtol: Relative water-balance rate tolerance.
    """
    _grid(grid)
    if grid_geometry != "orthogonal":
        raise ValueError("Only dense orthogonal RichardsWarp arrays are supported.")
    if not isinstance(native_top_down, (bool, np.bool_)):
        raise TypeError("native_top_down must be boolean.")
    storage = _dense_field(specific_storage, grid.shape, "specific_storage")
    if np.any(storage != 0.0):
        raise ValueError(
            "The theta*V adapter requires specific_storage == 0; hydraulic storage "
            "potential is not mobile aqueous water."
        )
    if dispersion_coordinates not in ("physical", "native_downward"):
        raise ValueError(
            "dispersion_coordinates must be 'physical' or 'native_downward'."
        )
    cell_fields = {}
    for name, values in (
        ("theta_start", theta_start),
        ("theta_end", theta_end),
        ("injection_volume", injection_volume),
        ("injection_concentration", injection_concentration),
        ("extraction_volume", extraction_volume),
        ("evaporation_volume", evaporation_volume),
        ("mass_loading", mass_loading),
    ):
        field = _dense_field(values, grid.shape, name)
        if name.startswith("theta_") and np.any(field > 1.0):
            raise ValueError("Retention theta must lie between zero and one.")
        cell_fields[name] = field[::-1].copy() if native_top_down else field
    shapes = (
        (grid.nz, grid.ny, grid.nx + 1),
        (grid.nz, grid.ny + 1, grid.nx),
        (grid.nz + 1, grid.ny, grid.nx),
    )
    faces = []
    for axis, (name, values) in enumerate(
        (("qx_volume", qx_volume), ("qy_volume", qy_volume), ("qz_volume", qz_volume))
    ):
        field = _dense_field(values, shapes[axis], name, signed=True)
        if native_top_down:
            field = field[::-1].copy()
            if axis == 2:
                field *= -1.0
        faces.append(field)
    tensor = _dispersion_tensor(dispersion, grid.shape)
    if native_top_down:
        tensor = tensor[::-1].copy()
    if dispersion_coordinates == "native_downward":
        tensor[..., 2, :] *= -1.0
        tensor[..., :, 2] *= -1.0
    absolute = None
    if absolute_face_volumes is not None:
        if len(absolute_face_volumes) != 3:
            raise ValueError(
                "RichardsWarp absolute_face_volumes requires x, y and z arrays."
            )
        amounts = []
        for axis, values in enumerate(absolute_face_volumes):
            field = _dense_field(values, shapes[axis], f"absolute_face_volumes[{axis}]")
            amounts.append(field[::-1].copy() if native_top_down else field)
        absolute = tuple(amounts)
    packet = FlowInterval(
        start_time,
        end_time,
        cell_fields["theta_start"] * grid.cell_volumes,
        cell_fields["theta_end"] * grid.cell_volumes,
        faces[0],
        faces[1],
        faces[2],
        dispersion=tensor,
        inflow_concentrations=inflow_concentrations,
        dispersion_boundaries=dispersion_boundaries,
        injection_volume=cell_fields["injection_volume"],
        injection_concentration=cell_fields["injection_concentration"],
        extraction_volume=cell_fields["extraction_volume"],
        evaporation_volume=cell_fields["evaporation_volume"],
        mass_loading=cell_fields["mass_loading"],
        absolute_face_volumes=absolute,
        label=label,
    )
    packet.prepare(
        grid,
        water_balance_atol=water_balance_atol,
        water_balance_rtol=water_balance_rtol,
    )
    return packet
