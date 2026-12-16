"""DarcyWarp accepted-water receipts for pathlines and conservative transport.

The native extension records the accepted discrete face flows, package rates
and hydraulic storage before later forcing updates. Mobile porosity is supplied
independently here. Native lengths must be metres; conversion from the model's
time unit is explicit. No hydraulic equation is reconstructed or solved here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from ..mesh.structured3d import StructuredGrid3D
from ..transport.flow import FlowInterval
from ..transport.model import _dispersion_tensor, _field
from .flow import ParticleFlowInterval
from .geometry import LayeredParticleGrid, ParticleCellGeometry

if TYPE_CHECKING:
    from ..random_walk.flow import RandomWalkFlowInterval

DARCYWARP_RECEIPT_API = 2
DARCYWARP_SOURCE_REVISION = "84114daa18ab2c2bb8509b715c4d49e29f5fa913"


def _validate_receipt(receipt: Any, row_order: str) -> tuple[int, ...]:
    if getattr(receipt, "api_version", None) not in (1, DARCYWARP_RECEIPT_API):
        raise ValueError(
            "DarcyWarp accepted-water receipt API version 1 or 2 is required."
        )
    if row_order not in ("increasing_y", "decreasing_y"):
        raise ValueError("row_order must be increasing_y or decreasing_y.")
    dimension = getattr(receipt, "dimension", None)
    shape = tuple(receipt.shape)
    if dimension not in (2, 3) or len(shape) != dimension:
        raise ValueError("DarcyWarp receipts must describe a 2D or 3D structured grid.")
    if any(isinstance(n, (bool, np.bool_)) or int(n) != n or n <= 0 for n in shape):
        raise ValueError("DarcyWarp receipt dimensions must be positive integers.")
    return shape


def _cells(
    values: Any, receipt: Any, row_order: str, name: str, *, signed=False
) -> np.ndarray:
    native = _field(values, tuple(receipt.shape), name, signed=signed)
    if receipt.dimension == 2:
        native = native[None, ...]
    else:
        native = native[::-1]
    if row_order == "decreasing_y":
        native = native[:, ::-1]
    return native.copy()


def _native_cell_ids(
    values: Any, receipt: Any, row_order: str, name: str
) -> np.ndarray:
    """Convert flat native cell identifiers to the physical array ordering."""
    ids = np.asarray(values)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(
            f"{name} must contain one-dimensional integer cell identifiers."
        )
    count = int(np.prod(receipt.shape))
    if np.any((ids < 0) | (ids >= count)):
        raise ValueError(f"{name} contains a cell outside the native grid.")
    native_ids = np.arange(count, dtype=np.int64).reshape(receipt.shape)
    physical_order = (
        _cells(native_ids, receipt, row_order, name).astype(np.int64).reshape(-1)
    )
    native_to_physical = np.empty(count, dtype=np.int64)
    native_to_physical[physical_order] = np.arange(count, dtype=np.int64)
    return native_to_physical[ids]


def _bounds(receipt: Any, row_order: str) -> tuple[np.ndarray, np.ndarray]:
    """Return full static cell bounds in increasing physical layer order."""
    if receipt.dimension == 2:
        shape = (1, *receipt.shape)
        return np.zeros(shape), np.ones(shape)
    bottom = getattr(receipt, "cell_bottom", None)
    top = getattr(receipt, "cell_top", None)
    if bottom is not None and top is not None:
        return (
            _cells(bottom, receipt, row_order, "cell_bottom", signed=True),
            _cells(top, receipt, row_order, "cell_top", signed=True),
        )
    nz, ny, nx = receipt.shape
    interfaces = np.asarray(receipt.z_interfaces, dtype=np.float64)
    if interfaces.shape == (nz + 1,):
        interfaces = np.broadcast_to(interfaces[:, None, None], (nz + 1, ny, nx))
    if interfaces.shape != (nz + 1, ny, nx) or np.any(~np.isfinite(interfaces)):
        raise ValueError("DarcyWarp receipt has invalid vertical interface geometry.")
    return (
        _cells(interfaces[1:], receipt, row_order, "cell_bottom", signed=True),
        _cells(interfaces[:-1], receipt, row_order, "cell_top", signed=True),
    )


def _mask(values: Any, receipt: Any, row_order: str, name: str) -> np.ndarray:
    converted = _cells(values, receipt, row_order, name)
    if np.any((converted != 0) & (converted != 1)):
        raise ValueError(f"DarcyWarp {name} mask must contain only zero and one.")
    return converted.astype(bool)


def darcywarp_transport_grid(
    receipt: Any,
    *,
    row_order: str = "increasing_y",
    horizontal_origin: tuple[float, float] = (0.0, 0.0),
) -> StructuredGrid3D | LayeredParticleGrid:
    """Build fixed orthogonal or per-column DIS geometry from a water receipt.

    Three-dimensional layer arrays are top first and are reversed into physical
    ascending z. Varying elevations and vertical pass-through cells produce a
    ``LayeredParticleGrid`` with reciprocal native connections. The native row
    convention is explicitly selectable. A 2D
    aquifer uses a unit-thickness horizontal embedding; particle z is a fixed
    plotting coordinate, not a predicted aquifer elevation. Its mobile volume
    is supplied separately using physical saturated thickness.

    :param receipt: Immutable receipt from ``model.accepted_water_receipt``.
    :param row_order: Whether increasing native row indices increase or decrease y.
    :param horizontal_origin: Physical minimum x and y coordinates in metres.
    """
    shape = _validate_receipt(receipt, row_order)
    origin = np.asarray(horizontal_origin, dtype=np.float64)
    if origin.shape != (2,) or np.any(~np.isfinite(origin)):
        raise ValueError("horizontal_origin must contain two finite coordinates.")
    ny, nx = shape[-2:]
    dx = np.broadcast_to(np.asarray(receipt.dx, dtype=float), (nx,))
    dy = np.broadcast_to(np.asarray(receipt.dy, dtype=float), (ny,))
    if any(not np.all(np.isfinite(axis) & (axis > 0)) for axis in (dx, dy)):
        raise ValueError("DarcyWarp horizontal cell widths must be finite and positive.")
    if row_order == "decreasing_y":
        dy = dy[::-1]
    nz = 1 if receipt.dimension == 2 else shape[0]
    bottom, top = _bounds(receipt, row_order)
    active = _mask(receipt.active, receipt, row_order, "active")
    passed = _mask(
        getattr(receipt, "pass_through", 0), receipt, row_order, "pass_through"
    )
    x_faces = origin[0] + np.r_[0., np.cumsum(dx)]
    y_faces = origin[1] + np.r_[0., np.cumsum(dy)]
    flat_bottom = np.broadcast_to(bottom[:, :1, :1], bottom.shape)
    flat_top = np.broadcast_to(top[:, :1, :1], top.shape)
    regular = (
        not np.any(passed)
        and np.array_equal(bottom, flat_bottom)
        and np.array_equal(top, flat_top)
        and np.all(top > bottom)
        and np.array_equal(top[:-1], bottom[1:])
    )
    if regular:
        z_faces = np.concatenate((bottom[:, 0, 0], top[-1:, 0, 0]))
        return StructuredGrid3D(
            nx, ny, nz, x_faces=x_faces, y_faces=y_faces, z_faces=z_faces, active=active
        )
    return LayeredParticleGrid(
        nx,
        ny,
        nz,
        x_faces=x_faces,
        y_faces=y_faces,
        cell_bottom=bottom,
        cell_top=top,
        active=active,
        pass_through=passed,
    )


def _duration(
    receipt: Any, start_time: float, time_unit_seconds: float, steady_duration
):
    unit = float(time_unit_seconds)
    start = float(start_time)
    if not np.isfinite(unit) or unit <= 0 or not np.isfinite(start):
        raise ValueError("Time-unit conversion must be positive and start_time finite.")
    if receipt.dt is None:
        if steady_duration is None:
            raise ValueError(
                "A steady DarcyWarp receipt requires steady_duration in seconds."
            )
        seconds = float(steady_duration)
        native = seconds / unit
    else:
        if steady_duration is not None:
            raise ValueError(
                "steady_duration cannot override an accepted transient timestep."
            )
        native = float(receipt.dt)
        seconds = native * unit
    if not np.isfinite(native) or not np.isfinite(seconds) or min(native, seconds) <= 0:
        raise ValueError("DarcyWarp receipt duration must be finite and positive.")
    if not np.isfinite(start + seconds) or start + seconds <= start:
        raise ValueError("DarcyWarp physical interval endpoints are not representable.")
    return native, start + seconds


def _face_volumes(receipt: Any, row_order: str, duration: float):
    shape = tuple(receipt.shape)
    ny, nx = shape[-2:]
    nz = 1 if receipt.dimension == 2 else shape[0]
    if receipt.dimension == 2:
        qx = _field(receipt.qx_rate, (ny, nx + 1), "qx_rate", signed=True)[None]
        qy = _field(receipt.qy_rate, (ny + 1, nx), "qy_rate", signed=True)[None]
        if receipt.qz_rate is not None and np.any(np.asarray(receipt.qz_rate) != 0):
            raise ValueError(
                "Horizontal DarcyWarp tracking cannot contain vertical face flow."
            )
        qz = np.zeros((2, ny, nx), dtype=np.float64)
    else:
        qx = _field(receipt.qx_rate, (nz, ny, nx + 1), "qx_rate", signed=True)[::-1]
        qy = _field(receipt.qy_rate, (nz, ny + 1, nx), "qy_rate", signed=True)[::-1]
        qz = -_field(receipt.qz_rate, (nz + 1, ny, nx), "qz_rate", signed=True)[::-1]
    if row_order == "decreasing_y":
        qx, qy, qz = qx[:, ::-1], -qy[:, ::-1], qz[:, ::-1]
    return tuple(value * duration for value in (qx, qy, qz))


def _grid_bounds(grid: StructuredGrid3D | LayeredParticleGrid):
    if isinstance(grid, LayeredParticleGrid):
        return grid.cell_bottom, grid.cell_top
    return (
        np.broadcast_to(grid.z_faces[:-1, None, None], grid.shape),
        np.broadcast_to(grid.z_faces[1:, None, None], grid.shape),
    )


def darcywarp_particle_interval(
    grid: StructuredGrid3D | LayeredParticleGrid,
    receipt: Any,
    *,
    effective_porosity: Any,
    start_time: float,
    time_unit_seconds: float,
    steady_duration: float | None = None,
    saturated_thickness: Any | None = None,
    row_order: str = "increasing_y",
    evaporation_fraction: Any = 0.0,
    water_balance_atol: float = 1.0e-12,
    water_balance_rtol: float = 1.0e-10,
) -> ParticleFlowInterval:
    """Map accepted DarcyWarp flow to forward/backward groundwater paths.

    Physical pore volume is ``effective_porosity * saturated_bulk_volume``.
    Elastic hydraulic storage is independently validated and never creates a
    particle capture source. Native CHD and package exchange remain cell sources
    and sinks; they are not reassigned to arbitrary geometric boundary faces.
    Convertible 3D cells use their physical saturated bounds. Each accepted BE
    step holds its endpoint geometry and pore volume fixed during traversal;
    the water-table jump preserves local fractional height. Backward tracking
    applies the inverse jump after traversing that same step. Two-dimensional
    unconfined paths use native saturated thickness with a fixed plotting z.

    :param grid: Matching grid returned by :func:`darcywarp_transport_grid`.
    :param receipt: Verified accepted native water receipt.
    :param effective_porosity: Scalar or native cell-order mobile porosity, in (0,1].
    :param start_time: Physical beginning of the accepted packet, seconds.
    :param time_unit_seconds: Seconds per native model time unit, e.g. 86400 for days.
    :param steady_duration: Duration in seconds assigned to a steady flow field.
    :param saturated_thickness: Required physical thickness for confined 2D;
        unconfined receipts supply accepted thickness themselves.
    :param row_order: Native row orientation used to construct the grid.
    :param evaporation_fraction: Native cell-order fraction of external extraction
        that removes water without a passive solute; default zero.
    :param water_balance_atol: Absolute permitted native hydraulic defect, m3/s.
    :param water_balance_rtol: Relative permitted native hydraulic defect.
    """
    if not isinstance(grid, (StructuredGrid3D, LayeredParticleGrid)):
        raise TypeError(
            "DarcyWarp tracking requires structured or layered particle geometry."
        )
    _validate_receipt(receipt, row_order)
    expected = darcywarp_transport_grid(
        receipt,
        row_order=row_order,
        horizontal_origin=(float(grid.x_faces[0]), float(grid.y_faces[0])),
    )
    for name in ("x_faces", "y_faces", "active"):
        if not np.array_equal(getattr(grid, name), getattr(expected, name)):
            raise ValueError("DarcyWarp receipt and tracking geometry differ.")
    for actual, desired in zip(_grid_bounds(grid), _grid_bounds(expected)):
        if not np.array_equal(actual, desired):
            raise ValueError("DarcyWarp receipt and tracking geometry differ.")
    if not np.array_equal(
        np.broadcast_to(getattr(grid, "pass_through", False), grid.shape),
        np.broadcast_to(getattr(expected, "pass_through", False), expected.shape),
    ):
        raise ValueError("DarcyWarp receipt and tracking pass-through geometry differ.")
    porosity = _cells(effective_porosity, receipt, row_order, "effective_porosity")
    if np.any((porosity[grid.active] <= 0) | (porosity[grid.active] > 1)):
        raise ValueError("Effective porosity must lie in (0,1] in every active cell.")
    bottom, top = _grid_bounds(grid)
    thickness_start = getattr(receipt, "saturated_thickness_start", None)
    thickness_end = getattr(receipt, "saturated_thickness_end", None)
    native_thickness = thickness_start is not None or thickness_end is not None
    if native_thickness:
        if thickness_start is None or thickness_end is None:
            raise ValueError(
                "Native saturated thickness requires both accepted endpoints."
            )
        if saturated_thickness is not None:
            raise ValueError(
                "Native accepted saturated_thickness cannot be overridden."
            )
        thickness_start = _cells(
            thickness_start, receipt, row_order, "saturated_thickness_start"
        )
        thickness_end = _cells(
            thickness_end, receipt, row_order, "saturated_thickness_end"
        )
        if receipt.dimension == 3:
            full = top - bottom
            if np.any((thickness_start > full) & grid.active) or np.any(
                (thickness_end > full) & grid.active
            ):
                raise ValueError(
                    "Native saturated thickness exceeds its physical cell thickness."
                )
    elif receipt.dimension == 2:
        if saturated_thickness is None:
            raise ValueError(
                "A confined 2D aquifer requires its physical saturated_thickness."
            )
        thickness_start = _cells(
            saturated_thickness, receipt, row_order, "saturated_thickness"
        )
        if np.any(thickness_start[grid.active] <= 0):
            raise ValueError(
                "Confined aquifer thickness must be positive in active cells."
            )
        thickness_end = thickness_start
    else:
        if saturated_thickness is not None:
            raise ValueError(
                "3D DarcyWarp mobile volume uses the native layer geometry."
            )
        thickness_start = top - bottom
        thickness_end = thickness_start
    dy = np.diff(grid.y_faces)[None, :, None]
    dx = np.diff(grid.x_faces)[None, None, :]
    bulk_start = thickness_start * dy * dx
    bulk_end = thickness_end * dy * dx
    water_start = np.where(grid.active, porosity * bulk_start, 0.0)
    water_end = np.where(grid.active, porosity * bulk_end, 0.0)
    cell_type = _cells(
        getattr(receipt, "cell_type", 0), receipt, row_order, "cell_type"
    )
    moving = np.any(cell_type[grid.active] != 0) or not np.array_equal(
        thickness_start, thickness_end
    )
    geometry_start = None
    geometry_end = None
    if moving or isinstance(grid, LayeredParticleGrid):
        if receipt.dimension == 2:
            geometry_start = ParticleCellGeometry(bottom, top)
            geometry_end = ParticleCellGeometry(bottom, top)
        else:
            geometry_start = ParticleCellGeometry(bottom, bottom + thickness_start)
            geometry_end = ParticleCellGeometry(bottom, bottom + thickness_end)
    native_duration, end_time = _duration(
        receipt, start_time, time_unit_seconds, steady_duration
    )
    face_volumes = _face_volumes(receipt, row_order, native_duration)
    fraction = _cells(evaporation_fraction, receipt, row_order, "evaporation_fraction")
    if np.any(fraction > 1):
        raise ValueError("evaporation_fraction must lie in [0,1].")
    injection = (
        _cells(receipt.injection_rate, receipt, row_order, "injection_rate")
        * native_duration
    )
    extraction = (
        _cells(receipt.extraction_rate, receipt, row_order, "extraction_rate")
        * native_duration
    )
    storage = (
        _cells(
            receipt.storage_uptake_rate,
            receipt,
            row_order,
            "storage_uptake_rate",
            signed=True,
        )
        * native_duration
    )
    link_rates = np.asarray(getattr(receipt, "link_rate", ()), dtype=np.float64)
    link_from = _native_cell_ids(
        np.asarray(getattr(receipt, "link_from_cell", ()), dtype=np.int64),
        receipt,
        row_order,
        "link_from_cell",
    )
    link_to = _native_cell_ids(
        np.asarray(getattr(receipt, "link_to_cell", ()), dtype=np.int64),
        receipt,
        row_order,
        "link_to_cell",
    )
    if link_rates.shape != link_from.shape or link_to.shape != link_from.shape:
        raise ValueError(
            "DarcyWarp nonlocal connection arrays must have matching shapes."
        )
    if np.any(~np.isfinite(link_rates)):
        raise ValueError("DarcyWarp connection rates must be finite.")
    packet = ParticleFlowInterval(
        start_time,
        end_time,
        water_start,
        water_end,
        *face_volumes,
        hydraulic_storage_change=storage,
        injection_volume=injection,
        extraction_volume=extraction * (1.0 - fraction),
        evaporation_volume=extraction * fraction,
        absolute_face_volumes=tuple(np.abs(value) for value in face_volumes),
        geometry_start=geometry_start,
        geometry_end=geometry_end,
        link_from_cell=link_from if link_rates.size else None,
        link_to_cell=link_to if link_rates.size else None,
        link_volume=link_rates * native_duration if link_rates.size else None,
        absolute_link_volume=np.abs(link_rates) * native_duration
        if link_rates.size
        else None,
        label="DarcyWarp accepted groundwater flow",
    )
    packet.prepare(
        grid,
        water_balance_atol=water_balance_atol,
        water_balance_rtol=water_balance_rtol,
    )
    return packet


def _transport_dispersion(dispersion: Any, receipt: Any, row_order: str) -> np.ndarray:
    """Map physical tensor components without rotating their physical axes."""
    native_shape = tuple(receipt.shape)
    if (
        receipt.dimension == 2
        and native_shape == (3, 3)
        and np.shape(dispersion) == (3, 3)
    ):
        raise ValueError(
            "Ambiguous 3x3 dispersion input on a 3x3 2D grid: supply an explicit "
            "(ny,nx,3) diagonal field or (ny,nx,3,3) tensor field."
        )
    tensor = _dispersion_tensor(dispersion, native_shape)
    if receipt.dimension == 2:
        values = np.asarray(dispersion)
        if values.ndim == 0 or values.shape == native_shape:
            tensor[..., 2, 2] = 0.0
        if np.any(tensor[..., 2, :] != 0) or np.any(tensor[..., :, 2] != 0):
            raise ValueError(
                "Horizontal DarcyWarp transport requires zero vertical dispersion."
            )
        tensor = tensor[None]
    else:
        tensor = tensor[::-1]
    if row_order == "decreasing_y":
        tensor = tensor[:, ::-1]
    return tensor


def darcywarp_random_walk_interval(
    grid: StructuredGrid3D | LayeredParticleGrid,
    receipt: Any,
    *,
    effective_porosity: Any,
    storage_convention: str,
    start_time: float,
    time_unit_seconds: float,
    steady_duration: float | None = None,
    saturated_thickness: Any | None = None,
    row_order: str = "increasing_y",
    evaporation_fraction: Any = 0.0,
    dispersion: Any = 0.0,
    injection_concentration: Any = 0.0,
    mass_loading: Any = 0.0,
    dispersion_boundaries: Mapping[str, Any] | None = None,
    water_balance_atol: float = 1.0e-12,
    water_balance_rtol: float = 1.0e-10,
) -> RandomWalkFlowInterval:
    """Map accepted DarcyWarp flow to explicit mobile-pore-volume random walks.

    This supports layered and moving saturated geometry, native vertical
    pass-through links and hydraulic storage independent of mobile pore volume.
    All tracked wet solute is stored in the supplied ``effective_porosity``
    times physical saturated volume. Elastic hydraulic accumulation does not
    create solute mass. Concentration can therefore change when hydraulic and
    mobile-volume changes differ. Dry parcels retain mass even if the native
    flow solver uses a numerical dry-flow floor. This convention is explicit;
    it does not assert equivalence to the MODFLOW GWT storage formulation.

    :param grid: Matching physical grid from :func:`darcywarp_transport_grid`.
    :param receipt: Verified accepted native water receipt.
    :param effective_porosity: Independent mobile porosity in native cell order.
    :param storage_convention: Required explicit ``mobile_pore_volume`` choice.
    :param start_time: Beginning of this packet in physical seconds.
    :param time_unit_seconds: Seconds per native model time unit.
    :param steady_duration: Physical seconds assigned to a steady field.
    :param saturated_thickness: Physical aquifer thickness for a confined 2D receipt.
    :param row_order: Native row orientation used to construct the grid.
    :param evaporation_fraction: Solute-free fraction of external extraction.
    :param dispersion: Physical m2/s tensor in (x,y,z) components and native cell
        order; scalar 2D values imply horizontal dispersion only.
    :param injection_concentration: Aggregate incoming concentration in native
        cell order; mixed sources require the flow-weighted concentration.
    :param mass_loading: Direct interval solute mass per cell in native order, kg.
    :param dispersion_boundaries: Physical sides with zero-concentration absorption.
    :param water_balance_atol: Absolute permitted hydraulic defect, m3/s.
    :param water_balance_rtol: Relative permitted hydraulic defect.
    """
    from ..random_walk.flow import RandomWalkFlowInterval

    hydraulics = darcywarp_particle_interval(
        grid,
        receipt,
        effective_porosity=effective_porosity,
        start_time=start_time,
        time_unit_seconds=time_unit_seconds,
        steady_duration=steady_duration,
        saturated_thickness=saturated_thickness,
        row_order=row_order,
        evaporation_fraction=evaporation_fraction,
        water_balance_atol=water_balance_atol,
        water_balance_rtol=water_balance_rtol,
    )
    packet = RandomWalkFlowInterval(
        hydraulics,
        storage_convention=storage_convention,
        dispersion=_transport_dispersion(dispersion, receipt, row_order),
        injection_concentration=_cells(
            injection_concentration, receipt, row_order, "injection_concentration"
        ),
        mass_loading=_cells(mass_loading, receipt, row_order, "mass_loading"),
        dispersion_boundaries=dispersion_boundaries,
    )
    packet.prepare(
        grid,
        water_balance_atol=water_balance_atol,
        water_balance_rtol=water_balance_rtol,
    )
    return packet


def darcywarp_transport_interval(
    grid: StructuredGrid3D,
    receipt: Any,
    *,
    effective_porosity: Any,
    start_time: float,
    time_unit_seconds: float,
    steady_duration: float | None = None,
    saturated_thickness: Any | None = None,
    row_order: str = "increasing_y",
    evaporation_fraction: Any = 0.0,
    dispersion: Any = 0.0,
    injection_concentration: Any = 0.0,
    mass_loading: Any = 0.0,
    dispersion_boundaries: Mapping[str, Any] | None = None,
    water_balance_atol: float = 1.0e-12,
    water_balance_rtol: float = 1.0e-10,
) -> FlowInterval:
    """Map balance-compatible native DarcyWarp water to solute/RWPT transport.

    Actual hydraulic accumulation must equal physical mobile-volume change.
    A transient confined step with nonzero elastic storage therefore rejects;
    stationary fields work regardless of configured Ss. Elastic storage alone
    does not define the density/porosity/solute partition needed to extend this
    mass transport contract. Ordinary advective path tracking supports those
    transient steps through :func:`darcywarp_particle_interval`.

    :param grid: Matching physical grid from :func:`darcywarp_transport_grid`.
    :param receipt: Verified accepted native water receipt.
    :param effective_porosity: Independent mobile porosity in native cell order.
    :param start_time: Beginning of this packet in physical seconds.
    :param time_unit_seconds: Seconds per native model time unit.
    :param steady_duration: Physical seconds assigned to a steady field.
    :param saturated_thickness: Physical aquifer thickness for a 2D receipt.
    :param row_order: Native row orientation used to construct the grid.
    :param evaporation_fraction: Solute-free fraction of external extraction.
    :param dispersion: Physical m2/s tensor in (x,y,z) components and native cell
        order; scalar 2D values imply horizontal dispersion only.
    :param injection_concentration: Concentration of aggregate cell injection,
        supplied in native order; use the flow-weighted value for mixed sources.
    :param mass_loading: Nonnegative direct interval solute mass in native order.
    :param dispersion_boundaries: Physical-side dispersive boundary concentrations.
    :param water_balance_atol: Absolute permitted hydraulic defect, m3/s.
    :param water_balance_rtol: Relative permitted hydraulic defect.
    """
    path = darcywarp_particle_interval(
        grid,
        receipt,
        effective_porosity=effective_porosity,
        start_time=start_time,
        time_unit_seconds=time_unit_seconds,
        steady_duration=steady_duration,
        saturated_thickness=saturated_thickness,
        row_order=row_order,
        evaporation_fraction=evaporation_fraction,
        water_balance_atol=water_balance_atol,
        water_balance_rtol=water_balance_rtol,
    )
    if isinstance(grid, LayeredParticleGrid):
        raise ValueError(
            "Eulerian DarcyWarp transport requires a fixed orthogonal grid; "
            "ParticleTracker and darcywarp_random_walk_interval support layered "
            "and pass-through geometry."
        )
    if receipt.dimension == 3 and path.geometry_end is not None:
        bottom, top = _grid_bounds(grid)
        for geometry in (path.geometry_start, path.geometry_end):
            if not np.array_equal(geometry.cell_bottom, bottom) or not np.array_equal(
                geometry.cell_top, top
            ):
                raise ValueError(
                    "Eulerian DarcyWarp transport requires fixed saturated 3D geometry; "
                    "ParticleTracker and darcywarp_random_walk_interval support "
                    "moving saturated bounds."
                )
    duration = path.end_time - path.start_time
    mobile_change = path.water_volume_end - path.water_volume_start
    hydraulic_change = path.hydraulic_storage_change
    allowed = water_balance_atol * duration + water_balance_rtol * np.maximum(
        np.abs(mobile_change), np.abs(hydraulic_change)
    )
    if np.any(
        np.abs(mobile_change - hydraulic_change)[grid.active] > allowed[grid.active]
    ):
        raise ValueError(
            "DarcyWarp hydraulic storage differs from mobile pore-volume change. "
            "Eulerian solute transport needs an explicit elastic-storage water/solute "
            "partition; ordinary ParticleTracker or darcywarp_random_walk_interval "
            "with explicit mobile_pore_volume storage supports this receipt."
        )
    tensor = _transport_dispersion(dispersion, receipt, row_order)
    packet = FlowInterval(
        path.start_time,
        path.end_time,
        path.water_volume_start,
        path.water_volume_end,
        path.qx_volume,
        path.qy_volume,
        path.qz_volume,
        dispersion=tensor,
        injection_volume=path.injection_volume,
        extraction_volume=path.extraction_volume,
        evaporation_volume=path.evaporation_volume,
        injection_concentration=_cells(
            injection_concentration, receipt, row_order, "injection_concentration"
        ),
        mass_loading=_cells(mass_loading, receipt, row_order, "mass_loading"),
        dispersion_boundaries=dispersion_boundaries,
        absolute_face_volumes=path.absolute_face_volumes,
        label="DarcyWarp accepted mobile-water transport",
    )
    packet.prepare(
        grid,
        water_balance_atol=water_balance_atol,
        water_balance_rtol=water_balance_rtol,
    )
    return packet


def darcywarp_particle_positions(
    receipt: Any,
    cells: Any,
    local_coordinates: Any = (0.5, 0.5, 0.5),
    *,
    endpoint: str = "start",
    row_order: str = "increasing_y",
    horizontal_origin: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Place markers at explicit fractions of accepted saturated cells.

    The cell tuples use native DarcyWarp order. Local coordinates use physical
    x/y/z fractions; z is a plotting coordinate for a horizontal 2D model.
    Dry and inactive release cells fail explicitly. This helper does not move
    releases to a different layer or infer a recharge face.

    :param receipt: Verified accepted DarcyWarp water receipt.
    :param cells: One or more native (k,j,i) or (j,i) cell tuples.
    :param local_coordinates: A shared (x,y,z) fraction or one fraction per release.
    :param endpoint: Accepted ``start`` or ``end`` saturated geometry.
    :param row_order: Native row orientation of the particle grid.
    :param horizontal_origin: Physical minimum x/y coordinates, metres.
    """
    shape = _validate_receipt(receipt, row_order)
    if endpoint not in ("start", "end"):
        raise ValueError("endpoint must be start or end.")
    native = np.asarray(cells)
    if native.ndim == 1:
        native = native[None]
    if (
        native.ndim != 2
        or native.shape[1] != receipt.dimension
        or not np.issubdtype(native.dtype, np.integer)
    ):
        raise ValueError("Release cells must be integer native cell tuples.")
    if np.any(native < 0) or np.any(native >= np.asarray(shape)[None]):
        raise ValueError("A release cell lies outside the DarcyWarp grid.")
    fractions = np.broadcast_to(
        np.asarray(local_coordinates, dtype=np.float64), (len(native), 3)
    )
    if np.any(~np.isfinite(fractions)) or np.any((fractions < 0) | (fractions > 1)):
        raise ValueError("Local release coordinates must be finite fractions in [0,1].")
    grid = darcywarp_transport_grid(
        receipt, row_order=row_order, horizontal_origin=horizontal_origin
    )
    flat_native = np.ravel_multi_index(tuple(native.T), shape)
    ids = _native_cell_ids(flat_native, receipt, row_order, "release_cells")
    if np.any(~grid.active.reshape(-1)[ids]):
        raise ValueError("A release cell is inactive or pass-through.")
    bottom, top = _grid_bounds(grid)
    thickness = getattr(receipt, f"saturated_thickness_{endpoint}", None)
    if thickness is not None:
        saturated = _cells(thickness, receipt, row_order, "saturated_thickness")
        if np.any(saturated.reshape(-1)[ids] <= 0):
            raise ValueError(
                "A release cell is physically dry at the selected endpoint."
            )
        if receipt.dimension == 3:
            if np.any((saturated > top - bottom) & grid.active):
                raise ValueError(
                    "Native saturated thickness exceeds its physical cell thickness."
                )
            top = bottom + saturated
    k, j, i = np.unravel_index(ids, grid.shape)
    positions = np.empty((len(ids), 3), dtype=np.float64)
    positions[:, 0] = grid.x_faces[i] + fractions[:, 0] * np.diff(grid.x_faces)[i]
    positions[:, 1] = grid.y_faces[j] + fractions[:, 1] * np.diff(grid.y_faces)[j]
    positions[:, 2] = bottom[k, j, i] + fractions[:, 2] * (
        top[k, j, i] - bottom[k, j, i]
    )
    return positions


@dataclass(frozen=True, slots=True)
class DarcyWarpExchange:
    """One applied package entry at a groundwater particle's cell.

    ``rate`` is m3/s and positive into groundwater. More than one entry can be
    eligible at the same cell; their existence does not identify which weak
    sink captured an individual marker. SFR metadata identifies the reach and
    retains the donor's native units and native cell ordering; only ``rate``
    and the flat ``cell`` field are converted to SI/physical tracker ordering.
    """

    package: str
    identifier: str
    cell: int
    rate: float
    metadata: Mapping[str, Any]


def darcywarp_capture_candidates(
    receipt: Any,
    cell_indices: Any,
    *,
    time_unit_seconds: float,
    direction: str = "forward",
    row_order: str = "increasing_y",
) -> tuple[tuple[DarcyWarpExchange, ...], ...]:
    """Identify actual package exchanges eligible to capture selected markers.

    Supply the stopped markers' flat physical cell indices and the receipt
    during which they stopped. Forward capture selects applied extraction;
    backward capture selects applied injection. Opposing entries in one cell
    remain distinct, and all eligible entries are returned without assigning
    an unsupported subcell capture probability. A captured SFR marker reaches
    its groundwater-to-channel exchange; this function does not trace it along
    the channel.

    :param receipt: Accepted v2 receipt for the relevant tracking step.
    :param cell_indices: Flat particle cell indices in physical grid ordering.
    :param time_unit_seconds: Positive seconds per native model time unit.
    :param direction: ``forward`` or ``backward`` capture direction.
    :param row_order: Native row orientation of the particle grid.
    """
    _validate_receipt(receipt, row_order)
    if getattr(receipt, "api_version", 1) < 2:
        raise ValueError(
            "Package capture attribution requires DarcyWarp receipt version 2."
        )
    if direction not in ("forward", "backward"):
        raise ValueError("direction must be forward or backward.")
    unit = float(time_unit_seconds)
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("time_unit_seconds must be finite and positive.")
    cells = np.asarray(cell_indices)
    if cells.ndim != 1 or not np.issubdtype(cells.dtype, np.integer):
        raise ValueError("cell_indices must be a one-dimensional integer array.")
    count = int(np.prod(receipt.shape))
    if np.any((cells < 0) | (cells >= count)):
        raise ValueError("A capture cell lies outside the DarcyWarp grid.")
    by_cell: dict[int, list[DarcyWarpExchange]] = {}
    for package, entries in receipt.package_entries.items():
        native_cells = np.asarray(entries.cells)
        rates = np.asarray(entries.rates, dtype=np.float64)
        if native_cells.shape != rates.shape or native_cells.ndim != 1:
            raise ValueError(
                "Native package entry cells and rates must have matching shapes."
            )
        if len(entries.identifiers) != len(rates) or np.any(~np.isfinite(rates)):
            raise ValueError(
                "Native package entries require finite rates and matching identifiers."
            )
        connected = native_cells >= 0
        mapped = _native_cell_ids(
            native_cells[connected], receipt, row_order, "package_cells"
        )
        metadata = entries.metadata
        if metadata and len(metadata) != len(rates):
            raise ValueError("Native package metadata must match its entries.")
        for native_index, cell in zip(np.flatnonzero(connected), mapped):
            rate = float(rates[native_index]) / unit
            eligible = rate < 0 if direction == "forward" else rate > 0
            if not eligible:
                continue
            details = dict(metadata[native_index]) if metadata else {}
            exchange = DarcyWarpExchange(
                str(package),
                str(entries.identifiers[native_index]),
                int(cell),
                rate,
                MappingProxyType(details),
            )
            by_cell.setdefault(int(cell), []).append(exchange)
    return tuple(tuple(by_cell.get(int(cell), ())) for cell in cells)
