"""Accepted water-volume intervals for conservative transient solute transport.

Each packet represents constant mean face rates and sources with affine cell
water storage. Preserve chronological packets through a flow reversal: a net
water volume cannot identify the concentration carried in each direction.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..backend.precision import PrecisionPolicy
from ..mesh.structured3d import StructuredGrid3D
from .model import TransportProblem, _dispersion_tensor, _field


def _readonly(values: Any) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    result.flags.writeable = False
    return result


def _boundary_copy(values: Mapping[str, Any] | None, name: str) -> Mapping | None:
    if values is None:
        return None
    if not isinstance(values, Mapping):
        raise TypeError(f"{name} must be a side-to-concentration mapping.")
    copied = {}
    for side, concentration in values.items():
        copied[side] = _readonly(concentration)
    return MappingProxyType(copied)


@dataclass(frozen=True, slots=True)
class FlowInterval:
    """Prescribed accepted water transfers over one chronological interval.

    All water-transfer arrays contain actual interval volumes, not discharge
    rates. Inputs are copied; prepared packets and their arrays are fixed.
    A packet cannot resolve a flow reversal within its duration. Split such
    records at their native accepted substeps before transport.

    :param start_time: Accepted interval start, seconds.
    :param end_time: Strictly later accepted interval end, seconds.
    :param water_volume_start: Initial cell water volumes, m3.
    :param water_volume_end: Final cell water volumes, m3.
    :param qx_volume: Signed x-face water volumes, positive toward increasing x.
    :param qy_volume: Signed y-face water volumes, positive toward increasing y.
    :param qz_volume: Signed z-face water volumes, positive toward increasing z.
    :param dispersion: Physical scalar, diagonal or symmetric tensor, m2/s.
    :param inflow_concentrations: Physical-side advective inflow concentrations.
    :param dispersion_boundaries: Independent physical-side Dirichlet concentrations.
    :param injection_volume: Actual nonnegative injected water per cell, m3.
    :param injection_concentration: Concentration of injected water, mass/m3.
    :param extraction_volume: Water removed with the local solute concentration, m3.
    :param evaporation_volume: Water removed without carrying solute, m3.
    :param mass_loading: Direct nonnegative solute mass added over this interval.
    :param absolute_face_volumes: Optional x/y/z absolute-volume totals for reversal checks.
    :param label: Optional diagnostic name for the accepted interval.
    """

    start_time: float
    end_time: float
    water_volume_start: Any
    water_volume_end: Any
    qx_volume: Any
    qy_volume: Any
    qz_volume: Any
    _: KW_ONLY
    dispersion: Any = 0.0
    inflow_concentrations: Mapping[str, Any] | None = None
    dispersion_boundaries: Mapping[str, Any] | None = None
    injection_volume: Any = 0.0
    injection_concentration: Any = 0.0
    extraction_volume: Any = 0.0
    evaporation_volume: Any = 0.0
    mass_loading: Any = 0.0
    absolute_face_volumes: tuple[Any, Any, Any] | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        start = float(self.start_time)
        end = float(self.end_time)
        duration = end - start
        if not np.isfinite(start) or not np.isfinite(end) or not np.isfinite(duration):
            raise ValueError("Flow interval times and duration must be finite.")
        if duration <= 0.0:
            raise ValueError("Flow interval end_time must be later than start_time.")
        object.__setattr__(self, "start_time", start)
        object.__setattr__(self, "end_time", end)
        for name in (
            "water_volume_start",
            "water_volume_end",
            "qx_volume",
            "qy_volume",
            "qz_volume",
            "dispersion",
            "injection_volume",
            "injection_concentration",
            "extraction_volume",
            "evaporation_volume",
            "mass_loading",
        ):
            object.__setattr__(self, name, _readonly(getattr(self, name)))
        for name in ("inflow_concentrations", "dispersion_boundaries"):
            object.__setattr__(self, name, _boundary_copy(getattr(self, name), name))
        if self.absolute_face_volumes is not None:
            if len(self.absolute_face_volumes) != 3:
                raise ValueError(
                    "absolute_face_volumes must contain x, y and z arrays."
                )
            volumes = tuple(_readonly(values) for values in self.absolute_face_volumes)
            object.__setattr__(self, "absolute_face_volumes", volumes)
        if self.label is not None and not isinstance(self.label, str):
            raise TypeError("label must be a string or None.")

    def transport_payload(self) -> dict[str, Any]:
        """Return independent versioned data for native package interchange."""
        from ..interchange import export_transport_payload

        return export_transport_payload(self, "flow_interval")

    def prepare(
        self,
        grid: StructuredGrid3D,
        precision_policy: PrecisionPolicy | None = None,
        water_balance_atol: float = 1.0e-12,
        water_balance_rtol: float = 1.0e-10,
    ) -> PreparedFlowInterval:
        """Validate, copy and prepare physical fields for one grid.

        :param grid: Physical Cartesian transport geometry.
        :param precision_policy: Concentration precision with FP64 reductions.
        :param water_balance_atol: Permitted absolute water-balance defect, m3/s.
        :param water_balance_rtol: Relative defect against cell water throughput.
        """
        return PreparedFlowInterval(
            self, grid, precision_policy, water_balance_atol, water_balance_rtol
        )


class PreparedFlowInterval:
    """Validated mean-rate water data and exact affine storage for one interval.

    Construct through :meth:`FlowInterval.prepare`. Normalized arrays are
    immutable snapshots; rebuilding a packet is required to change forcing.

    :param interval: Accepted water-volume packet.
    :param grid: Physical Cartesian geometry.
    :param precision_policy: Concentration precision with FP64 reductions.
    :param water_balance_atol: Absolute rate defect tolerance, m3/s.
    :param water_balance_rtol: Relative rate defect tolerance.
    """

    def __init__(
        self,
        interval: FlowInterval,
        grid: StructuredGrid3D,
        precision_policy: PrecisionPolicy | None = None,
        water_balance_atol: float = 1.0e-12,
        water_balance_rtol: float = 1.0e-10,
    ) -> None:
        if not isinstance(interval, FlowInterval):
            raise TypeError("interval must be a FlowInterval.")
        if not isinstance(grid, StructuredGrid3D):
            raise TypeError("grid must be a StructuredGrid3D.")
        if grid.n_active == 0:
            raise ValueError("FlowInterval requires at least one active cell.")
        if (
            not np.isfinite(water_balance_atol)
            or not np.isfinite(water_balance_rtol)
            or water_balance_atol < 0.0
            or water_balance_rtol < 0.0
        ):
            raise ValueError("Water-balance tolerances must be finite and nonnegative.")
        self.interval = interval
        self.grid = grid
        self.shape = grid.shape
        self.active = grid.active.reshape(-1).copy()
        self.active.flags.writeable = False
        self.start_time = interval.start_time
        self.end_time = interval.end_time
        self.duration = self.end_time - self.start_time
        self.label = interval.label
        self.precision_policy = precision_policy or PrecisionPolicy()
        self.water_balance_atol = float(water_balance_atol)
        self.water_balance_rtol = float(water_balance_rtol)
        self.water_start = _readonly(
            _field(
                interval.water_volume_start, self.shape, "water_volume_start"
            ).reshape(-1)
        )
        self.water_end = _readonly(
            _field(interval.water_volume_end, self.shape, "water_volume_end").reshape(
                -1
            )
        )
        self.water_rate = _readonly((self.water_end - self.water_start) / self.duration)
        for name in ("water_start", "water_end"):
            if np.any(getattr(self, name)[~self.active] != 0.0):
                raise ValueError("Water inventory must vanish in inactive cells.")
        for name in (
            "injection_volume",
            "injection_concentration",
            "extraction_volume",
            "evaporation_volume",
            "mass_loading",
        ):
            values = _field(getattr(interval, name), self.shape, name).reshape(-1)
            if name != "injection_concentration" and np.any(
                values[~self.active] != 0.0
            ):
                raise ValueError(f"{name} must vanish in inactive cells.")
            setattr(self, name, _readonly(values))
        face_shapes = (
            (grid.nz, grid.ny, grid.nx + 1),
            (grid.nz, grid.ny + 1, grid.nx),
            (grid.nz + 1, grid.ny, grid.nx),
        )
        face_volumes = []
        for name, shape in zip(("qx_volume", "qy_volume", "qz_volume"), face_shapes):
            values = _readonly(
                _field(getattr(interval, name), shape, name, signed=True)
            )
            setattr(self, name, values)
            face_volumes.append(values)
        self.absolute_face_volumes = None
        if interval.absolute_face_volumes is not None:
            absolute = []
            for axis, values in enumerate(interval.absolute_face_volumes):
                actual = _field(
                    values, face_shapes[axis], f"absolute_face_volumes[{axis}]"
                )
                net = np.abs(face_volumes[axis])
                tolerance = (
                    self.water_balance_atol * self.duration
                    + self.water_balance_rtol * np.maximum(actual, net)
                )
                if np.any(actual < net - tolerance):
                    raise ValueError(
                        "Absolute face volumes cannot be smaller than net magnitudes."
                    )
                if np.any(actual > net + tolerance):
                    raise ValueError(
                        "Unresolved face-flow reversal: provide chronological intervals."
                    )
                absolute.append(_readonly(actual))
            self.absolute_face_volumes = tuple(absolute)
        self.dispersion = _readonly(_dispersion_tensor(interval.dispersion, self.shape))
        self._start_problem = self._make_problem(self.water_start)
        dry = self.active & (self.water_start == 0.0) & (self.water_end == 0.0)
        if np.any(dry):
            incident = self._start_problem.face_flow[self._start_problem.cell_faces]
            transferred = np.any(incident != 0.0, axis=1)
            transferred |= (self.injection_volume > 0.0) | (
                self.extraction_volume > 0.0
            )
            transferred |= self.evaporation_volume > 0.0
            if np.any(dry & transferred):
                raise ValueError(
                    "A cell dry throughout the interval cannot carry water transfers; "
                    "provide chronological wetting and drying intervals."
                )
        self.water_balance_error = self._start_problem.water_balance_error

    def _make_problem(self, water: np.ndarray) -> TransportProblem:
        return TransportProblem(
            self.grid,
            water,
            self.qx_volume / self.duration,
            self.qy_volume / self.duration,
            self.qz_volume / self.duration,
            dispersion=self.dispersion,
            inflow_concentrations=self.interval.inflow_concentrations,
            dispersion_boundaries=self.interval.dispersion_boundaries,
            injection_rate=self.injection_volume / self.duration,
            injection_concentration=self.injection_concentration,
            extraction_rate=self.extraction_volume / self.duration,
            mass_loading_rate=self.mass_loading / self.duration,
            water_volume_rate=self.water_rate,
            water_loss_rate=self.evaporation_volume / self.duration,
            allow_dry=True,
            precision_policy=self.precision_policy,
            water_balance_atol=self.water_balance_atol,
            water_balance_rtol=self.water_balance_rtol,
        )

    def water_at(self, time: float) -> np.ndarray:
        """Return flattened affine water storage, including exact endpoint values.

        :param time: Physical time inside this closed interval, seconds.
        """
        value = float(time)
        if not np.isfinite(value) or value < self.start_time or value > self.end_time:
            raise ValueError("Requested time is outside the prepared flow interval.")
        if value == self.start_time:
            return self.water_start.copy()
        if value == self.end_time:
            return self.water_end.copy()
        fraction = (value - self.start_time) / self.duration
        return (1.0 - fraction) * self.water_start + fraction * self.water_end

    def problem_at(self, time: float) -> TransportProblem:
        """Prepare spatial coefficients using the physical water storage at time.

        :param time: Physical stage time inside this interval, seconds.
        """
        water = self.water_at(time)
        if float(time) == self.start_time:
            return self._start_problem
        return self._make_problem(water)

    def slice(self, start_time: float, end_time: float) -> _PreparedFlowWindow:
        """Return a prepared window preserving this packet's validated rates.

        Window endpoints can lose small water increments when large inventories
        are rounded. The window therefore delegates physical stage evaluation to
        this interval and never reconstructs a rate from those rounded endpoints.

        :param start_time: Subinterval start, at or after this packet's start.
        :param end_time: Subinterval end, later than start and no later than this end.
        """
        return _PreparedFlowWindow(self, start_time, end_time)


@dataclass(frozen=True, slots=True)
class _PreparedFlowWindow:
    """Read-only bounds on one prepared interval without a new water ledger."""

    _parent: PreparedFlowInterval
    start_time: float
    end_time: float
    water_start: np.ndarray = field(init=False, repr=False)
    water_end: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        start = float(self.start_time)
        end = float(self.end_time)
        if not np.isfinite(start) or not np.isfinite(end) or end <= start:
            raise ValueError(
                "A prepared flow window must have finite, increasing times."
            )
        if start < self._parent.start_time or end > self._parent.end_time:
            raise ValueError("Requested window is outside the prepared flow interval.")
        object.__setattr__(self, "start_time", start)
        object.__setattr__(self, "end_time", end)
        object.__setattr__(self, "water_start", _readonly(self._parent.water_at(start)))
        object.__setattr__(self, "water_end", _readonly(self._parent.water_at(end)))

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    @property
    def grid(self) -> StructuredGrid3D:
        return self._parent.grid

    @property
    def shape(self) -> tuple[int, int, int]:
        return self._parent.shape

    @property
    def active(self) -> np.ndarray:
        return self._parent.active

    @property
    def water_rate(self) -> np.ndarray:
        return self._parent.water_rate

    @property
    def label(self) -> str | None:
        return self._parent.label

    @property
    def precision_policy(self) -> PrecisionPolicy:
        return self._parent.precision_policy

    @property
    def water_balance_error(self) -> float:
        return self._parent.water_balance_error

    def _checked_time(self, time: float) -> float:
        value = float(time)
        if not np.isfinite(value) or value < self.start_time or value > self.end_time:
            raise ValueError("Requested time is outside the prepared flow window.")
        return value

    def water_at(self, time: float) -> np.ndarray:
        """Evaluate the original affine water path inside this window.

        :param time: Physical time within the closed window, seconds.
        """
        return self._parent.water_at(self._checked_time(time))

    def problem_at(self, time: float) -> TransportProblem:
        """Use the original validated storage, face and source rates.

        :param time: Physical stage time within the closed window, seconds.
        """
        return self._parent.problem_at(self._checked_time(time))

    def slice(self, start_time: float, end_time: float) -> _PreparedFlowWindow:
        """Restrict this window while retaining its original prepared parent.

        :param start_time: New window start within this window.
        :param end_time: Later new window end within this window.
        """
        start = self._checked_time(start_time)
        end = self._checked_time(end_time)
        return _PreparedFlowWindow(self._parent, start, end)
