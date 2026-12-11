# SPDX-License-Identifier: AGPL-3.0-only
"""Persistent optional Warp backend for conservative three-dimensional transport.

The MC limiter and shared-face donor-budget structure adapt FloodWarp's
``src/floodwarp/fv2_kernels.py`` at
5d1410dd4d3a2985ca587dcd7e5bcb051dcbaf6f (AGPL-3.0-only). The transported
inventory here is solute mass in fixed cell water volumes, without shallow-water
momentum, hydrostatic or wet/dry physics. Workspace ownership, matrix-free Krylov
callbacks and fixed-stage CUDA graph reuse draw on DarcyWarp at
9e7b6286a89c31ca140fb7ccb716d1df13c6ee71; see ``warp_krylov.py`` and the repository
third-party notices for the adapted components.

Geometry, face discharges, tensor-flux coefficients and mass budgets are FP64.
Concentration buffers use the problem's FP32 or FP64 storage policy. Only small
diagnostic/reduction arrays cross to the host during stepping; full-field copies
are confined to reset, explicit output and explicitly requested samples.
Mass diagnostics use fixed-order compensated FP64 chunks and recursive partial
reductions, avoiding global atomic accumulation and its order-dependent error.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..backend.warp_backend import require_warp
from .warp_krylov import WarpFGMRESWorkspace

wp = require_warp()

_BUDGET_CHUNK = 256


@wp.func
def _mc_gradient(backward: wp.float64, centred: wp.float64, forward: wp.float64):
    zero = wp.float64(0.0)
    if backward * forward <= zero or backward * centred <= zero:
        return zero
    magnitude = wp.min(wp.float64(2.0) * wp.abs(backward), wp.abs(centred))
    magnitude = wp.min(magnitude, wp.float64(2.0) * wp.abs(forward))
    return wp.sign(backward) * magnitude


@wp.kernel
def _slopes(
    concentration: wp.array(dtype=Any),
    active: wp.array(dtype=wp.int32),
    neighbours: wp.array2d(dtype=wp.int32),
    centres: wp.array2d(dtype=wp.float64),
    widths: wp.array2d(dtype=wp.float64),
    slopes: wp.array2d(dtype=wp.float64),
):
    cell, axis = wp.tid()
    gradient = wp.float64(0.0)
    if active[cell] != 0:
        lower = neighbours[cell, 2 * axis]
        upper = neighbours[cell, 2 * axis + 1]
        if lower >= 0 and upper >= 0:
            value = wp.float64(concentration[cell])
            # Bound reconstructed values at this cell's faces by neighbouring
            # cell values, including when this cell is wider than its neighbours.
            backward = (value - wp.float64(concentration[lower])) / widths[cell, axis]
            forward = (wp.float64(concentration[upper]) - value) / widths[cell, axis]
            centred = (
                wp.float64(concentration[upper]) - wp.float64(concentration[lower])
            ) / (centres[upper, axis] - centres[lower, axis])
            gradient = _mc_gradient(backward, centred, forward)
            # Limit reconstruction slopes, never clip the evolved concentration.
            bound = (
                wp.float64(2.0) * wp.max(value, wp.float64(0.0)) / widths[cell, axis]
            )
            gradient = wp.sign(gradient) * wp.min(wp.abs(gradient), bound)
    slopes[cell, axis] = gradient


@wp.kernel
def _face_flux(
    concentration: wp.array(dtype=Any),
    slopes: wp.array2d(dtype=wp.float64),
    widths: wp.array2d(dtype=wp.float64),
    left: wp.array(dtype=wp.int32),
    right: wp.array(dtype=wp.int32),
    axes: wp.array(dtype=wp.int32),
    water_flow: wp.array(dtype=wp.float64),
    inflow: wp.array(dtype=wp.float64),
    indptr: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
    coefficients: wp.array(dtype=wp.float64),
    offset: wp.array(dtype=wp.float64),
    muscl: int,
    affine: int,
    flux: wp.array(dtype=wp.float64),
):
    face = wp.tid()
    flow = water_flow[face]
    donor = left[face]
    sign = wp.float64(1.0)
    if flow < wp.float64(0.0):
        donor = right[face]
        sign = wp.float64(-1.0)
    trace = wp.float64(0.0)
    if donor >= 0:
        trace = wp.float64(concentration[donor])
        if muscl != 0:
            axis = axes[face]
            trace += sign * wp.float64(0.5) * widths[donor, axis] * slopes[donor, axis]
    elif affine != 0:
        trace = inflow[face]
    value = flow * trace
    for entry in range(indptr[face], indptr[face + 1]):
        value += coefficients[entry] * wp.float64(concentration[indices[entry]])
    if affine != 0:
        value += offset[face]
    flux[face] = value


@wp.kernel
def _donor_factors(
    concentration: wp.array(dtype=Any),
    active: wp.array(dtype=wp.int32),
    faces: wp.array2d(dtype=wp.int32),
    water: wp.array(dtype=wp.float64),
    source: wp.array(dtype=wp.float64),
    extraction: wp.array(dtype=wp.float64),
    flux: wp.array(dtype=wp.float64),
    timestep: wp.array(dtype=wp.float64),
    safety: wp.float64,
    factors: wp.array(dtype=wp.float64),
):
    cell = wp.tid()
    factor = wp.float64(1.0)
    if active[cell] != 0:
        value = wp.float64(concentration[cell])
        outgoing = extraction[cell] * value
        for side in range(6):
            sign = wp.float64(1.0)
            if side % 2 == 0:
                sign = wp.float64(-1.0)
            outgoing += wp.max(sign * flux[faces[cell, side]], wp.float64(0.0))
        demand = timestep[0] * outgoing
        available = wp.max(
            water[cell] * value + timestep[0] * source[cell], wp.float64(0.0)
        )
        if demand > wp.float64(0.0) and available < demand:
            factor = safety * available / demand
    factors[cell] = factor


@wp.kernel
def _scale_faces(
    flux: wp.array(dtype=wp.float64),
    left: wp.array(dtype=wp.int32),
    right: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    factors: wp.array(dtype=wp.float64),
    limited_faces: wp.array(dtype=wp.int32),
):
    face = wp.tid()
    limited_faces[face] = 0
    value = flux[face]
    donor = left[face]
    if value < wp.float64(0.0):
        donor = right[face]
    if donor >= 0 and active[donor] != 0:
        factor = factors[donor]
        if factor < wp.float64(1.0) and value != wp.float64(0.0):
            limited_faces[face] = 1
        flux[face] = value * factor


@wp.kernel
def _euler_update(
    concentration: wp.array(dtype=Any),
    active: wp.array(dtype=wp.int32),
    faces: wp.array2d(dtype=wp.int32),
    water: wp.array(dtype=wp.float64),
    source: wp.array(dtype=wp.float64),
    extraction: wp.array(dtype=wp.float64),
    factors: wp.array(dtype=wp.float64),
    flux: wp.array(dtype=wp.float64),
    timestep: wp.array(dtype=wp.float64),
    output: wp.array(dtype=Any),
):
    cell = wp.tid()
    value = wp.float64(0.0)
    if active[cell] != 0:
        old = wp.float64(concentration[cell])
        divergence = wp.float64(0.0)
        for axis in range(3):
            divergence += flux[faces[cell, 2 * axis + 1]] - flux[faces[cell, 2 * axis]]
        value = old + timestep[0] / water[cell] * (
            source[cell] - extraction[cell] * old * factors[cell] - divergence
        )
    output[cell] = output.dtype(value)


@wp.kernel
def _blend(
    accepted: wp.array(dtype=Any),
    second_stage: wp.array(dtype=Any),
    candidate: wp.array(dtype=Any),
):
    cell = wp.tid()
    candidate[cell] = candidate.dtype(
        wp.float64(0.5) * (wp.float64(accepted[cell]) + wp.float64(second_stage[cell]))
    )


@wp.kernel
def _reset_statistics(partials: wp.array2d(dtype=wp.float64)):
    row, index = wp.tid()
    value = wp.float64(0.0)
    if index == 1:
        value = wp.float64(1.0e300)
    elif index == 2:
        value = wp.float64(-1.0e300)
    partials[row, index] = value


@wp.kernel
def _cell_budget(
    concentration: wp.array(dtype=Any),
    active: wp.array(dtype=wp.int32),
    injection_mass: wp.array(dtype=wp.float64),
    extraction: wp.array(dtype=wp.float64),
    loading: wp.array(dtype=wp.float64),
    factors: wp.array(dtype=wp.float64),
    timestep: wp.array(dtype=wp.float64),
    weight: wp.float64,
    limited: int,
    count: int,
    partials: wp.array2d(dtype=wp.float64),
):
    block = wp.tid()
    start = block * _BUDGET_CHUNK
    end = wp.min(start + _BUDGET_CHUNK, count)
    scale = weight * timestep[0]
    totals = wp.vec4d(wp.float64(0.0))
    compensation = wp.vec4d(wp.float64(0.0))
    for cell in range(start, end):
        if active[cell] != 0:
            factor = wp.float64(1.0)
            if limited != 0:
                factor = factors[cell]
            withdrawn = extraction[cell] * wp.float64(concentration[cell]) * factor
            invalid = wp.float64(0.0)
            if not wp.isfinite(withdrawn):
                invalid = wp.float64(1.0)
            values = wp.vec4d(
                invalid,
                scale * injection_mass[cell],
                scale * withdrawn,
                scale * loading[cell],
            )
            adjusted = values - compensation
            updated = totals + adjusted
            compensation = (updated - totals) - adjusted
            totals = updated
    partials[block, 0] += totals[0]
    partials[block, 7] += totals[1]
    partials[block, 8] += totals[2]
    partials[block, 9] += totals[3]


@wp.kernel
def _boundary_budget(
    flux: wp.array(dtype=wp.float64),
    left: wp.array(dtype=wp.int32),
    right: wp.array(dtype=wp.int32),
    timestep: wp.array(dtype=wp.float64),
    weight: wp.float64,
    limited_faces: wp.array(dtype=wp.int32),
    limited: int,
    count: int,
    row_offset: int,
    partials: wp.array2d(dtype=wp.float64),
):
    block = wp.tid()
    start = block * _BUDGET_CHUNK
    end = wp.min(start + _BUDGET_CHUNK, count)
    totals = wp.vec4d(wp.float64(0.0))
    compensation = wp.vec4d(wp.float64(0.0))
    for face in range(start, end):
        invalid = wp.float64(0.0)
        if not wp.isfinite(flux[face]):
            invalid = wp.float64(1.0)
        integrated = wp.float64(0.0)
        if left[face] < 0 or right[face] < 0:
            outward = flux[face]
            if left[face] < 0:
                outward = -outward
            integrated = weight * timestep[0] * outward
        limited_count = wp.float64(0.0)
        if limited != 0:
            limited_count = wp.float64(limited_faces[face])
        values = wp.vec4d(
            invalid,
            wp.max(-integrated, wp.float64(0.0)),
            wp.max(integrated, wp.float64(0.0)),
            limited_count,
        )
        adjusted = values - compensation
        updated = totals + adjusted
        compensation = (updated - totals) - adjusted
        totals = updated
    partials[row_offset + block, 0] += totals[0]
    partials[row_offset + block, 5] += totals[1]
    partials[row_offset + block, 6] += totals[2]
    partials[row_offset + block, 10] += totals[3]


@wp.kernel
def _state_statistics(
    accepted: wp.array(dtype=Any),
    candidate: wp.array(dtype=Any),
    active: wp.array(dtype=wp.int32),
    water: wp.array(dtype=wp.float64),
    count: int,
    partials: wp.array2d(dtype=wp.float64),
):
    block = wp.tid()
    start = block * _BUDGET_CHUNK
    end = wp.min(start + _BUDGET_CHUNK, count)
    minimum = wp.float64(1.0e300)
    maximum = wp.float64(-1.0e300)
    invalid = wp.float64(0.0)
    totals = wp.vec2d(wp.float64(0.0))
    compensation = wp.vec2d(wp.float64(0.0))
    for cell in range(start, end):
        if active[cell] != 0:
            before = wp.float64(accepted[cell])
            after = wp.float64(candidate[cell])
            if not wp.isfinite(after):
                invalid += wp.float64(1.0)
            minimum = wp.min(minimum, after)
            maximum = wp.max(maximum, after)
            values = wp.vec2d(water[cell] * before, water[cell] * after)
            adjusted = values - compensation
            updated = totals + adjusted
            compensation = (updated - totals) - adjusted
            totals = updated
    partials[block, 0] += invalid
    partials[block, 1] = minimum
    partials[block, 2] = maximum
    partials[block, 3] = totals[0]
    partials[block, 4] = totals[1]


@wp.kernel
def _reduce_statistics(
    source: wp.array2d(dtype=wp.float64),
    count: int,
    output: wp.array2d(dtype=wp.float64),
):
    block, column = wp.tid()
    start = block * _BUDGET_CHUNK
    end = wp.min(start + _BUDGET_CHUNK, count)
    total = wp.float64(0.0)
    compensation = wp.float64(0.0)
    if column == 1:
        total = wp.float64(1.0e300)
    elif column == 2:
        total = wp.float64(-1.0e300)
    for row in range(start, end):
        value = source[row, column]
        if column == 1:
            total = wp.min(total, value)
        elif column == 2:
            total = wp.max(total, value)
        else:
            adjusted = value - compensation
            updated = total + adjusted
            compensation = (updated - total) - adjusted
            total = updated
    output[block, column] = total


@wp.kernel
def _copy_statistics(
    source: wp.array2d(dtype=wp.float64), statistics: wp.array(dtype=wp.float64)
):
    column = wp.tid()
    statistics[column] = source[0, column]


@wp.kernel
def _implicit_rhs(
    accepted: wp.array(dtype=Any),
    active: wp.array(dtype=wp.int32),
    faces: wp.array2d(dtype=wp.int32),
    water: wp.array(dtype=wp.float64),
    source: wp.array(dtype=wp.float64),
    affine_flux: wp.array(dtype=wp.float64),
    timestep: wp.array(dtype=wp.float64),
    rhs: wp.array(dtype=Any),
):
    cell = wp.tid()
    value = wp.float64(0.0)
    if active[cell] != 0:
        divergence = wp.float64(0.0)
        for axis in range(3):
            divergence += affine_flux[faces[cell, 2 * axis + 1]]
            divergence -= affine_flux[faces[cell, 2 * axis]]
        value = water[cell] * wp.float64(accepted[cell]) + timestep[0] * (
            source[cell] - divergence
        )
    rhs[cell] = rhs.dtype(value)


@wp.kernel
def _implicit_action(
    concentration: wp.array(dtype=Any),
    active: wp.array(dtype=wp.int32),
    faces: wp.array2d(dtype=wp.int32),
    water: wp.array(dtype=wp.float64),
    extraction: wp.array(dtype=wp.float64),
    linear_flux: wp.array(dtype=wp.float64),
    timestep: wp.array(dtype=wp.float64),
    output: wp.array(dtype=Any),
):
    cell = wp.tid()
    value = wp.float64(0.0)
    if active[cell] != 0:
        concentration_value = wp.float64(concentration[cell])
        divergence = wp.float64(0.0)
        for axis in range(3):
            divergence += linear_flux[faces[cell, 2 * axis + 1]]
            divergence -= linear_flux[faces[cell, 2 * axis]]
        value = water[cell] * concentration_value + timestep[0] * (
            divergence + extraction[cell] * concentration_value
        )
    output[cell] = output.dtype(value)


@wp.kernel
def _precondition(
    values: wp.array(dtype=Any),
    active: wp.array(dtype=wp.int32),
    water: wp.array(dtype=wp.float64),
    diagonal: wp.array(dtype=wp.float64),
    timestep: wp.array(dtype=wp.float64),
    output: wp.array(dtype=Any),
):
    cell = wp.tid()
    value = wp.float64(0.0)
    if active[cell] != 0:
        shifted = water[cell] + timestep[0] * diagonal[cell]
        value = wp.float64(values[cell])
        if wp.abs(shifted) > wp.float64(1.0e-300):
            value /= shifted
    output[cell] = output.dtype(value)


@wp.kernel
def _sample(
    concentration: wp.array(dtype=Any),
    indices: wp.array(dtype=wp.int32),
    output: wp.array(dtype=Any),
):
    index = wp.tid()
    output[index] = concentration[indices[index]]


# Register the complete set before the first compilation/capture. Adding a new
# generic overload later can reload a Warp module and invalidate assumptions of
# a graph captured by another transport instance using a different precision.
for _storage_type in (wp.float32, wp.float64):
    _storage_array = wp.array(dtype=_storage_type)
    wp.overload(_slopes, {"concentration": _storage_array})
    wp.overload(_face_flux, {"concentration": _storage_array})
    wp.overload(_donor_factors, {"concentration": _storage_array})
    wp.overload(
        _euler_update, {"concentration": _storage_array, "output": _storage_array}
    )
    wp.overload(
        _blend,
        {
            "accepted": _storage_array,
            "second_stage": _storage_array,
            "candidate": _storage_array,
        },
    )
    wp.overload(_cell_budget, {"concentration": _storage_array})
    wp.overload(
        _state_statistics, {"accepted": _storage_array, "candidate": _storage_array}
    )
    wp.overload(_implicit_rhs, {"accepted": _storage_array, "rhs": _storage_array})
    wp.overload(
        _implicit_action, {"concentration": _storage_array, "output": _storage_array}
    )
    wp.overload(_precondition, {"values": _storage_array, "output": _storage_array})
    wp.overload(_sample, {"concentration": _storage_array, "output": _storage_array})


class WarpTransportBackend:
    """Keep accepted/trial states and all transport work buffers on one device.

    :param problem: Prepared ``TransportProblem`` with conservative face data.
    :param device: Warp device identifier, including ``"cpu"`` for kernel checks.
    :param use_cuda_graphs: Capture fixed explicit stages on CUDA by default.
        Disable to execute the identical stage kernels without capture.
    """

    name = "warp"

    def __init__(
        self, problem: Any, device: str = "cpu", use_cuda_graphs: bool = True
    ) -> None:
        self.problem = problem
        self._device = wp.get_device(device)
        self.device = str(self._device)
        self.shape = tuple(problem.shape)
        self.size = int(problem.size)
        self.n_faces = int(problem.n_faces)
        self.dtype = np.dtype(problem.storage_dtype)
        if self.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("Transport concentration storage must be FP32 or FP64.")
        if np.dtype(problem.precision_policy.reduction_dtype) != np.dtype(np.float64):
            raise ValueError("Transport reductions must be FP64.")
        self.wp_dtype = wp.float32 if self.dtype == np.dtype(np.float32) else wp.float64
        self.active = self._upload(problem.active, wp.int32)
        self.water = self._upload(problem.water_volume, wp.float64)
        self.injection_mass = self._upload(
            np.asarray(problem.injection_rate)
            * np.asarray(problem.injection_concentration),
            wp.float64,
        )
        self.extraction = self._upload(problem.extraction_rate, wp.float64)
        self.loading = self._upload(problem.mass_loading_rate, wp.float64)
        self.source = self._upload(
            np.asarray(problem.injection_rate)
            * np.asarray(problem.injection_concentration)
            + np.asarray(problem.mass_loading_rate),
            wp.float64,
        )
        self.centres = self._upload(problem.centres, wp.float64)
        self.widths = self._upload(problem.cell_widths, wp.float64)
        self.neighbours = self._upload(problem.neighbours, wp.int32)
        self.cell_faces = self._upload(problem.cell_faces, wp.int32)
        self.left = self._upload(problem.left, wp.int32)
        self.right = self._upload(problem.right, wp.int32)
        self.axes = self._upload(problem.axis, wp.int32)
        self.water_flow = self._upload(problem.face_flow, wp.float64)
        self.inflow = self._upload(problem.inflow, wp.float64)
        self.indptr = self._upload(problem.dispersion_indptr, wp.int32)
        self.indices = self._upload(problem.dispersion_indices, wp.int32)
        self.coefficients = self._upload(problem.dispersion_data, wp.float64)
        self.offset = self._upload(problem.dispersion_offset, wp.float64)
        self.diagonal = self._upload(problem.linear_diagonal, wp.float64)
        self.accepted = wp.zeros(self.size, dtype=self.wp_dtype, device=self._device)
        self.candidate = wp.zeros(self.size, dtype=self.wp_dtype, device=self._device)
        self.stage_one = wp.zeros(self.size, dtype=self.wp_dtype, device=self._device)
        self.stage_two = wp.zeros(self.size, dtype=self.wp_dtype, device=self._device)
        self.zero = wp.zeros(self.size, dtype=self.wp_dtype, device=self._device)
        self.rhs = wp.zeros(self.size, dtype=self.wp_dtype, device=self._device)
        self.slopes = wp.zeros((self.size, 3), dtype=wp.float64, device=self._device)
        self.flux = wp.zeros(self.n_faces, dtype=wp.float64, device=self._device)
        self.limited_faces = wp.zeros(self.n_faces, dtype=wp.int32, device=self._device)
        self.factors = wp.ones(self.size, dtype=wp.float64, device=self._device)
        self.timestep = wp.zeros(1, dtype=wp.float64, device=self._device)
        self.statistics = wp.zeros(11, dtype=wp.float64, device=self._device)
        self._cell_blocks = (self.size + _BUDGET_CHUNK - 1) // _BUDGET_CHUNK
        self._face_blocks = (self.n_faces + _BUDGET_CHUNK - 1) // _BUDGET_CHUNK
        self._statistic_rows = self._cell_blocks + self._face_blocks
        self._partials_a = wp.zeros(
            (self._statistic_rows, 11), dtype=wp.float64, device=self._device
        )
        self._partials_b = wp.zeros(
            (self._statistic_rows, 11), dtype=wp.float64, device=self._device
        )
        self.safety = 1.0 - 4.0 * float(np.finfo(self.dtype).eps)
        self.use_cuda_graphs = bool(use_cuda_graphs)
        self.graphs_enabled = self.use_cuda_graphs and bool(self._device.is_cuda)
        self._graphs: dict[str, Any] = {}
        self._krylov: WarpFGMRESWorkspace | None = None
        self._sample_indices_host: np.ndarray | None = None
        self._sample_indices = None
        self._sample_output = None
        self._has_trial = False

    def _upload(self, values: Any, dtype: Any) -> Any:
        host_dtype = np.int32 if dtype == wp.int32 else np.float64
        host = np.ascontiguousarray(np.asarray(values, dtype=host_dtype))
        return wp.array(host, dtype=dtype, device=self._device)

    def reset(self, initial: Any) -> None:
        """Upload a fresh accepted concentration and invalidate the pending trial.

        :param initial: Finite nonnegative scalar or three-dimensional grid-shaped array.
        """
        values = np.array(initial, dtype=self.dtype, copy=True)
        if values.ndim == 0:
            values = np.full(self.shape, values.item(), dtype=self.dtype)
        if values.shape != self.shape:
            raise ValueError(f"initial concentration must have shape {self.shape}.")
        active = np.asarray(self.problem.active, dtype=bool)
        flattened = np.ascontiguousarray(values.reshape(-1))
        if np.any(~np.isfinite(flattened[active])) or np.any(flattened[active] < 0.0):
            raise ValueError("initial concentration must be finite and nonnegative.")
        flattened[~active] = 0.0
        self.accepted.assign(flattened)
        wp.copy(self.candidate, self.accepted)
        self._has_trial = False

    def to_numpy(self) -> np.ndarray:
        """Explicitly download a copy of the current accepted concentration."""
        return np.array(self.accepted.numpy(), copy=True).reshape(self.shape)

    def sample(self, indices: Any) -> np.ndarray:
        """Explicitly download only the requested flat observation cells.

        :param indices: One-dimensional integer cell indices.
        """
        requested = np.asarray(indices)
        if requested.ndim != 1 or requested.dtype.kind not in "iu":
            raise ValueError("sample indices must be a one-dimensional integer array.")
        if np.any(requested < 0) or np.any(requested >= self.size):
            raise ValueError("sample cell index is outside the grid.")
        requested = np.asarray(requested, dtype=np.int32)
        if requested.size == 0:
            return np.empty(0, dtype=self.dtype)
        if self._sample_indices_host is None or not np.array_equal(
            requested, self._sample_indices_host
        ):
            self._sample_indices_host = requested.copy()
            self._sample_indices = self._upload(requested, wp.int32)
            self._sample_output = wp.empty(
                requested.size, dtype=self.wp_dtype, device=self._device
            )
        wp.launch(
            _sample,
            dim=requested.size,
            inputs=[self.accepted, self._sample_indices, self._sample_output],
            device=self._device,
        )
        return np.array(self._sample_output.numpy(), copy=True)

    def _launch_flux(self, concentration: Any, *, muscl: bool, affine: bool) -> None:
        if muscl:
            wp.launch(
                _slopes,
                dim=(self.size, 3),
                inputs=[
                    concentration,
                    self.active,
                    self.neighbours,
                    self.centres,
                    self.widths,
                    self.slopes,
                ],
                device=self._device,
            )
        wp.launch(
            _face_flux,
            dim=self.n_faces,
            inputs=[
                concentration,
                self.slopes,
                self.widths,
                self.left,
                self.right,
                self.axes,
                self.water_flow,
                self.inflow,
                self.indptr,
                self.indices,
                self.coefficients,
                self.offset,
                int(muscl),
                int(affine),
                self.flux,
            ],
            device=self._device,
        )

    def _launch_budget(
        self, concentration: Any, *, weight: float, limited: bool
    ) -> None:
        wp.launch(
            _cell_budget,
            dim=self._cell_blocks,
            inputs=[
                concentration,
                self.active,
                self.injection_mass,
                self.extraction,
                self.loading,
                self.factors,
                self.timestep,
                wp.float64(weight),
                int(limited),
                self.size,
                self._partials_a,
            ],
            device=self._device,
        )
        wp.launch(
            _boundary_budget,
            dim=self._face_blocks,
            inputs=[
                self.flux,
                self.left,
                self.right,
                self.timestep,
                wp.float64(weight),
                self.limited_faces,
                int(limited),
                self.n_faces,
                self._cell_blocks,
                self._partials_a,
            ],
            device=self._device,
        )

    def _launch_euler(self, source: Any, output: Any, *, muscl: bool) -> None:
        self._launch_flux(source, muscl=muscl, affine=True)
        wp.launch(
            _donor_factors,
            dim=self.size,
            inputs=[
                source,
                self.active,
                self.cell_faces,
                self.water,
                self.source,
                self.extraction,
                self.flux,
                self.timestep,
                wp.float64(self.safety),
                self.factors,
            ],
            device=self._device,
        )
        wp.launch(
            _scale_faces,
            dim=self.n_faces,
            inputs=[
                self.flux,
                self.left,
                self.right,
                self.active,
                self.factors,
                self.limited_faces,
            ],
            device=self._device,
        )
        self._launch_budget(source, weight=0.5, limited=True)
        wp.launch(
            _euler_update,
            dim=self.size,
            inputs=[
                source,
                self.active,
                self.cell_faces,
                self.water,
                self.source,
                self.extraction,
                self.factors,
                self.flux,
                self.timestep,
                output,
            ],
            device=self._device,
        )

    def _launch_state_statistics(self) -> None:
        wp.launch(
            _state_statistics,
            dim=self._cell_blocks,
            inputs=[
                self.accepted,
                self.candidate,
                self.active,
                self.water,
                self.size,
                self._partials_a,
            ],
            device=self._device,
        )
        source = self._partials_a
        destination = self._partials_b
        count = self._statistic_rows
        while count > 1:
            next_count = (count + _BUDGET_CHUNK - 1) // _BUDGET_CHUNK
            wp.launch(
                _reduce_statistics,
                dim=(next_count, 11),
                inputs=[source, count, destination],
                device=self._device,
            )
            source, destination = destination, source
            count = next_count
        wp.launch(
            _copy_statistics,
            dim=11,
            inputs=[source, self.statistics],
            device=self._device,
        )

    def _reset_statistics(self) -> None:
        wp.launch(
            _reset_statistics,
            dim=(self._statistic_rows, 11),
            inputs=[self._partials_a],
            device=self._device,
        )

    def _enqueue_ssprk2(self, advection: str) -> None:
        self._reset_statistics()
        self._launch_euler(self.accepted, self.stage_one, muscl=advection == "muscl")
        self._launch_euler(self.stage_one, self.stage_two, muscl=advection == "muscl")
        wp.launch(
            _blend,
            dim=self.size,
            inputs=[self.accepted, self.stage_two, self.candidate],
            device=self._device,
        )
        self._launch_state_statistics()

    def _explicit_trial(self, advection: str) -> None:
        if not self.graphs_enabled:
            self._enqueue_ssprk2(advection)
            return
        graph = self._graphs.get(advection)
        if graph is False:
            self._enqueue_ssprk2(advection)
            return
        if graph is None:
            # Compile kernels and prime allocations before capture. Only trial
            # buffers are written, so warm-up cannot advance accepted time.
            self._enqueue_ssprk2(advection)
            wp.synchronize_device(self._device)
            try:
                with wp.ScopedCapture(device=self._device) as capture:
                    self._enqueue_ssprk2(advection)
                graph = capture.graph
                self._graphs[advection] = graph
            except RuntimeError:
                # Preserve an ordinary-kernel execution path on CUDA runtimes
                # that do not support graph capture for this configuration.
                self._graphs[advection] = False
                self._enqueue_ssprk2(advection)
                return
        wp.capture_launch(graph)

    def _apply_implicit(self, values: Any, output: Any) -> None:
        self._launch_flux(values, muscl=False, affine=False)
        wp.launch(
            _implicit_action,
            dim=self.size,
            inputs=[
                values,
                self.active,
                self.cell_faces,
                self.water,
                self.extraction,
                self.flux,
                self.timestep,
                output,
            ],
            device=self._device,
        )

    def _apply_preconditioner(self, values: Any, output: Any) -> None:
        wp.launch(
            _precondition,
            dim=self.size,
            inputs=[
                values,
                self.active,
                self.water,
                self.diagonal,
                self.timestep,
                output,
            ],
            device=self._device,
        )

    def _implicit_trial(
        self,
        *,
        relative_tolerance: float,
        absolute_tolerance: float,
        maximum_iterations: int,
        restart: int,
    ) -> tuple[bool, int, float]:
        if self._krylov is None or self._krylov.restart != int(restart):
            self._krylov = WarpFGMRESWorkspace(
                size=self.size,
                dtype=self.dtype,
                active=self.active,
                device=self._device,
                restart=restart,
            )
        self._launch_flux(self.zero, muscl=False, affine=True)
        wp.launch(
            _implicit_rhs,
            dim=self.size,
            inputs=[
                self.accepted,
                self.active,
                self.cell_faces,
                self.water,
                self.source,
                self.flux,
                self.timestep,
                self.rhs,
            ],
            device=self._device,
        )
        result = self._krylov.solve(
            rhs=self.rhs,
            initial=self.accepted,
            apply_operator=self._apply_implicit,
            apply_preconditioner=self._apply_preconditioner,
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
            maximum_iterations=maximum_iterations,
        )
        wp.copy(self.candidate, self._krylov.solution)
        self._reset_statistics()
        self._launch_flux(self.candidate, muscl=False, affine=True)
        self._launch_budget(self.candidate, weight=1.0, limited=False)
        self._launch_state_statistics()
        return result.converged, result.iterations, result.residual

    def trial_step(
        self,
        dt: float,
        *,
        method: str,
        advection: str,
        relative_tolerance: float = 1.0e-10,
        absolute_tolerance: float = 1.0e-12,
        maximum_iterations: int = 300,
        restart: int = 30,
    ) -> dict[str, Any]:
        """Prepare a complete trial and diagnostics without changing accepted state.

        :param dt: Positive finite trial duration in seconds.
        :param method: ``ssprk2`` or ``backward_euler``.
        :param advection: ``upwind`` or ``muscl``; implicit uses upwind only.
        :param relative_tolerance: Relative initial-residual Krylov tolerance.
        :param absolute_tolerance: Absolute Krylov residual tolerance.
        :param maximum_iterations: Total maximum Krylov iterations.
        :param restart: Persistent FGMRES restart length.
        """
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive.")
        if method not in ("ssprk2", "backward_euler"):
            raise ValueError("method must be 'ssprk2' or 'backward_euler'.")
        if advection not in ("upwind", "muscl"):
            raise ValueError("advection must be 'upwind' or 'muscl'.")
        if method == "backward_euler" and advection != "upwind":
            raise ValueError("backward_euler supports upwind advection only.")
        self._has_trial = False
        self.timestep.assign(np.array([dt], dtype=np.float64))
        linear_converged = True
        linear_iterations = 0
        linear_residual = 0.0
        if method == "ssprk2":
            self._explicit_trial(advection)
        else:
            linear_converged, linear_iterations, linear_residual = self._implicit_trial(
                relative_tolerance=relative_tolerance,
                absolute_tolerance=absolute_tolerance,
                maximum_iterations=maximum_iterations,
                restart=restart,
            )
        # Eleven scalar diagnostics, never a full concentration field.
        statistics = self.statistics.numpy()
        self._has_trial = True
        finite = bool(statistics[0] == 0.0 and np.all(np.isfinite(statistics)))
        return {
            "finite": finite,
            "minimum": float(statistics[1]),
            "maximum": float(statistics[2]),
            "mass_before": float(statistics[3]),
            "mass_after": float(statistics[4]),
            "boundary_in": float(statistics[5]),
            "boundary_out": float(statistics[6]),
            "injection": float(statistics[7]),
            "extraction": float(statistics[8]),
            "loading": float(statistics[9]),
            "linear_converged": bool(linear_converged),
            "linear_iterations": int(linear_iterations),
            "linear_residual": float(linear_residual),
            "limited_faces": int(statistics[10]),
        }

    def accept(self) -> None:
        """Commit by copying into stable storage retained by captured graphs."""
        if not self._has_trial:
            raise RuntimeError("No trial concentration is available to accept.")
        wp.copy(self.accepted, self.candidate)
        self._has_trial = False
