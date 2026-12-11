# SPDX-License-Identifier: AGPL-3.0-only
"""Persistent Warp inventory transport with prescribed changing water storage.

This extends the shared-face and matrix-free machinery in ``warp_backend.py``
and ``warp_krylov.py``. Those components adapt FloodWarp at
5d1410dd4d3a2985ca587dcd7e5bcb051dcbaf6f (AGPL-3.0-only) and DarcyWarp at
9e7b6286a89c31ca140fb7ccb716d1df13c6ee71 (AGPL-3.0-or-later); see the repository
third-party notices. No shallow-water momentum or groundwater solve is included.

Accepted mass and water remain FP64 device arrays. Concentration is a derived
FP32 or FP64 field, including zero reported concentration in dry cells whose
residual solute inventory remains explicit. Preparing prescribed coefficients
is a host-to-device boundary; trials transfer only scalar diagnostics to the
host. Checkpoints use device copies and never download the accepted fields.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .warp_backend import (
    _BUDGET_CHUNK,
    WarpTransportBackend,
    _copy_statistics,
    _scale_faces,
    wp,
)
from .warp_krylov import WarpFGMRESWorkspace

_STATISTIC_COUNT = 15


@wp.kernel
def _mass_donor_factors(
    concentration: wp.array(dtype=Any),
    mass: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    faces: wp.array2d(dtype=wp.int32),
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
        outgoing = extraction[cell] * wp.float64(concentration[cell])
        for side in range(6):
            sign = wp.float64(1.0)
            if side % 2 == 0:
                sign = wp.float64(-1.0)
            outgoing += wp.max(sign * flux[faces[cell, side]], wp.float64(0.0))
        demand = timestep[0] * outgoing
        available = wp.max(mass[cell] + timestep[0] * source[cell], wp.float64(0.0))
        if demand > wp.float64(0.0) and available < demand:
            factor = safety * available / demand
    factors[cell] = factor


@wp.kernel
def _mass_euler_update(
    concentration: wp.array(dtype=Any),
    mass: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    faces: wp.array2d(dtype=wp.int32),
    source: wp.array(dtype=wp.float64),
    extraction: wp.array(dtype=wp.float64),
    factors: wp.array(dtype=wp.float64),
    flux: wp.array(dtype=wp.float64),
    timestep: wp.array(dtype=wp.float64),
    output: wp.array(dtype=wp.float64),
):
    cell = wp.tid()
    value = wp.float64(0.0)
    if active[cell] != 0:
        divergence = wp.float64(0.0)
        for axis in range(3):
            divergence += flux[faces[cell, 2 * axis + 1]] - flux[faces[cell, 2 * axis]]
        value = mass[cell] + timestep[0] * (
            source[cell]
            - extraction[cell] * wp.float64(concentration[cell]) * factors[cell]
            - divergence
        )
    output[cell] = value


@wp.kernel
def _concentration_from_mass(
    mass: wp.array(dtype=wp.float64),
    water: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    output: wp.array(dtype=Any),
):
    cell = wp.tid()
    value = wp.float64(0.0)
    if active[cell] != 0 and water[cell] > wp.float64(0.0):
        value = mass[cell] / water[cell]
    output[cell] = output.dtype(value)


@wp.kernel
def _mass_blend(
    accepted: wp.array(dtype=wp.float64),
    second_stage: wp.array(dtype=wp.float64),
    output: wp.array(dtype=wp.float64),
):
    cell = wp.tid()
    output[cell] = (
        wp.float64(0.5) * accepted[cell] + wp.float64(0.5) * second_stage[cell]
    )


@wp.kernel
def _transient_rhs(
    mass: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    retained_rows: wp.array(dtype=wp.int32),
    faces: wp.array2d(dtype=wp.int32),
    source: wp.array(dtype=wp.float64),
    affine_flux: wp.array(dtype=wp.float64),
    timestep: wp.array(dtype=wp.float64),
    rhs: wp.array(dtype=Any),
):
    cell = wp.tid()
    value = wp.float64(0.0)
    if active[cell] != 0 and retained_rows[cell] == 0:
        divergence = wp.float64(0.0)
        for axis in range(3):
            divergence += affine_flux[faces[cell, 2 * axis + 1]]
            divergence -= affine_flux[faces[cell, 2 * axis]]
        value = mass[cell] + timestep[0] * (source[cell] - divergence)
    rhs[cell] = rhs.dtype(value)


@wp.kernel
def _transient_action(
    concentration: wp.array(dtype=Any),
    active: wp.array(dtype=wp.int32),
    retained_rows: wp.array(dtype=wp.int32),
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
        auxiliary = wp.float64(concentration[cell])
        if retained_rows[cell] != 0:
            value = auxiliary
        else:
            divergence = wp.float64(0.0)
            for axis in range(3):
                divergence += linear_flux[faces[cell, 2 * axis + 1]]
                divergence -= linear_flux[faces[cell, 2 * axis]]
            value = water[cell] * auxiliary + timestep[0] * (
                divergence + extraction[cell] * auxiliary
            )
    output[cell] = output.dtype(value)


@wp.kernel
def _transient_precondition(
    values: wp.array(dtype=Any),
    active: wp.array(dtype=wp.int32),
    retained_rows: wp.array(dtype=wp.int32),
    water: wp.array(dtype=wp.float64),
    diagonal: wp.array(dtype=wp.float64),
    timestep: wp.array(dtype=wp.float64),
    output: wp.array(dtype=Any),
):
    cell = wp.tid()
    value = wp.float64(0.0)
    if active[cell] != 0:
        value = wp.float64(values[cell])
        if retained_rows[cell] == 0:
            shifted = water[cell] + timestep[0] * diagonal[cell]
            if wp.abs(shifted) > wp.float64(1.0e-300):
                value /= shifted
    output[cell] = output.dtype(value)


@wp.kernel
def _implicit_inventory(
    auxiliary: wp.array(dtype=Any),
    mass: wp.array(dtype=wp.float64),
    water: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    retained_rows: wp.array(dtype=wp.int32),
    faces: wp.array2d(dtype=wp.int32),
    source: wp.array(dtype=wp.float64),
    extraction: wp.array(dtype=wp.float64),
    flux: wp.array(dtype=wp.float64),
    timestep: wp.array(dtype=wp.float64),
    output: wp.array(dtype=wp.float64),
):
    cell = wp.tid()
    value = wp.float64(0.0)
    if active[cell] != 0:
        concentration = wp.float64(auxiliary[cell])
        value = water[cell] * concentration
        if retained_rows[cell] != 0:
            divergence = wp.float64(0.0)
            for axis in range(3):
                divergence += flux[faces[cell, 2 * axis + 1]]
                divergence -= flux[faces[cell, 2 * axis]]
            value = mass[cell] + timestep[0] * (
                source[cell] - extraction[cell] * concentration - divergence
            )
    output[cell] = value


@wp.kernel
def _reset_transient_statistics(partials: wp.array2d(dtype=wp.float64)):
    row, column = wp.tid()
    value = wp.float64(0.0)
    if column == 1 or column == 11:
        value = wp.float64(1.0e300)
    elif column == 2:
        value = wp.float64(-1.0e300)
    partials[row, column] = value


@wp.kernel
def _transient_statistics(
    concentration: wp.array(dtype=Any),
    auxiliary: wp.array(dtype=Any),
    check_auxiliary: int,
    mass_before: wp.array(dtype=wp.float64),
    mass_after: wp.array(dtype=wp.float64),
    water_before: wp.array(dtype=wp.float64),
    water_after: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    count: int,
    partials: wp.array2d(dtype=wp.float64),
):
    block = wp.tid()
    start = block * _BUDGET_CHUNK
    end = wp.min(start + _BUDGET_CHUNK, count)
    minimum = wp.float64(1.0e300)
    maximum = wp.float64(-1.0e300)
    minimum_mass = wp.float64(1.0e300)
    invalid = wp.float64(0.0)
    totals = wp.vec4d(wp.float64(0.0))
    compensation = wp.vec4d(wp.float64(0.0))
    dry_mass = wp.float64(0.0)
    dry_compensation = wp.float64(0.0)
    for cell in range(start, end):
        if active[cell] != 0:
            value = wp.float64(concentration[cell])
            if not wp.isfinite(value) or not wp.isfinite(mass_after[cell]):
                invalid += wp.float64(1.0)
            minimum = wp.min(minimum, value)
            maximum = wp.max(maximum, value)
            minimum_mass = wp.min(minimum_mass, mass_after[cell])
            if check_auxiliary != 0:
                auxiliary_value = wp.float64(auxiliary[cell])
                minimum = wp.min(minimum, auxiliary_value)
                if not wp.isfinite(auxiliary_value):
                    invalid += wp.float64(1.0)
            values = wp.vec4d(
                mass_before[cell],
                mass_after[cell],
                water_before[cell],
                water_after[cell],
            )
            adjusted = values - compensation
            updated = totals + adjusted
            compensation = (updated - totals) - adjusted
            totals = updated
            if water_after[cell] == wp.float64(0.0):
                dry_adjusted = mass_after[cell] - dry_compensation
                dry_updated = dry_mass + dry_adjusted
                dry_compensation = (dry_updated - dry_mass) - dry_adjusted
                dry_mass = dry_updated
    partials[block, 0] += invalid
    partials[block, 1] = minimum
    partials[block, 2] = maximum
    partials[block, 3] = totals[0]
    partials[block, 4] = totals[1]
    partials[block, 11] = minimum_mass
    partials[block, 12] = dry_mass
    partials[block, 13] = totals[2]
    partials[block, 14] = totals[3]


@wp.kernel
def _reduce_transient_statistics(
    source: wp.array2d(dtype=wp.float64),
    count: int,
    output: wp.array2d(dtype=wp.float64),
):
    block, column = wp.tid()
    start = block * _BUDGET_CHUNK
    end = wp.min(start + _BUDGET_CHUNK, count)
    total = wp.float64(0.0)
    compensation = wp.float64(0.0)
    if column == 1 or column == 11:
        total = wp.float64(1.0e300)
    elif column == 2:
        total = wp.float64(-1.0e300)
    for row in range(start, end):
        value = source[row, column]
        if column == 1 or column == 11:
            total = wp.min(total, value)
        elif column == 2:
            total = wp.max(total, value)
        else:
            adjusted = value - compensation
            updated = total + adjusted
            compensation = (updated - total) - adjusted
            total = updated
    output[block, column] = total


# Register both storage precisions before compiling or capturing this module.
for _storage_type in (wp.float32, wp.float64):
    _storage_array = wp.array(dtype=_storage_type)
    wp.overload(_mass_donor_factors, {"concentration": _storage_array})
    wp.overload(_mass_euler_update, {"concentration": _storage_array})
    wp.overload(_concentration_from_mass, {"output": _storage_array})
    wp.overload(_transient_rhs, {"rhs": _storage_array})
    wp.overload(
        _transient_action, {"concentration": _storage_array, "output": _storage_array}
    )
    wp.overload(
        _transient_precondition, {"values": _storage_array, "output": _storage_array}
    )
    wp.overload(_implicit_inventory, {"auxiliary": _storage_array})
    wp.overload(
        _transient_statistics,
        {"concentration": _storage_array, "auxiliary": _storage_array},
    )


class WarpTransientTransportBackend(WarpTransportBackend):
    """Keep accepted solute inventory and trial hydrology on one Warp device.

    :param problem: Initial prepared model, permitting dry active cells.
    :param device: Warp device identifier; ``cpu`` permits kernel verification.
    :param use_cuda_graphs: Capture fixed explicit stages on CUDA by default.
    """

    def __init__(
        self, problem: Any, device: str = "cpu", use_cuda_graphs: bool = True
    ) -> None:
        super().__init__(problem, device=device, use_cuda_graphs=use_cuda_graphs)
        self._active_host = np.asarray(problem.active, dtype=bool).copy()
        self._accepted_water_host = np.asarray(
            problem.water_volume, dtype=np.float64
        ).copy()
        self._candidate_water_host = self._accepted_water_host.copy()
        self.water_volume = self.water
        self.mass = wp.zeros(self.size, dtype=wp.float64, device=self._device)
        self.candidate_mass = wp.zeros(self.size, dtype=wp.float64, device=self._device)
        self.stage_one_mass = wp.zeros(self.size, dtype=wp.float64, device=self._device)
        self.stage_two_mass = wp.zeros(self.size, dtype=wp.float64, device=self._device)
        self.candidate_water = self._upload(self._accepted_water_host, wp.float64)
        self.retained_rows = wp.zeros(self.size, dtype=wp.int32, device=self._device)
        self.statistics = wp.zeros(
            _STATISTIC_COUNT, dtype=wp.float64, device=self._device
        )
        self._partials_a = wp.zeros(
            (self._statistic_rows, _STATISTIC_COUNT),
            dtype=wp.float64,
            device=self._device,
        )
        self._partials_b = wp.zeros(
            (self._statistic_rows, _STATISTIC_COUNT),
            dtype=wp.float64,
            device=self._device,
        )
        self._stage_names = (
            "injection_mass",
            "extraction",
            "loading",
            "source",
            "water_flow",
            "inflow",
            "indptr",
            "indices",
            "coefficients",
            "offset",
            "diagonal",
        )
        self._start_arrays = {name: getattr(self, name) for name in self._stage_names}
        self._end_arrays = {
            name: wp.clone(self._start_arrays[name]) for name in self._stage_names
        }
        structure = (
            problem.dispersion_indptr.copy(),
            problem.dispersion_indices.copy(),
        )
        self._start_structure = structure
        self._end_structure = (structure[0].copy(), structure[1].copy())
        self._start_problem = problem
        self._end_problem = problem
        self._prepared = False
        self._changes_dry_status = False

    def reset(self, initial: Any, retained_mass: Any = 0.0) -> None:
        """Set a fresh accepted inventory at the currently accepted water volume.

        :param initial: Nonnegative initial concentration, scalar or grid-shaped.
        :param retained_mass: Nonnegative mass in initially dry active cells only.
        """
        values = np.asarray(initial, dtype=self.dtype)
        if values.ndim == 0:
            values = np.full(self.shape, values.item(), dtype=self.dtype)
        if values.shape != self.shape:
            raise ValueError(f"initial concentration must have shape {self.shape}.")
        concentration = np.array(values.reshape(-1), copy=True)
        if np.any(~np.isfinite(concentration[self._active_host])) or np.any(
            concentration[self._active_host] < 0.0
        ):
            raise ValueError("initial concentration must be finite and nonnegative.")
        concentration[~self._active_host] = 0.0
        retained = np.asarray(retained_mass, dtype=np.float64)
        if retained.ndim == 0:
            retained = np.full(self.shape, retained.item(), dtype=np.float64)
        if retained.shape != self.shape:
            raise ValueError(f"retained_mass must have shape {self.shape}.")
        retained = np.ascontiguousarray(retained.reshape(-1))
        if np.any(~np.isfinite(retained)) or np.any(retained < 0.0):
            raise ValueError("retained_mass must be finite and nonnegative.")
        permitted = self._active_host & (self._accepted_water_host == 0.0)
        if np.any(retained[~permitted] != 0.0):
            raise ValueError(
                "retained_mass is allowed only in active, initially dry cells."
            )
        mass = self._accepted_water_host * concentration.astype(np.float64) + retained
        concentration[self._accepted_water_host == 0.0] = 0.0
        self.accepted.assign(concentration)
        self.mass.assign(mass)
        wp.copy(self.candidate, self.accepted)
        wp.copy(self.candidate_mass, self.mass)
        wp.copy(self.candidate_water, self.water)
        self._candidate_water_host[:] = self._accepted_water_host
        self._has_trial = False
        self._prepared = False

    def _stage_values(self, problem: Any) -> dict[str, np.ndarray]:
        injected = problem.injection_rate * problem.injection_concentration
        return {
            "injection_mass": injected,
            "extraction": problem.extraction_rate,
            "loading": problem.mass_loading_rate,
            "source": injected + problem.mass_loading_rate,
            "water_flow": problem.face_flow,
            "inflow": problem.inflow,
            "indptr": problem.dispersion_indptr,
            "indices": problem.dispersion_indices,
            "coefficients": problem.dispersion_data,
            "offset": problem.dispersion_offset,
            "diagonal": problem.linear_diagonal,
        }

    def _update_stage(
        self,
        arrays: dict[str, Any],
        problem: Any,
        structure: tuple[np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        if not np.array_equal(
            structure[0], problem.dispersion_indptr
        ) or not np.array_equal(structure[1], problem.dispersion_indices):
            # Release captured graphs before any referenced allocation can go away.
            self._graphs.clear()
        for name, values in self._stage_values(problem).items():
            integer = name in ("indptr", "indices")
            host = np.ascontiguousarray(
                values, dtype=np.int32 if integer else np.float64
            )
            if tuple(arrays[name].shape) != host.shape:
                self._graphs.clear()
                arrays[name] = self._upload(host, wp.int32 if integer else wp.float64)
            else:
                arrays[name].assign(host)
        return (problem.dispersion_indptr.copy(), problem.dispersion_indices.copy())

    def _bind_stage(self, arrays: dict[str, Any]) -> None:
        for name in self._stage_names:
            setattr(self, name, arrays[name])

    def _validate_geometry(self, problem: Any) -> None:
        if tuple(problem.shape) != self.shape or int(problem.n_faces) != self.n_faces:
            raise ValueError("Transient preparation cannot change grid shape.")
        if np.dtype(problem.storage_dtype) != self.dtype:
            raise ValueError(
                "Transient preparation cannot change concentration precision."
            )
        for name in ("active", "centres", "cell_widths", "neighbours", "cell_faces"):
            if not np.array_equal(getattr(problem, name), getattr(self.problem, name)):
                raise ValueError(
                    "Transient preparation cannot change grid geometry or mask."
                )

    def prepare_step(self, start_problem: Any, end_problem: Any) -> None:
        """Upload trial hydrology without changing accepted water or solute.

        :param start_problem: Prepared physical water and coefficients at step start.
        :param end_problem: Prepared physical water and coefficients at step end.
        """
        self._validate_geometry(start_problem)
        self._validate_geometry(end_problem)
        if not np.array_equal(start_problem.water_volume, self._accepted_water_host):
            raise ValueError(
                "Trial start water differs from the accepted water volume."
            )
        self._has_trial = False
        self._prepared = False
        self._start_structure = self._update_stage(
            self._start_arrays, start_problem, self._start_structure
        )
        self._end_structure = self._update_stage(
            self._end_arrays, end_problem, self._end_structure
        )
        self._candidate_water_host[:] = end_problem.water_volume
        self.candidate_water.assign(self._candidate_water_host)
        retained = (
            self._active_host
            & (self._candidate_water_host == 0.0)
            & (end_problem.linear_diagonal == 0.0)
        )
        self.retained_rows.assign(retained.astype(np.int32))
        self._changes_dry_status = bool(
            np.any(
                self._active_host
                & (
                    (self._accepted_water_host == 0.0)
                    != (self._candidate_water_host == 0.0)
                )
            )
        )
        self._start_problem = start_problem
        self._end_problem = end_problem
        self._bind_stage(self._end_arrays)
        self._prepared = True

    def checkpoint(self) -> dict[str, Any]:
        """Copy accepted device arrays for an external interval transaction."""
        return {
            "owner": self,
            "concentration": wp.clone(self.accepted),
            "water_volume": wp.clone(self.water),
            "solute_mass": wp.clone(self.mass),
            "water_host": self._accepted_water_host.copy(),
        }

    def restore(self, checkpoint: dict[str, Any]) -> None:
        """Restore accepted state in place and invalidate any prepared trial.

        :param checkpoint: Opaque checkpoint returned by this backend instance.
        """
        if checkpoint.get("owner") is not self:
            raise ValueError("Checkpoint belongs to a different transient backend.")
        wp.copy(self.accepted, checkpoint["concentration"])
        wp.copy(self.water, checkpoint["water_volume"])
        wp.copy(self.mass, checkpoint["solute_mass"])
        self._accepted_water_host[:] = checkpoint["water_host"]
        self._prepared = False
        self._has_trial = False

    def snapshot(self) -> dict[str, np.ndarray]:
        """Explicitly download accepted concentration, water and wet/dry mass."""
        water = np.array(self.water.numpy(), copy=True).reshape(self.shape)
        mass = np.array(self.mass.numpy(), copy=True).reshape(self.shape)
        return {
            "concentration": self.to_numpy(),
            "water_volume": water,
            "solute_mass": mass,
            "retained_mass": np.where(water == 0.0, mass, 0.0),
        }

    def accept(self) -> None:
        """Commit mass, water and concentration into stable device allocations."""
        if not self._has_trial:
            raise RuntimeError("No transient trial is pending acceptance.")
        wp.copy(self.accepted, self.candidate)
        wp.copy(self.mass, self.candidate_mass)
        wp.copy(self.water, self.candidate_water)
        self._accepted_water_host[:] = self._candidate_water_host
        self._has_trial = False
        self._prepared = False

    def _derive_concentration(self, mass: Any, output: Any) -> None:
        wp.launch(
            _concentration_from_mass,
            dim=self.size,
            inputs=[mass, self.candidate_water, self.active, output],
            device=self._device,
        )

    def _reset_statistics(self) -> None:
        wp.launch(
            _reset_transient_statistics,
            dim=(self._statistic_rows, _STATISTIC_COUNT),
            inputs=[self._partials_a],
            device=self._device,
        )

    def _launch_state_statistics(self, auxiliary: Any = None) -> None:
        wp.launch(
            _transient_statistics,
            dim=self._cell_blocks,
            inputs=[
                self.candidate,
                self.candidate if auxiliary is None else auxiliary,
                int(auxiliary is not None),
                self.mass,
                self.candidate_mass,
                self.water,
                self.candidate_water,
                self.active,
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
                _reduce_transient_statistics,
                dim=(next_count, _STATISTIC_COUNT),
                inputs=[source, count, destination],
                device=self._device,
            )
            source, destination = destination, source
            count = next_count
        wp.launch(
            _copy_statistics,
            dim=_STATISTIC_COUNT,
            inputs=[source, self.statistics],
            device=self._device,
        )

    def _launch_mass_euler(
        self, concentration: Any, mass: Any, output: Any, *, muscl: bool
    ) -> None:
        self._launch_flux(concentration, muscl=muscl, affine=True)
        wp.launch(
            _mass_donor_factors,
            dim=self.size,
            inputs=[
                concentration,
                mass,
                self.active,
                self.cell_faces,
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
        self._launch_budget(concentration, weight=0.5, limited=True)
        wp.launch(
            _mass_euler_update,
            dim=self.size,
            inputs=[
                concentration,
                mass,
                self.active,
                self.cell_faces,
                self.source,
                self.extraction,
                self.factors,
                self.flux,
                self.timestep,
                output,
            ],
            device=self._device,
        )

    def _enqueue_ssprk2(self, advection: str) -> None:
        self._reset_statistics()
        self._bind_stage(self._start_arrays)
        self._launch_mass_euler(
            self.accepted, self.mass, self.stage_one_mass, muscl=advection == "muscl"
        )
        self._derive_concentration(self.stage_one_mass, self.stage_one)
        self._bind_stage(self._end_arrays)
        self._launch_mass_euler(
            self.stage_one,
            self.stage_one_mass,
            self.stage_two_mass,
            muscl=advection == "muscl",
        )
        wp.launch(
            _mass_blend,
            dim=self.size,
            inputs=[self.mass, self.stage_two_mass, self.candidate_mass],
            device=self._device,
        )
        self._derive_concentration(self.candidate_mass, self.candidate)
        self._launch_state_statistics()

    def _apply_implicit(self, values: Any, output: Any) -> None:
        self._launch_flux(values, muscl=False, affine=False)
        wp.launch(
            _transient_action,
            dim=self.size,
            inputs=[
                values,
                self.active,
                self.retained_rows,
                self.cell_faces,
                self.candidate_water,
                self.extraction,
                self.flux,
                self.timestep,
                output,
            ],
            device=self._device,
        )

    def _apply_preconditioner(self, values: Any, output: Any) -> None:
        wp.launch(
            _transient_precondition,
            dim=self.size,
            inputs=[
                values,
                self.active,
                self.retained_rows,
                self.candidate_water,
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
        self._bind_stage(self._end_arrays)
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
            _transient_rhs,
            dim=self.size,
            inputs=[
                self.mass,
                self.active,
                self.retained_rows,
                self.cell_faces,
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
        auxiliary = self._krylov.solution
        self._reset_statistics()
        self._launch_flux(auxiliary, muscl=False, affine=True)
        self._launch_budget(auxiliary, weight=1.0, limited=False)
        wp.launch(
            _implicit_inventory,
            dim=self.size,
            inputs=[
                auxiliary,
                self.mass,
                self.candidate_water,
                self.active,
                self.retained_rows,
                self.cell_faces,
                self.source,
                self.extraction,
                self.flux,
                self.timestep,
                self.candidate_mass,
            ],
            device=self._device,
        )
        self._derive_concentration(self.candidate_mass, self.candidate)
        self._launch_state_statistics(auxiliary)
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
        """Integrate a trial inventory without changing the accepted state.

        :param dt: Positive finite duration in seconds.
        :param method: ``ssprk2`` or ``backward_euler``.
        :param advection: ``upwind`` or ``muscl``; implicit stepping requires upwind.
        :param relative_tolerance: Relative initial-residual FGMRES tolerance.
        :param absolute_tolerance: Absolute true-residual FGMRES tolerance.
        :param maximum_iterations: Maximum total Krylov iterations.
        :param restart: Persistent Krylov restart length.
        """
        if not self._prepared:
            raise RuntimeError("prepare_step must precede a transient trial.")
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive.")
        if method not in ("ssprk2", "backward_euler"):
            raise ValueError("method must be 'ssprk2' or 'backward_euler'.")
        if advection not in ("upwind", "muscl"):
            raise ValueError("advection must be 'upwind' or 'muscl'.")
        if method == "backward_euler" and advection != "upwind":
            raise ValueError("backward_euler supports upwind advection only.")
        if method == "ssprk2" and self._changes_dry_status:
            raise ValueError("Wet/dry transitions require the implicit event step.")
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
            "limited_faces": int(statistics[10]),
            "minimum_mass": float(statistics[11]),
            "dry_mass_after": float(statistics[12]),
            "water_before": float(statistics[13]),
            "water_after": float(statistics[14]),
            "linear_converged": bool(linear_converged),
            "linear_iterations": int(linear_iterations),
            "linear_residual": float(linear_residual),
        }
