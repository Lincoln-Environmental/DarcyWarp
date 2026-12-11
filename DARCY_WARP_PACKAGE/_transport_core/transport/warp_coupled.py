# SPDX-License-Identifier: AGPL-3.0-only
"""Persistent Warp solve for a shared conservative transport operator.

The device Krylov workspace and deterministic reductions reuse the transport
components adapted from DarcyWarp and FloodWarp; see ``THIRD_PARTY_NOTICES.md``.
Hydraulic receipt assembly is an explicit host preparation boundary. Accepted
solute and water inventories stay in FP64 device buffers, and a trial downloads
only scalar diagnostics unless particular exchange fluxes are requested.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .warp_backend import (
    _BUDGET_CHUNK,
    _boundary_budget,
    _cell_budget,
    _copy_statistics,
    _sample,
    wp,
)
from .warp_krylov import WarpFGMRESWorkspace
from .warp_transient import (
    _concentration_from_mass,
    _reduce_transient_statistics,
    _reset_transient_statistics,
    _transient_statistics,
)

_STATISTIC_COUNT = 17


@wp.kernel
def _csr_action(
    values: wp.array(dtype=Any),
    indptr: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
    coefficients: wp.array(dtype=wp.float64),
    output: wp.array(dtype=Any),
):
    row = wp.tid()
    total = wp.float64(0.0)
    correction = wp.float64(0.0)
    for entry in range(indptr[row], indptr[row + 1]):
        value = coefficients[entry] * wp.float64(values[indices[entry]])
        adjusted = value - correction
        updated = total + adjusted
        correction = (updated - total) - adjusted
        total = updated
    output[row] = output.dtype(total)


@wp.kernel
def _diagonal_precondition(
    values: wp.array(dtype=Any),
    diagonal: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    output: wp.array(dtype=Any),
):
    row = wp.tid()
    value = wp.float64(0.0)
    if active[row] != 0:
        value = wp.float64(values[row])
        if wp.abs(diagonal[row]) > wp.float64(1.0e-300):
            value /= diagonal[row]
    output[row] = output.dtype(value)


@wp.kernel
def _coupled_rhs(
    mass: wp.array(dtype=wp.float64),
    source: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    reservoir: wp.array(dtype=wp.int32),
    indptr: wp.array(dtype=wp.int32),
    faces: wp.array(dtype=wp.int32),
    signs: wp.array(dtype=wp.float64),
    affine_flux: wp.array(dtype=wp.float64),
    output: wp.array(dtype=Any),
):
    cell = wp.tid()
    value = wp.float64(0.0)
    if active[cell] != 0 and reservoir[cell] == 0:
        divergence = wp.float64(0.0)
        correction = wp.float64(0.0)
        for entry in range(indptr[cell], indptr[cell + 1]):
            adjusted = signs[entry] * affine_flux[faces[entry]] - correction
            updated = divergence + adjusted
            correction = (updated - divergence) - adjusted
            divergence = updated
        value = mass[cell] + source[cell] - divergence
    output[cell] = output.dtype(value)


@wp.kernel
def _integrated_face_flux(
    concentration: wp.array(dtype=Any),
    indptr: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
    coefficients: wp.array(dtype=wp.float64),
    affine: wp.array(dtype=wp.float64),
    output: wp.array(dtype=wp.float64),
):
    face = wp.tid()
    total = affine[face]
    correction = wp.float64(0.0)
    for entry in range(indptr[face], indptr[face + 1]):
        value = coefficients[entry] * wp.float64(concentration[indices[entry]])
        adjusted = value - correction
        updated = total + adjusted
        correction = (updated - total) - adjusted
        total = updated
    output[face] = total


@wp.kernel
def _coupled_inventory(
    concentration: wp.array(dtype=Any),
    previous_mass: wp.array(dtype=wp.float64),
    water: wp.array(dtype=wp.float64),
    source: wp.array(dtype=wp.float64),
    extraction: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    reservoir: wp.array(dtype=wp.int32),
    indptr: wp.array(dtype=wp.int32),
    faces: wp.array(dtype=wp.int32),
    signs: wp.array(dtype=wp.float64),
    flux: wp.array(dtype=wp.float64),
    output: wp.array(dtype=wp.float64),
):
    cell = wp.tid()
    value = wp.float64(0.0)
    if active[cell] != 0:
        auxiliary = wp.float64(concentration[cell])
        value = water[cell] * auxiliary
        if reservoir[cell] != 0:
            divergence = wp.float64(0.0)
            correction = wp.float64(0.0)
            for entry in range(indptr[cell], indptr[cell + 1]):
                adjusted = signs[entry] * flux[faces[entry]] - correction
                updated = divergence + adjusted
                correction = (updated - divergence) - adjusted
                divergence = updated
            value = (
                previous_mass[cell]
                + source[cell]
                - extraction[cell] * auxiliary
                - divergence
            )
    output[cell] = value


@wp.kernel
def _exchange_statistics(
    flux: wp.array(dtype=wp.float64),
    faces: wp.array(dtype=wp.int32),
    signs: wp.array(dtype=wp.float64),
    count: int,
    row_offset: int,
    partials: wp.array2d(dtype=wp.float64),
):
    block = wp.tid()
    start = block * _BUDGET_CHUNK
    end = wp.min(start + _BUDGET_CHUNK, count)
    totals = wp.vec2d(wp.float64(0.0))
    correction = wp.vec2d(wp.float64(0.0))
    for entry in range(start, end):
        signed_mass = flux[faces[entry]] * signs[entry]
        values = wp.vec2d(
            wp.max(signed_mass, wp.float64(0.0)),
            wp.max(-signed_mass, wp.float64(0.0)),
        )
        adjusted = values - correction
        updated = totals + adjusted
        correction = (updated - totals) - adjusted
        totals = updated
    partials[row_offset + block, 15] = totals[0]
    partials[row_offset + block, 16] = totals[1]


for _storage_type in (wp.float32, wp.float64):
    _storage_array = wp.array(dtype=_storage_type)
    wp.overload(_csr_action, {"values": _storage_array, "output": _storage_array})
    wp.overload(
        _diagonal_precondition, {"values": _storage_array, "output": _storage_array}
    )
    wp.overload(_coupled_rhs, {"output": _storage_array})
    wp.overload(_integrated_face_flux, {"concentration": _storage_array})
    wp.overload(_coupled_inventory, {"concentration": _storage_array})


class WarpCoupledBackend:
    """Solve an assembled domain-and-exchange system in persistent device storage.

    :param size: Total flattened cell count across the named domains.
    :param active: Fixed flattened geometric active mask.
    :param precision_policy: Concentration precision with FP64 mass reductions.
    :param device: Warp execution device.
    :param use_cuda_graphs: Capture eligible CSR matrix-vector actions on CUDA.
    """

    def __init__(
        self,
        size: int,
        active: Any,
        precision_policy: Any,
        device: str = "cpu",
        use_cuda_graphs: bool = True,
    ) -> None:
        self.size = int(size)
        self.dtype = np.dtype(precision_policy.storage_dtype)
        if precision_policy.reduction_dtype != np.dtype(np.float64):
            raise ValueError("Coupled transport requires FP64 reductions.")
        self._active_host = np.ascontiguousarray(active, dtype=bool).reshape(-1)
        if (
            self.size < 1
            or self._active_host.shape != (self.size,)
            or not np.any(self._active_host)
        ):
            raise ValueError(
                "Require a nonempty active mask matching the coupled size."
            )
        self._device = wp.get_device(device)
        self._storage_type = (
            wp.float32 if self.dtype == np.dtype(np.float32) else wp.float64
        )
        self.active = wp.array(
            self._active_host.astype(np.int32), dtype=wp.int32, device=self._device
        )
        self.accepted = wp.zeros(
            self.size, dtype=self._storage_type, device=self._device
        )
        self.candidate = wp.zeros_like(self.accepted)
        self.rhs = wp.zeros_like(self.accepted)
        self.mass = wp.zeros(self.size, dtype=wp.float64, device=self._device)
        self.water = wp.zeros_like(self.mass)
        self.candidate_mass = wp.zeros_like(self.mass)
        self.candidate_water = wp.zeros_like(self.mass)
        self.statistics = wp.zeros(
            _STATISTIC_COUNT, dtype=wp.float64, device=self._device
        )
        self._unit_time = wp.array(np.ones(1), dtype=wp.float64, device=self._device)
        self._arrays: dict[str, Any] = {}
        self._operator_graphs: dict[tuple[int, int], Any] = {}
        self.use_cuda_graphs = bool(use_cuda_graphs)
        self.graphs_enabled = self.use_cuda_graphs and bool(self._device.is_cuda)
        self._krylov = None
        self._has_trial = False
        self._statistic_rows = 0
        self._cell_blocks = (self.size + _BUDGET_CHUNK - 1) // _BUDGET_CHUNK
        self._face_blocks = 0
        self._exchange_blocks = 0
        self._face_count = 0
        self._exchange_count = 0
        self.flux = None
        self._partials_a = None
        self._partials_b = None

    def _assign(self, name: str, values: Any, *, integer: bool = False) -> None:
        host = np.ascontiguousarray(values, dtype=np.int32 if integer else np.float64)
        array = self._arrays.get(name)
        if array is None or tuple(array.shape) != host.shape:
            self._operator_graphs.clear()
            self._arrays[name] = wp.array(
                host, dtype=wp.int32 if integer else wp.float64, device=self._device
            )
        else:
            array.assign(host)

    def _prepare(self, step: Any) -> None:
        if step.size != self.size or not np.array_equal(step.active, self._active_host):
            raise ValueError(
                "A coupled trial cannot change its geometry or active mask."
            )
        self._has_trial = False
        integer_names = {
            "matrix_indptr",
            "matrix_indices",
            "face_indptr",
            "face_indices",
            "divergence_indptr",
            "divergence_faces",
            "left",
            "right",
            "exchange_faces",
            "reservoir",
        }
        for name in (
            "source_mass",
            "extraction_volume",
            "injection_mass",
            "loading_mass",
            "matrix_indptr",
            "matrix_indices",
            "matrix_data",
            "diagonal",
            "reservoir",
            "face_indptr",
            "face_indices",
            "face_data",
            "face_offset",
            "left",
            "right",
            "divergence_indptr",
            "divergence_faces",
            "divergence_signs",
            "exchange_faces",
            "exchange_signs",
        ):
            self._assign(name, getattr(step, name), integer=name in integer_names)
        self.candidate_water.assign(
            np.ascontiguousarray(step.water_end, dtype=np.float64)
        )
        face_count = len(step.left)
        if self.flux is None or self._face_count != face_count:
            self._operator_graphs.clear()
            self.flux = wp.zeros(face_count, dtype=wp.float64, device=self._device)
        self._face_count = face_count
        self._exchange_count = len(step.exchange_faces)
        self._face_blocks = (face_count + _BUDGET_CHUNK - 1) // _BUDGET_CHUNK
        self._exchange_blocks = (
            self._exchange_count + _BUDGET_CHUNK - 1
        ) // _BUDGET_CHUNK
        rows = self._cell_blocks + self._face_blocks + self._exchange_blocks
        if rows != self._statistic_rows:
            self._partials_a = wp.zeros(
                (rows, _STATISTIC_COUNT), dtype=wp.float64, device=self._device
            )
            self._partials_b = wp.zeros_like(self._partials_a)
            self._statistic_rows = rows

    def reset(self, concentration: Any, water: Any, mass: Any) -> None:
        """Set accepted fields without reconstructing authoritative mass from C.

        :param concentration: Flattened initial concentration in storage precision.
        :param water: Flattened physical water inventory in FP64.
        :param mass: Flattened authoritative wet-plus-retained solute mass in FP64.
        """
        values = (
            np.ascontiguousarray(concentration, dtype=self.dtype).reshape(-1),
            np.ascontiguousarray(water, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(mass, dtype=np.float64).reshape(-1),
        )
        for field in values:
            if (
                field.shape != (self.size,)
                or np.any(~np.isfinite(field))
                or np.any(field < 0.0)
            ):
                raise ValueError(
                    "Accepted fields must have the coupled size and be finite/nonnegative."
                )
            if np.any(field[~self._active_host] != 0.0):
                raise ValueError(
                    "Inactive cells must have zero physical inventory and concentration."
                )
        self.accepted.assign(values[0])
        self.water.assign(values[1])
        self.mass.assign(values[2])
        wp.copy(self.candidate, self.accepted)
        wp.copy(self.candidate_water, self.water)
        wp.copy(self.candidate_mass, self.mass)
        self._has_trial = False

    def _launch_operator(self, values: Any, output: Any) -> None:
        wp.launch(
            _csr_action,
            dim=self.size,
            inputs=[
                values,
                self._arrays["matrix_indptr"],
                self._arrays["matrix_indices"],
                self._arrays["matrix_data"],
                output,
            ],
            device=self._device,
        )

    def _apply_operator(self, values: Any, output: Any) -> None:
        if not self.graphs_enabled:
            self._launch_operator(values, output)
            return
        key = (values.ptr, output.ptr)
        graph = self._operator_graphs.get(key)
        if graph is False:
            self._launch_operator(values, output)
            return
        if graph is None:
            self._launch_operator(values, output)
            wp.synchronize_device(self._device)
            try:
                with wp.ScopedCapture(device=self._device) as capture:
                    self._launch_operator(values, output)
                graph = capture.graph
                self._operator_graphs[key] = graph
            except RuntimeError:
                self._operator_graphs[key] = False
                self._launch_operator(values, output)
                return
        wp.capture_launch(graph)

    def _apply_preconditioner(self, values: Any, output: Any) -> None:
        wp.launch(
            _diagonal_precondition,
            dim=self.size,
            inputs=[values, self._arrays["diagonal"], self.active, output],
            device=self._device,
        )

    def _collect_statistics(self, auxiliary: Any) -> np.ndarray:
        arrays = self._arrays
        wp.launch(
            _reset_transient_statistics,
            dim=(self._statistic_rows, _STATISTIC_COUNT),
            inputs=[self._partials_a],
            device=self._device,
        )
        wp.launch(
            _cell_budget,
            dim=self._cell_blocks,
            inputs=[
                auxiliary,
                self.active,
                arrays["injection_mass"],
                arrays["extraction_volume"],
                arrays["loading_mass"],
                self.water,
                self._unit_time,
                wp.float64(1.0),
                0,
                self.size,
                self._partials_a,
            ],
            device=self._device,
        )
        if self._face_blocks:
            wp.launch(
                _boundary_budget,
                dim=self._face_blocks,
                inputs=[
                    self.flux,
                    arrays["left"],
                    arrays["right"],
                    self._unit_time,
                    wp.float64(1.0),
                    arrays["left"],
                    0,
                    self._face_count,
                    self._cell_blocks,
                    self._partials_a,
                ],
                device=self._device,
            )
        if self._exchange_blocks:
            wp.launch(
                _exchange_statistics,
                dim=self._exchange_blocks,
                inputs=[
                    self.flux,
                    arrays["exchange_faces"],
                    arrays["exchange_signs"],
                    self._exchange_count,
                    self._cell_blocks + self._face_blocks,
                    self._partials_a,
                ],
                device=self._device,
            )
        wp.launch(
            _transient_statistics,
            dim=self._cell_blocks,
            inputs=[
                self.candidate,
                auxiliary,
                1,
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
        return self.statistics.numpy()

    def trial(self, step: Any, linear_options: dict[str, Any]) -> dict[str, Any]:
        """Solve and diagnose a joint candidate without mutating accepted state.

        :param step: Prepared integrated local-and-exchange CSR operator.
        :param linear_options: Relative/absolute tolerances, iteration limit and restart.
        """
        self._prepare(step)
        restart = int(linear_options["restart"])
        if self._krylov is None or self._krylov.restart != restart:
            self._operator_graphs.clear()
            self._krylov = WarpFGMRESWorkspace(
                size=self.size,
                dtype=self.dtype,
                active=self.active,
                device=self._device,
                restart=restart,
            )
        arrays = self._arrays
        wp.launch(
            _coupled_rhs,
            dim=self.size,
            inputs=[
                self.mass,
                arrays["source_mass"],
                self.active,
                arrays["reservoir"],
                arrays["divergence_indptr"],
                arrays["divergence_faces"],
                arrays["divergence_signs"],
                arrays["face_offset"],
                self.rhs,
            ],
            device=self._device,
        )
        solved = self._krylov.solve(
            rhs=self.rhs,
            initial=self.accepted,
            apply_operator=self._apply_operator,
            apply_preconditioner=self._apply_preconditioner,
            relative_tolerance=linear_options["relative_tolerance"],
            absolute_tolerance=linear_options["absolute_tolerance"],
            maximum_iterations=linear_options["maximum_iterations"],
        )
        auxiliary = self._krylov.solution
        if self._face_count:
            wp.launch(
                _integrated_face_flux,
                dim=self._face_count,
                inputs=[
                    auxiliary,
                    arrays["face_indptr"],
                    arrays["face_indices"],
                    arrays["face_data"],
                    arrays["face_offset"],
                    self.flux,
                ],
                device=self._device,
            )
        wp.launch(
            _coupled_inventory,
            dim=self.size,
            inputs=[
                auxiliary,
                self.mass,
                self.candidate_water,
                arrays["source_mass"],
                arrays["extraction_volume"],
                self.active,
                arrays["reservoir"],
                arrays["divergence_indptr"],
                arrays["divergence_faces"],
                arrays["divergence_signs"],
                self.flux,
                self.candidate_mass,
            ],
            device=self._device,
        )
        wp.launch(
            _concentration_from_mass,
            dim=self.size,
            inputs=[
                self.candidate_mass,
                self.candidate_water,
                self.active,
                self.candidate,
            ],
            device=self._device,
        )
        statistics = self._collect_statistics(auxiliary)
        self._has_trial = True
        return dict(
            finite=bool(statistics[0] == 0.0 and np.all(np.isfinite(statistics))),
            minimum=float(statistics[1]),
            maximum=float(statistics[2]),
            mass_before=float(statistics[3]),
            mass_after=float(statistics[4]),
            boundary_in=float(statistics[5]),
            boundary_out=float(statistics[6]),
            injection=float(statistics[7]),
            extraction=float(statistics[8]),
            loading=float(statistics[9]),
            minimum_mass=float(statistics[11]),
            exchange_forward=float(statistics[15]),
            exchange_reverse=float(statistics[16]),
            linear_converged=bool(solved.converged),
            linear_iterations=int(solved.iterations),
            linear_residual=float(solved.residual),
        )

    def accept(self) -> None:
        """Commit a checked candidate in place, preserving device pointers."""
        if not self._has_trial:
            raise RuntimeError("No coupled trial is pending acceptance.")
        wp.copy(self.accepted, self.candidate)
        wp.copy(self.water, self.candidate_water)
        wp.copy(self.mass, self.candidate_mass)
        self._has_trial = False

    def checkpoint(self) -> dict[str, Any]:
        """Copy accepted device state without a full host field download."""
        return dict(
            owner=self,
            concentration=wp.clone(self.accepted),
            water_volume=wp.clone(self.water),
            solute_mass=wp.clone(self.mass),
        )

    def restore(self, checkpoint: dict[str, Any]) -> None:
        """Restore this backend's accepted buffers and discard any trial.

        :param checkpoint: Opaque checkpoint from this backend instance.
        """
        if checkpoint.get("owner") is not self:
            raise ValueError("Checkpoint belongs to a different coupled backend.")
        wp.copy(self.accepted, checkpoint["concentration"])
        wp.copy(self.water, checkpoint["water_volume"])
        wp.copy(self.mass, checkpoint["solute_mass"])
        self._has_trial = False

    def snapshot(self) -> dict[str, np.ndarray]:
        """Explicitly download accepted flat concentration, water and mass fields."""
        water = np.array(self.water.numpy(), copy=True)
        mass = np.array(self.mass.numpy(), copy=True)
        return dict(
            concentration=np.array(self.accepted.numpy(), copy=True),
            water_volume=water,
            solute_mass=mass,
            retained_mass=np.where(water == 0.0, mass, 0.0),
        )

    def sample_flux(self, indices: Any) -> np.ndarray:
        """Download only explicitly requested integrated trial face masses.

        :param indices: Flattened face indices of the currently pending trial.
        """
        if not self._has_trial:
            raise RuntimeError("Exchange sampling requires a pending coupled trial.")
        requested = np.asarray(indices)
        if requested.ndim != 1 or not np.issubdtype(requested.dtype, np.integer):
            raise ValueError("Face indices must be a one-dimensional integer array.")
        if np.any(requested < 0) or np.any(requested >= self._face_count):
            raise ValueError("Requested coupled face index is outside the trial.")
        if requested.size == 0:
            return np.empty(0, dtype=np.float64)
        selected = wp.array(
            np.ascontiguousarray(requested, dtype=np.int32),
            dtype=wp.int32,
            device=self._device,
        )
        output = wp.empty(len(requested), dtype=wp.float64, device=self._device)
        wp.launch(
            _sample,
            dim=len(requested),
            inputs=[self.flux, selected, output],
            device=self._device,
        )
        return np.array(output.numpy(), copy=True)
