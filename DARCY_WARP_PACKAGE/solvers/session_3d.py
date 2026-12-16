# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reusable operator/session state for structured 3D solves.

The session owns validated host-side operator data and stable update/version
semantics. Both backends share this case/session contract; the fast backend
keeps GPU buffer and graph identities across operator-value changes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from DARCY_WARP_PACKAGE.grid import spacing as axis_spacing

from DARCY_WARP_PACKAGE.config import NP_FLOAT
from DARCY_WARP_PACKAGE.physics.faces_3d import validate_reciprocal_faces
from DARCY_WARP_PACKAGE.physics.inputs_3d import binary_mask, floating_field
from DARCY_WARP_PACKAGE.validation.head_checks import invalid_head_values
from DARCY_WARP_PACKAGE.physics.ghb_3d import validate_ghb_fields
from DARCY_WARP_PACKAGE.physics.drn_riv_3d import (validate_boundary_entries,
    validate_drn_fields, validate_riv_fields)


class ThreeDOperatorSession:
    """Persistent 3D operator inputs with in-place RHS/face updates."""

    def __init__(
        self,
        *,
        faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        active: np.ndarray,
        bc_mask: np.ndarray,
        bc_values: np.ndarray,
        rhs: np.ndarray,
        initial_head: np.ndarray | None,
        dx: float | np.ndarray,
        dy: float | np.ndarray,
        dz: float,
        z_interfaces: np.ndarray | None = None,
        face_dtype=None,
        ghb_conductance=None,
        ghb_head=None,
        ghb_mask=None,
        drn_conductance=None,
        drn_elevation=None,
        drn_mask=None,
        riv_conductance=None,
        riv_stage=None,
        riv_bottom=None,
        riv_mask=None,
        drn_entries=None,
        riv_entries=None,
        reducing_wel_entries=None,
        evt_entries=None,
        hfb_entries=None,
        pass_through=None,
        vertical_links=None,
    ) -> None:
        self._closed = False
        self.revision = 0
        self.source_revision = 0
        self.reducing_wel_revision = 0
        self.evt_revision = 0
        self.operator_revision = 0
        self.topology_revision = 0
        self.prescribed_revision = 0
        self.face_revision = 0
        self.ghb_revision = 0
        self.drn_riv_revision = 0
        self.z_interfaces = None if z_interfaces is None else np.asarray(z_interfaces,dtype=float).copy()
        self.layer_geometry = None
        self.dz = float(dz) if z_interfaces is None else None
        self.active = binary_mask(value=active, name="active")
        if self.active.ndim != 3:
            raise ValueError("3D session fields must have shape (nz, ny, nx).")
        self.dx = float(dx) if z_interfaces is None else axis_spacing(dx, self.active.shape[2], "dx")
        self.dy = float(dy) if z_interfaces is None else axis_spacing(dy, self.active.shape[1], "dy")
        self.face_dtype = NP_FLOAT if face_dtype is None else np.dtype(face_dtype).type
        self.pass_through = None if pass_through is None else np.array(pass_through, dtype=bool, copy=True)
        self.vertical_links = vertical_links
        self.faces = self._validated_faces(faces)
        self.bc_mask = binary_mask(value=bc_mask, name="bc_mask")
        self.bc_values = floating_field(value=bc_values, name="bc_values")
        self.rhs = floating_field(value=rhs, name="rhs")
        self.initial_head = None if initial_head is None else floating_field(value=initial_head, name="initial_head")
        self._fast_workspace_holder: dict[str, Any] = {}
        self._npf662_workspace_holder: dict[str, Any] = {}
        self._validate()
        self.ghb_conductance, self.ghb_head = validate_ghb_fields(
            conductance=ghb_conductance, head=ghb_head, mask=ghb_mask,
            active=self.active, fixed=self.bc_mask)
        self.drn_conductance, self.drn_elevation = validate_drn_fields(
            conductance=drn_conductance, elevation=drn_elevation, mask=drn_mask,
            active=self.active, fixed=self.bc_mask)
        self.riv_conductance, self.riv_stage, self.riv_bottom = validate_riv_fields(
            conductance=riv_conductance, stage=riv_stage, bottom=riv_bottom, mask=riv_mask,
            active=self.active, fixed=self.bc_mask)
        self.drn_entries = validate_boundary_entries(entries=drn_entries, package='DRN',
            shape=self.shape, active=self.active, fixed=self.bc_mask)
        self.riv_entries = validate_boundary_entries(entries=riv_entries, package='RIV',
            shape=self.shape, active=self.active, fixed=self.bc_mask)
        self.reducing_wel_entries = validate_boundary_entries(entries=reducing_wel_entries,
            package='WEL', shape=self.shape, active=self.active, fixed=self.bc_mask)
        from DARCY_WARP_PACKAGE.physics.evt_3d import validate_evt_entries
        self.evt_entries = validate_evt_entries(entries=evt_entries, shape=self.shape,
                                                active=self.active, fixed=self.bc_mask)
        self.hfb_entries = hfb_entries
        self.hfb_base_faces = None
        self.sfr_packages = ()
        if self.drn_entries is not None and (self.drn_conductance is not None
                or self.drn_elevation is not None):
            raise ValueError('Supply DRN through dense fields or sparse entries, not both')
        if self.riv_entries is not None and (self.riv_conductance is not None
                or self.riv_stage is not None):
            raise ValueError('Supply RIV through dense fields or sparse entries, not both')

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(value) for value in self.active.shape)

    def _validated_faces(self, faces):
        """Check input reciprocity and preserve positive connections at execution precision.

        :param faces: Reciprocal conductance arrays for all six orientations.
        :return: Solver-owned face coefficients in the selected physical precision.
        :raises ValueError: If conductances are invalid or lack reciprocal endpoints.
        """
        if len(faces) != 6 or any(np.asarray(face).dtype.kind not in 'biuf' for face in faces):
            raise ValueError("faces must contain six real numeric arrays")
        has_links = self.vertical_links is not None and self.vertical_links[0].size > 0
        if has_links:
            upper, lower = self.vertical_links
            zp, zm = np.array(faces[4], order='C'), np.array(faces[5], order='C')
            coefficient = zp.ravel()[upper]
            if (np.any(~np.isfinite(coefficient)) or np.any(coefficient <= 0.)
                    or not np.array_equal(coefficient, zm.ravel()[lower])):
                raise ValueError('Pass-through face conductance must be positive and reciprocal')
            zp.ravel()[upper] = 0.
            zm.ravel()[lower] = 0.
            faces = (*faces[:4], zp, zm)
        values = validate_reciprocal_faces(faces=faces, active=self.active, canonicalize=True, copy_arrays=False)
        if has_links:
            values[4].ravel()[upper] = coefficient
            values[5].ravel()[lower] = coefficient
        stored = tuple(floating_field(value=face, name="face", dtype=self.face_dtype) for face in values)
        if any(np.any((face > 0.0) & (narrowed == 0.0)) for face, narrowed in zip(values, stored)):
            raise ValueError("positive face conductances must remain representable in the model dtype.")
        return stored

    def _validate_prescribed_heads(self, values):
        fixed = (self.active != 0) & (self.bc_mask != 0)
        if np.any(invalid_head_values(head=values[fixed])):
            raise ValueError("Invalid active prescribed head")

    def _validate(self) -> None:
        shape = self.shape
        for name, array in (
            ("bc_mask", (self.bc_mask,)),
            ("bc_values", (self.bc_values,)),
            ("rhs", (self.rhs,)),
        ):
            for item in array:
                if item.shape != shape:
                    raise ValueError(f"{name} field shape {item.shape} does not match {shape}.")
        if self.initial_head is not None and self.initial_head.shape != shape:
            raise ValueError("initial_head shape does not match the operator shape.")
        for name, value in (("bc_values", (self.bc_values,)), ("rhs", (self.rhs,))):
            if any(not np.all(np.isfinite(item)) for item in value):
                raise ValueError(f"{name} must contain finite values.")
        if np.any(self.rhs[self.active == 0] != 0.0):
            raise ValueError("Inactive source would be lost; rhs must be zero in inactive cells.")
        for name, mask in (("active", self.active), ("bc_mask", self.bc_mask)):
            if not np.all(np.isfinite(mask)) or np.any((mask != 0) & (mask != 1)):
                raise ValueError(f"{name} must be a finite binary mask.")
        if np.any((self.bc_mask != 0) & (self.active == 0)):
            raise ValueError("bc_mask may only select active cells.")
        self._validate_prescribed_heads(self.bc_values)
        if self.initial_head is not None and not np.all(np.isfinite(self.initial_head)):
            raise ValueError("initial_head must contain finite values.")
        spacing=(self.dx,self.dy,self.dz) if self.z_interfaces is None else ()
        if any(not np.isfinite(float(value)) or float(value) <= 0.0 for value in spacing):
            raise ValueError("dx, dy, and dz must be positive finite values.")
        if self.z_interfaces is not None:
            from DARCY_WARP_PACKAGE.physics.npf662_layers import layered_geometry
            self.layer_geometry=layered_geometry(z_interfaces=self.z_interfaces,shape=shape,dx=self.dx,dy=self.dy,
                active=self.active if self.pass_through is not None else None)

    def update_rhs(self, rhs: np.ndarray) -> None:
        self._ensure_open()
        value = floating_field(value=rhs, name="rhs", dtype=self.rhs.dtype)
        if value.shape != self.shape:
            raise ValueError(f"rhs shape {value.shape} does not match {self.shape}.")
        if not np.all(np.isfinite(value)):
            raise ValueError("rhs must contain finite values.")
        if np.any(value[self.active == 0] != 0.0):
            raise ValueError("Inactive source would be lost; rhs must be zero in inactive cells.")
        self.rhs[...] = value
        self.source_revision += 1
        self.revision += 1

    def update_initial_head(self, initial_head: np.ndarray | None) -> None:
        self._ensure_open()
        if initial_head is None:
            self.initial_head = None
        else:
            value = floating_field(value=initial_head, name="initial_head")
            if value.shape != self.shape:
                raise ValueError(f"initial_head shape {value.shape} does not match {self.shape}.")
            if not np.all(np.isfinite(value)):
                raise ValueError("initial_head must contain finite values.")
            self.initial_head = value.copy()
        self.revision += 1

    def update_boundary_values(self, bc_values: np.ndarray) -> None:
        """Update Dirichlet values without changing the boundary topology."""

        self._ensure_open()
        value = floating_field(value=bc_values, name="bc_values", dtype=self.bc_values.dtype)
        if value.shape != self.shape:
            raise ValueError(f"bc_values shape {value.shape} does not match {self.shape}.")
        if not np.all(np.isfinite(value)):
            raise ValueError("bc_values must contain finite values.")
        self._validate_prescribed_heads(value)
        self.bc_values[...] = value
        self.prescribed_revision += 1
        self.operator_revision += 1
        self.revision += 1

    def update_ghb(self, *, ghb_conductance, ghb_head, ghb_mask=None):
        """Replace cell GHB values atomically; preserve device buffer ownership."""
        self._ensure_open()
        conductance, head = validate_ghb_fields(conductance=ghb_conductance,
            head=ghb_head, mask=ghb_mask, active=self.active, fixed=self.bc_mask)
        if conductance is None:
            raise ValueError("Use zero conductance to disable GHB cells")
        previous = np.zeros(self.shape, dtype=bool) if self.ghb_conductance is None else self.ghb_conductance > 0.0
        topology_changed = not np.array_equal(previous, conductance > 0.0)
        if self.ghb_conductance is None:
            self.ghb_conductance, self.ghb_head = conductance, head
        else:
            self.ghb_conductance[...] = conductance
            self.ghb_head[...] = head
        self.ghb_revision += 1
        self.operator_revision += 1
        self.topology_revision += int(topology_changed)
        self.revision += 1

    def _drn_occupancy(self):
        """Flat conducting-cell indicator of the current DRN representation."""
        if self.drn_entries is not None:
            occupied = np.zeros(self.active.size, dtype=bool)
            occupied[self.drn_entries.flat_cells] = True
            return occupied
        return (np.zeros(self.active.size, dtype=bool) if self.drn_conductance is None
                else (self.drn_conductance > 0.).ravel())

    def update_reducing_wel_entries(self, *, entries):
        """Replace flow-reducing wells for the next solve.

        :param entries: ``(cell, withdrawal, upper, lower)`` records or None.
        """
        self._ensure_open()
        if entries is None and self.reducing_wel_entries is None:
            return
        validated = validate_boundary_entries(entries=entries, package='WEL',
            shape=self.shape, active=self.active, fixed=self.bc_mask)
        previous = self.reducing_wel_entries
        same_cells = previous is not None and validated is not None and np.array_equal(
            previous.flat_cells, validated.flat_cells)
        if same_cells and all(np.array_equal(getattr(previous, name), getattr(validated, name))
                for name in ('conductance', 'second_level', 'third_level')):
            return
        self.reducing_wel_entries = validated
        self.reducing_wel_revision += 1
        self.operator_revision += 1
        self.revision += 1
        if not same_cells:
            self.topology_revision += 1

    def _riv_occupancy(self):
        """Flat conducting-cell indicator of the current RIV representation."""
        if self.riv_entries is not None:
            occupied = np.zeros(self.active.size, dtype=bool)
            occupied[self.riv_entries.flat_cells] = True
            return occupied
        return (np.zeros(self.active.size, dtype=bool) if self.riv_conductance is None
                else (self.riv_conductance > 0.).ravel())

    def update_evt_entries(self, *, entries):
        """Replace the EVT stresses for the next solution.

        :param entries: Groundwater EVT entry records, or None to clear them.
        """
        from DARCY_WARP_PACKAGE.physics.evt_3d import validate_evt_entries

        self._ensure_open()
        if entries is None and self.evt_entries is None:
            return
        validated = validate_evt_entries(entries=entries, shape=self.shape,
                                         active=self.active, fixed=self.bc_mask)
        previous = self.evt_entries
        same_cells = previous is not None and validated is not None and np.array_equal(
            previous.cells, validated.cells)
        if same_cells and all(np.array_equal(getattr(previous, name), getattr(validated, name))
                for name in ('parameters', 'knot_offsets', 'knots')):
            return
        self.evt_entries = validated
        self.evt_revision += 1
        self.operator_revision += 1
        self.revision += 1
        if not same_cells:
            self.topology_revision += 1

    def update_drn(self, *, drn_conductance, drn_elevation, drn_mask=None):
        """Replace owned dense DRN fields after validating the complete update.

        Supplying dense fields replaces any sparse entry list for the package.

        :param drn_conductance: Integrated conductance [L2/T], scalar or grid; None disables DRN.
        :param drn_elevation: Activation elevation [L], scalar or grid; None disables DRN.
        :param drn_mask: Optional binary (nz, ny, nx) selection mask.
        :return: None.
        :raises ValueError: If any field is invalid or selects an unusable cell.
        """
        self._ensure_open()
        conductance, elevation = validate_drn_fields(conductance=drn_conductance,
            elevation=drn_elevation, mask=drn_mask, active=self.active, fixed=self.bc_mask)
        previous = self._drn_occupancy()
        current = np.zeros(self.active.size, dtype=bool) if conductance is None else (conductance > 0.).ravel()
        self.drn_conductance, self.drn_elevation = conductance, elevation
        self.drn_entries = None
        self.drn_riv_revision += 1
        self.operator_revision += 1
        self.revision += 1
        if not np.array_equal(previous, current):
            self.topology_revision += 1
            self._fast_workspace_holder.clear()

    def update_riv(self, *, riv_conductance, riv_stage, riv_bottom, riv_mask=None):
        """Replace owned dense RIV fields after validating the complete update.

        Supplying dense fields replaces any sparse entry list for the package.

        :param riv_conductance: Integrated conductance [L2/T], scalar or grid; None disables RIV.
        :param riv_stage: River surface elevation [L], scalar or grid.
        :param riv_bottom: Riverbed bottom [L], scalar or grid.
        :param riv_mask: Optional binary (nz, ny, nx) selection mask.
        :return: None.
        :raises ValueError: If any field is invalid or selects an unusable cell.
        """
        self._ensure_open()
        conductance, stage, bottom = validate_riv_fields(conductance=riv_conductance,
            stage=riv_stage, bottom=riv_bottom, mask=riv_mask, active=self.active, fixed=self.bc_mask)
        previous = self._riv_occupancy()
        current = np.zeros(self.active.size, dtype=bool) if conductance is None else (conductance > 0.).ravel()
        self.riv_conductance, self.riv_stage, self.riv_bottom = conductance, stage, bottom
        self.riv_entries = None
        self.drn_riv_revision += 1
        self.operator_revision += 1
        self.revision += 1
        if not np.array_equal(previous, current):
            self.topology_revision += 1
            self._fast_workspace_holder.clear()

    def update_drn_entries(self, entries):
        """Replace owned sparse DRN entries after validating the complete update.

        Supplying entries replaces any dense field pair for the package.

        :param entries: Sparse ``(cell, conductance, elevation)`` records, a
            cell-to-values mapping, or None to remove every drain.
        :return: None.
        :raises ValueError: If any entry is invalid; the model is unchanged then.
        """
        self._ensure_open()
        validated = validate_boundary_entries(entries=entries, package='DRN',
            shape=self.shape, active=self.active, fixed=self.bc_mask)
        previous = self._drn_occupancy()
        current = np.zeros(self.active.size, dtype=bool)
        if validated is not None:
            current[validated.flat_cells] = True
        self.drn_entries = validated
        self.drn_conductance = self.drn_elevation = None
        self.drn_riv_revision += 1
        self.operator_revision += 1
        self.revision += 1
        if not np.array_equal(previous, current):
            self.topology_revision += 1
            self._fast_workspace_holder.clear()

    def update_riv_entries(self, entries):
        """Replace owned sparse RIV entries after validating the complete update.

        Supplying entries replaces any dense field triple for the package.

        :param entries: Sparse ``(cell, conductance, stage, bottom)`` records, a
            cell-to-values mapping, or None to remove every river entry.
        :return: None.
        :raises ValueError: If any entry is invalid; the model is unchanged then.
        """
        self._ensure_open()
        validated = validate_boundary_entries(entries=entries, package='RIV',
            shape=self.shape, active=self.active, fixed=self.bc_mask)
        previous = self._riv_occupancy()
        current = np.zeros(self.active.size, dtype=bool)
        if validated is not None:
            current[validated.flat_cells] = True
        self.riv_entries = validated
        self.riv_conductance = self.riv_stage = self.riv_bottom = None
        self.drn_riv_revision += 1
        self.operator_revision += 1
        self.revision += 1
        if not np.array_equal(previous, current):
            self.topology_revision += 1
            self._fast_workspace_holder.clear()

    def update_face_conductance(
        self,
        faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        self._ensure_open()
        values = self._validated_faces(faces)
        topology_changed = any(not np.array_equal(old > 0.0, value > 0.0)
                               for old, value in zip(self.faces, values))
        for old, value in zip(self.faces, values):
            old[...] = value
        self.face_revision += 1
        self.operator_revision += 1
        self.topology_revision += int(topology_changed)
        if topology_changed:
            self._fast_workspace_holder.clear()
        self.revision += 1

    def solve(self, *, solver: str, device: str, implementation: str = "classic", **kwargs: Any):
        """Solve using the current operator state and selected 3D backend."""
        self._ensure_open()
        if self.z_interfaces is not None:
            raise ValueError('Layered NPF uses its diagonal-preconditioned GMRES path, not the legacy session backend')
        if self.drn_conductance is not None or self.riv_conductance is not None:
            raise ValueError('The selected legacy Cartesian session backend does not implement native 3D DRN/RIV')
        from DARCY_WARP_PACKAGE.solvers_3d import (
            solve_chebyshev_7point_3d,
            solve_multigrid_kcycle_7point_3d,
        )

        solver_name = str(solver).strip().lower()
        if solver_name not in {"kcycle", "chebyshev"}:
            raise ValueError("solver must be 'kcycle' or 'chebyshev'.")
        backend = solve_multigrid_kcycle_7point_3d if solver_name == "kcycle" else solve_chebyshev_7point_3d
        solve_kwargs = dict(kwargs)
        if self.ghb_conductance is not None:
            solve_kwargs.update(ghb_conductance=self.ghb_conductance, ghb_head=self.ghb_head)
        # ``initial_head`` is part of the persistent state but transient calls
        # may intentionally override it (for example, a warm start from the
        # previous period).  Let the explicit call value win without passing a
        # duplicate keyword to the backend.
        initial_head = solve_kwargs.pop("initial_head", self.initial_head)
        return_info = bool(solve_kwargs.pop("return_info", True))
        implementation_mode = str(implementation).strip().lower()
        if implementation_mode not in {"classic", "fast"}:
            raise ValueError("implementation must be 'classic' or 'fast'.")
        if implementation_mode == "fast":
            if np.dtype(self.face_dtype) != np.dtype(np.float64):
                raise ValueError("Legacy fast 3D requires FP64 face fields")
            if solver_name != "kcycle":
                raise ValueError("implementation='fast' currently supports solver='kcycle' only.")
            if bool(solve_kwargs.pop("unconfined", False)):
                from DARCY_WARP_PACKAGE.solvers.fast_3d import solve_fast_unconfined_kcycle_3d

                result = solve_fast_unconfined_kcycle_3d(
                    tx_p=self.faces[0], tx_m=self.faces[1], ty_p=self.faces[2], ty_m=self.faces[3],
                    tz_p=self.faces[4], tz_m=self.faces[5], rhs=self.rhs, active=self.active,
                    bc_mask=self.bc_mask, bc_values=self.bc_values, initial_head=initial_head,
                    dx=self.dx, dy=self.dy, dz=self.dz, return_info=return_info, device=device,
                    _workspace_holder=self._fast_workspace_holder,
                    **solve_kwargs,
                )
            else:
                from DARCY_WARP_PACKAGE.solvers.fast_3d import solve_fast_confined_kcycle_3d

                result = solve_fast_confined_kcycle_3d(
                    tx_p=self.faces[0], tx_m=self.faces[1], ty_p=self.faces[2], ty_m=self.faces[3],
                    tz_p=self.faces[4], tz_m=self.faces[5], rhs=self.rhs, active=self.active,
                    bc_mask=self.bc_mask, bc_values=self.bc_values, initial_head=initial_head,
                    dx=self.dx, dy=self.dy, dz=self.dz, return_info=return_info, device=device,
                    _workspace_holder=self._fast_workspace_holder,
                    **solve_kwargs,
                )
            if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
                result[1].setdefault("session_revision", int(self.revision))
                result[1].setdefault("operator_revision", int(self.operator_revision))
                result[1].setdefault("topology_revision", int(self.topology_revision))
                result[1].setdefault("session_backend", "fast_3d")
            return result
        result = backend(
            tx_p=self.faces[0],
            tx_m=self.faces[1],
            ty_p=self.faces[2],
            ty_m=self.faces[3],
            tz_p=self.faces[4],
            tz_m=self.faces[5],
            rhs=self.rhs,
            active=self.active,
            bc_mask=self.bc_mask,
            bc_values=self.bc_values,
            initial_head=initial_head,
            dx=self.dx,
            dy=self.dy,
            dz=self.dz,
            device=device,
            return_info=return_info,
            **solve_kwargs,
        )
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
            result[1].setdefault("session_revision", int(self.revision))
            result[1].setdefault("session_backend", "classic_3d")
            if "budget" not in result[1] and result[1].get("converged"):
                from DARCY_WARP_PACKAGE.physics.budget_3d import compute_3d_flow_budget

                result[1]["budget"] = compute_3d_flow_budget(
                    head=result[0], source=self.rhs, faces=self.faces, active=self.active,
                    bc_mask=self.bc_mask, ghb_conductance=self.ghb_conductance, ghb_head=self.ghb_head,
                )
        return result

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("ThreeDOperatorSession is closed.")

    def close(self) -> None:
        self._closed = True
        self.faces = tuple()
        self.active = np.empty((0, 0, 0), dtype=np.int32)
        self.bc_mask = np.empty((0, 0, 0), dtype=np.int32)
        self.bc_values = np.empty((0, 0, 0))
        self.rhs = np.empty((0, 0, 0))
        self.initial_head = None
        self.ghb_conductance = self.ghb_head = None
        self.drn_conductance = self.drn_elevation = None
        self.riv_conductance = self.riv_stage = self.riv_bottom = None
        self.z_interfaces = None
        self.layer_geometry = None
        for record in self._fast_workspace_holder.values():
            if isinstance(record,dict) and record.get('linear_fgmres') is not None:
                record['linear_fgmres'].close()
        self._fast_workspace_holder.clear()
        workspace=self._npf662_workspace_holder.get('workspace')
        if workspace is not None:workspace.close()
        self._npf662_workspace_holder.clear()
        if hasattr(self, '_accepted_equations'):
            self._accepted_equations.clear()
