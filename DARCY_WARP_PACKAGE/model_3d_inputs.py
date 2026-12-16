# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validated, solver-neutral inputs for structured 3D Darcy models.

The 3D solver already accepts ordinary NumPy fields.  ``Model3DInputs`` is a
small boundary between case construction and solver execution: case studies
can assemble and validate their fields without adding case-specific concepts
to :class:`WarpDarcySolver3D`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
from DARCY_WARP_PACKAGE.grid import spacing as axis_spacing

from DARCY_WARP_PACKAGE.physics.inputs_3d import binary_mask, floating_field
from DARCY_WARP_PACKAGE.physics.ghb_3d import validate_ghb_fields
from DARCY_WARP_PACKAGE.physics.recharge_3d import recharge_depth_rate


FaceConductance = tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]


def _array(name: str, value: np.ndarray, shape: tuple[int, int, int], dtype: np.dtype) -> np.ndarray:
    array = floating_field(value=value, name=name, dtype=dtype)
    if array.shape != shape:
        raise ValueError(f"{name} shape {array.shape} does not match {shape}.")
    return array


@dataclass(frozen=True)
class Model3DInputs:
    """Validated fields and grid information for one structured 3D model.

    Cell arrays use the solver's ``(nz, ny, nx)`` order. Conductivity may be zero
    in inactive cells, but all values must be finite and non-negative.

    :param R_field: Surface recharge in model length per unit time. Supply a
        uniform scalar or a horizontal ``(ny, nx)`` field. Positive adds water.
    :param rhs: Optional additional volumetric rates per cell, in model
        volume per unit time, such as injection or pumping from a well.
    :param dx: Required column width in model length units.
    :param dy: Required row height in model length units.
    :param dz: Layer thickness for uniform models.
    :param z_interfaces: Explicit top-to-bottom elevations, shape (nz+1, ny, nx).
        Layered models accept nx widths in dx and ny heights in dy.
    """

    kx: np.ndarray
    ky: np.ndarray
    kz: np.ndarray
    active: np.ndarray
    bc_mask: np.ndarray
    bc_values: np.ndarray
    rhs: np.ndarray | None = None
    initial_head: np.ndarray | None = None
    dx: float | np.ndarray | None = None
    dy: float | np.ndarray | None = None
    dz: float | None = None
    named_masks: Mapping[str, np.ndarray] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    ghb_conductance: np.ndarray | float | None = None
    ghb_head: np.ndarray | float | None = None
    ghb_mask: np.ndarray | None = None
    R_field: np.ndarray | float | None = None
    wel_entries: Any = None
    z_interfaces: np.ndarray | None = None

    def __post_init__(self) -> None:
        kx = np.asarray(self.kx)
        if kx.ndim != 3:
            raise ValueError(f"3D fields must have three dimensions; got {kx.shape}.")
        shape = tuple(int(value) for value in kx.shape)
        if any(value <= 0 for value in shape):
            raise ValueError(f"3D fields must have positive dimensions; got {shape}.")

        for name, value in (("kx", self.kx), ("ky", self.ky), ("kz", self.kz)):
            conductivity = _array(name, value, shape, np.dtype(np.float64))
            if np.any(conductivity < 0.0):
                raise ValueError(f"{name} must be non-negative.")
            object.__setattr__(self, name, conductivity)

        active = binary_mask(value=self.active, name="active", shape=shape)
        bc_mask = binary_mask(value=self.bc_mask, name="bc_mask", shape=shape)
        if np.any((bc_mask != 0) & (active == 0)):
            raise ValueError("bc_mask cannot select inactive cells.")
        object.__setattr__(self, "active", active)
        object.__setattr__(self, "bc_mask", bc_mask)
        conductance, boundary_head = validate_ghb_fields(conductance=self.ghb_conductance,
            head=self.ghb_head,mask=self.ghb_mask,active=active,fixed=bc_mask)
        object.__setattr__(self, "ghb_conductance", conductance)
        object.__setattr__(self, "ghb_head", boundary_head)
        if self.ghb_mask is not None:
            object.__setattr__(self, "ghb_mask", binary_mask(value=self.ghb_mask,name="ghb_mask",shape=shape))
        object.__setattr__(self, "bc_values", _array("bc_values", self.bc_values, shape, np.dtype(np.float64)))
        if self.rhs is not None:
            object.__setattr__(self, "rhs", _array("rhs", self.rhs, shape, np.dtype(np.float64)))
        recharge = recharge_depth_rate(R_field=self.R_field, horizontal_shape=shape[1:])
        object.__setattr__(self, "R_field", recharge)
        from DARCY_WARP_PACKAGE.physics.wel import validate_well_entries
        object.__setattr__(self, "wel_entries", validate_well_entries(
            entries=self.wel_entries, shape=shape, active=active))
        if self.initial_head is not None:
            object.__setattr__(
                self,
                "initial_head",
                _array("initial_head", self.initial_head, shape, np.dtype(np.float64)),
            )

        if self.z_interfaces is not None:
            z = _array("z_interfaces", self.z_interfaces, (shape[0]+1, *shape[1:]), np.dtype(np.float64))
            object.__setattr__(self, "z_interfaces", z)
        for name, spacing in (("dx", self.dx), ("dy", self.dy), ("dz", self.dz)):
            if name == "dz" and self.z_interfaces is not None and spacing is None:
                continue
            if spacing is None:
                raise ValueError(f"{name} is required.")
            if name in ("dx", "dy") and np.ndim(spacing):
                if self.z_interfaces is None:
                    raise ValueError("Variable spacing requires z_interfaces")
                count = shape[2] if name == "dx" else shape[1]
                object.__setattr__(self, name, axis_spacing(spacing, count, name))
                continue
            spacing_value = float(spacing)
            if not np.isfinite(spacing_value) or spacing_value <= 0.0:
                raise ValueError(f"{name} must be finite and > 0; got {spacing!r}.")
            object.__setattr__(self, name, spacing_value)

        masks: dict[str, np.ndarray] = {}
        for name, mask in dict(self.named_masks).items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("named_masks keys must be non-empty strings.")
            mask_array = np.asarray(mask)
            if mask_array.shape != shape:
                raise ValueError(f"named mask {name!r} shape {mask_array.shape} does not match {shape}.")
            if not np.all(np.isfinite(mask_array)):
                raise ValueError(f"named mask {name!r} must contain finite values.")
            masks[name] = np.asarray(mask_array != 0, dtype=bool).copy()
        object.__setattr__(self, "named_masks", masks)

        metadata = dict(self.metadata)
        try:
            json.dumps(metadata)
        except (TypeError, ValueError) as exc:
            raise ValueError("metadata must be JSON serialisable.") from exc
        object.__setattr__(self, "metadata", metadata)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Grid shape in ``(nz, ny, nx)`` order."""

        return tuple(int(value) for value in self.kx.shape)

    @property
    def nz(self) -> int:
        return self.shape[0]

    @property
    def ny(self) -> int:
        return self.shape[1]

    @property
    def nx(self) -> int:
        return self.shape[2]

    def build_solver(
        self,
        *,
        device: str = "cuda:0",
        solver: str = "kcycle",
        face_conductance: FaceConductance | None = None,
        **solver_kwargs: Any,
    ):
        """Build a ``WarpDarcySolver3D`` using its public build API.

        ``face_conductance`` is an optional precomputed six-array tuple.  It
        lets callers that need boundary fluxes reuse the exact same faces for
        solving and diagnostics; when omitted, faces are built from K fields by
        ``WarpDarcySolver3D.build_from_K_fields``.
        """

        from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

        if self.z_interfaces is not None:
            if face_conductance is not None:
                raise ValueError("Layered NPF builds conductances from physical K")
            solver_kwargs.setdefault("formulation", "mf6_6_6_2_npf")
            solver_kwargs.setdefault("implementation", "fast")
        instance = WarpDarcySolver3D(
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            dx=self.dx,
            dy=self.dy,
            dz=self.dz if self.dz is not None else 1.,
            device=device,
            solver=solver,
            **solver_kwargs,
        )
        if face_conductance is None:
            build = instance.build_from_K_fields if self.z_interfaces is None else instance.build_from_layers
            build(
                **({} if self.z_interfaces is None else dict(z_interfaces=self.z_interfaces)),
                kx_field=self.kx,
                ky_field=self.ky,
                kz_field=self.kz,
                active=self.active,
                bc_mask=self.bc_mask,
                bc_values=self.bc_values,
                rhs=self.rhs,
                R_field=self.R_field,
                initial_head=self.initial_head,
                wel_entries=self.wel_entries,
                ghb_conductance=self.ghb_conductance, ghb_head=self.ghb_head, ghb_mask=self.ghb_mask,
            )
        else:
            if len(face_conductance) != 6:
                raise ValueError("face_conductance must contain six arrays.")
            instance.build_from_face_conductance(
                tx_p=face_conductance[0],
                tx_m=face_conductance[1],
                ty_p=face_conductance[2],
                ty_m=face_conductance[3],
                tz_p=face_conductance[4],
                tz_m=face_conductance[5],
                active=self.active,
                bc_mask=self.bc_mask,
                bc_values=self.bc_values,
                rhs=self.rhs,
                R_field=self.R_field,
                initial_head=self.initial_head,
                wel_entries=self.wel_entries,
                ghb_conductance=self.ghb_conductance, ghb_head=self.ghb_head, ghb_mask=self.ghb_mask,
            )
        return instance
