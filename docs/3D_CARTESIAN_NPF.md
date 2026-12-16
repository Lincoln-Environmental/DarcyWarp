# Structured 3D groundwater flow

[Refine rows and columns around wells and streams](grid_refinement.md) using layered NPF.

Use `WarpDarcySolver3D` or `create_solver(dim=3, ...)` from
`DARCY_WARP_PACKAGE`. The factory takes `nx`, `ny`, `nz`, `dx` and `dz`.
`dy` defaults to `dx`. Cell fields have shape `(nz, ny, nx)`, ordered from the
top layer down. Use the active and fixed-head masks to set the model domain
and prescribed heads. Exterior and inactive faces are no-flow.

Supply surface recharge in the same way as in 2D. Pass `R_field` as a scalar
or a horizontal `(ny, nx)` array in length per unit time, positive for recharge
and negative for withdrawal. With metres and days, 1 mm/day is `0.001`.
DarcyWarp multiplies by `dx * dy` and applies the rate to the uppermost active
cell in each column. A completely inactive column receives zero. If the
uppermost active cell has prescribed head, the column receives zero recharge.
For a MODFLOW 6 RCHA comparison with inactive cells in the top layer, set
the RCHA receiving-layer array (`IRCH`) to the same active layers.

For explicit screened wells, supply sparse `wel_entries` with signed volumetric
rates [L³/T]: negative rates abstract and positive rates inject. Multiple wells
may occupy one cell. Use `update_wel()` to replace or remove them,
`wel_budget()` for gross/net package totals and `accepted_wel_rates()` for
rates bound to an accepted state. `Model3DInputs` also accepts wells. A raw
`(nz, ny, nx)` `rhs` remains available for other signed volumetric sources.
Recharge, WEL and raw `rhs` are independently owned, so updating one does not
overwrite the others.

| Formulation | Geometry | Supported flow |
| --- | --- | --- |
| `legacy` | Flat Cartesian, uniform layer thickness | Confined and unconfined, steady and backward Euler transient |
| `mf6_6_6_2_npf` | Uniform Cartesian or conventional layered DIS | Confined and convertible, steady and backward Euler NPF/STO |
| Transformed terrain | Archived experimental research | Separate formulation outside the Cartesian/NPF release |

Build legacy and uniform NPF models with `build_from_K_fields`. Legacy
confined models can also use six reciprocal face arrays through
`build_from_face_conductance`. `Model3DInputs` is a reusable container for
uniform grids. Use `build_from_layers` for NPF with explicit elevation
interfaces of shape `(nz + 1, ny, nx)`. Each column's interfaces must
decrease strictly with depth. Layered DIS uses conventional orthogonal
connections.

Both Cartesian and NPF/STO support native cell-based GHB in steady and
transient solves. Supply `ghb_conductance` and `ghb_head` when building,
then use `update_ghb()` for boundary changes. Conductance is integrated,
independent of K and saturation, and contributes both a diagonal term and
external-head forcing. See the [native 3D GHB release](3D_NATIVE_GHB.rst)
for budgets, CPU/CUDA and MF6 checks, precision controls and runtime profiles.
Exterior face arrays remain no-flow; they cannot encode a GHB.

The fast `mf6_6_6_2_npf` formulation additionally supports native DRN and RIV
for confined or convertible, steady or transient models. Dense cell fields and
sparse entries are accepted by `build_from_K_fields()` and
`build_from_layers()`. Multiple entries in one cell retain independent
conductance and elevations. Use `update_drn()`, `update_riv()`,
`update_drn_entries()` and `update_riv_entries()` to replace or remove package
definitions. `accepted_drn_discharge()`, `accepted_riv_discharge()` and
`accepted_boundary_entry_rates()` expose accepted cell and entry rates,
positive out of the aquifer. Legacy Cartesian and experimental terrain DRN/RIV
are not supported. See the [current package release](../source/package_audit.rst).

The fast NPF implementation owns its FP64 physical fields independently of
`DARCY_FLOAT`. The classic NPF path still requires a globally FP64 configuration.
Use Python 3.12 and Warp 1.17.0 for the validated configuration. Convertible, layered and transient
NPF use `implementation="fast"` and `solver="kcycle"` on the model. The
default Krylov choice for those NPF solves is K-cycle-preconditioned FGMRES.
Explicit `npf_preconditioner="kcycle", npf_krylov_method="fgmres"` selects
the same path. Diagonal GMRES remains an explicit reference selected with
`npf_preconditioner="diagonal"`; pair it with `npf_krylov_method="fgmres"`
only when diagonal FGMRES is specifically intended.
`NPF662NewtonControls` and `NPF662KCycleControls` are package exports.
Select V-cycle with `NPF662KCycleControls(cycle_kind="v")`. For an MF6 workspace,
pass `solver_options={"npf_cycle_kind": "v"}` to retain the selected profile's
other settings.
See the [GPU implementation guide](3D_IMPLEMENTATIONS.rst) for the measured
K-cycle configuration, Cartesian fast-path selection and timing conventions.
Physical acceptance thresholds are unchanged.
Uniform confined steady NPF retains the direct Cartesian solver when Krylov
controls are omitted.

Checked sparse recovery on CUDA uses NVIDIA cuDSS for FP64 factorisation and
solution. The host assembles the sparse Jacobian and checks the correction in
the original equations using the existing backward-error and residual gates.
The GPU allocation is checked against cuDSS's memory estimate before
factorisation. The solver warns and retries the correction with SciPy SuperLU
if CUDA dependencies are unavailable, available device memory is insufficient
or the allocation fails. The linear diagnostics record the CPU backend and
the reason for the retry. CPU solves use SciPy SuperLU for the same recovery.

For a CUDA model with coupled MF6 SFR, set
`NPF662NewtonControls(sfr_cudss_first=True)` to try a sparse Newton direction
that includes downstream SFR routing before Krylov. For an imported model,
pass `solver_options={"sfr_cudss_first": True}` to apply the same change to
the selected profile. The ordinary directions remain available if the
coupled line search rejects the sparse correction. Physical acceptance uses
the same tolerances in both orders. The option defaults to `False`.
For transient routed corrections, the initial head-change cap includes
confined cells and convertible cells that are wet or can rewet. Large
displacements that stay below a convertible cell's bottom remain subject
to the full coupled line search.
At a saturation or storage transition, the routed search can reuse an
already evaluated descent in the flow residual when the combined head and
flow merit accepts only a nearly stationary step. Final head and flow
acceptance still uses both established tests.

Imported DIS models with pass-through cells use linked active-column
factors when the selected profile caches vertical line factors. The fine
grid includes skipped-layer connections in the line solve, residual, and
correction energy. Coarse grids represent those links through their endpoint
diagonals. An explicit `NPF662KCycleControls` can select
`pass_through_line_factors=True` with `cached_line_factors=True`.
On sparse CUDA grids, the physical face and tiled boundary kernels use
an active-cell worklist while preserving the original grid indexing.
When wet faces change, the CUDA solver labels the connected components and
computes their restraint weights on the device. The acceptance diagnostics
report the connectivity rebuilds and device-to-host transfers.

Install the optional CUDA 12 recovery dependencies in the DarcyWarp environment.

```sh
python -m pip install 'nvmath-python==1.0.1' 'nvidia-cudss-cu12==0.8.0.10' 'cuda-core>=1.3,<2'
```

Pass `unconfined=True` and a binary `npf_cell_type` array for mixed
confined and convertible cells. For a uniform convertible grid, pass a flat
`top_elevation` at solve time. Layered DIS uses the supplied interfaces.
With `pass_through`, the physical residual and Jacobian connect the
owning layers across the specified excluded cells. The structured K-cycle
uses the endpoint diagonal contributions for long vertical links. HFB
modifies reciprocal horizontal face conductance before the NPF Newton
saturation factor is applied.
A seven-day NPF/STO step uses the previous physical head and Ss/Sy storage.

```python
head, info = model.solve(
    unconfined=True,
    npf_cell_type=cell_types,
    transient=True,
    dt=7.0,
    head_prev=previous_head,
    ss=1e-5,
    sy=0.15,
)
```

`head_prev` is the previous physical state. Use `update_initial_head`
to choose a separate iterative starting point, `update_R_in_place(rate)`
to change the recharge depth rate, `update_wel()` to change explicit wells,
`update_rhs` to change additional volumetric sources,
`update_boundary_values` to change prescribed heads,
and `update_K_fields` to change physical conductivity and its derived
faces. Check `info["converged"]`, the residual and the water balance before
advancing the timestep. Returned heads own their storage. A later steady
solve clears transient storage terms.

The MF6 6.6.2 contract covers default NPF connections and default Ss/Sy
storage with Newton saturation smoothing. XT3D, variable CV, rewetting,
perched flow and alternative STO options are outside this contract. The
layered formulation supports MF6 EVT/EVTA, convertible-cell WEL
`AUTO_FLOW_REDUCE` and coupled MF6 SFR. Legacy SFR2, UZF, transport and
comprehensive drying and rewetting parity remain unsupported. The original 3D
promotion was qualified on CPU FP64, and
subsequent GPU qualification and device-native history optimisations are
now on `main`. The [current NPF GPU performance guide](../source/npf_gpu_native.rst)
summarises final timings and acceptance. The
[initial GPU qualification](3D_GPU_RELEASE_NOTES.md) remains available as
historical evidence. GPU convergence still depends on the model and its
explicit iteration budget.

Pass `sfr_packages` to `build_from_layers()` and use
`update_sfr_packages(packages=...)` between timesteps. Resident histories can
take an `sfr_forcing` package tuple for each timestep while keeping network
identity and channel-storage activation fixed. `sfr_state()` and
`restore_sfr_state(states=...)` expose immutable, network-validated channel
checkpoints. The [SFR verification report](SFR_PORT.md) describes the reach
outputs and accepted storage conventions.

NPF Newton solves accept physical endpoints on the selected Warp device.
`acceptance_mode="independent"` adds the CPU reference.
`acceptance_mode="periodic"` with `acceptance_interval=N` verifies on every
Nth physical step. Give a continued `solve_transient_npf()` history the
appropriate one-based `acceptance_step` to maintain the schedule.
On failure the history reports `accepted_steps` and `accepted_head`.
It retains the rejected trial as a diagnostic without advancing the
accepted resident groundwater or stream checkpoint.
Single-step `solve(return_info=False)` calls raise
`GroundwaterConvergenceError` on rejection. Use `return_info=True` to
inspect the rejected candidate and its stop reason. Retry from the
preceding accepted heads and channel checkpoint.

The uniform confined direct K-cycle path retains its independent endpoint
safeguard. Newton also uses the reference for ungrounded or dry components
and explicitly requested roundoff acceptance. Changing wet connectivity can
require host component relabeling, and difficult nonlinear steps can invoke
sparse recovery. These paths retain existing physical thresholds.

CUDA transient NPF defaults to device-resident storage and persistent
hierarchy refresh. `npf_device_native` explicitly selects how the
transient state is assembled. Use `solve_transient_npf()` for multi-step
GPU-resident histories. See the
[current GPU guide](../source/npf_gpu_native.rst) for timings, validation
and the reproducible comparison command.

## Device-resident multi-step NPF/STO history

For repeated transient steps, the explicitly selected `solve_transient_npf()`
API keeps intermediate heads on the device and returns the full history
after the final step. The following self-contained example uses the same
two-layer DIS configuration and physical units as the small NPF tests.
The fast NPF implementation does not require a global precision override.

```python
import numpy as np

from DARCY_WARP_PACKAGE import WarpDarcySolver3D
from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls

nz, ny, nx = 2, 4, 6
shape = (nz, ny, nx)
z_interfaces = np.broadcast_to(
    np.array([6.0, 3.0, 0.0])[:, None, None],
    (nz + 1, ny, nx),
).copy()
active = np.ones(shape, dtype=int)
fixed = np.zeros(shape, dtype=int)
fixed[:, :, 0] = 1
values = np.full(shape, 4.0)
initial = np.full(shape, 4.0)
recharge = np.full((ny, nx), 0.001)  # 1 mm/day
cell_types = np.zeros(shape, dtype=int)
cell_types[0] = 1  # upper layer convertible

with WarpDarcySolver3D(
    nx=nx, ny=ny, nz=nz, dx=2.0, dy=3.0,
    device="cuda:0", implementation="fast",
    formulation="mf6_6_6_2_npf",
) as model:
    model.build_from_layers(
        z_interfaces=z_interfaces,
        kx_field=np.ones(shape),
        ky_field=np.full(shape, 0.7),
        kz_field=np.full(shape, 0.2),
        active=active, bc_mask=fixed,
        bc_values=values, R_field=recharge, initial_head=initial,
    )
    heads, info = model.solve_transient_npf(
        recharge_rates=[0.001, 0.0015, 0.00025],  # m/day in successive periods
        dt=7.0, head_prev=initial,
        ss=1e-3, sy=0.15,
        unconfined=True, npf_cell_type=cell_types,
        npf_device_native=True,
        npf_preconditioner="kcycle",
        npf_newton_controls=NPF662NewtonControls(
            timestep_predictor=True, reuse_trial_state=True,
        ),
        npf_kcycle_controls=NPF662KCycleControls(
            levels=3, coarse_sweeps=2,
            cached_line_factors=True,
            preconditioner_precision="float32",
            device_hierarchy_build=True,
        ),
        max_outer=50, max_cycles=500, krylov_restart=12,
    )
    if not info["converged"] or info["accepted_steps"] != 3:
        raise RuntimeError(f"NPF/STO history not accepted: {info}")
    assert heads.shape == (3, nz, ny, nx)
```

`recharge_rates` supplies absolute depth rates for the history, replacing the
built-in `R_field` for those steps. Supply a scalar, one rate per step, a
static `(ny, nx)` map or a `(nstep, ny, nx)` stack. `wel_rates` independently
supplies the well schedule and replaces the built WEL component for those
steps. With explicit recharge and WEL schedules, optional `source_factors`
scale only the additional volumetric `rhs`.
Timestep lengths may also vary, but conductivity, storage, cell types, geometry and
prescribed heads are fixed *within* a single history call. Call
`update_K_fields()` between histories when hydraulic conductivity changes.

Always check `info["converged"]` and `info["accepted_steps"]` before
using the result. If a timestep fails, the output can include a final
unaccepted trial for diagnosis, which must not be advanced as a valid head.
Accepted package/source objects bind the physical inputs, heads, rates and
timestep duration. Their gross/net rates and integrated volumes exclude
rejected trials. Configured WEL rates, prescribed-head compensation and the
realised MF6 cell-budget exchange are distinct quantities and should be
reported separately.

The [current NPF GPU performance guide](../source/npf_gpu_native.rst)
gives the qualified 500 x 500 x 5 runtime, strict control files, matching
MF6 comparison and timing boundaries. This small example demonstrates the
API, not the large benchmark profile.

## MODFLOW 6 formulation attribution

The `mf6_6_6_2_npf` option is an independent implementation of selected
**USGS MODFLOW 6** Node Property Flow (NPF) and Storage (STO) equations and
numerical conventions, using Python and NVIDIA Warp. It is not an official
USGS distribution or a claim to implement every MODFLOW 6 option.

Reference: Langevin, C. D., Hughes, J. D., Provost, A. M., and contributors
(2025), *MODFLOW 6 Modular Hydrologic Model*, version 6.6.2,
USGS software release, [doi:10.5066/F76Q1VQV](https://doi.org/10.5066/F76Q1VQV).
The [official software citation](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/CITATION.cff)
gives the complete contributor list. MODFLOW 6 is released under
[CC0-1.0](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/LICENSE.md).

See [third-party acknowledgements](../THIRD_PARTY_NOTICES.md) for the
complete attribution and the separate NVIDIA Warp adapted-code licence.

## Verification

The layered example checks head and flow against an independent series-resistance solution.

```bash
DARCY_FLOAT=float64 python -m examples.verify_3d_series_flow
```

The November 5 CPU validation covered 20 physical cases over 20 weekly
steps, with 400 successful DarcyWarp/MF6 endpoint comparisons and 800
independently audited engine endpoints. The maximum head difference was
`7.74e-8 m` and the maximum relative face-flow L2 difference was `1.65e-7`.
The historical protocol, archived metrics and replay command are recorded
at the validated revision.

- [Steady NPF comparison](https://github.com/Lincoln-Environmental/DarcyWarp/blob/bbb0e4b594730a8e4e8359b911b342124e2083e2/docs/NPF662_CPU_PARITY_2026-11-05.md)
- [Twenty-step NPF/STO comparison](https://github.com/Lincoln-Environmental/DarcyWarp/blob/bbb0e4b594730a8e4e8359b911b342124e2083e2/docs/NPF662_TRANSIENT_CPU_PARITY_2026-11-05.md)
