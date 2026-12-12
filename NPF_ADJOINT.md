# Native NPF662 derivatives

After a converged K-cycle step, import `NPFLinearization` from
`DARCY_WARP_PACKAGE.solvers.npf662_adjoint`. Construct `op = NPFLinearization(solver)`.
Use `dh, dq = op.jvp(direction, face_flows=True)` and
`gradient = op.vjp(head_weights, face_forcing=flux_weights)`. For a weighted
least-squares objective seed the VJP with precision times simulated minus
observed. Call `op.close()` before closing the solver. The operator borrows the
workspace until the next forward solve. Refresh or rebind after a state change.

Directions are DIS fields. Conductivity and positive-face flow append an x,y,z
axis. Device inputs use flattened cells and FP64 Warp arrays. Set `device=True`
for device results. Fields are `conductivity`, `source` (net volumetric inflow),
`fixed` (CHD), `ghb_head`, `ghb_conductance`, `previous` (old head),
`ss` and `sy`. For multiple records per cell sum the direct sources from
`stress_partials` before applying the tangent and scatter their pullbacks
after applying the adjoint. Convert areal recharge to volume rate first.
Use one accepted state per step, propagating previous head derivatives backwards
until a steady step resets history. Model Optimizers implements this replay.

The implicit solves use the final physical balance, endpoint face derivatives,
storage tangent and the K-cycle as an approximate inverse on both paths.
FGMRES checks the true row-scaled residual. The transpose is assembled as
an action on both directed face contributions before row scaling.
A single scalar gradient needs one linear solve, independent of field count.
The derivative is local to the accepted active set. Check perturbations near
switches. Routed streams and reduced wells are outside this interface.

## Reproduction and measured scope

Run `python -m pytest tests/test_npf662_adjoint.py -s` then
`python working_tests/npf_adjoint.py` with this checkout importable. On Warp
1.17 CPU, two layers with heterogeneous anisotropic K, inactive cells, CHD,
GHB, distributed forcing and pumping, joint heads and face discharges had
relative directional differences of 5.63e-7 (convertible steady), 5.58e-7
(convertible transient) and 1.41e-9 (confined transient) at a perturbation of
1e-4. The 2 × 48 × 96 transient case gave these single warmed measurements
in seconds. Total includes forward, binding and reverse. The benchmark counts
dense field slots including masked and prescribed entries.

| Case | Build | Forward | Bind | Tangent | Reverse | Total | Reverse iterations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Confined | .0064 | .386 | .0019 | .198 | .205 | .592 | 24 |
| Convertible | .0078 | .457 | .0025 | .286 | .300 | .760 | 35 |

These figures exclude transient trajectory replay. CUDA parity requires the
hardware-gated test. No changes to solver defaults or forward acceptance.

## Fixed-geometry checkpoint reuse

Call `op.refresh(conductivity_changed=False)` at a new accepted step within the
same solver workspace, followed by `state = op.checkpoint()`. Calling
`op.restore(state)` restores the derivative inputs and face slopes only.
The current forward solution is unchanged. Keep grid, NPF cell types, active
and prescribed masks and conductivity fixed across this window. Cell fields
include head, previous pressure head when transient, storage properties,
GHB fields and the local combined restraint. No face matrix, Krylov basis or
factorisation is saved per step. Use `state.memory_bytes` to measure device
storage. The same approximate preconditioner is applied across the window.
For changing topology or long schedules replay from head checkpoints instead.

`op.objective_gradient(residual, weights)` takes the simulated minus observed
head grid and inverse standard deviations. For general observation operators
apply their transpose to the weighted residual and call `op.vjp` directly.

## Boundary discharges and barriers

With `boundary_flows=True`, JVP appends a dictionary of realised discharge
changes, positive out of groundwater. For the VJP supply a matching
`boundary_forcing` dictionary. GHB uses the flattened grid. DRN, RIV and EVT
use the solver's stable cell-sorted record order including repeated locations.
Each flux includes direct parameter effects as well as the head response.

* `drn` controls are conductance and elevation per record.
* `riv` controls are conductance, stage and riverbed elevation.
* `evt` controls are maximum volumetric extraction, surface elevation,
  extinction depth and surface fraction. Internal segment knots stay fixed.
* `hfb` takes one signed hydraulic characteristic per input record in its
  original order. The derivative includes either added series resistance or a
  negative-characteristic multiplier. Zero and repeated faces raise errors.

Use forward replay for DRN, RIV and EVT records. The short fixed-geometry
checkpoint is restricted to steps without those lists. The independent
joint test changes active and inactive drains, river regimes, linear and
segmented evaporation, two barrier orientations, GHB and hydraulic fields.
