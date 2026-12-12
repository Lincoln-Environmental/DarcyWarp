# Native transient transport products

Import `TransportStep` from `DARCY_WARP_PACKAGE.transport_adjoint`. The entry point accepts
an initialised FP64 Warp `TransientTransportSolver` and one water interval.
The trial uses the production forward backend and leaves its accepted fields
and clock unchanged. Use a dedicated solver and immutable forcing for the
duration of the calculation. The implicit step shares the backend Krylov
workspace, so concurrent products on the same solver are unsupported.

```python
import numpy as np
from DARCY_WARP_PACKAGE.transport_adjoint import TransportStep

step = TransportStep.from_interval(solver, interval)
direction = {"mass": np.ones(step.n)}
d_concentration = step.jvp(direction)["concentration"].numpy().copy()
mask = np.zeros(step.n)
mask[well_cell] = 1.0
gradient = step.vjp({"concentration": mask})
d_well_d_mass = gradient["mass"].numpy().copy()
objective, gradient = step.objective_gradient(
    {"concentration": np.full(step.n, measured)}, {"concentration": mask}
)
```

`values` contains the trial endpoint. Products return borrowed Warp arrays.
Copy any result needed after the next product of the same kind. Inputs may
be same-device FP64 arrays or matching NumPy fields in native flattened
order. Unknown names raise an error. Omitted directions and observation
weights are zero. The objective is half the sum of squared weighted errors,
with weight fields supplied for each selected output. Finite targets are
required even where the supplied weight is zero.

## Independent variables

- `mass` is entering cell inventory, including any dry stock. `water` and
  `candidate_water` are entering and ending physical water volumes. Given
  entering wet concentration C and water W, supply dM = W dC + C dW.
- Stage controls are `source` (injected mass per time plus loading),
  `extraction` (water removed per time), `water_flow` (signed volumetric
  face rate), `inflow` (boundary concentration), `coefficients` and `offset`
  (the prepared dispersive flux stencil and affine term). Prefix each key
  with `start_` or `end_`. Use `step.inputs` for shapes and available keys.
  A constant source in SSPRK2 enters both stages. Sum those two VJP fields
  for the corresponding rate gradient. Face ordering is x, then y, then z.
- Backward Euler uses only ending stage rates. A wet/dry event selects the
  production implicit upwind step even when SSPRK2 is configured. The
  reported concentration is zero in dry cells. The conservative inventory
  can remain nonzero.

## Numerical contract

SSPRK2 differentiates both Euler stages, upwind or MUSCL reconstruction,
the selected monotonised central slope, the nonnegative trace bound,
outgoing-mass donor factors and the final inventory blend. Warp transposes
linear direction kernels. The implementation uses no coloured probing.
Backward Euler solves A dc = db - (dA)c at the converged auxiliary state.
The reverse solution uses the transposes of the native face flux and
transient action kernels and the same diagonal preconditioner. Both use
the production restarted FGMRES. Inspect `step.metrics` and, for implicit
products, `step.implicit.info` for iteration counts and true residuals.
Failure to converge raises an exception.

Derivatives hold grid geometry, active mask, dry/retained rows, dispersion
sparsity, duration and branch choices fixed. At zero flow the left donor is
selected. A flat or sign-changing reconstruction has zero slope derivative.
Ties are branch derivatives and can differ from a two-sided perturbation.
A required substep or unsupported precision fails explicitly.

The generic interval interface takes already assembled coefficients. Changes
to dispersion and water content must include the derivative of face
conductance. For example, the test independently differentiates the harmonic
mean on an isotropic grid. There is no automatic conversion from hydraulic
model controls to receipt derivatives in this interface. Tests in
`tests/test_transport_adjoint.py` compare against independent accepted
native runs with two perturbation sizes, both advection schemes, backward
Euler, an active donor limiter and dry inventory events. These were verified
on Warp CPU with FP64. CUDA was unavailable.

## Live steady NPF water-to-solute derivative

Enable water receipts before solving. Use the latest converged
`mf6_6_6_2_npf` K-cycle state and an initialised, matching Warp tracer.
The following example uses the solver's native time unit of one day.

```python
from DARCY_WARP_PACKAGE.transport import TransientTransportSolver
from DARCY_WARP_PACKAGE.transport_adjoint import NPFTransportStep

model.enable_water_receipts()
head, info = model.solve(return_info=True, **solve_options)
grid = model.transport_grid(head=head, info=info)
options = dict(effective_porosity=0.30, time_unit_seconds=86400.0,
               steady_duration=600.0, injection_concentration=0.2)
packet = model.solute_interval(grid, head=head, info=info, start_time=0., **options)
tracer = TransientTransportSolver(grid, backend="warp", device="cpu")
tracer.reset(0.1, water_volume=packet.water_volume_start)
live = NPFTransportStep(model, tracer, head=head, info=info, **options)
try:
    dc = live.jvp({"conductivity": dK})["concentration"].numpy().copy()
    grad = live.vjp({"concentration": well_weights})
    d_well_d_K = grad["conductivity"].numpy().copy()
finally:
    live.close()
```

The chain uses native hydraulic JVP/VJP with oriented face and boundary
forcing. It accounts for the fixed-head reaction balancing all physical
cell sources, separate positive and negative exchange, extraction excluding
evaporation, and initial cell mass equal to concentration times pore volume.
Opposing well entries retain their individual signs and entry order.
`source` is the volumetric RHS before prescribed wells and areal recharge.
`recharge` is a horizontal depth rate. `wel` is a vector of prescribed
entry rates. GHB, packed boundary entries, fixed heads, K and HFB controls
follow the NPF derivative layouts. `effective_porosity`,
`initial_concentration`, `injection_concentration`, `mass_loading` and
`evaporation_fraction` are cell fields. Mass loading is mass per interval.
Inputs and their gradients are in native top-first DIS order, with a
trailing three components for K. Concentration and mass outputs are in
ascending transport order. The converter handles horizontal row reversal.
Pass `include_head=True` for simultaneous hydraulic and tracer observations.
The optional `head` field uses flattened native DIS order and has zero
values and weights on inactive cells. Its terminal seed combines with
transport flux derivatives before solving the hydraulic transpose.

Routed SFR uses the native pressure and routing solve. The aquifer receipt
uses minus the signed exchange with the stream. A reach without a connected
cell still routes water downstream, and multiple connected reaches can
share an aquifer cell. Use the packed `sfr` controls and related fields
from `NPFLinearization`. Stream inflows to groundwater carry the specified
cell injection concentration. Channel solute transport is outside this
interface. On a confluence with an unconnected reach, a fixed stage and
two connections to one cell, the isolated SFR perturbation gave relative
errors below 3.6e-7 against full-forward concentration and mass changes.

Transport may subcycle over the same water receipt. The native solver
determines the accepted time grid. Set `transport_checkpoint_budget`
(default 4) to bound the number of saved inventory states. In a subcycled
run inspect `live.transport.diagnostics` for the accepted, rejected and replayed
step counts, peak number of saved states and numerical device bytes per
checkpoint. These exclude the current linearisation and solver workspaces.
One hydraulic tangent or transpose solve serves the full transport interval.
Four-step SSPRK2 and backward Euler checks gave relative errors below
1.52e-10 and 2.60e-8 respectively. At fixed step lengths the controls
include one `mass_loading` field over the entire interval.

The live interface supports steady confined orthogonal 3-D NPF with zero
dispersion. The production converter’s restrictions on moving geometry and
unmatched elastic storage still apply. Zero signed source entries select the injection branch.
A zero signed face rate selects the transport left donor. At a switching
point validate that branch with a one-sided perturbation.

`tests/test_npf_transport.py` exercises the actual receipt converter, opposing
wells, GHB, CHD, DRN, RIV, SFR, recharge, hydraulic and direct tracer fields on
a two-layer grid with inactive cells. Single-step directional relative errors
were below 1.3e-10 for joint controls and 1.5e-8 for isolated hydraulic
changes. An equal-head vertical face test gave 9.4e-8 or better on the
selected side and demonstrated why a centred perturbation spanning two
donors disagrees.
