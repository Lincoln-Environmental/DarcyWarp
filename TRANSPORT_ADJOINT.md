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
