# Native NPF662 derivatives

After a converged K-cycle or [packed V-cycle](NPF_PACKED.md) step, import `NPFLinearization` from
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
storage tangent and the forward multigrid hierarchy. Packed solves retain
DIS indexing for all parameters and outputs. FGMRES and the packed CPU
PCG path check the true row-scaled residual. The transpose is assembled as
an action on both directed face contributions before row scaling.
A single scalar gradient needs one linear solve, independent of field count.
The derivative is local to the accepted active set. Check perturbations near
switches. The stress and routed stream interfaces below include both
state-mediated and direct flux derivatives.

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
GHB fields and the local combined restraint. Each checkpoint also saves
changing DRN, RIV, reducing WEL and EVT records, plus SFR hydraulic inputs,
entry channel histories, converged endpoints and branch diagnostics. Restore
recomputes local reach slopes. It leaves the forward channel state intact.
Keep HFB characteristics, face connectivity and the stream graph fixed.
No face matrix, Krylov basis or factorisation is saved per step.
`state.memory_bytes` counts owned Warp array capacities, excluding shared
graph topology, session scratch and Python overhead. The same approximate
preconditioner is applied across the window. Bound the number of checkpoints
and replay the forward session from head and channel checkpoints for longer
schedules. The single-step interface leaves scheduling to its caller.

`op.objective_gradient(residual, weights)` takes the simulated minus observed
head grid and inverse standard deviations. Either array can be a flattened
FP64 Warp field. The device path reuses the solve scratch for weighting and
reads back a scalar objective. Set `device=True` to retain the gradients on
the device. For general observations apply their transpose to the weighted
residual and call `op.vjp` directly.

## Boundary discharges and barriers

With `boundary_flows=True`, JVP appends a dictionary of realised discharge
changes, positive out of groundwater. For the VJP supply a matching
`boundary_forcing` dictionary. GHB uses the flattened grid. DRN, RIV, reducing WEL and EVT
use the solver's stable cell-sorted record order including repeated locations.
Each flux includes direct parameter effects as well as the head response.

* `drn` controls are conductance and elevation per record.
* `riv` controls are conductance, stage and riverbed elevation.
* `evt` controls are maximum volumetric extraction, surface elevation,
  extinction depth and surface fraction. Internal segment knots stay fixed.
* `reducing_wel` controls are positive requested withdrawal, upper and lower
  thresholds. In the cubic transition with normalized height t, the control
  slopes are t²(3−2t), −t times the head slope, and (t−1) times that slope.
  The returned discharge is realised withdrawal, positive out of the aquifer.
* `hfb` takes one signed hydraulic characteristic per input record in its
  original order. The derivative includes either added series resistance or a
  negative-characteristic multiplier. Zero and repeated faces raise errors.

The independent joint test changes active and inactive drains, river regimes,
linear and segmented evaporation, three withdrawals on the same cell spanning
all reduction regimes, two barrier orientations, GHB and hydraulic fields.

## Routed streams

Multiple device-routed SFR networks can exchange water with the same steady
or transient NPF aquifer. Wide and tabular sections are supported. Supply, exchange and discharge propagate
through the full reach graph. Distributaries use the authored fractions.
Repeated groundwater-cell indices accumulate exchange. Pass an `sfr` field
of shape (reaches, 5) with columns for external inflow, runoff, rainfall
(all volumetric rates), streambed K and Manning n. The `sfr` entry returned
by `boundary_flows=True` has three columns for depth, downstream discharge
and aquifer-to-stream exchange. Use the same columns for `boundary_forcing`.
Stage has the depth derivative at fixed bed elevation. Stream depletion can
be formed by differencing discharges and their derivatives from two
independent pumping scenarios sharing the parameterisation.

Pack reaches in solver package order and within each package in native
reach order. `sfr_evaporation` and `sfr_stage` follow this same order, with
unused stage rows inactive. Concatenate diversion entries separately. Only
storage-enabled packages contribute rows to the two-column history and
endpoint tables. Device views share the packed buffers. Each network has
its own routing graph while all exchanges sharing a groundwater cell enter
the same physical tangent or transpose solve.

Let u be upstream flow, l lateral inflow, d depth, Q Manning discharge and
g the signed stream gain. For wet wide rectangular flow the accepted balance
is Q(d) = u + (l + g)/2. With wetted conductance C and direct gain change r
at fixed depth, the tangent is

    δd = (δu + (δl + r)/2 + Q δn/n) / (5Q/(3d) + C/2)
    δg = r − C δd
    δout = δu + δl + δg

The adjoint visits levels in reverse order. The hydraulic Krylov actions
remove the local stream slope used in the original forward preconditioner
and add the full routed derivative or its transpose. The original Newton
assembly still evaluates its own local perturbation. The new derivative
sweep does not use it to approximate routing.

Additional packed controls are `sfr_evaporation` (potential depth rate per
reach), `sfr_stage` (per reach, fixed stages only), and `sfr_diversion` in
network diversion order. Rates allocated by EXCESS, FRACTION, THRESHOLD and
UPTO use the remaining supply after preceding diversions. Linearization
selects the accepted branch, including runoff and evaporation limits.
Tabular area, perimeter, top width and conveyance slopes include sloping
segments and adjacent walls. Section geometry, routing topology and ordinary
edge fractions are fixed.

With channel storage, `sfr_previous` has columns for entry upstream and
downstream endpoint discharges. The corresponding observation `sfr_state`
contains the two accepted endpoints. Pass its JVP to the next step as
`sfr_previous`. Pass the next step's `sfr_previous` cotangent back as
`boundary_forcing={"sfr_state": seed}`. Link head history separately via
`previous`. A steady step resets head history and passes the original
upstream endpoint through unchanged. Initial endpoints supplied to this
operator are independent. Include the initial-stage to discharge derivative
separately if that mapping depends on the calibrated parameters.

For old inlet and outlet a, b and new values u, v, differentiate the
accepted kinematic residual multiplied by reach length L. Write A(x) for
the area at inverse Manning depth D(x), w for storage weight and dt for the
accepted step. The residuals in order of increasing Courant regime are

    w(v−u)+(1−w)(b−a) + L/(2dt) [A(u)+A(v)−A(a)−A(b)] − l − g
    v−u + L/dt [A(u)−A(a)] − l − g                       (Courant > 1)

Both use d = [D(u)+D(v)]/2, including the dependence of D on roughness.
The active Courant branch is fixed. Differentiate the local continuity
equation implicitly for v and then d, including evaporation and exchange.
Only the small reach-local derivatives are reused across Krylov iterations.

Dry and nearly dry channels use the native branch rules. A prescribed stage
below the bed passes its supply downstream. A depleted fixed stage loses all
available supply to the aquifer and cancels evaporation. Inactive reaches have
fixed zero hydraulic outputs. The bed conductance and wetted surface width
use their distinct smoothing derivatives. At a zero downstream discharge,
the tangent uses the endpoint depth as the unknown, with the right-hand
area slope from the bottom width and zero discharge slope.

At zero discharge the inverse Manning slope can be infinite. On a dormant
reach hold that inlet and any exactly balanced zero supply fixed. At a dry
history endpoint hold its discharge fixed. Nonzero JVP directions through
these switches raise an error and the corresponding cotangents are projected
out. Inspect `op.diagnostics["sfr_fixed_dry_history"]` for this restriction.
For a transient channel, the optional `sfr_previous_depth` control instead
perturbs the two **hydraulic depths implied by the old discharges**, holding
current geometry and roughness fixed. For a wet endpoint, use either this
control or `sfr_previous` for the same physical perturbation. For a dry
endpoint use a one-sided increase in depth. Even where the implied discharge
changes only at higher order, the area can have a finite first derivative.
This is not an initial-stage parameter. When initializing from stages,
apply the derivative of the actual initial-stage to discharge mapping,
including any smoothing. A dormant pointed bed or onset of groundwater
emergence can lack a regular depth root. Opening such a branch is rejected.
Host routing on a different device is unsupported.

Depth inversion of tabular sections now interpolates within the final
bisection bracket, preserving the same Manning certificate and all downstream
acceptance criteria. This avoids a zero wave speed caused by the two nearby
discharges in the native Courant calculation returning the same rounded
depth. In a CPU sweep of 1,001 wet discharges from 1 to 2.8 on the test
trapezoid at depth tolerance 1e−12, zero wave speed occurrences fell from
493 to zero. Maximum discharge residual fell from 1.18e−12 to 1.33e−15.
Run `python -m working_tests.sfr_tabular_rating` to compare with the
analytical trapezoid rating curve. Maximum relative wave speed error was
0.00123 for the native 9.99e−13 discharge interval, where subtraction of
nearly equal areas limits precision. This diagnostic measures the forward
Courant estimate independently of the implicit derivative checks.

With channel storage, the six-reach CPU full-forward checks at step 1e−4
gave relative stream and endpoint errors of 6.53e−10 at Courant 0.26–0.45,
8.42e−9 on the high Courant branch and 5.06e−9 for steady initialization.
The latter two cases include a sloping tabular section, wet evaporation,
a specified stage and sequential FRACTION and UPTO diversions. The two-step
rectangular restart test changes reducing wells, streambed K and forcing
between steady and transient solves and restores the earlier checkpoint for
the reverse sweep. Joint relative error was 5.70e−7 and the absolute
transpose discrepancy was 1.05e−12. The same restart on the
tabular section now passes at unchanged depth tolerance 1e−12, with joint
relative error 5.70e−7 and transpose discrepancy 5.59e−13. A separate network
with a dry upstream arm, depleted fixed stage, runoff-fed zero inlet and
shallow wetted section gave stream errors of 1.12e−8 without channel storage
and 9.24e−9 with storage. A one-sided full-forward test at zero previous
discharge gave 3.26e−8 relative error for the hydraulic depth control.
The low Courant version with a wet inlet and dry outlet gave 2.71e−9.
An eleven-reach test across three networks sharing cells used one
steady-only package between two transient packages. Its relative stream
error was 7.97e−9 and its transpose discrepancy was 3.16e−13 after
checkpoint restoration.

The six-reach test checks two merging arms and a repeated cell. Relative
directional errors for the stream outputs at a 1e-4 perturbation were
1.23e-9 (steady) and 1.20e-9 (transient aquifer). A separate CPU run with
`run(96, 48, streams=True, gradients=True)` in the benchmark used 9,216
convertible/confined cells and 94 reaches. Preparation took .0088 s, forward
.517 s, binding .0034 s, tangent .285 s and reverse .282 s (34 Krylov
iterations). Total .802 s excludes preparation and diagnostic tangent.
The joint head and flow error was 1.32e-6, with 1.65e-10 for stream outputs.

## Larger independent CPU checks

From an importable checkout call `check_network()` and
`check_network(512, 256)` in `working_tests.npf_adjoint`. Both use a
transient two-layer heterogeneous NPF aquifer with convertible upper cells,
steady routing, a confluence, groundwater pumping and a repeated stream cell.
The script measures one pullback of a weighted sum of heads and flows and
checks it against two independent full forwards. The centred direction
perturbs all supported base fields together, including the stream controls.
These are solver tests, with no optimiser, prior or ensemble construction.

| Cells | Free cells | Reaches | Build s | Forward s | Bind s | JVP s | Reverse s | Forward + bind + reverse s | Peak process MiB | Joint relative error | Stream relative error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 65,022 | 254 | .157 | 3.042 | .025 | 1.909 | 1.867 | 4.933 | 476 | 1.16e-6 | 8.84e-11 |
| 262,144 | 261,118 | 510 | .235 | 12.091 | .094 | 7.568 | 7.912 | 20.097 | 999 | 1.23e-6 | 1.10e-10 |

Both cases used one transpose solve of 37 Krylov iterations. The larger
case had 1,305,590 free-cell entries across Kx, Ky, Kz, Ss and source alone.
The script reports 2,623,990 allocated control slots when counting every
field including inactive or fixed entries. These counts do not establish
identifiability. Peak RSS uses Linux ru_maxrss through the gradient, including
the Python process and warmed kernels. The single CPU was shared with
regression work. Timings include other work on the CPU and should only be used to assess scale.


## Transient channel storage benchmarks

Run `check_network(96, 48, storage=True)` and
`check_network(256, 128, storage=True)` in the same module. Each row measures
one accepted coupled transient step on Warp 1.17 CPU after warmup. The last
two columns use full forward central differences at 1e−4. Slots include
fixed, inactive and history entries. Timings are single shared-CPU runs,
excluding calibration, full trajectory replay and independent perturbations.

| Cells | Reaches | Slots | Build s | Forward s | Bind s | Tangent s | Reverse s | Total s | Krylov iterations | Peak process MiB | Joint error | Stream error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9,216 | 94 | 92,818 | .009 | .455 | .005 | .250 | .262 | .722 | 34 | 364 | 1.32e−6 | 5.88e−11 |
| 65,536 | 254 | 657,138 | .049 | 2.327 | .015 | 1.735 | 1.717 | 4.060 | 37 | 520 | 1.16e−6 | 5.01e−11 |

Total is forward + binding + reverse for a weighted scalar sum. Reverse
cost was 0.58 and 0.74 times forward time respectively, with one transposed
hydraulic solve per scalar gradient. No CUDA measurements were made.

## Observation errors and stale steps

The default objective remains weighted least squares. Where the measurement
model allows occasional large errors, set a positive soft-L1 cutoff in
standard deviations. The following example uses a 10 mm standard deviation
with heads in metres.

```python
op = NPFLinearization(solver)
try:
    value, gradient = op.objective_gradient(
        simulated - observed, weights=100.0,
        fields=("conductivity", "source"), cutoff=2.0,
    )
finally:
    op.close()
```

For a standardized residual `r = weight * (simulated - observed)` and
cutoff `c`, the cost per observation is `c² (sqrt(1 + (r/c)²) - 1)`.
The derivative with respect to r tends to ±c. Multiply by the weight
again before using it as the head seed. The host helper
`observation_loss(r, cutoff=c)` returns summed cost and the derivative
with respect to r for arbitrary observation arrays. The device path
uses the same loss with a single reduction. Use finite values at every
cell, with zero weight at unobserved cells. Raw heads and simulated
discharges remain unchanged by this choice of objective.

Each accepted solve has a distinct identity even if iteration counts
repeat. Re-solve after changing forcing or conductivity. Refresh after
each accepted step. Use the default `op.refresh()` when faces change.
A rejected step cannot supply derivatives. Rebuild the derivative if
the solver replaces its workspace. Checkpoints from another operator,
changed faces or changed cell types cannot be restored. The derivative
raises on use after close. Nonfinite direction fields are invalid even
at masked cells.

See the [Freyberg stress tests](benchmark_results/freyberg/dw_comparison/robust/README.md)
for a transient example combining regional and cellwise controls,
uncertain recharge, scattered observation errors and independent native
MODFLOW 6 replays.
