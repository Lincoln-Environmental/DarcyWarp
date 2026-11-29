# SFR and EVT implementation on dev

DarcyWarp routes MF6 SFR reaches inside the 3D `mf6_6_6_2_npf` groundwater
solver. Every nonlinear residual evaluation uses the current groundwater
heads and reroutes the network, including line-search trials. Warp CPU and
CUDA execute the physical calculations in FP64. The MF6 executable is used
for comparison runs only.

## Supported inputs

| Input | Current support |
| --- | --- |
| Grid | Layered structured 3D DIS. Several reaches can exchange with the same free cell. Exchange is suppressed on prescribed-head and inactive cells. External reaches carry water through the network. |
| Hydraulics | One-point wide rectangular reaches and MF6 TAB6 cross sections with per-segment Manning multipliers. Conductance uses wetted perimeter, and groundwater head is clipped at the streambed bottom. |
| Routing | Steady native midpoint iteration, kinematic-wave channel storage, splits and confluences, destination-based USTRF, four diversion priorities and external outlets. |
| Stress data | Inflow, rainfall, wetted-area evaporation, signed runoff, `STATUS`, `STAGE`, diversions, `UPSTREAM_FRACTION`, `MANNING`, `BEDK`, period-selected TAB6 cross sections, initial stages, Manning unit conversions and eligible scalar TS6 values. Settings inherit by reach and keyword. |
| Groundwater EVT | EVT list and EVTA array input, linear and segmented extinction, specified surface-rate fractions, eligible scalar TS6 and mapped volumetric rates. |

SFR auxiliary input columns and actual MVR transfers remain unsupported. The
SFR `MOVER` registration flag is accepted when the simulation has no MVR
package. Additional model
dependencies such as LAK, UZF, HFB and transport are subject to the MF6
importer's package checks. A 2D coupled SFR interface and legacy SFR2 model
import are pending.

## Numerical implementation

- The steady hybrid iteration follows `sfr_calc_steady`. In depletion cases,
  MF6 can accept a bracketed depth before the unconstrained midpoint Manning
  equation closes. The initial port overestimated stage by 0.01753 m in the
  0.01 L³/T inflow case.
- The tabular depth iteration uses the native finite difference. When
  cancellation makes the derivative zero or that iteration runs out of
  iterations, DarcyWarp brackets the same Manning discharge equation. MF6
  6.6.2 can accept an extreme depth in this case.
- The NPF–SFR Jacobian approximation follows `sfr_fn`. Each reach is perturbed
  locally with upstream flows held fixed. The complete routed residual is
  evaluated when accepting a groundwater state, including dependencies on
  heads in upstream cells.
- Accepted channel state contains the preceding upstream and downstream
  discharge per reach. Trial evaluations read that state and use scratch
  results. Rejected steps retain the preceding endpoint state. The
  `sfr_state()` and `restore_sfr_state(states=...)` methods expose immutable
  checkpoints validated against geometry, connectivity and reach order.
  Resident histories update flow and timing buffers before the next
  previous-state preconditioner evaluation. Accepted flows advance on device
  after public acceptance. Subsequent steps reuse those device buffers when
  the corresponding host checkpoint still owns the state.
- The native MF6 6.6.2 STORAGE budget has an upstream defect. The
  `kinematic_storage` function references `DONE` without importing it, and
  its low-Courant expression has the opposite sign to a release budget.
  DarcyWarp's `storage` is positive for release and uses the accumulation
  term in `kinematic_residual`. `storage_volume` follows the separate MF6
  VOLUME auxiliary based on wetted surface area times midpoint depth.
  `kinematic_residual` is the volumetric continuity residual. The constrained
  solver rejects a state with unresolved continuity at zero discharge.
  Channel storage is accounted for separately from groundwater STO.
- Independent Python and NumPy endpoint checks evaluate the actual device
  outputs for Manning depth, capped exchange, atmospheric fluxes, continuity,
  routing, storage and sign equality. The JSON report retains maximum, RMS and
  signed network residuals alongside the groundwater acceptance metrics.
  The independent groundwater check computes its local SFR derivatives in
  bulk on Warp CPU. It evaluates the groundwater equations independently of
  the production CUDA residual.
- Device geometry, CSR, forcing and scratch buffers persist across nonlinear
  evaluations. CUDA graphs are enabled by default. Set `SFRPackage(use_graph=False, ...)`
  to disable routing graph capture. Consecutive singleton levels run in one
  kernel lane. Independent reaches run in parallel and sparse reach entries
  scatter their exchange to groundwater cells.

## Public API and outputs

Use `Reach` and `SFRNetwork` to define geometry and topology. Construct
`SFRPackage(network=..., inflow=..., lateral=...)` and pass it in
`build_from_layers(sfr_packages=...)`. For forcing changes, call
`update_sfr_packages(packages=...)` with the same network object and the new
package inputs. `storage_weight` enables channel storage in transient NPF
steps. Supply `initial_stage` if the stream starts wet. See the docstrings in
[`physics/sfr.py`](../DARCY_WARP_PACKAGE/physics/sfr.py) for parameter units.

Exchange is outward-positive from groundwater. A positive `exchange` is a
gain to the stream, and `groundwater_rhs` contains equal-and-opposite
contributions, summed by cell. `sfr_reaches` in `darcywarp_report.json` keeps
reach-number order and includes stage, depth, upstream flow including
external inflow, downstream flow before diversion, external outflow,
individual connection and diversion flows, realised rainfall, runoff and
evaporation, exchange and channel storage. External outflow is the remainder
after actual connected transfers. Discharges use the original model's
volumetric units.

## Verification scope

The regression suite compares CPU and CUDA routing with native MF6 6.6.2
for rectangular gaining, losing, dry and supply-limited reaches and coupled
split/confluence models with shared groundwater cells. Additional tests
cover the four diversion priorities, negative runoff, tabular Manning
inversion, transient storage separation, restart and rejected timestep
ownership. List EVT and array EVTA are checked together in a transient
native MF6 model containing WEL, recharge, GHB, DRN and RIV.

    python -m pytest -q tests/test_sfr_port.py tests/test_sfr_history.py tests/test_mf6_import.py
    DARCYWARP_TEST_CPU_ONLY=1 python -m pytest -q tests/test_sfr_port.py tests/test_sfr_history.py tests/test_mf6_import.py

For a disposable copy of an unchanged MF6 input workspace, run the benchmark
driver below. It keeps solver timings and common saved head, stage, budget
and observation errors, including partial results on rejected steps.

    python -m working_tests.benchmark_sfr \
      --model-directory /path/to/copied-model --output /path/to/results \
      --mf6 /path/to/mf6 --device cpu --device cuda:0

Use the official 6.6.2 autotest checkout with its Python dependencies
installed to reproduce the suite results.

    python -m working_tests.verify_official_sfr \
      --autotest /path/to/modflow6/autotest --module 'test_gwf*sfr*' \
      --output /path/to/official-results --mf6 /path/to/mf6 --device cpu --device cuda:0

Create a separate synthetic scale benchmark for both solvers.

    python -m working_tests.build_sfr_benchmark --output /path/to/workspace \
      --rows 500 --columns 1000 --reaches 3000 --transient-steps 3

Add `--branching` to use repeated splits and confluences. The benchmark
driver above compares the shared generated input files.

Measure the routing queues independently of groundwater Krylov iterations.

    python -m working_tests.benchmark_sfr_routes \
      --model-directory /path/to/workspace --output /path/to/routing.json \
      --device cpu --device cuda:0 --repetitions 30

The [per-case official results](../benchmark_results/sfr_mf662_audit/official_cases.jsonl)
cover 48 original upstream GWF test cases. Both backends completed 25. The
importer excluded 19 for missing packages, discretizations or groundwater
formulations. Four original negative tests terminated with errors in native
MF6. Several cases save only stream observations. The report records head
errors only at saved native head records.
The SFR, MF6 importer, 2D and 3D groundwater and native-parity regression
suite passed 155 tests with three skips in the CUDA-enabled run. The clean
Warp CPU run passed 152 tests with six skips.

The unchanged official `sfr-wetperim` case had maximum evaporation and outlet
errors of `6.83e-8` and `1.55e-7` in original volumetric flow units. Its free
groundwater component has a nearly uniform head datum difference of
`0.01751` in model length units. Subtracting each run's spatial mean leaves
a maximum difference of `2.27e-7` or less. The raw head error is retained
in the report.

`ex-gwf-sfr-p01` completed in native MF6. Both Warp backends accepted steps
1–93 and reached the nonlinear iteration limit at period 3, step 43. The
two common saved head records had maximum error `9.12e-8 ft` and RMS
`4.53e-8 ft`. The maximum independent reach continuity residual at the
last accepted step was `1.15e-14 ft³/s`. The rejected step had a groundwater
physical RMS residual of `0.1174 ft³/s`.

## Coupled solve timings

The synthetic serial case uses two layers, 1,000,000 active groundwater
cells, 3,000 stream reaches, one steady step and three transient steps.
All three solvers used the same stored MF6 inputs and accepted all four
steps. Measurements used an Intel Core Ultra 9 285K, RTX 4070 Ti SUPER,
Warp 1.17.0 and native MF6 6.6.2. The Warp runs used a warm kernel cache,
FP64 physical calculations and the existing FP32 K-cycle preconditioner.
The native wall-clock profiler measures the `Solve` interval and the Warp
timer covers residual assembly, Newton iterations and the K-cycle/FGMRES
solve. Both exclude loading, model conversion, solver setup and output.
Warp's additional endpoint audit is measured separately. The native timing
build used GCC 16.2.0. Its heads matched the stock Intel Fortran build to
`1.85e-12 m`. Pass `--native-timing-listing` the listing from the timed run
to include the comparable solver clocks in the JSON report. The
[native timing patch](../working_tests/mf6_662_wall_profile.patch) enables
these clocks in a reference build.

| Metric | Native MF6 | Warp CPU | Warp CUDA |
| --- | ---: | ---: | ---: |
| Coupled iterative solve, s | 96.23 | 24.75 | 1.54 |
| Separate Warp independent acceptance, s | — | 4.00 | 4.02 |
| Newton / Krylov iterations | — | 10 / 70 | 10 / 61 |
| Warp allocator peak, MiB | — | — | 1,570 |
| Maximum head error against stock MF6, m | — | 3.27e-7 | 3.29e-7 |
| RMS head error against stock MF6, m | — | 2.06e-7 | 2.08e-7 |

The CUDA nonlinear solve was 62× faster than the profiled native MF6 run
and 16× faster than Warp CPU on this model. The steady CUDA step took
0.97 s, followed by three transient steps between 0.19 and 0.20 s.
Production CUDA assembles,
routes and couples SFR at each changed Newton head. The final reference
check uses bulk Warp CPU routing, and the independent NumPy evaluator checks
the actual device stream results. The high-Courant branch defers downstream
depth inversion until it needs the midpoint depth for exchange.

In an isolated first-period routing batch on the same chain, CUDA graph
replay took 161 ms per route, down from 392 ms. Warp CPU took 1.64 ms per
route. This measures the serial dependency chain directly. The coupled
CUDA speedup chiefly comes from accelerating the larger groundwater solve.
Run-specific errors and measurements are available for the
[million-cell serial case](../benchmark_results/sfr_mf662_audit/serial_million.json),
its [isolated routing test](../benchmark_results/sfr_mf662_audit/serial_routing.json)
and the [50-reach transient branching case](../benchmark_results/sfr_mf662_audit/branching_50.json).
The small branching case took 2.27 ms in the timed native solver, 37.7 ms
on Warp CUDA and 131 ms on Warp CPU.
For the million-cell CUDA solution, the maximum independently evaluated
reach continuity residual was `6.01e-11 m³/day`, the largest absolute net
network residual was `8.06e-8 m³/day`, and the groundwater–stream exchange
aggregates balanced to the reported precision.

## Reference sources and remaining qualification

- [MF6 6.6.2 `gwf-sfr.f90`](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterFlow/gwf-sfr.f90),
  [steady](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterFlow/submodules/gwf-sfr-steady.f90),
  [constant](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterFlow/submodules/gwf-sfr-constant.f90),
  [transient](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterFlow/submodules/gwf-sfr-transient.f90),
  [routing residual and storage](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/ModelUtilities/GwfSfrCommon.f90),
  and [cross-section routines](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/ModelUtilities/SfrCrossSectionUtils.f90).
- The official [NWT 1.3.0 `gwf2sfr7_NWT.f`](https://github.com/MODFLOW-ORG/mfnwt/blob/d21872ae899b2401680a7213211f774443521853/src/gwf2sfr7_NWT.f)
  provides `CALCUNSATFLOBOT`, `CALC_UNSAT_INFIL` and `TRAILWAVE`. The existing
  legacy routines cover bed-bottom capacity and rectangular infiltration.
  The Warp wave initialization computes moisture-dependent conductivity and
  native trailing-wave groups. Wave propagation and interactions, unsaturated
  storage, changing groundwater elevation, delayed recharge and coupled
  legacy SFR2 solves remain pending. The official `Sfr2weltab` input
  completed in native MODFLOW-NWT. Coupled DarcyWarp SFR2 qualification
  is paused.
- The local Middle Humboldt River Basin model has 1,583 SFR reaches on a
  6 × 428 × 329 grid. Its original namefile requires HFB6. This qualifies as
  an import dependency gap. No package was removed for comparison.
- The million-cell benchmark is synthetic. Published regional agreement,
  2D coupling and end-to-end legacy SFR2 agreement remain open.

See [third-party notices](../THIRD_PARTY_NOTICES.md) for USGS attribution and
licensing.
