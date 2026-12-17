# SFR and EVT implementation on dev

DarcyWarp routes MF6 SFR reaches inside the 3D `mf6_6_6_2_npf` groundwater
solver and the native 2D thickness-integrated semismooth Newton solver.
The [local refinement solver](grid_refinement.md#blocks-and-quadtree)
uses the same reach routing with (layer, leaf) groundwater addresses.
Every nonlinear residual evaluation uses the current groundwater
heads and reroutes the network, including line-search trials. Warp CPU and
CUDA execute the physical calculations in FP64. The MF6 executable is used
for comparison runs only.

## Supported inputs

| Input | Current support |
| --- | --- |
| Grid | Layered structured DIS, locally refined rectangular DISV cells or a structured 2D grid. Several reaches can exchange with the same free cell. Exchange is suppressed on prescribed-head and inactive cells. External reaches carry water through the network. |
| Hydraulics | One-point wide rectangular reaches and MF6 TAB6 cross sections with per-segment Manning multipliers. Conductance uses wetted perimeter, and groundwater head is clipped at the streambed bottom. |
| Routing | Steady native midpoint iteration, kinematic-wave channel storage, splits and confluences, destination-based USTRF, four diversion priorities and external outlets. |
| Stress data | Inflow, rainfall, wetted-area evaporation, signed runoff, `STATUS`, `STAGE`, diversions, `UPSTREAM_FRACTION`, `MANNING`, `BEDK`, period-selected TAB6 cross sections, initial stages, Manning unit conversions and eligible scalar TS6 values. Settings inherit by reach and keyword. |
| Groundwater EVT | EVT list and EVTA array input, linear and segmented extinction, specified surface-rate fractions, eligible scalar TS6 and mapped volumetric rates. |

SFR auxiliary input columns and actual MVR transfers remain unsupported. The
SFR `MOVER` registration flag is accepted when the simulation has no MVR
package. Additional model
dependencies such as LAK, UZF, HFB and transport are subject to the MF6
importer's package checks. For MODFLOW-2005 and MODFLOW-NWT, use the separate
[legacy SFR2 driver](SFR2.md).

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
- When streams provide the only apparent groundwater restraint, the
  solver assembles the response to uniform head shifts of the coupled
  components using one routing backend per sensitivity check. Joint modes
  are verified with simultaneous perturbations. The 3D solver projects
  the previous or initial datum onto compatible floating modes and checks
  the full physical equations before it applies the correction. Components
  independently grounded by storage or boundaries bypass routed sensitivity.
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
- Production Warp kernels check Manning depth, capped exchange, atmospheric
  fluxes, continuity, routing and storage at the actual candidate endpoint.
  The device check compares signed and gross reach exchange with the
  contributions assembled in groundwater rows. Reports retain maximum, RMS
  and signed network residuals alongside groundwater acceptance metrics.
  The independent NumPy endpoint check and CPU groundwater reference remain
  available through `acceptance_mode`. The NumPy path selects the
  Courant-number branch from the accepted history and current forcing.
- The 3D solver allocates exchange buffers per connected free cell when fewer
  than half of the grid cells receive exchange. Reaches from all packages
  share these buffers. Assembly preserves both gross rates when gains and
  losses cancel. The endpoint audit sums reach rates using a separate map.
  `sfr_routing_work` reports the slot count and exchange buffer bytes.
- Warp CPU traverses the reach levels in one topologically ordered call.
  CUDA graphs are enabled by default. Long rectangular networks with up to
  32 reaches per level, no evaporation and bounded upstream path counts can
  solve intermediate Newton routes in parallel. The predictor supports both
  steady flow and kinematic storage. After up to five corrections, any inlet
  mismatch triggers an ordered sweep that solves affected reaches again.
  On a consecutively numbered chain the predictor doubles the propagation
  distance with two alternating weight arrays. A 3,000-reach chain needs
  12 propagation launches per correction and 47,984 bytes of path weights.
  The general graph previously used 23 launches and 758,156 bytes of path
  data on that chain. These counts exclude the hydraulic solves. For the
  accepted endpoint the solver computes fresh hydraulic solutions and
  checks every inlet in upstream order. A changed inlet triggers a new
  solve even when the difference is only one floating-point increment.
- Set `SFRPackage(use_graph=False, ...)` to disable routing graph capture.
  For hybrid routing, `SFRPackage(routing_backend="cpu", ...)` or
  `run_mf6_model(sfr_routing_backend="cpu", ...)` uses Warp CPU routing with
  sparse transfers and CUDA groundwater iteration, derivatives and acceptance.
  When checking IMS closure, the solver saves only the preceding heads at
  mapped reaches. Each router returns two maxima and a failure flag.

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

For 2D, supply packages to `WarpDarcySolver.build_from_fields(sfr_packages=...)`
or `update_sfr_packages(packages=...)`. Reach cells use `(0, row, column)`.
`solve(formulation="unconfined")` uses the semismooth Newton backend when
SFR is installed. The 2D residual converts areal recharge to volumetric
flow and adds the routed SFR exchange in volumetric units. A history can
provide `sfr_packages_per_period` to change forcing. Restart with the
accepted 2D heads and the channel states returned by `sfr_state()`.
`acceptance_mode` selects device, independent or periodic verification.
The 2D tests cover streamflow-limited infiltration, shared cells, transient
storage, rollback and agreement with a single-layer 3D model in the
fully saturated range where their equations coincide.
In 2D, stream-only components require an independently constrained datum
or a routed sensitivity that supplies absolute restraint.

The workspace runner writes a binary HEAD prefix, a JSON-lines timestep
journal and an atomic accepted checkpoint. Continue an interrupted
workspace using the same inputs and output directory.

    python -m working_tests.continue_mf6_workspace /path/to/model /path/to/output

Use `--existing-heads` once to seed a new run from an older accepted HEAD
prefix when SFR channel storage is disabled. The checkpoint stores the
heads needed by STO and any accepted channel state. The importer reconstructs
inherited stresses, HFB and time-series settings from the original model at
the next timestep. The regional receipt records the checkpoint and original
reference locations.
[Middle Humboldt continuation](../benchmark_results/sfr_mf662_audit/middle_humboldt_continuation.json)

When the standard local Newton approximation stalls, routed SFR recovery
forms finite-difference columns using a single baseline CPU route and
recomputes only the downstream reaches affected by each perturbation.
It retains the original routing kernel and accepts corrections using the
production physical residual. In `ex-gwf-sfr-p01`, the accepted correction
at period 3, step 43 used 33 routing calls, solved 479 reach states and
factored a matrix with 613 nonzero entries. A CUDA run spent `4.87 ms`
constructing the Jacobian and `8.29 ms` in total recovery, compared with
`26.1 ms` and `29.4 ms` using full-network routes. The recalculation still
scales quadratically in the worst case of a single serial chain.
If all ordinary linear directions fail, routed recovery can also use
cuDSS on a CUDA solve. Missing optional CUDA libraries or unavailable
device memory fall back to CPU SuperLU. Both paths require the same
production physical line search and final acceptance.

## Verification scope

The [follow-up audit](../benchmark_results/sfr_mf662_audit/e9bc166_followup.md)
records the original reproducers, native parity gates and repeated timing
measurements after `e9bc166`.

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

The [official comparison report](../benchmark_results/sfr_mf662_audit/official_acceptance.jsonl)
contains 73 primary models, including transport and mover cases, and six
discovery exclusions. Four input tests failed in native MF6 as expected.
Both Warp backends completed 25 original cases and passed the gates for
their available stream comparisons. The other 44 models are listed with
their importer or solver exclusions. Of the 25 completed cases, only
`sfr-wetperim` saves native head results. The comparison gates use a
`1e-6 m` maximum head, stage and depth difference and a native budget
tolerance of `1e-6 + 1e-6 × peak magnitude` in original units. These
comparison gates are separate from the solver's physical acceptance.

The revised wetting comparison classifies finite Newton heads using NPF
saturation and reads native DATA-SAT when available. It reports dry sentinels
separately. The saved Middle Humboldt prefix and USGS rewetting case have
zero wet/dry disagreements in either direction.
[Wetting comparison](../benchmark_results/sfr_mf662_audit/wetting_drying_comparison.json)
[Groundwater face-flow comparison](../benchmark_results/sfr_mf662_audit/wetting_drying_face_flows.json)

The unchanged official `sfr-wetperim` case had maximum evaporation and outlet
errors of `6.83e-8` and `1.55e-7` in original volumetric flow units. The
first steady step has closed groundwater boundaries, no sources and zero
SFR bed conductivity. A uniform head satisfies the steady equations at
any datum in this case. The following transient step retains the preceding
datum through storage. The maximum raw head difference was `0.01751 m`.
The maximum difference after removing the uniform datum was `2.27e-7 m`.
Both errors are recorded in the report.

Native MF6 and both Warp backends completed all 101 unchanged
`ex-gwf-sfr-p01` steps. The three saved native head records had maximum
error `9.11e-8 ft` and RMS `3.85e-8 ft`. A separate native run that saved
heads every step gave maximum error `6.52e-7 ft` and RMS `4.80e-8 ft` over
all 101 steps. Maximum reach continuity and net
network residuals were `1.15e-14 ft³/s` and `2.61e-14 ft³/s`.
At period 3, step 43 the original local correction stalled with groundwater
RMS residual `0.1174 ft³/s`. Evaluating the native endpoint in the DarcyWarp
physical equations gave `1.99e-9 ft³/s` using the preceding DarcyWarp
state. Including downstream exchange response in one sparse recovery
correction reduced the residual and allowed the usual Newton path to
converge. The initial linearisation still uses local MF6-style derivatives.
[p01 comparison report](../benchmark_results/sfr_mf662_audit/p01_acceptance.json)

The unchanged USGS `test028_sfr_rewet_nr` completed all 200 steps on both
backends. Across 41 native head outputs the CUDA maximum error was
`5.53e-7` and RMS was `5.49e-8` in model length units.
[Wetting and drying benchmark](../benchmark_results/sfr_mf662_audit/rewet_nr.json)

A confined test with WEL injection and SFR as the only outlet closed
reach continuity and matched the native heads within `1.52e-9 m` on both
Warp backends. [Stream grounding comparison](../benchmark_results/sfr_mf662_audit/stream_grounding.json)

The unchanged USGS `test029_lgrsfr_parent` standalone parent now converges
from its original initial heads on CPU and CUDA in 115 nonlinear iterations.
When the first Newton update stalled, the solver proposed heads from the
surface-water Manning stage and accepted the proposal only after checking
the original coupled residual. The previous CUDA run stopped at groundwater
RMS residual `0.811`. The new CUDA endpoint has groundwater RMS residual
`2.35e-9` and maximum reach continuity residual `3.33e-16` in model flow units.
The stock MF6 head comparison still exceeds the preferred absolute gate
with a maximum difference of `1.93e-5` and RMS difference of `5.83e-7`.
A separate native run with tighter IMS convergence controls and the same
physical inputs gives maximum/RMS head differences of `1.85e-8`/`3.63e-10`
on CPU and `1.84e-8`/`3.63e-10` on CUDA in model length units.

The upstream example inventory also includes the following exclusions.

| Example | Dependency |
| --- | --- |
| `ex-gwf-sfr-p01b` | LAK, MVR and UZF |
| `ex-gwf-sfr-pindersauera/b` | Nonuniform DIS column widths and a convertible NPF configuration without NEWTON |
| `ex-gwf-drn-p01`, `ex-gwf-sagehen` | MVR and UZF |
| `ex-gwf-lak-p02` | LAK and MVR |
| `ex-gwf-lgr` coupled configuration | Multiple GWF models and GWF–GWF exchange |
| `ex-gwt-prudic2004t2` | LAK, MVR and GWT transport |
| `ex-gwt-synthetic-valley` | DISV, LAK and GWT transport |

## 3D NPF performance check

Run the [convertible aquifer benchmark](../working_tests/benchmark_npf_sfr_runtime.py)
from the repository root with `DARCY_FLOAT=float64 python -m working_tests.benchmark_npf_sfr_runtime`.
It selects CUDA when available. It warms the kernels on a small case before
solving a 4 × 120 × 216 grid with spatially variable conductivity, recharge
and fixed heads on opposite sides. The transient history uses 1, 2 and 1 day
steps with varying recharge and inflow. The existing five-level profile uses
current conductances, FP32 multigrid, FP64 FGMRES and FP64 physical residuals.

One run per revision on one Xeon Platinum 8573C core with Warp 1.17.0 gave
the following numerical solve times. The timer covers residual evaluation
and Newton and Krylov iterations. It excludes import, solver setup, output
and independent verification. The script also prints public solve call times.

| Grid and stream case | Baseline `56f6328` | First pass `552a8b8` | Krylov iterations on both |
| --- | ---: | ---: | ---: |
| Convertible, steady, no SFR | 2.250 s | 1.156 s | 22 |
| Convertible, steady, 1,500 reaches | 2.295 s | 1.205 s | 22 |
| Convertible, three steps with storage, 1,500 reaches | 3.002 s | 1.870 s | 31 |
| Confined, steady plus three steps with storage, 3,000 reaches | 4.709 s | 2.656 s | 44 |

The confined comparison used `build_sfr_benchmark` with 160 rows and 324
columns, then the importer with device acceptance. Heads, stages, flows,
exchange and storage matched the baseline at every saved step. Against
native MF6 6.6.2 the largest head difference was 6.28e-8 m, the largest stage
difference was 5.46e-10 m and the largest exchange difference was
2.71e-9 m³/day. The 1,500-reach cases used 552,720 bytes for exchange
and audit buffers including the extra maps, down from 9,123,840 bytes.
Mixed multigrid device arrays fell from 33,716,944 to 23,355,568 bytes.
These allocations cover only the named parts of the solver.

The 500 × 1,000 two-layer case above also exercised the same importer on
one million cells with 3,000 reaches. Its steady solve took 37.42 s on
`56f6328` and 23.55 s after optimisation, with 41 Krylov iterations in both.
The baseline process was killed at the transition to transient flow.
Resuming it from the steady checkpoint gave identical heads, stream results
and water budgets to the uninterrupted optimised run through all four steps.
The latter took 36.58 s of numerical solve time. The stream exchange buffers
used 4,276,000 bytes instead of 88,000,000 bytes. Both steady measurements
used `MALLOC_ARENA_MAX=1`, `MALLOC_TRIM_THRESHOLD_=65536` and
`MALLOC_MMAP_THRESHOLD_=131072` on this memory-limited host.

### Steady to transient memory use

The MF6 importer writes the heads, package budgets and SFR checkpoint at
the accepted endpoint. It skips the additional full-grid snapshots used by
the public solver's accepted-state accessors. Direct solver and transport
calls retain their normal snapshots. The independent reference builds
sparse matrices only when required. When the grid, properties and barriers
match, the first transient step keeps the reference face arrays and
releases the steady sparse operators. Subsequent steps refresh the storage
and boundary data. The saturated K-cycle updates its storage diagonal in
place when the hierarchy is compatible.

The short vertical line solver keeps the forward sweep local for one,
two, three, four and eight layers. In mixed precision FGMRES stores the
K-cycle corrections in their original FP32 format and converts each value
to FP64 before multiplication. This saves 96 MB of correction storage per
million cells with a restart length of 24. The Arnoldi vectors, physical
equations and convergence checks remain FP64.

The second pass used the same single-core Warp CPU benchmarks with the
same convergence controls. Each row compares one numerical solve per
revision. The solver call includes setup and acceptance but excludes
model construction and translation.

| 103,680 cells | Numerical, `552a8b8` | Numerical, second pass | Solver call, second pass |
| --- | ---: | ---: | ---: |
| Convertible steady, no SFR | 1.231 s | 0.846 s | 1.143 s |
| Convertible steady, 1,500 reaches | 1.252 s | 0.920 s | 1.122 s |
| Convertible storage, three steps, 1,500 reaches | 1.663 s | 1.239 s | 1.538 s |
| Confined steady plus three storage steps, 3,000 reaches | 2.475 s | 1.530 s | 2.113 s |

Heads and stream fields matched the previous revision at every saved
step. The confined case also retained the same budgets and final physical
metrics as the run checked against MF6 6.6.2 above.

For the million-cell transition check, build the input with
`python -m working_tests.build_sfr_benchmark --output sfr_million --rows 500 --columns 1000 --reaches 3000 --transient-steps 3`
and run `run_mf6_model` on CPU with `acceptance_mode="device"`.
The second pass used default allocator settings. No step was restored
from a checkpoint. Numerical time was 20.54 s, solver calls took 25.45 s
and the complete run took 29.14 s. The earlier `552a8b8` run with the
allocator settings above took 36.58 s, 51.83 s and 56.39 s respectively.
The four saved head records were byte-identical and the reach results,
water budgets and physical acceptance metrics matched. Both runs used
41, 8, 8 and 8 Krylov iterations.

Peak resident memory measured through Linux `VmHWM` was 1,762 MiB.
Extending the same steady case to ten daily transient steps gave a peak
of 1,768 MiB with all 11 steps accepted in one process. Every transient
step reused the Newton workspace and multigrid hierarchy. The first four
head records, reach results and water budgets matched the shorter run.
The process measurements include the reader and the saved reach histories.

The CUDA kernels compiled to SM 8.9 PTX. CUDA runtime performance and
device memory peaks still need measurement on hardware.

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
Warp's production endpoint acceptance and optional independent reference
are measured separately. The native timing
build used GCC 16.2.0. Its heads matched the stock Intel Fortran build to
`1.85e-12 m`. Pass `--native-timing-listing` the listing from the timed run
to include the comparable solver clocks in the JSON report. The
[native timing patch](../working_tests/mf6_662_wall_profile.patch) enables
these clocks in a reference build.

| Metric | Native MF6 | Warp CPU | Warp CUDA | CUDA with CPU routing |
| --- | ---: | ---: | ---: | ---: |
| Numerical solve, s | 96.23 | 25.00 | 1.52 | 0.239 |
| Production acceptance, s | — | 0.105 | 0.007 | 0.008 |
| Optional verification, s | — | 4.16 | 5.43 | — |
| Setup, s | — | 7.61 | 1.82 | 1.46 |
| Import, s | — | 0.61 | 0.86 | 0.95 |
| Public solve calls, s | — | 32.78 | 3.25 | 1.60 |
| Head file output, s | — | 0.010 | 0.009 | 0.009 |
| End-to-end, s | 84.85 (stock build) | 33.75 | 4.51 | 2.96 |
| Maximum head error against stock MF6, m | — | 3.27e-7 | 3.29e-7 | 3.30e-7 |
| RMS head error against stock MF6, m | — | 2.06e-7 | 2.08e-7 | 2.08e-7 |

Device and independent modes returned identical heads and stream results
on each backend. Independent mode raised CUDA end-to-end time to 9.22 s.
The CUDA Warp allocator peak was 1,624 MiB in both routing modes.
The CUDA production endpoint had a maximum reach continuity residual of
`6.01e-11 m³/day` and an absolute network residual of `8.06e-8 m³/day`.
Groundwater and stream exchange balanced at reported precision.
[Acceptance-mode measurements](../benchmark_results/sfr_mf662_audit/acceptance_modes.json)
[Serial hybrid measurements](../benchmark_results/sfr_mf662_audit/serial_hybrid.json)

In the 582,025-cell, 12-step confined WEL/STO case, CUDA numerical solve
time was 4.14 s and production acceptance was 0.005 s. Independent
verification added 9.68 s. Both modes produced identical heads. Maximum
and RMS differences against native MF6 were `1.02e-8 m` and `1.90e-9 m`.
[WEL/STO acceptance comparison](../benchmark_results/sfr_mf662_audit/wel_sto_acceptance.json)

The existing 1,012,500-cell DRN and RIV benchmarks retained their original
zero-exchange controls. Across three solves per layout, device acceptance
took 0.030–0.031 s. Optional verification added 2.15–2.24 s, and the maximum
head difference between modes was `7.11e-15 m`.
[DRN and RIV acceptance benchmark](../benchmark_results/drn_riv_3d/cuda_acceptance_runtime.json)

The serial route benchmark spends 161 ms per CUDA graph replay in the
3,000-reach chain. Nsight measured 162.5 ms on average inside the steady
routing kernel, with one block, one active routing lane and 255 registers
per thread. Head gathering averaged 2 µs. Warp CPU routes the chain in
1.64 ms. The sparse hybrid run transferred 15 reach-head arrays to CPU
and 65 reach and connection arrays to CUDA over all four timesteps.
[Serial routing measurements](../benchmark_results/sfr_mf662_audit/serial_routing.json)

Full CUDA API traces include model setup and public output copies. The
device and independent runs each issued 138 uploads and 206 downloads,
including seven downloads of at least one FP64 groundwater grid. The
hybrid run issued 203 uploads and 228 downloads with the same seven
grid-sized downloads. The additional downloads were sparse routing and
reduction data.
[Nsight transfer counts](../benchmark_results/sfr_mf662_audit/cuda_transfers.json)

On the 3,070-reach network with up to 1,024 simultaneous reaches, isolated
routing took 1.61 ms on CPU and 1.34 ms with CUDA graphs. Coupled solve
times were 382 ms on CPU, 74.3 ms on CUDA and 76.9 ms with sparse CPU
routing. CUDA had maximum head error `8.34e-9 m` and RMS `1.40e-9 m`
against native MF6. The routing backend remains explicitly selectable.
[Wide routing measurements](../benchmark_results/sfr_mf662_audit/wide_routing.json)
[Wide model comparison](../benchmark_results/sfr_mf662_audit/wide_coupled.json)

`run_mf6_model(..., resident_history=True)` retains accepted groundwater
heads, transient storage state, and accepted SFR channel endpoints on
CUDA. The importer writes head history and stream reports at the end of
the run. This mode disables periodic checkpoints and can use an existing
checkpoint as its starting point. Use the regular output mode for
progressive checkpointing. Independent acceptance and recovery can still
request the state they need on the host.

Across Middle Humboldt periods 99–110 the resident path reduced
GPU-to-host traffic from 245.6 MB to 62.8 kB. The largest remaining
download was 88 bytes. Changing forcing still uploads, and the nonlinear
driver still reads convergence reductions. The trace excludes the final
history downloads. Reusing unchanged DRN, RIV, WEL and EVT cell indices
reduced resident host-to-device traffic in the same window from 194.0 MB
to 89.3 MB.
[Resident CUDA transfer measurements](../benchmark_results/sfr_mf662_audit/middle_humboldt_resident_transfers.json)

Fully wetted, supply-unlimited wide reaches solve the steady Manning and
streambed exchange balance in the cube root of depth. The candidate depth
must satisfy the existing Manning discharge bracket. Drying, supply-limited,
and tabular reaches retain the hybrid solve. The local groundwater exchange
tangent still uses the native head perturbation.

On Middle Humboldt periods 98–110, V-cycle with CUDA routing and acceptance
took 2.02 s of numerical solve time, down from 3.81 s for the previous CUDA
route. The replay accepted all 13 steps without sparse recovery. Against
stock MF6 6.6.2, the groundwater head RMS was 0.0198 mm and the maximum
was 11.61 mm. This covers the bounded replay only.
[Regional wide-reach timing and parity](../benchmark_results/sfr_mf662_audit/middle_humboldt_wide_reach_cuda.json)

## Reference sources and remaining qualification

- [MF6 6.6.2 `gwf-sfr.f90`](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterFlow/gwf-sfr.f90),
  [steady](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterFlow/submodules/gwf-sfr-steady.f90),
  [constant](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterFlow/submodules/gwf-sfr-constant.f90),
  [transient](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterFlow/submodules/gwf-sfr-transient.f90),
  [routing residual and storage](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/ModelUtilities/GwfSfrCommon.f90),
  and [cross-section routines](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/ModelUtilities/SfrCrossSectionUtils.f90).
- The port covers native SFR2 infiltration capacity, rectangular and
  eight-point compartment allocation, leading and trailing wave propagation,
  interception, and the resulting volumetric recharge and storage in
  individual compartments. The CPU and CUDA wave tests use a direct
  comparison with the official Fortran routines. Storage and recharge
  are measured independently. The largest closure residual reproduced in
  the native pulse experiment was `1.04301e-6 L³/T` for a unit-area
  compartment. Trial wave states own their data and accepted states can
  be saved as NumPy archives. The [coupled SFR2 comparison](SFR2.md)
  now runs all 1,500 steps of `Sfr2weltab` with nonuniform row widths,
  UPW and TABFILES wells. It also runs three MODFLOW-2005 variants.
  The [layered and refined checks](SFR2.md#extended-validation-and-device-coverage)
  compare channel storage, controlled exchanges, delayed scalar delivery and
  a wide-channel case shared with MF6 GWF, GWT and GWE.
  The earlier native-only receipt below records the initial baseline.
  [Validation figures](sfr2_validation.pdf)
  [Coupled metrics](../benchmark_results/sfr2/results.json)
  [NWT 1.3.0 source](https://github.com/MODFLOW-ORG/mfnwt/blob/d21872ae899b2401680a7213211f774443521853/src/gwf2sfr7_NWT.f)
  [Wave comparison receipt](../benchmark_results/sfr_mf662_audit/sfr2_native_wave_columns.json)
  [Native Sfr2weltab receipt](../benchmark_results/sfr_mf662_audit/sfr2weltab_native.json)
- HFB and DIS pass-through now import the original Middle Humboldt River
  Basin model, with 1,583 SFR reaches, 249,996 owning cells and 70,073
  pass-through cells. Before safeguarded routed recovery, DarcyWarp CUDA
  stopped at period 1, step 1 with `line_search_failed` and groundwater RMS
  flow residual `1.298 ft³/day`. With recovery, it accepts the original
  first timestep in 30 nonlinear iterations with relative cell imbalance
  `6.05e-11`. Stock MF6 6.6.2 rejects the published multi-record binary
  starting-head array. The archive's MF6 6.1.0 accepts that layout and gives
  first-step maximum/RMS head differences of `1.24e-3`/`5.59e-5 ft`.
  The archived 6.1.0 run reached all 661 timesteps. A separate 6.6.2 run
  with equivalent binary headers exposed an RCHA/EVTA auxiliary reset
  at period 2. The importer now follows the pinned 6.6.2 behavior.
  The first 11 corrected CUDA steps survived a CUDA driver segfault in
  period 12. The continuation recovered those steps without replay.
  Tighter MF6 tolerances over the first ten periods reduced the maximum
  head difference from `0.0615405 ft` to `0.00079724 ft`. Profiled sparse
  recovery in period 17 spent 224 seconds in one SuperLU factorization and 1.12 seconds in a
  later cuDSS factorization. Native CUDA transient recovery now tries
  cuDSS first and retains SuperLU as a fallback. The continuation uses
  `--krylov-budget 128` and the established physical acceptance criteria.
  [Regional continuation receipt](../benchmark_results/sfr_mf662_audit/middle_humboldt_continuation.json)
  A separate restartable production checkpoint reaches period 175. Periods
  151–175 took 4.11 s of CUDA numerical solve time with V-cycle and no sparse
  recovery. The largest head difference in those periods was 41.17 mm in a
  cell that both models reported below the cell bottom.
  [Period-175 checkpoint and parity](../benchmark_results/sfr_mf662_audit/middle_humboldt_through_period_175.json)
  A fresh run from the original initial conditions accepted all 661 steps
  using CUDA V-cycle, CUDA stream routing and device physical acceptance.
  Numerical solve time was 135.26 s, and the full run through the final
  output write took 293.01 s. The saved MF6 6.6.2 run took 2,100.093 s.
  Groundwater head RMS difference was 0.0318 mm. The maximum was 77.67 mm
  in a cell with zero saturated thickness in both models, exceeding the
  5 mm regional criterion. The maximum among wet cells in both models was
  2.73 mm. The largest stream-network continuity residual was
  `1.00e-6 ft³/day`.
  [Complete regional CUDA run](../benchmark_results/sfr_mf662_audit/middle_humboldt_complete_cuda.json)
  A matched speed test kept the full head history and final report and
  disabled checkpoint writes. All 661 steps accepted in 271.72 s end to end,
  with 134.83 s in the numerical solver. Removing checkpoints saved 21.29 s
  end to end, including 20.67 s across 660 matched post-acceptance intervals.
  Over 13 matched steps, retaining the head output on CUDA until the end
  produced the same heads to roundoff. File writing took about 20 ms in
  each mode. The added final transfer took 30 ms. The importer still used
  a host head for each subsequent storage step in both modes.
  [Checkpoint-free CUDA timing](../benchmark_results/sfr_mf662_audit/middle_humboldt_checkpoint_speed_test.json)
  With `resident_history=True`, all 661 steps accepted in 250.64 s
  end to end and 134.58 s of numerical solve time. All 660 transient
  steps used the previous CUDA head directly. The accepted groundwater
  history downloaded once at the end. Against MF6 6.6.2, the head RMS
  difference was 0.0319 mm, the wet/wet maximum was 2.73 mm, and the
  finite-head maximum remained above the 5 mm criterion at 77.80 mm.
  This full run preceded the separate boundary-index optimisation.
  [Resident full regional run](../benchmark_results/sfr_mf662_audit/middle_humboldt_resident_full_cuda.json)
- Official MF6 6.6.2 `test_gwf_rch02` passes with head maximum/RMS errors of
  `6.98e-9`/`3.97e-9` on CPU and `5.66e-7`/`3.61e-7` on CUDA in model length units.
  The original USGS `test036_twrihfb_nr` converges on both backends with
  maximum/RMS head differences of `9.19e-6`/`5.04e-6 m` against stock MF6
  controls and `1.74e-7`/`1.04e-7 m` against a tighter native IMS run
  using the same physical inputs.
- Routine NPF and coupled 2D SFR acceptance use device physical checks.
  Rare 3D floating components and sparse nonlinear recovery still use
  host calculations. Legacy 2D groundwater and the direct confined 3D
  path still use CPU component and local balance checks, including
  grouped roundoff and the established endpoint thresholds.

See [third-party notices](../THIRD_PARTY_NOTICES.md) for USGS attribution and
licensing.
