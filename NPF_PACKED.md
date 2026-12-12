# Packed NPF solves

The native 3D NPF solver can store Newton corrections, the Krylov basis
and multigrid levels on free cells. The physical model, accepted heads,
fluxes, stresses and parameters still use the original DIS indices.
The dense backend remains the default.

```python
head, info = model.solve(
    npf_layout="packed",
    acceptance_mode="independent",
)
print(info["npf_layout"], info["krylov_method"], info["layout_reason"])
```

Use the same keyword with `solve_transient_npf`. For a compatible MF6
import or Model Optimizers evaluation use `precision="float64"` and
`solver_options={"npf_layout": "packed"}`. Retain the original physical
and nonlinear controls for the comparison. Inspect the per-period records
for the actual backend and for `multigrid["hierarchy_reused"]`.

## Selection

* `dense` keeps the established solver, including its existing compact
  CUDA basis optimisation on sparse grids.
* `packed` requests the free-cell hierarchy. The FP64 CPU implementation
  chooses PCG for grounded confined systems with a symmetric unshifted
  operator, including prescribed sources, CHD, GHB and confined storage.
  Use `npf_krylov_method="fgmres"` to force flexible GMRES. Convertible
  cells, dynamic connectivity, pass-through links, head-dependent stress
  packages and CUDA retain FGMRES.
* `auto` is opt-in. On the native Newton path it considers single-layer
  confined CPU cases with at least 4,096 free cells and no nonlinear
  boundary package. It uses a conservative occupancy bound for compact
  storage against the dense basis and hierarchy estimate. The 4,096
  threshold is a heuristic. The timing crossover remains unmeasured. The
  direct uniform confined backend remains available. Use
  `npf_preconditioner="kcycle"` to select the Newton path explicitly.
* The packed path accepts `NPF662KCycleControls(levels=...,
  use_cuda_graph=...)`. With no controls it allows up to nine levels,
  stopping below 128 unknowns. An explicit diagonal preconditioner,
  mixed precision or specialised line/cycle controls retain the existing
  implementation. Inspect `layout_reason` for fallback. The importer’s
  tuned presets have precedence over automatic selection.

CUDA uses direction-major arrays, contiguous across cells for a fixed
direction. CPU uses contiguous per-cell stencils. Both use FP64 weights
and 32-bit indices. A fine face stencil takes 48 bytes per free row in
one layer and 72 in 3D, excluding vectors and maps. FP32 weights would
reduce these to 32 and 48 bytes. Packed weights stay FP64 pending
mixed-precision validation. CUDA requests conditional restart graphs
where supported. Set `use_cuda_graph=False` to disable packed captures.
The existing device reductions report true residuals. Hierarchy value
refresh checks a single invalid-diagonal counter on the host. Routed
derivative actions retain their explicit stream orchestration.

## Equations and safeguards

* The solver computes the physical residual and accepted budgets using
  the native face, storage and package kernels. On sparse CPU grids the
  physical face loop visits active rows, including prescribed cells.
  Free corrections eliminate prescribed rows while retaining the face
  contribution on the free diagonal. Net CHD flux remains observable.
* The saturated hierarchy uses row-major free indices, four or six
  directional neighbours and geometric 2 × 2 or 2 × 2 × 2 blocks. Only
  actual positive-direction faces contribute. Internal flux cancels.
  Boundary and storage restraints sum directly to avoid subtracting
  large nearly equal diagonals. Holes create no hydraulic edges. Long
  vertical links contribute diagonal restraint in the smoother. The
  physical Jacobian keeps the entire link.
* Piecewise-constant prolongation and summed restriction are transposes.
  Red then black relaxation leaves zero black residual in exact
  arithmetic. Restriction therefore visits only red cells. The reverse
  sweep is black then red, including a symmetric bottom solve. A fixed
  positive gain of 1.7 scales the coarse correction. Tests compare the
  hierarchy to `P.T @ A @ P` and check symmetry and positivity using
  independent probes.
* PCG applies the unscaled operator. The row-scaled equation is generally
  nonsymmetric. Each estimated stop is checked against the true scaled
  native Jacobian action. Recurrence drift restarts the solve. Curvature
  failure, ungrounded rows and invalid diagonals stay visible. Existing
  Newton recovery, local balance, component, roundoff and independent
  acceptance policies still apply.
* FGMRES uses the existing native scaled Jacobian and restart safeguards.
  JVP and VJP share the forward hierarchy. The transpose solves
  `D^-1 A^T u = D^-1 g`. Gather and scatter preserve full-grid parameters
  and observations, including repeated observation indices. Routed
  sensitivities use persistent full-grid scratch for nonlocal contributions.
  Checkpoint replay restores the physical derivatives and refreshes the
  PCG diagonal for that step. Reuse the model for new K fields or time
  steps to retain topology and buffers. Rebuild if the grid or masks change.
  See [NPF derivatives](NPF_ADJOINT.md).

## CPU evidence

[Recorded measurements](benchmark_results/npf_packed_cpu.json) give
the controls, timing boundaries, Krylov counts, comparison errors and
numerical checks. These are single runs on an AMD EPYC 9V74 with Warp
1.17.0 and single-threaded BLAS. The starting DarcyWarp `dev` revision
was `47cd278a`. The reference calibration branch was `445b5b9d`, beyond
the previously audited `84ee8a1e`. No CUDA device was available.
Compilation to SM 89 PTX succeeded for the packed, adjoint and FGMRES
modules. Graph capture, device timing and GPU memory are unmeasured.

### Canterbury at 250 m

The grid is 1 × 1,424 × 1,458. Of 723,317 active cells, 4,503 have
prescribed heads, leaving 718,814 free rows. All native comparisons
start from the same DEM with prescribed values applied. The study's
nearest-valid DEM treatment for seven missing pixels, K fields, recharge,
GHB and geometry are unchanged. Native comparisons use FP64, inner
forcing 1e-7, restart 10 for FGMRES, a shared 160-iteration budget
per outer step and independent acceptance. No sparse recovery was used.

| Native solve | Build (s) | Setup (s) | Numerical (s) | Solve call (s) | Krylov | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense K, six levels | 0.59 | 1.68 | 88.73 | 91.89 | 60 | 3,738 |
| Dense K, five levels, cached FP64 line factors | 0.77 | 9.16 | 59.59 | 70.19 | 60 | 3,769 |
| Packed V, six levels | 0.74 | 3.03 | 3.39 | 7.84 | 50 | 2,920 |
| Packed V, auto, eight occupied levels | 0.73 | 2.86 | 3.31 | 7.60 | 49 | 2,827 |

Numerical time is `info["seconds"]`. The public solve call includes
preparation, numerical work, endpoint verification and result handling.
Archive decoding and model construction are outside the call. The
independent endpoint checks alone took 1.26 s on both cached dense and
auto packed runs. RSS is the process high-water mark through the
forward call, including loaded study arrays. Memory depends on the
driver and array lifetime. The native model retains full-grid data for
physics, package outputs and verification. Its peak exceeds that of the
standalone study implementation.

The original 2D replay took 152.22 s against 151.02 s reported. Its
own 2.5e-6 stopping controls left a 7.58e-5 m maximum difference from
standard NPF. The standard NPF replay took 91.89 s against 100.54 s
reported. The study's SciPy implementation took 7.25 s in its iteration
loop against 7.41 s reported, plus 0.47 s preparation and 1.24 s
independent checks. It used 1,656 MiB, took 3.09 s for the adjoint and
agreed with dense NPF to 7.78e-10 m. It uses its own unscaled stopping
and physical polishing sequence. Only the native rows in the table
use matched Newton and acceptance controls.

The native six-level solutions agreed to 7.94e-10 m maximum and
6.07e-11 m RMS. Independent maximum differences in m³/day were
2.12e-8 for faces, 6.14e-8 for GHB, 1.02e-8 for CHD and 6.07e-8 for
cell residuals. The auto packed run had physical RMS 7.61e-10 m³/day,
relative cell imbalance 8.41e-13 and signed imbalance 1.56e-6 m³/day.
The native gate accepts physical RMS ≤ 1e-12 m³/day **or** relative
imbalance ≤ 1e-8, subject to the additional independent, head, local
and component checks. These results qualified by relative imbalance.

### What produced the speedup

Each row below solves the same first Newton equation to the same true
scaled residual target of 0.00193208. The six-level preconditioner
builds are outside these times.

| Basis and preconditioner | Krylov | Iterations | Preconditioner (s) | Total (s) |
| --- | --- | ---: | ---: | ---: |
| Full grid, K | FGMRES | 25 | 32.77 | 36.27 |
| Active, K | FGMRES | 25 | 35.14 | 36.39 |
| Free, K | FGMRES | 25 | 35.02 | 36.22 |
| Free, V, gain 1 | FGMRES | 45 | 1.54 | 3.72 |
| Free, V, gain 1.7 | FGMRES | 23 | 0.79 | 1.88 |
| Free, V, gain 1.7 | PCG | 23 | 0.65 | 1.15 |

Restricting the basis alone barely changed wall time. The dense
preconditioner still traversed the grid. The major gain came from
compact neighbour access, direct aggregation, the matched transfer
pair and symmetric red-black smoothing together. Construction fell
from 1.34 to 0.28 s and hierarchy storage from 420.91 to 103.40 MB.
The weighted coarse correction then reduced iterations. PCG eliminated
Arnoldi orthogonalisation and retained five extra vectors, reusing
the finest right-hand side and correction buffers. FGMRES at restart
10 stores 21 vectors just for its two bases. These timings isolate
algorithm changes. Individual cache misses, bandwidth, allocation
cost and the separate contribution of each smoother kernel were not
instrumented.

### Derivative and repeated-evaluation costs

For the observed-head objective, sum the squared normalised residuals
and multiply by one half. Accumulate observations sharing a cell before
the transpose solve. The conductivity derivative is pulled back to
transmissivity with the original thickness and fixed GHB conductance.

| Run | Bind (s) | Tangent (s) | Objective + reverse (s) | Solve + bind + reverse (s) |
| --- | ---: | ---: | ---: | ---: |
| Cached dense | 0.52 | 41.55 | 33.82 | 104.52 |
| Packed, six levels | 0.53 | 1.72 | 1.89 | 10.26 |
| Packed, auto | 0.52 | 1.77 | 1.90 | 10.02 |

The totals sum component timings, excluding model construction and
the separate tangent test. The cached dense derivative used its saved
accepted state, revalidated with zero Newton updates. The auto packed
run required 33 reverse and 35 tangent iterations. The relative dot
error was 2.76e-10. With seed 2026 and a centred relative perturbation
of 1e-4, the directional derivative was -5620.97790 by finite difference
and -5620.97734 by adjoint, a relative difference of 9.97e-8.
Two changed K fields reused the hierarchy and took 5.186 and 5.192 s
per solve, plus 0.385 and 0.296 s respectively to update K. Both
used 49 Krylov iterations. The process peaked at 3,354 MiB including
derivative fields and both finite differences.

### Geometry and package coverage

The issued all-convertible case has 762 prescribed heads below their
cell bottoms. Both layouts reject it at input validation. The study's
existing deep mixed experiment, starting at its confined solution, had
331 zero diagonal entries among 267,849 convertible cells. All 331 were
dry with neighbours and nonzero residuals up to 164.93 m³/day. This
diagnosis concerns the linearisation at that state. Geometric isolation
was absent and globally ruling out a wet solution would require more
evidence. The coastal experiment had no such initial rows. Neither mixed
Canterbury experiment is counted as a qualifying regional solve here.

The synthetic sweep used independent checks and a relative cell
imbalance tolerance of 1e-10. Numerical seconds exclude setup and audit.
The mixed case has a convertible top layer and two confined layers.

| Grid | Target active | Type | Dense (s) | Packed (s) | Ratio |
| --- | ---: | --- | ---: | ---: | ---: |
| 1 × 160 × 192 | 100% | Confined | 0.685 | 0.106 | 6.5× |
| 1 × 160 × 192 | 75% | Confined | 0.954 | 0.087 | 10.9× |
| 1 × 160 × 192 | 50% | Confined | 1.027 | 0.068 | 15.1× |
| 1 × 160 × 192 | 25% | Confined | 1.167 | 0.062 | 18.9× |
| 1 × 352 × 512 | 35% | Confined | 6.872 | 0.261 | 26.4× |
| 3 × 64 × 112 | 50% | Confined | 0.512 | 0.086 | 6.0× |
| 3 × 64 × 112 | 50% | Mixed | 0.490 | 0.196 | 2.5× |

The 103,680-cell convertible benchmark used the existing tuned dense
profile with FP32 current-coefficient line factors and the packed FP64
preconditioner. Both solve FP64 physics with the same 1e-7 relative
gate and independent checks. This is a comparison with the tuned
profile, separate from the matching FP64 comparisons above.

| 4 × 120 × 216 | Tuned dense (s) | Packed (s) | Max head difference (m) | Max exchange difference (m³/day) |
| --- | ---: | ---: | ---: | ---: |
| Steady without SFR | 0.786 | 0.518 | | |
| Steady, 1,500 reaches | 0.734 | 0.546 | 1.52e-8 | 9.09e-10 |
| Three transient steps, 1,500 reaches | 1.075 | 0.762 | 1.69e-10 | 9.82e-12 |

The transient public call fell from 2.062 to 1.549 s. Packed took 40
Krylov iterations against 31 dense, with cheaper applications. It
reused the hierarchy on steps two and three. Maximum outlet difference
was 8.95e-10 m³/day. Strong vertical anisotropy and extensive pass-through
links can favour line relaxation. Keep the dense default for general 3D
and GPU use pending wider measurements. For large single-layer confined
CPU cases including full rectangles, prefer opt-in `auto`.

### Reproduction

Use a Linux checkout with Warp 1.17, the existing test dependencies and
the pinned MODFLOW 6.6.2 executable for live comparisons. Allow the
Warp cache to populate before collecting timings. These scripts emit
the timing records locally and require no study modules.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_npf_packed.py tests/test_3d_groundwater.py tests/test_sfr_history.py tests/test_npf662_adjoint.py tests/test_mf6_import.py
python -m working_tests.benchmark_npf_packed
python -m working_tests.benchmark_npf_packed_ablation
```

The sweep uses fresh subprocesses and runs CUDA when available.
The ablation defaults to a synthetic grid. With the original
`CANTERBURY_FORWARD` archive path set, the regional commands are

```bash
CANTERBURY_LAYOUT=dense python -m working_tests.benchmark_npf_canterbury
export CANTERBURY_DENSE_HEAD="$PWD/canterbury_dense.npy"
CANTERBURY_LAYOUT=cached python -m working_tests.benchmark_npf_canterbury
CANTERBURY_LAYOUT=packed python -m working_tests.benchmark_npf_canterbury
CANTERBURY_LAYOUT=auto python -m working_tests.benchmark_npf_canterbury
```

The benchmark checks the archive digest and writes the dense reference
to its current working directory. Use the following for regional
attribution and the routed comparison.

```python
import os
from pathlib import Path

import warp as wp
from working_tests.benchmark_npf_canterbury import build, inputs
from working_tests.benchmark_npf_packed_ablation import compare
from working_tests.benchmark_npf_sfr_runtime import compare_layouts

wp.init()
archive = inputs(Path(os.environ["CANTERBURY_FORWARD"]))
model = build(archive, "cpu")[0]
compare(model)
model.close()
print(compare_layouts("cpu", baseline="tuned"))
```

The five-file CPU regression run passed 183 tests with 10 skips.
Live MF6 maximum head errors were 3.13e-12 m for masked steady
flow and 9.86e-11 m for mixed transient flow. Maximum steady face-flow
difference was 1.34e-11 m³/day. Tests cover independent analytical heads,
holes, disconnected components, pass-through, near-dry and forced dry
states, mixed storage, stress sensitivities and routed steady-to-transient
checkpoint replay. Eight targeted Model Optimizers checks also passed
with FP64 packed overrides in a separate test harness. There are no
changes to Model Optimizers.
