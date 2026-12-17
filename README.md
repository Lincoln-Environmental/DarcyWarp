# DarcyWarp

**Fast structured groundwater flow on CPUs and NVIDIA GPUs.**

Software version: **0.4.0** · [Releases](https://github.com/Lincoln-Environmental/DarcyWarp/releases) · [Changelog](CHANGELOG.md).

[![CI](https://github.com/Lincoln-Environmental/DarcyWarp/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Lincoln-Environmental/DarcyWarp/actions/workflows/ci.yml)
[![Licence: AGPL-3.0-or-later](https://img.shields.io/badge/Licence-AGPL--3.0--or--later-163b4c)](LICENSE)

[Quick start](#quick-start) · [Capabilities](#what-darcywarp-does) · [Documentation](#documentation) · [Validation](#validation-and-performance) · [Contributing](CONTRIBUTING.md) · [Citation](#citation)

DarcyWarp solves saturated groundwater flow using [NVIDIA Warp](https://github.com/NVIDIA/warp).
It supports confined and unconfined aquifers, steady and transient simulations,
and repeated solves with changing recharge or aquifer properties. The repository
includes the solver, small reproducible examples, MODFLOW 6 comparisons and
ensemble benchmarks.

The experimental [integrated hydrology driver](docs/integrated_hydrology.md)
routes surface runoff and run-on, computes irrigation from soil moisture,
and passes delayed recharge, withdrawals and reach inflows to the 3D solver.
Run `python -m examples.integrated_hydrology` for a self-contained CPU example
or `python -m examples.integrated_uncertainty` for a paired ensemble.

The current package release adds explicit 2D/3D WEL and native 3D DRN/RIV to
the fast `mf6_6_6_2_npf` formulation, together with sparse multi-entry
boundaries, accepted exchange/source budgets and independent transient source
schedules. It also makes K-cycle-preconditioned FGMRES the nonlinear 3D NPF
default and consolidates numerical qualification into 100 maintained cases.
See the [concise release summary](source/package_audit.rst) for the inherited
bug fixes, evidence scope and remaining limitations.

For pumping wells and streams, see [grid refinement](docs/grid_refinement.md)
for rectilinear DIS, block and quadtree grids. The two local layouts use
`LocalFlowSolver` for steady or transient layered flow, including
convertible cells and routed streams. Run
`python -m examples.refined_stream_depletion` to compare all three with
analytical drawdown and stream depletion. For [solute and heat on all
three layouts](docs/grid_refinement.md#solute-and-heat-on-refined-grids),
run `python -m examples.refined_transport`. The [validation report](docs/refined_validation.pdf)
compares heads, stream loss, concentration and temperature with analytical
solutions and live MF6 GWF, GWT, GWE, SFT and SFE runs. See
[advanced refined transport](docs/refined_workflows.md) for bounded
reconstruction, dispersion tensors, routed stream transport, particles,
adjoints, regridding and device-resident pumping periods.

DarcyWarp provides **two-dimensional horizontal flow on a square-cell grid** and
**three-dimensional flow on structured Cartesian and layered DIS grids**. The
3D solver includes a legacy Cartesian formulation and an explicit MF6 6.6.2
NPF/STO formulation. See the [3D guide](docs/3D_CARTESIAN_NPF.md) for setup,
solver selection and validation scope. The [3D implementation guide](docs/3D_IMPLEMENTATIONS.rst)
covers solver selection and reproduction. The
[initial GPU release notes](docs/3D_GPU_RELEASE_NOTES.md) preserve
the historical qualification and its original runtime comparisons.

The [packed NPF guide](NPF_PACKED.md) covers opt-in free-cell solves,
CPU measurements, adjoint replay and CUDA validation scope. The default
solver selection is unchanged.

The [NPF transient GPU guide](docs/NPF662_GPU_NATIVE.rst) describes the opt-in
device acceptance and persistent hierarchy implementation, including
convertible benchmarks, conductivity updates and reproduction commands.
The [current NPF GPU performance guide](source/npf_gpu_native.rst) summarizes
the accelerated 3D transient history on `main`. For 500 x 500 x 5 cells
over 20 weekly steps, the explicitly selected fast profile recorded
**0.972 s versus 104.391 s** for convertible NPF/STO (about 107x) and
**1.378 s versus 346.408 s** for confined NPF/STO (about 251x).
These comparisons measure the synchronized DarcyWarp GPU history API
against one saved MODFLOW 6 engine run. External model construction and
independent benchmark audits are reported separately.
Those original performance cases have no GHB.

[Native 3D GHB](docs/3D_NATIVE_GHB.rst) adds cell-based general-head boundaries
to Cartesian and NPF/STO, including steady/transient CPU/CUDA and live MF6
checks. The guide documents the build/update API, boundary budgets, the faster
Cartesian FGMRES option and reproducible `run_3d_sanity.py --ghb` commands.
All six large GHB cases pass their recorded sanity gates and outperform matching MF6 runs. With the
explicit FP64 roundoff profile, convertible NPF takes **1.819 s versus
142.638 s MF6** for twenty steps on 500 x 500 x 5 cells. The release report
contains all steady/transient timings, accuracy measurements and controls.

The WEL/DRN/RIV qualification archives also retain million-cell package
measurements of about **1.36 s** for steady current-coefficient NPF with an
FP32 K-cycle preconditioner and **2.35 s** for a 20-step resident NPF/STO
history. Eight strict regional comparisons passed their recorded head and
individual DRN/RIV exchange gates, with maxima of about **9.55e-8 m** and
**6.99e-7 m³/day**, respectively. These are historical measurements of their
recorded source revisions, not timings rerun for this release documentation.

The direct parity audit retains **1e-6 m as the preferred maximum head-error
target**. The current large-model maximum is **6.467e-5 m**; convertible NPF
transients agree within **5.338e-8 m**. Matched-state flow, GHB and storage
checks support the equation parity; the guide distinguishes MF6's stored
saturation in reported budgets from saturation refreshed at final heads.
MF6 benchmark settings remain unchanged. Run
`working_tests/verify_3d_ghb_mf6_parity.py` against saved sanity results for
the separate head and operator checks.

The [3D ugly-T anisotropy matrix](docs/3D_UGLY_T_ANISOTROPY.rst) reuses the
2D channel/lens field with Kh/Kv = 1, 10 and 100, GHB off/on and
steady/transient cases. All 36 small-grid cases and all 36 large GPU physical
checks pass with practical controls. At 500 x 500 x 5, 32 original MF6
comparisons pass; four missing references are recovered with separately
recorded solver strategies and unchanged convergence tolerances. The largest
head difference is **5.023e-5 m**; **9/36** large comparisons meet the preferred
1e-6 m target. Original failures and all timings remain in the report.
Run `working_tests/run_3d_ugly_t_matrix.py` to reproduce the matrix.

The [2D GPU release notes](docs/2D_GPU_RELEASE_NOTES.rst) cover the parallel
reductions, faster transient profile and GHB parity repairs, with fresh
before/after main benchmarks and unchanged convergence gates. The profile is
explicitly selected using
[`2d_transient_runtime_controls.json`](working_tests/2d_transient_runtime_controls.json).

**Developed by Patrick Durney and Jaco Fourie at [Lincoln Agritech Ltd](https://lincolnagritech.co.nz/), which owns the DarcyWarp software.** DarcyWarp is released under the [GNU Affero General Public License v3.0 or later](LICENSE).

## Synthetic groundwater verification example

![DarcyWarp steady recharge example: simulated groundwater head and comparison with the analytical solution](source/_static/steady_recharge.svg)

*A small confined aquifer with uniform recharge, fixed heads at its two ends and
no flow across its sides. The figure is generated by the [example below](#quick-start);
it shows a numerical solution and its analytical reference, not field observations.*

## What DarcyWarp does

| Formulation | Grid | Supported physics and modes | Solvers |
| --- | --- | --- | --- |
| 2D thickness-integrated | Square cells, `(ny, nx)` | Confined or unconfined, steady or transient; GHB, explicit WEL and 2D Newton DRN/RIV | PCG, K-cycle, Picard, semismooth Newton; experimental FAS |
| 3D legacy Cartesian | Uniform layers, `(nz, ny, nx)` | Confined or unconfined, steady or transient; native GHB | Classic and fast K-cycle; opt-in confined FGMRES |
| 3D MF6 6.6.2 NPF/STO | Uniform Cartesian or layered DIS, `(nz, ny, nx)`, including vertical pass-through | Confined or convertible, steady or backward-Euler transient Ss/Sy, GHB, DRN, RIV, HFB, WEL, EVT/EVTA and coupled MF6 SFR | K-cycle-preconditioned FGMRES by default, direct confined fast path, explicit diagonal reference and device-resident transient history |

All formulations run on CPU or NVIDIA CUDA using Warp and support active-cell
and fixed-head masks. In 2D and 3D, pass surface recharge as `R_field`
in length per unit time, positive into the aquifer. For example, in a
metre/day model, 1 mm/day is `0.001` on any grid. In 3D you can also
supply explicit sparse `wel_entries` or raw volumetric per-cell `rhs`; these
sources are independently owned. WEL rates are signed volumes per unit time,
negative for abstraction and positive for injection. The native 3D NPF
formulation and MF6 importer also support head-dependent `AUTO_FLOW_REDUCE`
withdrawals in convertible cells. The MF6 importer defaults
to mixed-fast execution: FP32 K-cycle preconditioning with FP64 heads,
residuals, outer FGMRES and physical acceptance. Native NPF history calls
can select mixed precision explicitly.

The NPF Newton solver checks groundwater and stream conservation on the
execution device. The independent CPU reference is available with
`acceptance_mode="independent"` or at a specified interval with
`acceptance_mode="periodic"`.

The [SFR verification report](docs/SFR_PORT.md) lists the MF6 SFR inputs
implemented, model dependencies and measured comparisons. The separate
[legacy SFR2 driver](docs/SFR2.md) runs layered MODFLOW-2005 LPF and
MODFLOW-NWT UPW models with channel storage, delayed recharge and diversions.
Use the [refined 3D workflow](docs/SFR2.md#layered-and-refined-groundwater)
for stream and well mapping on rectilinear, block and quadtree grids.
The [validation figures](docs/sfr2_validation.pdf) include groundwater,
stream solute and heat comparisons against MODFLOW 6.
The [UZF1 and LAK3 guide](docs/UZF_LAK.md) covers infiltration, soil
storage, lake stage, bed and bank leakage, and routing to streams on the
same grids. It includes a runnable example, [hydraulic comparisons](docs/UZF_LAK.md#infiltration-and-delayed-recharge)
and [solute and temperature figures](docs/UZF_LAK.md#solute-and-sensible-heat).
See the [limits on drying and lake geometry](docs/UZF_LAK.md#numerical-checks-and-scope)
and the [transport and particle scope](docs/transport.md).

See [2D solver selection](source/capabilities.rst),
[structured 3D models](docs/3D_CARTESIAN_NPF.md) and
[current 3D NPF GPU execution](source/npf_gpu_native.rst) for API and
validation details. Transformed terrain is archived research, outside the maintained solver tree. See the [development archive](docs/DEVELOPMENT_ARCHIVE.md).

## Heat transport

Use `DARCY_WARP_PACKAGE.heat.DarcyHeat` for passive heat transport on accepted 2D, orthogonal 3D and locally refined block or quadtree flow fields.
The [heat guide](docs/heat.md) covers thermal inputs, steady and transient solves, energy budgets, and comparisons with the seasonal analytical solution and MODFLOW 6 GWE. Run `python -m examples.native_heat` for a working example.

## Native solute transport and particle tracking

The `dev` package now includes conservative advection–dispersion transport,
ordinary forward/backward groundwater particles, mass-carrying random walks
and ordinary SFR channel markers. Their implementations are installed inside
DarcyWarp and consume its actual accepted water histories. The native package
is self-contained; a universal solver checkout is not required.

```bash
python -m pip install .
python -m examples.run_native_solute_transport
python -m examples.run_native_darcywarp_layered_random_walk
python -m examples.run_native_sfr_channels
```

Use `DARCY_WARP_PACKAGE.transport`, `.particles`, `.random_walk` and
`.channel_particles`. Both groundwater model classes expose accepted-flow
conversion helpers such as `model.solute_interval(...)` and
`model.random_walk_interval(...)`. Recording is opt-in with
`model.enable_water_receipts()` before the hydraulic solve.

The structured Eulerian interval interface checks mobile-water closure and
fixed-grid requirements. `DarcyTransport` accepts 3D DIS and local receipts
directly and supports an explicit equilibrated storage option. Random walks support layered/moving saturation and independent
hydraulic storage with the explicit `mobile_pore_volume` convention. SFR
tracking consumes accepted diversion allocations and physical wetted area.
The [native transport guide](docs/transport.md) gives examples, units, source
and sink semantics, mass accounting, and the remaining restrictions. The
[receipt contract](docs/transport-receipts.md) explains accepted 2D/3D histories.
NumPy and Warp CPU tests cover this integration; actual CUDA qualification
remains a separate step.

## Quick start

### 1. Create the environment

From a terminal with Conda available:

```bash
git clone --depth 1 https://github.com/Lincoln-Environmental/DarcyWarp.git
cd DarcyWarp
conda env create -f environment.yml
conda activate darcywarp
```

The environment installs the numerical and plotting dependencies, Sphinx,
and the pip dependencies in [requirements-pip.txt](requirements-pip.txt).
NVIDIA Warp is distributed as `warp-lang` and imported as `warp`; this repository
pins `warp-lang==1.17.0` for the NPF Krylov backend. CPU release checks
use Python 3.12. Run the commands below from the repository root.

### Reuse an imported MF6 model

Compile the original MF6 workspace once, then pass the resulting `.dw` file
to subsequent runs. FloPy reads the MF6 workspace during compilation.
The setup is a single portable file containing the static model and forcing
for the original timestep sequence, including time-series values and SFR
inputs. Running from the file does not require the MF6 workspace or FloPy.

```python
from pathlib import Path

from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup

if __name__ == "__main__":
    mf6_workspace = Path("models/mf6")
    setup_file = Path("models/aquifer.dw")
    output_directory = Path("outputs/aquifer")
    device = "cuda:0"

    if not setup_file.exists():
        prepare_mf6_setup(model_directory=mf6_workspace, setup_file=setup_file)
    report = run_mf6_model(model_directory=setup_file, output_directory=output_directory, device=device)
```

Recompile with `overwrite=True` when the MF6 inputs change. Checkpoints are
tied to the setup used to produce them, so they can follow a moved setup
file and cannot be resumed with a recompiled one. Use a new output directory
for each run you want to keep. CUDA runs with device
SFR routing use resident heads and compact diagnostics by default. Periodic
restart checkpoints are disabled by default. Set `checkpoint_interval` to a
positive number of timesteps to enable them. On narrow stream networks,
`sfr_routing_backend="cpu", resident_history=True` runs the ordered SFR
sweep on the CPU while keeping groundwater, FGMRES and head history on CUDA.
This mode transfers mapped reach heads and routed rates on each evaluation.

### 2. Run a small model

```bash
python -m examples.steady_recharge
```

This example builds a small confined aquifer, solves it on the CPU and checks
the result against an analytical head profile. It uses explicit SI units and
does not require MODFLOW 6 or external data.

Results are saved in `outputs/steady_recharge/`:

| File | Contents |
| --- | --- |
| `steady_recharge.npz` | Model inputs, simulated and analytical heads, and coordinates. |
| `steady_recharge.png` | Groundwater head map and comparison profile. |
| `steady_recharge.svg` | The same figure in a scalable vector format. |

The first run compiles Warp kernels, so its elapsed time includes setup. Edit the
explicit parameters in [examples/steady_recharge.py](examples/steady_recharge.py)
to change the model or select `device="cuda:0"` on a compatible NVIDIA GPU.
The [quickstart guide](source/quickstart.rst) explains the geometry, equation,
boundary placement and convergence check.

## Build your own model

Use the public factory, `DARCY_WARP_PACKAGE.create_solver`, to construct a model,
then supply NumPy arrays for aquifer properties, recharge, the active domain and
boundary conditions. The [worked example](examples/steady_recharge.py) shows the
complete build, solve, check and cleanup sequence.

Use `create_solver(dim=3, ...)` or the public `WarpDarcySolver3D` class for
3D models. Run `DARCY_FLOAT=float64 python -m examples.verify_3d_series_flow`
for an analytical layered NPF check on CPU.

For other formulations, start with the [capability guide](source/capabilities.rst)
and the [confined and transient](tests/test_2d_groundwater.py) or
[unconfined](tests/test_2d_unconfined.py) examples exercised by the test suite.
Keep units consistent across conductivity, transmissivity, recharge, storage
and simulation time. Inspect convergence diagnostics and water balance for the
case being modelled.

## Import an existing MODFLOW 6 model

The initial structured GWF importer reads native MF6 files through FloPy and
runs the supported NPF/STO physics directly in DarcyWarp. See the
[MF6 import guide](docs/MF6_IMPORT.md) for the current restrictions and the
manually executable example. This development interface is not yet a general
MF6 replacement.

## Validation and performance

The repository contains analytical checks, independent CPU comparisons,
MODFLOW 6 comparison drivers, transient storage and water-balance checks, and
tests of solver selection and precision. The [validation guide](source/validation.rst)
maps these checks to their source files and explains how to reproduce them.

The small example above checks a simple confined case. Existing comparison
datasets and benchmark summaries record particular configurations; they do not
establish accuracy or runtime for every model or solver setting. Site models
still require appropriate conceptualisation, boundary conditions and calibration
or evaluation against observations.

### Freyberg calibration and uncertainty

[Robust adjoint calibration and recharge uncertainty](benchmark_results/freyberg/dw_comparison/robust/README.md) includes fresh noisy networks and paired outlier tests.

The [Freyberg comparison](benchmark_results/freyberg/dw_comparison/workflow/README.md)
compares adjoint calibration and randomized maximum likelihood with localized
PEST++ IES under matched CPU budgets. It includes independent MODFLOW 6
forecast checks, uncertainty scores and [reproduction instructions](benchmark_results/freyberg/README.md#reproduce).

### Run an ensemble benchmark

For example, run the Warp recharge and transmissivity suites after the quick start:

```bash
python -m DARCY_WARP_PACKAGE.bench_and_plot \
  --run_warp \
  --nx 1000 --ny 1000 --dx 100.0 \
  --n_cases 48 --seed 42 \
  --device cuda:0 \
  --out_dir outputs/benchmarks
```

This is a GPU benchmark, separate from the small CPU introduction. MODFLOW 6
comparisons also require an `mf6` executable. The wrapper creates comparison
plots only when an MF6 summary is available; check that its configuration matches
the Warp run before using the plots. See the
[benchmark guide](source/benchmarking.rst) for CPU reference runs, worker counts,
precision choices, output files and cache behaviour. Compare timings only with
the grid, hardware, precision, convergence criteria and setup costs identified.

## Documentation

| Guide | Start here for |
| --- | --- |
| [Quickstart](source/quickstart.rst) | Installation and a complete first model. |
| [Capabilities and solver selection](source/capabilities.rst) | 2D formulations, backend choices, boundaries, precision and limitations. |
| [WEL, DRN and RIV release](source/package_audit.rst) | Current package APIs, inherited fixes, solver default, qualification and limitations. |
| [Structured 3D models](docs/3D_CARTESIAN_NPF.md) | Cartesian/layered DIS, NPF/STO and the device-resident history API. |
| [Current 3D GPU performance](source/npf_gpu_native.rst) | Verified 20-step GPU/MF6 timings, controls, acceptance and timing scope. |
| [Validation](source/validation.rst) | Analytical checks, numerical comparisons and their scope. |
| [2D GPU release](docs/2D_GPU_RELEASE_NOTES.rst) | Runtime profile, GHB parity fixes, current main timings and reproducible GPU checks. |
| [Benchmarking](source/benchmarking.rst) | Ensemble workflows, flags, generated files and troubleshooting. |
| [Build the documentation](source/docs_build.rst) | A local HTML documentation site. |
| [Contributing](CONTRIBUTING.md) | Development checks and useful issue reports. |

Build the HTML documentation with:

```bash
python -m sphinx -b html source build/html
```

Then open `build/html/index.html`. The equivalent Make target is `make docs`.

## Related work

[FloodWarp](https://github.com/Lincoln-Environmental/floodwarp) provides
two-dimensional surface-water and flood modelling. DarcyWarp focuses on
groundwater. Each repository documents its own numerical scope and workflows.

## Citation

The original method is described by **Durney and Fourie (2026)** in
*Environmental Modelling & Software*, **204**, 107081:
[DarcyWarp: a GPU-accelerated multigrid solver for repeated 2D groundwater solves](https://doi.org/10.1016/j.envsoft.2026.107081).

The paper covers the steady, fixed-transmissivity solver. Transient, unconfined
and subsequent precision/performance developments have their own checks in the
repository; the paper's results should be read within its original scope.

If you use DarcyWarp in research, cite the paper and record the exact software
commit or release used. [CITATION.cff](CITATION.cff) provides the software and
paper metadata recognised by GitHub's **Cite this repository** menu. Describe
the formulation, solver, precision and convergence settings alongside your results.

## Development, ownership and acknowledgements

DarcyWarp was developed by **Patrick Durney and Jaco Fourie** at
**[Lincoln Agritech Ltd](https://lincolnagritech.co.nz/)**.
**The software is owned by Lincoln Agritech Ltd.**

DarcyWarp's `mf6_6_6_2_npf` formulation independently implements selected
NPF (Node Property Flow) and STO (Storage) methods described in **USGS
MODFLOW 6.6.2**, using Python and NVIDIA Warp. MODFLOW 6 is a scientific
reference and validation comparator; DarcyWarp is not an official USGS
implementation or USGS-endorsed software.

The project also includes a modified GMRES implementation adapted from
NVIDIA Warp (Apache-2.0) in `terrain_gmres_3d.py`.

See [third-party acknowledgements and licences](THIRD_PARTY_NOTICES.md)
for the MODFLOW 6 software citation and the adapted NVIDIA Warp copyright,
modification notice and licence text. FloPy is used in independent comparison
workflows.

For questions about the code, [open an issue](https://github.com/Lincoln-Environmental/DarcyWarp/issues).
For research enquiries, contact [Patrick Durney](mailto:patrick.durney@lincolnagritech.co.nz).

## Licence

This repository is licensed under the GNU Affero General Public License v3.0 or
later (`AGPL-3.0-or-later`). See [LICENSE](LICENSE) for the full licence text.
