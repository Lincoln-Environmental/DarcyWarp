# Import an existing MODFLOW 6 model (initial development implementation)

Edit the explicit workspace, output and device settings in
[examples/run_mf6_model.py](../examples/run_mf6_model.py), then run:

    python -m examples.run_mf6_model

The reusable entry point is
DARCY_WARP_PACKAGE.mf6_import.run_mf6_model. FloPy reads the workspace,
including external array files, and DarcyWarp solves the imported model.
The original files are not rewritten and MF6 is not executed. An optional
reference_head_file points to an existing native MF6 binary head file.

Existing output directories are allowed. The example passes overwrite=True,
which replaces only darcywarp.hds, darcywarp.hds.partial,
darcywarp_report.json and darcywarp_rejected.npz; all unrelated files are retained. The library
defaults to overwrite=False to protect previous run results.

The default precision profile is mixed_fast: FP64 geometry, physical
coefficients, heads, outer FGMRES, residuals and acceptance, with a fast FP32
K-cycle preconditioner, cached line factors and CUDA graphs where supported.
NPF solves use production-device physical acceptance by default. Pass
precision="float64" to run_mf6_model for a full FP64 preconditioner, or
supply explicit native solver_options. Actual per-step head and preconditioner
precision are recorded in the JSON report. The fast NPF backend owns its
precision; no DARCY_FLOAT environment override or process restart is required,
even if a legacy FP32 solver has already been imported. Physical acceptance
thresholds use the selected checked-in benchmark profile, including its
relative cell-imbalance criterion. The importer reads the actual
working_tests/npf_ghb_five_level_controls.json for steady convertible,
GHB/DRN/RIV and confined WEL models, npf_runtime_controls.json for other
convertible models, or
npf_confined_runtime_controls.json otherwise. The package profile uses
80 Newton iterations, 4000 shared Krylov iterations per outer iteration,
restart 8, five multigrid levels, current coefficients and the qualified
1e-7 relative cell-imbalance limit. The head-equivalent RMS gate remains
1e-6 in model length units. Explicit solver_options take precedence.

Use `acceptance_mode="independent"` to add the CPU physical reference to
each production endpoint. Use `acceptance_mode="periodic"` with a positive
`acceptance_interval` to add it on multiples of that interval. Step numbers
are one-based across the entire TDIS schedule, including steady steps.
A failed check rejects the timestep and preserves the preceding channel
checkpoint and saved groundwater outputs. Nullspace and roundoff
safeguards can still require the reference. The per-step report separates
production and independent acceptance time.

For steady convertible imports (including mixed confined/convertible layers),
the numerical starting profile uses restart 16, 500 shared Krylov iterations
per outer iteration and a current-coefficient K-cycle with the upstream
saturation derivative on its diagonal. The continuation shift starts at 8%
of the median of the direction-averaged full-thickness horizontal conductance
scales, Kx*b*dy/dx and Ky*b*dx/dy, over convertible active cells. The initial
head-step cap is five median convertible cell thicknesses. These are the
empirically qualified regional defaults, not universal optimum controls;
both are explicitly overridable. The diagonal shift is on the numerical
correction only and decays to zero. Physical fluxes, storage, residuals and
acceptance always use the original equations. No transient storage term is
regularised. The Newton diagonal is enabled for current-coefficient
preconditioners in both steady and transient NPF; set newton_diagonal=False
for diagnostic comparison. Drying damping and projection cannot suppress
default NPF vertical exchange, and dry projection is committed only after
physical acceptance. An exact dry zero row is distinguished from
a wet floating or forced component and from a transient cell releasing storage.

Progress is printed and flushed by default: model and grid summary, profile
and resolved settings, stress-period translation, operator setup, reference
and component preparation, multigrid setup, Newton and FGMRES progress,
physical acceptance and elapsed times. Inner Krylov progress uses existing
residual readbacks at restart boundaries, throttled to approximately five
seconds after the first block; it adds no GPU synchronisation.
Pass verbose=False to suppress these messages. The JSON report records the
selected profile, resolved options, per-step effective solver settings,
iteration counts and final physical metrics. Initial head, thickness and
conductivity ranges and dry/saturated convertible-cell counts are reported
without changing the MF6 initial condition.

The Newton solver now detects stagnation using the measured true FGMRES
residual (four restart blocks with less than 0.1% reduction). It rejects
failed directions with less than 1% total linear residual reduction, first
retrying the unchanged Newton Jacobian with fully saturated K-cycle
coefficients and then with diagonal preconditioning when the selected
K-cycle stagnates. Existing Picard and full-saturated correction directions
remain available. These are numerical recovery paths, not changes to the
accepted physical equations or convergence criteria. Progress reports
the preconditioner, residual reduction and line-search damping. A rejected
timestep retains a JSON failure report with nonlinear history and
darcywarp_rejected.npz with rejected heads and residuals; no rejected
head is written to the accepted output.

## Initial supported contract

- Single GWF model, structured DIS with positive scalar or variable [DELR and DELC](grid_refinement.md) and positive
  thickness in active cells. Layer interfaces may vary spatially. DIS
  `IDOMAIN=-1` cells connect the nearest owning layers through consecutive
  pass-through cells. `IDOMAIN=0` interrupts the connection. The two active
  endpoints supply the vertical resistance. Storage and recharge remain
  with the original receiving cells, and original active elevations are
  preserved even where excluded layers have zero thickness.
- IC, default NPF conductance and axis-aligned anisotropy; confined or NEWTON
  convertible cells; default STO specific storage and specific yield with
  matching ICONVERT and ICELLTYPE.
- HFB on adjacent cells in one layer for confined and NEWTON convertible
  NPF. Positive characteristics add a series resistance, negative values
  multiply the native face conductance, and zero closes the connection.
  Stress-period blocks replace the previous barrier list. An omitted block
  inherits it and an empty block removes the barriers.
- CHD, GHB, WEL, RCH/RCHA, DRN and RIV. Multiple packages are combined;
  multiple GHB entries in a cell are conductance-weighted, and DRN/RIV/WEL
  entries retain individual physical inputs. Recharge receiving cells are
  resolved from the original MF6 list or IRCH array. IDOMAIN-excluded and
  prescribed-head RCHA cells receive no recharge; list recharge on excluded
  cells is rejected. Recharge is passed as volumetric RHS forcing.
- WEL `AUTO_FLOW_REDUCE` uses the MF6 6.6.2 cubic reduction for abstraction
  in convertible cells. The reduction interval begins at the cell bottom
  and spans the specified fraction of layer thickness. Injection and
  confined-cell pumping retain the requested rate. Independent entries keep
  their original rates and package fractions, including across stress periods.
  The report records requested and realised reducing-well outflow separately
  from ordinary signed WEL source budgets.
- EVT and EVTA provide MF6 groundwater evapotranspiration, including list
  segments, optional surface-rate fraction and array receiving layers. The
  3D solver retains individual EVT records and sums their volumetric fluxes
  per cell. The result reports realised EVT inflow, outflow and net rate.
- RCHA and EVTA with `AUXMULTNAME` follow MF6 6.6.2 array-loader semantics.
  An explicit `PERIOD` block resets an omitted auxiliary multiplier to
  zero. A stress period without a new block inherits the previous multiplier.
- SFR supports wide and tabular channel sections, per-reach groundwater
  exchange, diversion priorities, separate rainfall, runoff and evaporation,
  fixed-stage and inactive reaches, and optional kinematic channel storage.
  Period inputs can change upstream fractions, roughness, streambed
  conductivity and TAB6 sections. Accepted reach stages, depths, flows and
  storage appear in `sfr_reaches`. The run-level `sfr_topology` maps connection
  and diversion arrays to zero-based reach indices. See [SFR implementation and verification](SFR_PORT.md).
- TDIS fixed timesteps (including TSMULT), zero-duration steady initialization
  and steady/transient transitions. Supported scalar TS6 inputs are evaluated
  over the original timestep interval.
  Inherited periods and explicitly empty list stress periods are distinguished.
- MF6 row/layer ordering and original model length/time units are retained.
  DarcyWarp uses its own solver and acceptance controls rather than IMS.
- All accepted timesteps are written to darcywarp.hds (double-precision MF6
  binary HEAD format). darcywarp_report.json records timings, scalar budgets
  and optional head comparisons at matching time-step records. Original OC
  selection, MF6 binary CBC, observations and listing-file output are not
  reproduced.

Unsupported packages or physical options raise UnsupportedMF6Model rather
than being silently substituted. Current exclusions include DISV/DISU,
vertical pass-through cells, active-cell pinch-outs, rotated anisotropy, XT3D, alternative
conductance/storage options, time-array series, ATS, UZF, MVR and coupled
multi-model simulations. SFR settings outside the supported contract are
reported by package and keyword. GHB, WEL, DRN, RIV and RCH list entries on
CHD cells are suppressed, matching native MF6 zero exchange on prescribed
heads. These suppressed records are counted by package and stress period.
List stresses on IDOMAIN=0 cells are invalid in native MF6 and are rejected
by default. Explicitly set ignore_inactive_boundaries=True to omit invalid
non-CHD records, with a warning and counts in the JSON report; this repairs
invalid input rather than establishing parity with the original input.
Inactive or duplicate CHD entries remain errors. Inactive/dry head markers
in native reference active cells are not compared. Full drying/rewetting parity is outside the native
solver's current qualification.

This is a correctness-first single-step driver. It updates package data
between stress periods and rebuilds when CHD membership changes. It does
not yet group steps into a GPU-resident history. A failed timestep is not
written as an accepted head; an incomplete run leaves a .partial file.

## Independent regional and layered audit

Run working_tests/benchmark_regional_mf6.py with the explicit stage and
tolerance settings in its main block. It supports single-step steady
structured DIS grids with CHD/GHB/DRN/RCHA, including multilayer models.
The native-head audit verifies translation, both directions of face flows,
vertical and horizontal conductance, recharge receiving layers, individual
package entries, native residual reassembly and agreement of the CPU and
production device evaluators. The accepted-head audit additionally checks
maximum/RMS head differences, gross package budgets and independent physical
acceptance. The default archive comparison gates are 0.005 m maximum head
difference, 0.0001 m RMS and 0.1 m lagged native saturated thickness difference;
select stricter gates for tightly converged native outputs. Flux checks use
1e-6 absolute and 1e-10 relative tolerance; gross package budgets use 1e-3 of
native package throughput. These comparison tolerances do not modify the
solver's acceptance criteria. Failed gates retain the JSON receipt and
spatial fields, but raise an error and cannot enter the benchmark table.

## Regression tests

    pytest -q tests/test_mf6_import.py

Tests cover translation from native input files, stress-period reuse and
clear, geometric timesteps, unsupported input, binary head round-trip and
native MF6 parity when the pinned reference executable is available. A single
integrated multilayer regression checks the actual Newton preconditioner
diagonal, Jacobian action, removal of the correction shift, vertically
connected drying and the native/accepted-head audits. CUDA
and CPU use the existing test device selection. This development adapter
must be qualified against independent regional workspaces before being
advertised as a general MODFLOW replacement.
