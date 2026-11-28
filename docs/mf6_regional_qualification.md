# Regional MODFLOW 6 qualification

The three available Zell–Sanford workspaces ran unchanged in native MF6 6.6.2 and passed DarcyWarp's independent FP64 mass-balance checks on an RTX 4070 Ti SUPER. The imports used the original initial heads, with CHD values applied by each engine. Native heads were used only in the comparison stage.

## Native references and equation audit

The archived primary listing identifies MF6 6.0.4 and records 20 outer iterations, 98 inner iterations and 48.418 seconds on the original machine. A rebuild of the official 6.0.4 release with GNU Fortran reproduced the 20 and 98 iterations on this machine in 15.803 seconds. MF6 6.6.2 took 16.851 seconds and 19 outer / 103 inner iterations. The two reruns differ by 0.116 mm head RMS, with a 36.3 mm maximum. Both used the archived NEWTON UNDER_RELAXATION formulation and original IMS settings. The 6.6.2 run used the COMPLEX preset, BICGSTAB, ILUT with five levels and a drop tolerance of 0.0001, and 0.1 m inner and outer head-change tolerances.

A separate 6.6.2 copy enabled NPF `SAVE_SATURATION`. Its head file matched the ordinary run exactly. The tight reference used the same physical inputs with `OUTER_DVCLOSE 1e-8`, `INNER_DVCLOSE 1e-9` and `INNER_RCLOSE 1e-7 STRICT`. It converged in 61 outer and 1,305 inner iterations in 103.602 seconds. The native diagonal residual RMS decreased from 0.01197 to $1.44\times10^{-9}$ m³/day. The observed runtime difference includes the different IMS work and is specific to this model. [USGS model archive](https://www.usgs.gov/data/modflow-6-models-used-simulate-long-term-average-surficial-groundwater-system-contiguous) · [MF6 6.0.4 release](https://github.com/MODFLOW-ORG/modflow6/releases/tag/6.0.4)

The independent FloPy audit found zero maximum absolute differences in the active masks, geometry, initial heads, conductivity, ICELLTYPE, recharge, CHD, GHB and DRN inputs passed to the primary DarcyWarp operator. K ranges from 1.884 to 1,000 m/day, layer thickness from 5 to 51.413 m, GHB conductance from 15,625 to 146,875 m²/day and DRN conductance from 1,217 to 2,937,500 m²/day. The audit matched all 2,281,733 physical faces in both native CSR directions, including rows bordering IDOMAIN exclusions. List budgets use full-grid user cell IDs. Native zero exchange confirmed CHD suppression for all 1,944 GHB overlaps and 809 DRN overlaps. Native RCHA also has zero exchange at CHD. Each DRN record retained its own elevation and conductance.

MF6 uses harmonic full-thickness conductance times the quadratic saturation fraction of the upstream cell. The quadratic smoothing width is $10^{-6}$ of aquifer thickness. MF6 updates its saturation array when assembling coefficients and can write that earlier saturation alongside the final heads. Reconstructing native flows with saved `DATA-SAT` reduced the maximum face error from 3.50 to $2.33\times10^{-10}$ m³/day on the ordinary run. The CPU and CUDA recomputations from the final heads agreed to $4.55\times10^{-13}$ m³/day maximum face error. On the tight native heads, recomputed and native face flows differed by $1.20\times10^{-10}$ m³/day RMS. These realizations have a single layer, so their audit exercises horizontal faces. [Pinned NPF source](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterFlow/gwf-npf.f90) · [Conductance formulas](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/ModelUtilities/GwfConductanceUtils.f90)

## Numerical cause and changes

The original regional solve reproduced a scaled initial residual of 180.53266 and relative imbalance of 1.45016. With the original five-level current-coefficient preconditioner, the true residual was 180.51795 after 96 Krylov iterations. FP64 factor storage and uncaptured execution gave the same result. A longer restart, saturated coefficients and a deeper V-cycle with additional coarse sweeps left the residual above 178. Diagonal preconditioning brought it to 10.40 in 96 iterations, and current-coefficient Picard reached 1.54 in 20 iterations. In a 128 × 128 window spanning 7,157 irregular active cells and conductivities from 6.58 to 1,000 m/day, the production CUDA JVP agreed with the sparse CPU Jacobian to $1.41\times10^{-16}$ relative L2. A centred finite difference across the original active-set thresholds gave $1.93\times10^{-5}$ relative L2.

The current-coefficient preconditioner previously omitted the diagonal from the upstream saturation derivative. At the same initial state, adding that term reached the 1% linear target in 35 iterations. On the extracted window, a one-level FP32 smoothing cycle matched independently assembled weighted Jacobi to 6.0e-8 relative L2. The finest preconditioner diagonal matched the independently assembled Newton diagonal to $4.66\times10^{-10}$ m²/day maximum absolute error. The temporary continuation shift brought the initial linear solve to the same target in 21 iterations. The shifted linear system has the form $(J+\sigma I)\Delta h=R$. Residual and budget evaluations remain on the unmodified MF6 equations. The shift decays with physical residual RMS and is zero during final refinement and acceptance.

A second failure came from source-free cells approaching the exact dry endpoint. Several rows had sub-$10^{-16}$ m³/day imbalance but reported tens of metres of head-equivalent error when divided by a vanishing conductance. Even the tight native solution exceeded 0.23 m RMS on this metric. Candidate heads within the existing head tolerance can be evaluated at the exact cell bottom. Both evaluators still check the original balance. The independent topology check recognises a dry singleton only when its derivative, residual, source and package exchange are all exactly zero. Wet floating components and dry rows with nonzero forcing still fail.

At the recorded regional qualification revision, the importer enabled the qualified controls for CUDA workspaces with at least 100,000 active cells, all convertible, in one steady layer with GHB and DRN. This uses the existing five-level hierarchy, a restart of 16, and the current-coefficient Newton diagonal. The initial shift is 8% of median full-thickness $K_x b$, and the head-step cap is five median layer thicknesses. Mixed-fast still uses FP32 K-cycle state and FP64 heads, physical fluxes, Krylov reductions and acceptance. Explicit solver controls take precedence. FloPy also needs a compatibility step for the other two workspaces: a temporary copy moves the native-valid trailing MXITER option before IMS6 and then restores external-array resolution to the archived path.

The subsequent layered implementation generalises the same steady numerical
starting profile to convertible steady structured DIS models, without a
cell-count, device, package or layer-count restriction. The diagonal of the
current-coefficient Newton preconditioner is corrected by default, including
transient NPF. The continuation shift is scaled from median convertible-cell
horizontal conductance in both directions; it remains a steady-only correction,
not a physical storage term. Vertical connections are retained in drying
safeguards. See [MF6 import](MF6_IMPORT.md) for effective controls and audit
gates. The large-model timing results below describe the recorded one-layer
qualification revision; do not treat them as new multilayer benchmarks.

## Canterbury evidence

The project checkout is `Canterbury_transmissivty_and_stream_depletion`. Its archived `forward_final.json` and field bundle trace the run to `QUICK_FLOW/Canterbury_transmissivity/run_forward_model.py`. That script prepends the QUICK_FLOW repository and imports its vendored DarcyWarp `WarpDarcySolver`. At forward-driver commit `84175d5`, the vendored solver was last changed by `3867f33`. The solver blob `b9365a9ded2d7452cdcab0001b0edc3597a2a21e` is identical to the DarcyWarp blob at `aa32a5f`. The archive records settings and convergence but has no Git hash for the executing checkout, so the matching blobs establish the historical implementation available to the driver.

The recorded 250 m solve has a 1,424 × 1,458 grid and 723,317 active cells. It used a heterogeneous prescribed transmissivity field, a 1–300 m GHB thickness field, and GHB conductance formed from transmissivity and a calibrated conductance factor with spatial overrides. The initial head was the coast datum on active cells. QUICK_FLOW requested FP64 on CUDA and solved a linear system with CUDA graph reuse. The three levels used 2 × 2 coarsening and active-mask-aware block averaging and bilinear transfer, 13 weighted Jacobi sweeps before and after the coarse correction, and three PCG sweeps at the coarsest level. The first 10 cycles took 0.169 seconds. The warm refinement took 45 cycles and 0.695 seconds, reaching $2.86\times10^{-5}$ flow RMS at a relative tolerance of $2.5\times10^{-6}$. The recorded build plus solve took 1.59 seconds.

Canterbury's fixed transmissivity and linear GHB produce a symmetric, repeatedly reusable operator. Zell–Sanford multiplies face conductance by current upstream saturation and has a switching drain derivative. The existing CUDA hierarchy, graph reuse and coarse approximation transfer to the regional preconditioner. A separate fixed-transmissivity initialisation would approximate a different system and is unnecessary for the three tested runs, which use the archived heads directly.

## Reproducing and interpreting the benchmarks

Run [the regional benchmark](../working_tests/benchmark_regional_mf6.py) from the DarcyWarp root with `python -m working_tests.benchmark_regional_mf6`. Set the paths and stage switches in its main block. Native execution retains the listing and binary files in a fresh directory. The translation-only, native-head audit, importer solve, accepted-head comparison and results table can run independently. The audit writes numeric differences, mapped fields and per-layer PNGs, and rejects failed translation, physical equation and solution comparison gates. Retain native_heads.json and solution.json with the original native run receipt to support the benchmark table. Failed importer steps retain `darcywarp_rejected.npz` with heads and residuals, and the JSON report contains their solver history.

The tested inputs are all part of the one-layer Zell–Sanford model family. The initial linear sweep is a bounded comparison at the same original head state. It measures the preconditioner mismatch and the effect of the Newton diagonal at the starting state. The native production runs also reach different accuracy from DarcyWarp. Numerical solve time, cached end-to-end time and fresh kernel compilation are reported separately.

| Case | Total / active cells | Native wall s | DarcyWarp process wall s | CUDA numerical s | Newton / Krylov | DarcyWarp RSS / GPU peak MiB | Head RMS vs native m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0101 | 2,111,857 / 1,143,362 | 16.85 | 25.73 | 1.30 | 25 / 214 | 3,306 / 3,104 | 8.68e-6 |
| 0104 | 1,675,299 / 708,994 | 15.94 | 18.75 | 0.58 | 17 / 114 | 2,657 / 2,496 | 3.37e-5 |
| 0108 | 3,487,608 / 1,393,711 | 154.55 | 40.18 | 1.76 | 23 / 191 | 4,892 / 4,928 | 6.06e-8 |

Process wall times and RSS come from GNU time. GPU peaks are sampled per process at 100 ms intervals. Native RSS was 1,116, 745 and 1,407 MiB. The primary run with a newly compiled NPF kernel took 31.8 seconds inside the importer. Its cached run and fresh-process repeat took 25.3 and 27.8 seconds inside the importer. The cached solve time was 1.30–1.36 seconds. The FP64 preconditioner also passed with 25 outer and 214 inner iterations. Its measured run included a newly compiled FP64 kernel.

The native 0104 run used the same IMS preset as 0101 and converged in 22 outer and 151 inner iterations. The 0108 run used its archived DBD and BICGSTAB settings with ILUT level 3, 0.001 m outer and 0.00001 m inner head tolerances. It converged in 87 outer and 2,240 inner iterations.

For 0101 against the tight reference, DarcyWarp head RMSE is 7.57e-12 m, maximum head error is 8.09e-9 m, and face-flow RMSE is 1.62e-10 m³/day. The maximum errors by entry are 2.77e-7 for DRN, 2.60e-8 for GHB, 2.61e-11 for CHD and 2.84e-14 m³/day for RCHA. The physical cellwise residual RMS is 5.64e-10 m³/day and the relative cell imbalance is 1.63e-13. The equivalent residual values for 0104 and 0108 are 2.13e-13 and 2.14e-12 in relative units.

[Regional benchmark table](../benchmark_results/mf6_regional_20261127/regional_benchmarks.csv)

## DEM ensemble timing boundaries

The [DEM ensemble runner](../working_tests/run_usgs_full_suite.py) reads the recorded 74-model manifest and the paired DEM input workspaces. Run the serial native, parallel native and sequential CUDA phases separately on an otherwise idle host. Each phase measures real wall time for its own ensemble. Native workspace copying takes place before the ensemble clock starts. The audit phase uses the saved endpoints after the timing phases.

DarcyWarp's `solve_seconds` measures initial residual evaluation, nonlinear searches, linear iterations, per-update operator and multigrid refreshes, internal convergence checks and the final device synchronization. The previous 2.10 s median used this interval. `darcywarp_numerical_solution_seconds` also includes layered face assembly, solver dispatch and reference geometry used by the solver, workspace allocation, solver-required host-to-device copies, K-cycle construction and head retrieval. Model construction and parameter assignment, the independent endpoint audit, head-file writing and MF6 parity have their own fields.

The stock MF6 6.6.2 `PROFILE_OPTION DETAIL` listing reports process CPU seconds. `Prepare solve` records time-step solver preparation. `Solve` includes nonlinear checks, coefficient assembly and the inner iterations. `Formulate` and `Linear solve` are subintervals of `Solve`. Initial sparse allocation is grouped with loading and model construction under `Initialize`. Stock runs provide end-to-end wall times and separate CPU diagnostics.

The [MF6 elapsed-time patch](../working_tests/mf6_662_wall_profile.patch) applies to MF6 6.6.2 source at `7cb7958`. It uses a monotonic wall clock and adds scopes around sparse system construction, saturated NPF face assembly and IMS allocation. Build the patched source with the release makefile and pass its executable through `--executable`. The paired numerical interval adds these disjoint setup scopes to `Prepare solve` and `Solve`. The native solution is already in host memory when `Solve` completes. CLI budget and file generation are measured separately. On DEM-start 0104, the instrumented GNU Fortran 16.2.0 and stock Intel builds both took 20 outer and 102 inner iterations, and differed by at most 1.42e-11 m in head.

The timed native runs use the archived IMS settings. The endpoint audit can use separate tight native references when the archived endpoint misses a head gate. Reference refinement times have their own field.

The audit can read completed native outputs through `--native-reference`. Without a new native ensemble, it defaults to the recorded DEM-start references and lists their process times separately. Paired numerical speedups require measured numerical wall times for both solvers.

The DEM holdout runs trace the fallback and refinement changes through the original archived DEM heads, the rejected trial states and the final independent audits. [DEM-start recovery evidence](../benchmark_results/usgs_dem_development_9999b41/qualification_summary.md)

The final common-configuration CUDA batch independently qualified all 74 DEM-start models against the saved native references. The record includes numerical and end-to-end timing at their respective boundaries, the 1606 runtime increase and the native timing limitations. [Final Zell qualification](../benchmark_results/usgs_full_suite_dem_4036cb8_cached_01/qualification_summary.md)
