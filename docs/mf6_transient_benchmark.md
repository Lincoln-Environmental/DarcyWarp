# Transient MODFLOW 6 qualification

The benchmark compares the original groundwater models at every fixed backward Euler timestep. It preserves DIS geometry, IC heads, NPF and STO inputs, package stresses and TDIS. Leading steady periods are solved independently by both solvers and appear in the same per-step audit. The output retains the supplied and realized time grids, independent local and global water balances, and head differences up to the unchanged 5 mm maximum and 0.1 mm RMS gates. The comparison converts feet to metres before testing the gates.

## Sources and compatibility

| Corpus | Pinned source | Transient workspaces | Importer-compatible |
| --- | --- | ---: | ---: |
| MODFLOW 6 test models | [96a6d4f](https://github.com/MODFLOW-ORG/modflow6-testmodels/tree/96a6d4fe015967972b051d311d34679224bc6d75) | 74 | 4 |
| MODFLOW 6 large test models | [9984fd5](https://github.com/MODFLOW-ORG/modflow6-largetestmodels/tree/9984fd5a7f1a6f45b5a07eb6e7efc139e41ebb2e) | 17 | 1 |
| Official example input release | [0d0a8c0](https://github.com/MODFLOW-ORG/modflow6-examples/tree/0d0a8c08d4b9b97c01eba93d6d6385fb9f22418b) | 61 | 1 |
| Local USGS archives | Long Island and Middle Humboldt | 5 | 0 |

The per-model inventory records dimensions, active cells, grid and package options, conductivities, storage, starting conditions, time grid and compatibility. [Transient corpus inventory](../benchmark_results/mf6_transient_20261129/inventory.csv)

The example-release SHA-256 is
`cf40b4b900aa6ba19fbd108f0857b192ed90c8bed2a9ebdb7642565c1b9cc406`.
The separate examples source checkout is `4815391c01e2b11c0eff1e57a9bc4bc5453484f1`.
The release supplies assembled original workspaces. [Official examples release](https://github.com/MODFLOW-ORG/modflow6-examples/releases/tag/current)

The Long Island archive contains 25 layers, 348 rows, 1,309 columns, 3,724,166 active cells and 181 timesteps spanning 5,478.1 days. Its WEL package specifies `AUTO_FLOW_REDUCE 0.1`, which makes extraction dependent on head in the bottom tenth of a convertible cell. The archive SHA-256 is `66bc4192b2284cf8f246cd78a7bcf073844dba9ddd1de22fcad700fba5f2e5f0`. [USGS Long Island model](https://www.usgs.gov/data/modflow-6-model-used-simulate-groundwater-flow-long-island-new-york-regional-aquifer-system)

Evaluating the native well-reduction law at the supplied Long Island IC heads reduces two of the 1,723 withdrawal entries in the first period. It reduces total requested extraction by 246,898 ft³/day at that initial state. [MF6 6.6.2 WEL package](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterFlow/gwf-wel.f90)

For requested withdrawal \(P>0\), bottom elevation \(b\), thickness \(T\)
and reduction fraction \(f\), let \(s=\mathrm{clip}((h-b)/\Delta,0,1)\)
with \(\Delta=(b+fT)-b\). The realised outward flow is
\(Ps^2(3-2s)\). Its derivative is \(6Ps(1-s)/\Delta\) inside the interval
and zero outside. MF6 uses \(f=0.1\) for an explicit nonpositive fraction
and caps fractions above one. DarcyWarp evaluates each well from the
current trial head and adds its tangent to the Newton and preconditioner
diagonal. It records realised rates from the accepted heads. [MF6 6.6.2 smoothing functions](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Utilities/SmoothingFunctions.f90)

The official `test026_WellReduction` fixture passed all 100 original
timesteps on the RTX 4070 Ti SUPER with mixed-fast precision and CUDA
graphs. The worst maximum head error was 17.2 nm and the largest cell WEL
rate difference was \(1.00\times10^{-7}\) m³/day. Independent cumulative
signed flow error was \(-3.33\times10^{-6}\) m³. Numerical solution times
were 0.952 s on CUDA and 0.0127 s on one MF6 CPU core. The fixture has 100
cells. The CUDA run used 251 outer iterations, 1,162 Krylov iterations,
one K-cycle hierarchy build and 1,162 K-cycle graph replays.
[Official well-reduction fixture](https://github.com/MODFLOW-ORG/modflow6-testmodels/tree/master/mf6/test026_WellReduction)

The four Middle Humboldt workspaces use six layers, 428 rows and 329 columns with 249,996 active cells. The capture and uncertainty cases have 155 timesteps, the calibration case has 661 and the forecast case has 761. They require HFB, EVT and SFR, as well as time-series inputs and boundary auxiliary options. The archive SHA-256 is `e41e185857730f24a43a34da52444280cfbe2c65249d28de9537ada54ade20b8`. [USGS Middle Humboldt model](https://doi.org/10.5066/P9UPZJJH)

The official FHB cases use TS6 and the STO storage-coefficient option. The two test-model FHB variants also declare perched conductance. The tidal example uses time series, time-varying auxiliary multipliers, EVT and alternative NPF vertical conductance options. All remain listed with their original packages. The inventory includes the same compatibility checks for DISV/DISU, model exchanges, variable grid spacing, rotated anisotropy, XT3D, vertical pass-through, alternative storage options and adaptive timestepping.

## Equations and independent checks

For area \(A\), thickness \(T\), bottom \(b\) and MF6 quadratic saturation fraction \(s(h)\), the default convertible storage volume up to a datum constant is

\[
V(h) = A T s(h)\left[S_s\left(h-b-\tfrac12T s(h)\right)+S_y\right].
\]

DarcyWarp and MF6 default STO both take the backward difference \([V(h_n)-V(h_{n-1})]/\Delta t\). When a convertible cell is fully saturated, further head change contributes only elastic storage. For a confined cell the elastic term is \(A T S_s(h_n-h_{n-1})/\Delta t\) and specific yield has no effect. The nonlinear tangent differentiates the same volume, including the derivative of the saturation fraction. The current physical head and the previous accepted head enter separately. Prescribed-head rows have no STO exchange. This correspondence follows from MF6 `SsTerms`, `SyTerms` and the Newton derivatives in `sto_fn`. [MF6 6.6.2 storage utilities](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/ModelUtilities/GwfStorageUtils.f90) · [MF6 6.6.2 STO package](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterFlow/gwf-sto.f90)

The audit reconstructs currents from saved heads and original stress inputs with an independent NumPy/SciPy evaluator. It aligns each native structured face with both directions in `FLOW-JA-FACE`. It retains DarcyWarp and native separate previous heads when calculating storage and drawdown. Each step records cellwise absolute and signed water-balance errors, independent acceptance, package exchanges, head percentiles, wet/dry agreement and RMS and maximum head errors. Global balance accumulates signed residuals in volume units using each accepted \(\Delta t\). The native CBC preserves individual package entries and separate STO-SS and STO-SY records. The comparison sums duplicate entries at each cell and reports the storage totals after combining elastic and yield contributions.

## Running the benchmark

Keep all model inputs and generated files in external directories. Run the script from the repository root using the external source directories and a fresh output directory. For example

```sh
python -m working_tests.benchmark_transient_mf6 inventory \
  --source tests=/data/modflow6-testmodels/mf6 \
  --source large=/data/modflow6-largetestmodels \
  --source examples=/data/mf6examples \
  --source local=/data/usgs-transient \
  --output /data/transient-benchmark
```

Use `reference`, `darcywarp`, `qualify` and `report` to run stages individually. Use `all` for the compatible corpus and repeat `--case` to select workspaces by their inventory identifiers. Pass `--executable` to select the native build and `--device cuda:0` for the CUDA solver. Unspecified length units use the explicit `--unspecified-length-m` setting, which defaults to metres. The authored Crinkle workspace leaves DIS length units unspecified, so its physical error report records the metre interpretation.

`stage-shared-start` reads the completed native steady endpoint and stages it as the common transient IC in a fresh workspace. It removes the leading steady periods, verifies the round-tripped grid, storage, stress and timestep values against the original, and records the time offset. Run the benchmark on that staged workspace as a separate input source. The shared-start experiment isolates transient differences after both models have independently completed the original initialization.

The native workspace copy enables heads, budgets and saturation at every step and adds iteration receipts. The reference outer and inner head closures default to \(10^{-8}\) and \(10^{-9}\) m, preserving an already tighter archive setting. The strict residual default is \(10^{-7}\) m³ per model time unit. A failure retains the partial outputs and stage error. Use a fresh output directory for a separate tighter reference to retain the earlier evidence.

The DarcyWarp numerical interval includes solver setup, operator assembly, transfers, state carried between timesteps, iterations, and retrieval of converged heads. Construction and translation, binary outputs and independent qualification use separate intervals. Workspace and hierarchy reuse, coefficient refreshes and graph activity are measured per step. The native `Prepare solve` interval includes model advance work. `Prepare time step` combines dynamic input reading with additional time preparation. The recorded native numerical interval uses the patched setup scopes, `Prepare solve` and `Solve`. The patch also reports the last two scopes for every timestep, with static setup reported separately. The comparison reports the resulting measured scope ratio and leaves dynamic input preparation separate. A stock CPU-time profiler cannot supply numerical wall-clock ratios. [MF6 wall-clock instrumentation](../working_tests/mf6_662_wall_profile.patch)

Run one model per process when collecting peak memory. The report records process RSS high water and the Warp device pool high water. The latter measures the solver allocator and leaves driver and graph allocations outside that particular metric. Five representative observation traces are sampled across the active-grid index range, and the report includes head and drawdown traces, a layerwise maximum error array, a map of the worst layer error by column and the cumulative water-balance curve.

## Initial verification

The independently rerun `tests/test001e_noUZF_3lay` case passed all 50 timesteps on Warp CPU against native MF6 on one CPU core. Maximum head difference was \(3.29\times10^{-9}\) m, maximum step RMS was \(1.29\times10^{-9}\) m, and wet/dry agreement held at every step. The cumulative signed DarcyWarp water-balance residual was \(9.90\times10^{-5}\) m³. Recomputing the native storage rates from the saved MF6 heads agreed with its budget within \(6.65\times10^{-12}\) m³/day.

The MF6 6.6.2 build with per-timestep timings recorded 50 matched preparation and iteration intervals. Their respective sums were 0.000052070 s and 0.003932603 s, consistent with the unrounded aggregates. The 50-step head comparison passed again against the saved CPU DarcyWarp heads. This fixture verifies the timer and comparison path.

## CUDA convergence corrections

Crinkle starts with a steady equilibrium. The importer previously enabled its steady continuation only when the entire simulation was steady. From the supplied Crinkle heads, the first Newton correction reached 643 m and the joint merit rejected every trial despite a drop in flow RMS. Applying the same conductance-scaled continuation during leading steady periods accepted the equilibrium in 93 updates. Subsequent transient steps retained zero continuation shift.

Crinkle later stalled at period 5, step 19. The final full Newton trial lowered flow RMS from 4.37 to 0.093 m³/day while the head-equivalent RMS increased from 5.40 to 10.69 mm as the wetting state changed. The joint search rejected it and took steps with fractions near 2 × 10⁻⁶. From the saved rejected heads and the same previous accepted step, a physical-flow search converged in six updates and matched the native head field within 36 nm. The existing transient search now retains the best measured physical decrease when the joint search fails, ahead of its bounded recovery. It evaluates the accepted residual with the unchanged physical laws and gates. The complete CUDA simulation passed all 181 timesteps from the supplied heads with a maximum head difference of 4.85 µm.

The two NWT problem 2 variants matched heads within 10 and 25 nm. Their raw wet/dry diagnostics differed on 381 and 409 cell-timesteps. The largest effective saturated depth on the disagreeing side was 8.1 × 10⁻²³ ft, too small to change the represented bottom elevation. The audit retains the raw signs and rejects any sign disagreement with a distinguishable saturated depth. Both variants passed head parity, local physical balance, storage and package budgets at every timestep.

The large confined shared-start run passed all ten transient steps and initially stalled on the final steady equation. Rebuilding the workspace at the rejected heads reproduced flow RMS of 1.23 × 10⁻⁶ m³/day and relative imbalance of 4.96 × 10⁻⁵, without an accepted update. Measuring the Krylov residual in flow units on the same heads accepted the equation in two updates with 462 FGMRES iterations. Relative imbalance reached 2.97 × 10⁻⁹ and the maximum MF6 head difference was 10.2 nm. Conductivity spans a factor of about 1.43 × 10⁷ in the model. The production path uses the same flow weighting only when the scaled confined steady FGMRES directions stall. The shared-start rerun used this retry and passed all eleven steps. The original twelve-step run passed again with the same last-step 14 Newton updates and 923 Krylov iterations. It never triggered the retry.

## Qualified CUDA simulations

All six compatible official workspaces passed every original-input step, for **591 of 591 timesteps**. Both post-initialization experiments passed, covering another 191 steps from identical starting heads. Crinkle's maximum difference after steady initialization was 4.79 µm with the shared head field and 4.85 µm in the original run. Its independently solved leading steady stage agreed within 39 nm.

| Original workspace | Active cells | Layers | Steps | Maximum head error (µm) | DarcyWarp numerical (s) | MF6 measured numerical (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three-layer column | 30 | 3 | 50 | 0.00329 | 0.784 | 0.00408 |
| Crinkle | 12,800 | 4 | 181 | 4.848 | 18.290 | 19.058 |
| Water-table recession | 22,801 | 1 | 288 | 0.00992 | 10.701 | 5.786 |
| NWT problem 2 | 22,400 | 14 | 30 | 0.00997 | 2.418 | 3.315 |
| Official NWT example 2a | 22,400 | 14 | 30 | 0.02424 | 2.420 | 5.523 |
| Large confined | 582,025 | 1 | 12 | 0.01015 | 15.306 | 81.088 |

The large confined measurements give a timing-scope ratio of 5.30. The end-to-end times were 17.31 s for DarcyWarp and 82.52 s for MF6. MF6 was faster on the 30-cell column and the recession case. The per-model CSV records the measured timestep distributions, closure, solver setup and output, iteration counts, paired ratios, CPU RSS, GPU allocator peak and simulated years per wall second.

The RTX 4070 Ti SUPER had 16,376 MiB of device memory and ran with driver 595.99.02 and Warp 1.17.0. The host had an Intel Core Ultra 9 285K, 24 logical CPUs and 125.3 GiB of RAM. The benchmark assigned one logical core to native MF6 and ran one CUDA solve at a time. The instrumented native build reported MF6 6.6.2 and GNU Fortran 16.2.0. Its executable SHA-256 is `fdfe00c19a6210f4b9e81e43793a7189b5fa3fc9246c32cc877a1698324e0062`.

Crinkle reused its workspace on 180 of 181 steps and built the hierarchy once. The large confined run reused its workspace on 11 of 12 steps, refreshed coefficients ten times and built the hierarchy twice at the steady solves. Its Warp allocator peak was 687 MiB. Separate 200 ms driver samples in the final confined reruns reached 922 MiB including CUDA overhead. The plots use the allocator scope consistently across all six cases.

The non-regional regression suite recorded 135 passes and one skip on CPU, and 136 passes on CUDA. Both runs deselected seven separately marked regional tests. The full Zell qualification is recorded separately against all 74 saved MF6 references.

The head and drawdown plots, per-timestep JSON, water-balance curves, discrepancy maps and measured runtime and memory scaling plots are retained with the external runs. On the benchmark host the original-input results are under `/tmp/darcywarp_transient_run_04` and the shared-start results are under `/tmp/darcywarp_transient_shared_run_02`.

[Original-input qualification and performance](../benchmark_results/mf6_transient_20261129/qualification.csv) · [Shared-start qualification](../benchmark_results/mf6_transient_20261129/shared_start.csv) · [Zell regression qualification](../benchmark_results/usgs_full_suite_dem_4036cb8_cached_01/qualification_summary.md)
