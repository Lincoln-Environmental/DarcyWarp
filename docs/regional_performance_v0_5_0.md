# DarcyWarp v0.5.0 regional performance findings

DarcyWarp ran these cases on one NVIDIA GeForce RTX 4070 Ti SUPER. Each measurement retains its execution revision and timing boundary. The native comparisons use saved MODFLOW 6.6.2 runs.

## Zell and Sanford

All 74 steady-state cases ran from existing prepared `.dw` inputs on the v0.5.0 production tree at `08403c9675ba38bb81ab779a2c6054bf042255b8`. The tests used K-cycle-preconditioned FGMRES, mixed-fast precision, CUDA graphs and qualified physical closure. Both solves started from the same DEM heads in the free cells, with the archived heads at fixed and inactive cells. Both passed physical acceptance in all 74 cases.

| Timing interval | Cases | Median (s) | 10th–90th percentile (s) |
| --- | ---: | ---: | ---: |
| DarcyWarp first solve on the already constructed model | 74 | 10.47 | 4.50–38.10 |
| DarcyWarp second solve on the live model | 74 | 6.44 | 2.58–33.57 |
| Newton and Krylov iterations within the second call | 74 | 1.20 | 0.47–29.35 |
| Archived MF6 engine elapsed | 74 | 173.77 | 39.21–1,533.45 |
| Instrumented MF6 post-construction compute | 61 | 81.70 | 27.06–715.24 |

The second call starts after the initial model build. It includes restoring the original DEM heads, numerical preparation, solver-required transfers, iteration and production acceptance. Its clock ends after CUDA synchronisation, before writing the accepted heads. This reproduces the warm-solve convention of the original single-instance benchmark. Here both calls use the same coefficients and forcing. Calibration with parameter changes also incurs the corresponding update and refresh costs. [Durney and Fourie, §2.7 and Tables 4–5](https://doi.org/10.1016/j.envsoft.2026.107081)

Keeping the model live saved a median **3.88 s per case**. All second calls reused the independent reference, Newton workspace and multigrid hierarchy. Of the 46 cases whose warm iterations took less than 2 s, the full warm solve took a median **4.35 s**. Six complete warm solves took less than 2 s. Cold and warm heads were identical in 71 cases. Across all 74, their largest maximum difference was **0.077795 mm** and their largest RMS difference was **0.005140 mm**. [Per-model clocks and run identities](../release_evidence/v0.5.0/zell-prepared-timings.csv)

The median per-model ratio of archived native engine time to warm DarcyWarp time was **23.50×** under the paper's convention. The native clock includes MF6's own initialization and configured output. The archived MF6 timings used their recorded IMS settings and shared the host during the earlier campaign. DarcyWarp ran sequentially under qualified physical closure. The independent historical DEM-start qualification passed all 74 cases, with a maximum head difference of **4.76 mm** against the selected MF6 references. [Historical head and budget qualification](../release_evidence/v0.5.0/zell-dem-reference.csv)

## Middle Humboldt

| Timing interval | Seconds |
| --- | ---: |
| Tight MF6 reference, engine elapsed | 2,330.166 |
| DarcyWarp, full prepared execution | 71.22 |
| DarcyWarp, full execution from the original MF6 workspace | 87.76 |
| Prepare the `.dw` file once | 24.66 |

The optimized V-cycle run at `4997033` accepted all **661 timesteps** and wrote every head record. Maximum head difference against the tight native reference was **0.9462 mm**. The merged release retained the qualified solver and reproduced the accuracy in its separate regional replay. The table retains the original measured wall times. [DarcyWarp performance receipt](../release_evidence/v0.5.0/humboldt-4997033.json) · [Native timing receipt](../release_evidence/v0.5.0/humboldt-native-timing.json) · [Release replay](../release_evidence/v0.5.0/regional-checks.json)

## Long Island

The model has **3.72 million active cells across 25 layers**. Stock MF6 and DarcyWarp completed all **181 stress periods** using the published 3 ft outer head-change tolerance. The isolated K-cycle run at `3ad8fd6` supplied the prepared timings below. The release replay produced the same heads.

| Timing interval | Seconds |
| --- | ---: |
| MF6, active process CPU time | 13,363.08 |
| MF6, elapsed wall time including a requested pause | 15,184 |
| DarcyWarp, full prepared wall time | 199.45 |
| DarcyWarp, synchronized post-construction compute | 161.07 |
| DarcyWarp, numerical iterations | 78.75 |

The native run wrote 71.2 GB of binary groundwater budgets and all 181 head records. The DarcyWarp timing used its standard head and report output. The native run provides process clocks and the CUDA run provides scoped wall clocks. The worst timestep RMS head difference was **2.411 mm**, the raw maximum was **2.116 m**, and the maximum where both models were wet was **0.517 m**. Both strict head and gross-package gates failed. The two runs demonstrate completed execution at the authored tolerance. [Native completion and comparison](../release_evidence/v0.5.0/long-island-native.json) · [Isolated DarcyWarp timings](../release_evidence/v0.5.0/long-island-cycles.json)
