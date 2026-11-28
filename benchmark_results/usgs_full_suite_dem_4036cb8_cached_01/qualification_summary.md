# Final Zell DEM-start qualification

DarcyWarp qualified **74 of 74** models on CUDA at `4036cb8`. All 71 previously qualified models retained qualification. Each solve started from the same free-cell DIS top heads used for its archived native MF6 reference, with archived heads retained on fixed and inactive cells. All runs used mixed-fast precision, five requested K-cycle levels, CUDA graphs and the existing 240-update limit. The 10 µm anchored-cell allowance, 1 µm acceptance head RMS gate and 5 mm maximum head parity gate were unchanged.

The independent audit used the archived IMS endpoint for 38 models and a cached tight MF6 endpoint for 36. It reran no Zell MF6 solves. The per-model table includes the selected parity reference, both head errors, face rates, package exchanges, physical closure, iteration counts, timings and initial-head digests.

| Case | Newton updates | FGMRES iterations | Relative cell imbalance | Tight head RMS (mm) | Tight head maximum (mm) | Iteration (s) | Numerical solution (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1301 | 193 | 47,621 | 4.43e-10 | 0.000657 | 0.036386 | 404.94 | 413.42 |
| 1503 | 116 | 27,707 | 9.02e-10 | 0.002212 | 0.038188 | 469.13 | 476.75 |
| 1809 | 63 | 9,134 | 1.43e-11 | 0.000885 | 0.021071 | 126.83 | 133.63 |
| 1606 | 49 | 9,292 | 7.66e-10 | 0.000421 | 0.189914 | 210.46 | 222.47 |
| 1807 | 84 | 23,287 | 1.68e-10 | 0.000150 | 0.003082 | 91.43 | 97.79 |

The baseline 1301 and 1503 failures followed short fallback steps that raised the nonlinear flow error sharply. Checked Newton recovery reached physical balance in both. At the tight MF6 endpoint for 1809, DarcyWarp reproduced the local face flows and residuals. One extra descending refinement on the final production path reduced the maximum parity difference from the baseline 7.92 mm to 0.021 mm. Four models used sparse recovery in the final run. [Targeted numerical evidence](../usgs_dem_development_9999b41/qualification_summary.md)

## Timing

The measured single-GPU sequential end-to-end batch took **5,585.24 s** (93 min 5 s), or **0.795 models/min**. Its 74 numerical solution intervals total 2,661.07 s. The host had an Intel Core Ultra 9 285K with 24 logical CPUs and 125.3 GiB of memory, and an RTX 4070 Ti SUPER with 16,376 MiB of GPU memory. The solve process could use logical CPUs 10–23. The subsequent independent audit used up to ten CPU workers.

| DarcyWarp scope | Median per model (s) |
| --- | ---: |
| Translation, construction and parameter assignment | 35.13 |
| Solver setup and operator assembly | 7.09 |
| Nonlinear and linear iterations with internal checks | 1.58 |
| Solution retrieval | 2.32 |
| Total numerical solution | 12.41 |
| Independent physical check in the importer | 1.76 |
| Head-file output | 0.010 |
| End to end through the importer | 53.19 |
| Later independent parity audit, per worker | 100.30 |

The prior 2.10 s median measured iteration work. The numerical solution interval also measures solver preparation, assembly, solver-required transfers, hierarchy setup and retrieval. Stage medians use separate distributions.

Across the 71 paired historical DarcyWarp passes, the median prior/current iteration-time ratio was 1.22 and the geometric mean was 1.22. The 5th, 25th, 75th and 95th percentiles were 0.83, 1.04, 1.44 and 1.68. The paired median end-to-end ratio was 1.53. Those historical runs had different host load. The largest iteration increase was 1606, from 160.07 to 210.46 s, with five sparse recovery solves. Its Newton updates fell from 69 to 49 and its FGMRES iterations from 15,944 to 9,292. The next largest iteration increase was 3.99 s. The 1807 control used the same 84 Newton updates and 23,287 FGMRES iterations and took 91.43 s versus 92.36 s.

The cached native MF6 process receipts give a median 173.80 s across all 74 cases and a sum of 44,561.39 s across the recorded single-core process intervals. Those jobs ran concurrently in the historical suite. The cached evidence lacks matched numerical wall intervals and isolated serial or parallel ensemble wall times, so exact paired solver speedups and ensemble speedups are unavailable. Tight native reference times are recorded separately from the cold archive process times. Small transient inventory and tooling checks used separate CPU cores during the DarcyWarp batch. Regional native runs and parity audits were outside the timed GPU batch.

[Per-model qualification and timings](dem_qualification.csv) · [Machine-readable summary](dem_results_summary.json) · [Timing boundaries](../../docs/mf6_regional_qualification.md)
