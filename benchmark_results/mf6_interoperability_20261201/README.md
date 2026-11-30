# MF6 regional interoperability benchmarks

## Long Island

### Matched V-cycle and K-cycle runs

All four runs used the same prepared Long Island model, original starting heads, transient forcing and 181-period schedule. Each wrote all 181 head records and satisfied the configured IMS-style head-change test at every accepted step. The solver was fixed at `3ad8fd6`, with mixed-fast precision, CUDA graphs and FGMRES restart 24 on the RTX 4070 Ti SUPER. The native reference and other benchmark simulations were paused during CUDA timing. [Machine-readable timings and closure measurements](long-island-cycle-comparison.json)

| Outer head-change limit | Cycle | Post-construction | Iterations only | Full prepared | Newton | Krylov | Sparse recoveries | Peak GPU MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.1 m | V | 205.17 s | 121.18 s | 246.36 s | 940 | 8,610 | 0 | 13,614 |
| 0.1 m | K | 190.82 s | 112.43 s | 229.07 s | 930 | 4,521 | 0 | 13,688 |
| 3 ft | V | 169.77 s | 83.48 s | 213.00 s | 738 | 5,595 | 0 | 13,588 |
| 3 ft | K | 161.07 s | 78.75 s | 199.45 s | 729 | 2,947 | 0 | 13,656 |

K-cycle reduced post-construction runtime by 7.0% at 0.1 m and 5.1% at 3 ft. The first steady period took 22 Newton and 372 Krylov iterations with V-cycle and 18 Newton and 164 Krylov iterations with K-cycle at both tolerances. The first 3 ft V-cycle attempt ended in a segmentation fault in the CUDA driver during Newton iteration 19. The table records the completed retry, which used a 64 MiB host stack limit and Python fault tracing. The cause of the driver fault is unconfirmed.

Across 181 periods, the largest V–K timestep RMS difference occurred in period 44 at both tolerances. It was 19.02 mm at 0.1 m and 22.74 mm at 3 ft. Maximum pointwise V–K differences were 135.0 mm at 0.1 m and 344.9 mm at 3 ft, including dry cells. Among jointly wet cells the maxima were 135.0 mm and 227.0 mm. [Per-period V–K head comparisons](long-island-vs-k-heads.csv)

### Earlier K-cycle measurements with concurrent native runs

The prepared model has 11,388,300 structured cells, 3,724,166 active cells, 25 layers and 181 periods. Preparation of the supplied workspace took 550.28 s. Both DarcyWarp runs used the supplied initial heads and stress schedules, including head-dependent pumping. Each wrote all 181 double-precision head records. The published IMS file specifies an outer head-change limit of 3 ft. The sensitivity run uses 0.1 m (0.328084 ft). All head changes used to certify these runs were measured on full, unshifted groundwater Newton corrections. The largest accepted head change in the sensitivity run was 0.099114 m.

| Outer head-change limit | Full prepared execution | Post-construction computation | Numerical iterations | Newton | Krylov | Sparse attempts | Peak GPU memory |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 ft | 319.47 s | 255.45 s | 78.96 s | 729 | 2,947 | 0 | 13,656 MiB |
| 0.1 m | 345.50 s | 281.44 s | 112.82 s | 930 | 4,521 | 0 | 13,854 MiB |

The RTX 4070 Ti SUPER ran mixed-fast FGMRES with a K-cycle, restart length 24 and CUDA graphs. The published-settings run used solver revision `f46e314`. The sensitivity run used `3ad8fd6`, which keeps the switch to unshifted Newton fixed when overriding the stopping tolerance. The accepted steady step was identical in both runs. Full elapsed time includes loading the prepared file, construction and output. Sampled memory covers the device. Native timing and reference runs were operating concurrently on separate CPU cores.

The first 32 matched original-settings MF6 periods had worst timestep RMS head differences of 2.026 mm (3 ft) and 2.015 mm (0.1 m). The largest differences among cells wet in both solutions were 0.264 m and 0.194 m. The raw maxima, including subsurface heads below the modelled bottoms of dry cells, were 0.979 m and 1.002 m. These measurements cover the first 32 periods. Over the complete 181-period DarcyWarp histories, changing the stopping tolerance changed heads by at most 1.272 mm in timestep RMS. The largest single difference between those two histories in jointly wet cells was 1.075 m in period 132.

Native MF6 6.6.2 with the supplied USGS settings wrote its first steady head record after 329.75 s, including loading and output. It used 12 outer and 600 inner iterations. A tighter reference independently completed the steady period. Its heads differed from the USGS-settings reference by 1.608 mm RMS and 7.681 mm maximum. The published-settings reference is the primary comparator. The full native runtime and matched speedup are pending at this snapshot.

## Corpus and timing scopes

The CSV contains one entry per inventoried workspace and additional entries for separately measured solver configurations. The prepared models, full histories and per-step audits are under the external DarcyWarpBenchmarks directory. Missing clocks denote missing or unmatched measurements. Compile failures and incomplete simulations retain a reason. Successful execution and independent qualification have separate statuses.

DarcyWarp computational timing synchronizes CUDA on both sides of numerical setup and solving, decoded forcing application, dynamic geometry construction and the resident-head transfer needed by the next timestep. Independent audits and output file writes lie outside these phase timers. Full elapsed time includes output and report generation. Lightweight solver progress callbacks contribute some host overhead to the measured solve. The separate iteration column uses the nonlinear iteration clock. MF6 computational timing uses monotonic native profiler intervals for solver allocation and timestep preparation, solution and finalization, excluding dynamic file input, output-control parsing and output. The timed native runs suppress IMS listings and per-iteration CSV. Legacy package and time-series input that cannot be isolated is flagged in the table. Only matched computational intervals contribute to headline speedups.

The seven PDF figures separate steady and transient workloads. Previous full-workspace DarcyWarp timings and current prepared execution include different input costs. The calibrated Middle Humboldt run retains its fixed numerical qualification at `4997033`. Its native cellwise binary budgets cover the first timestep. All-period checks use saved listings, reconstructed storage and SFR continuity. Long Island's listing comparisons cover gross package flows, including storage reconstructed from successive DarcyWarp heads. They do not establish cellwise flow parity.

## Source and run records

The Long Island USGS release identifies the 2005–2019 transient scenario and its original MF6 version. The timing receipts record the actual executable and DarcyWarp revision used in this campaign. [USGS Long Island release](https://doi.org/10.5066/P907ORL5)

The scripts in `working_tests` prepare and validate the persistent corpus, record synchronized execution, compare heads and package flows, and regenerate the CSV and figures. For an MF6-closure sensitivity run, `run_mf6_corpus_case.py` accepts `--closure mf6 --outer-tolerance-m 0.1`. The solver API uses `closure="mf6"` and accepts `outer_head_change_limit` in the model's native length units.

## Middle Humboldt with the published nonlinear closure

At `d2564f9`, the calibrated prepared model completed 661/661 timesteps with zero sparse recoveries. Both groundwater and full ordered stream routes used the source IMS outer limit of 0.01 ft (3.048 mm). Every timestep met the groundwater head, stream stage and transient inflow-change tests. The largest flow-equivalent change was 0.0099885 ft. The complete history differed from the saved tight MF6 reference by at most 0.94553 mm, with worst timestep RMS 0.003219 mm.

The synchronized corpus harness measured 129.28 s full, 116.02 s post-construction and 78.43 s in numerical iterations. Separate compilation took 39.36 s. The run used mixed-fast CUDA, V-cycle, FGMRES restart 8, 6,424 Newton iterations and 32,904 Krylov iterations. The original 71.22 s full qualification used a different harness and a 128-iteration Krylov budget. The authored run used the imported 4,000-iteration budget and ordered stream comparisons at candidate endpoints. These measurements do not isolate the runtime effect of the outer tolerance. All-period original-settings native head and listing comparisons remain in progress.
