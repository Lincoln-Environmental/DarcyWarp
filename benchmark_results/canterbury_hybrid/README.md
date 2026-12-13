# Canterbury 100 m | Does global exploration improve adjoint calibration?

**Keep conventional bounded adjoint L-BFGS-B as the default. Defer transferring the hybrid to Model Optimizers, RichardsWarp, FloodWarp or SHANZ.** The inexpensive, useful result was the ability to identify nearly head-equivalent fields with materially different fluxes. Use those as diagnostic scenarios in DarcyWarp. The case does not establish calibrated uncertainty for heads or fluxes.

The hybrid lost on the original training objective in **all six** matched comparisons. Its small holdout gains on 116 pilots changed sign when individual spatial blocks were omitted. At 1,012 pilots the result depended on initialisation. At cell scale, both starts lost on held-out RMSE at 120 solves. Five-minute polishing largely removed the difference. Nothing here establishes distinct mathematical minima or global convergence.

## Holdout and the uncalibrated control

All experiments used [the packaged 100 m study](../../DARCY_WARP_PACKAGE/canterbury_case_study), 628 × 908 cells, 280,836 active and 279,421 free. We fitted 1,461 of 1,826 heads. The [split](results/split.csv) selects 14 entire 50 × 50 cell blocks by seeded permutation and observation counts alone. Withheld targets were excluded from calibration, regularisation choice, localisation, sketches, stopping, model selection and RML draws. The separate historical replay uses all heads solely to audit the archive. No experiment started at the historical solution.

**One block contains 223 of 365 withheld wells.** Well-weighted RMSE at the uniform start was 2.736 m. Neither final IES mean nor any matched deterministic fit improved on this value. The regional-gradient starts were also competitive (2.687 to 2.701 m). This is strong evidence against equating lower calibration cost with better spatial prediction here. The withheld sites have a different spatial mix from the training set. No buffer separates adjacent blocks.

As a post-fit sensitivity check we also report the square root of the mean of the 14 block MSEs. This gives a one-well block the same weight as the 223-well block. Equal-block RMSE favoured IES (7.18 m) over the uniform field (7.41 m). Across the 142 wells outside the dense block, RMSE was 3.964 m uncalibrated, 3.965 m for 116-pilot IES, 3.944 m for 1,012-pilot IES and 4.13 to 4.14 m for conventional 1,012-pilot adjoint. These are alternative summaries of the same split. [Omitting one block at a time](results/robustness.csv) changed the sign of hybrid improvement for both pilot grids and both starts.

![Held-out locations and sensitivity of predicted flows to initialisation](results/spatial.png)

## Matched calibration

Each endpoint charges 120 hydraulic solves, counting each forward, tangent or adjoint once. Timings differ because a forward is more expensive. The [full ledger](results/calibration.csv) also compares equal elapsed-time caps. Each pair below lists the uniform start first and regional gradient second. The objective includes the prior penalty. Comparisons of that objective are within a parameterisation.

| Controls | Method | Training objective | Train RMSE (m) | Withheld RMSE (m) | Numerical (s) | Elapsed (s) |
|---|---|---:|---:|---:|---:|---:|
| 116 | L-BFGS-B | 84,574 / 84,573 | 4.300 / 4.300 | 3.074 / 3.076 | 86 / 90 | 121 / 127 |
| 116 | Multiscale | 84,577 / 84,580 | 4.301 / 4.301 | 3.073 / 3.076 | 86 / 87 | 121 / 123 |
| 116 | Fixed continuation | 84,579 / 84,577 | 4.302 / 4.301 | 3.070 / 3.069 | 84 / 87 | 119 / 123 |
| 116 | Adaptive continuation | 84,578 / 84,579 | 4.300 / 4.301 | 3.071 / 3.073 | 83 / 87 | 118 / 123 |
| 116 | Covariance probe | 84,583 / 84,582 | 4.302 / 4.300 | 3.077 / 3.068 | 86 / 85 | 120 / 118 |
| 116 | Hopping | 84,600 / 84,595 | 4.304 / 4.303 | 3.064 / 3.066 | 88 / 88 | 125 / 123 |
| 116 | Hybrid | 84,603 / 84,597 | 4.303 / 4.302 | 3.067 / 3.064 | 84 / 86 | 118 / 119 |
| 1,012 | L-BFGS-B | 59,740 / 59,782 | 3.865 / 3.867 | 2.823 / 2.811 | 90 / 92 | 124 / 128 |
| 1,012 | Hybrid | 60,068 / 60,156 | 3.882 / 3.892 | 2.822 / 2.838 | 85 / 86 | 118 / 117 |
| 280,836 | L-BFGS-B | 39,178 / 37,965 | 3.424 / 3.366 | 3.034 / 3.023 | 87 / 87 | 127 / 126 |
| 280,836 | Hybrid | 41,083 / 41,030 | 3.471 / 3.444 | 3.101 / 3.048 | 86 / 77 | 123 / 111 |

Conventional, continuation, multiscale and hopping each used 60 forwards and 60 adjoints. Covariance and hybrid used 55 forwards, 58 adjoints and seven tangents. The first 30 evaluations coincide for conventional and exploratory methods. At 60 s the 1,012-pilot conventional runs were at 2.782 and 2.781 m withheld RMSE. Later improvement of their training objective coincided with deterioration on the withheld wells. This retrospective observation played no role in stopping.

With the uniform cellwise start, both methods reset L-BFGS memory at 120 solves and continued ordinary full-objective optimisation. At the 300 s cutoff, baseline had used 139 forwards and 139 adjoints (205.9 s numerical, 298.6 s elapsed), reaching 38,710 and 2.996 m. Hybrid used 138 forwards, 141 adjoints and seven tangents (207.2 s numerical, 298.1 s elapsed), reaching 38,740 and 2.991 m. The small RMSE difference does not justify adding exploration. The last atomic evaluation can finish beyond a cutoff and is excluded there.

![Objective and holdout histories against actual work](results/progress.png)

## Predictive uncertainty

All ensembles use 16 members. Both RML variants and the 116-pilot IES used identical initial prior draws and perturbed training targets. The [budget table](results/budget.csv) charges preparation of the calibrated centre and sketch to both RML variants. At five minutes the latest complete ensembles were as follows. RMSE is for the ensemble mean. CRPS and widths are in metres. Lower CRPS is better.

| Method | Completed work | Elapsed (s) | Withheld RMSE | CRPS | 80% coverage | Width |
|---|---|---:|---:|---:|---:|---:|
| IES 116 | 10 updates | 277 | 2.758 | 1.397 | 55.6% | 3.382 |
| IES 1,012 | 10 updates | 287 | 2.764 | 1.375 | 57.5% | 3.386 |
| RML 116 | 5 pairs/member | 296 | 3.055 | 1.409 | 58.6% | 3.400 |
| Paired-probe RML 116 | 4 pair-equivalents/member | 282 | 3.043 | 1.399 | 59.2% | 3.407 |

RML checkpoints sum measured member prefixes at equal effort per member. They reconstruct serial cost from completed trajectories. IES checkpoints use actual completed PEST++ iterations. At one minute IES had one update (2.752 and 2.716 m for 116 and 1,012 pilots), while the RML centre was still being fitted. Every planned trajectory completed in under ten minutes. The 15 and 30 minute caps therefore report the same completed endpoints. There were no independent 15 or 30 minute runs. Additional iterations would mainly test local refinement and ensemble contraction.

| Completed run | F / A / tangent | Numerical / elapsed (s) | Train / withheld RMSE | CRPS | 80% coverage | Width |
|---|---:|---:|---:|---:|---:|---:|
| IES 116 | 208 / 0 / 0 | 211 / 325 | 4.623 / 2.761 | 1.406 | 55.6% | 3.385 |
| IES 1,012 | 208 / 0 / 0 | 217 / 337 | 4.599 / 2.769 | 1.391 | 55.9% | 3.385 |
| RML 116 | 253 / 265 / 13 | 372 / 520 | 4.299 / 3.080 | 1.424 | 58.6% | 3.390 |
| Paired-probe RML 116 | 269 / 249 / 13 | 383 / 541 | 4.300 / 3.072 | 1.421 | 58.6% | 3.393 |

Both RML runs spent 121.4 s on the MAP fit and 14.9 s on a rank-12 sketch, then 383.8 or 404.6 s on perturbed fits. Both cost 531 hydraulic solves. The paired probes saved 9 mm of withheld RMSE and 0.003 m of CRPS at 21 s additional cost, with unchanged coverage. These short, bounded randomised optimisations are approximate and truncation-sensitive.

The predictive distribution mixes a Gaussian at each member head with SD equal to the study's clipped site standard deviation. CRPS uses the analytic absolute-moment identity and the central interval uses mixture quantiles. The study weights need not represent pure measurement noise. Without additional error, the raw 80% ensemble intervals cover only 0.3 to 1.4% of held-out measurements, with mean widths of 0.038 to 0.109 m. Even with error included, all four ensembles substantially under-cover. See [all scores](results/uncertainty.csv).

![Interval calibration and scoring against elapsed time](results/prediction.png)

## Flux ambiguity and field plausibility

Positive values denote discharge from the groundwater system. River exchange sums the free-cell, T-dependent general-head flux. Coastal discharge sums only free-to-sea prescribed-head faces, excluding flows along fixed boundaries. The following are unvalidated ensemble predictions. No river or coastal discharge observations enter the study.

| Method | River exchange P10 / P50 / P90 (10³ m³/day) | Coastal discharge P10 / P50 / P90 (10³ m³/day) | Mean area at upper T bound |
|---|---:|---:|---:|
| IES 116 | −2,986 / −2,972 / −2,961 | 620 / 631 / 641 | 38.6% |
| IES 1,012 | −2,088 / −2,024 / −1,440 | 558 / 577 / 612 | 63.1% |
| RML 116 | 446 / 491 / 536 | 514 / 523 / 533 | 8.3% |
| Paired-probe RML 116 | 455 / 496 / 595 | 510 / 525 / 531 | 8.4% |

IES and RML disagree even on the sign of net river exchange. T controls both aquifer flow and river conductance. The IES upper-bound occupancy and very small head spread warrant particular caution. Coverage, flux direction and local plausibility cannot be inferred from head RMSE alone. The 16-member design is a cost-limited test of one localisation and regularisation configuration.

At 1,012 pilots, conventional runs differed by only 0.011 m in withheld RMSE, yet net river exchange differed by 239,000 m³/day. In the [original covariance experiment](results/original_flat_cov.json), a contracted perturbation changed training heads by 30 mm RMS and net river and coastal discharge by −26,049 and −12,137 m³/day. The leading direction changed heads by 464 mm RMS. Both steps had the same prior length before bound projection. A six-direction sketch can miss sensitive modes. Here “weak” describes a probe with a small measured head response.

Between starts, conventional RMS log₁₀ T field differences at 120 solves were 0.008, 0.077 and 0.134 for the original, finer and cellwise maps. Hybrid differences were 0.036, 0.083 and 0.164. Conventional adjacent-cell RMS log₁₀ T differences rose from 0.011 to 0.020 to 0.035. Cellwise calibration placed 18 to 19% of active cells on a bound, compared with 1.5% to 1.6% on the fine pilot grid. These are diagnostics of roughness, diversity and bound saturation. Independent geological or flux data are needed to judge realism. See [field diagnostics](results/fields.csv) and [ensemble diagnostics](results/ensemble_fields.csv).

## Hydraulic and derivative audit

The archived dual-annealing run fitted all 1,826 heads in 17,572 evaluations over 8,386.6 optimisation seconds. Its stage-two weighted SSE was 91,807.180 and the adjacent-pilot penalty was 2,732.207, giving 94,539.387. Reconstructing the archived float32 RBF field and independently solving the equivalent confined FP64 NPF system gave **94,539.159** and 4.01847 m RMSE. This differs by 0.00024% in objective. The separate exported best_head file gives 90,043.489 weighted SSE and 3.99599 m RMSE. Its active heads differ from the replay by 0.239 m RMS. We retained both records and used the stage-two parameter replay for verification. Different observations, hardware and stopping rules rule out a direct historic speedup or predictive ranking. [Replay record](results/archive.json).

The single confined layer has 300 m thickness, K = T / 300, harmonic face conductance, study recharge × 0.5, and C = 2 T × wetted width × 100 / 300 on free GHB cells. The legacy archive boundary policy preserves the original treatment of stage overlaps and missing stages. This is a reproducibility choice with physical limitations. Every native CPU solve used FP64 packed NPF, independent acceptance and the same initial model top. An additional reconstruction checks fixed heads, free-cell divergence, GHB and recharge. Across reported trials, maximum free-cell RMS residual was below 2.8 × 10⁻¹⁰ m³/day and absolute net defect divided by recharge below 8.4 × 10⁻¹⁴. Small numerical defects provide no evidence that the specified boundaries represent real fluxes.

| Controls | Weighted JVP/VJP relative error | Full centred difference relative error | GHB contribution to directional derivative |
|---|---:|---:|---:|
| [116](results/check_original.json) | 1.45e-10 | 2.59e-10 | −643.4 |
| [1,012](results/check_fine.json) | 1.08e-10 | 1.65e-10 | +91.6 |
| [Cellwise](results/check_cells.json) | 1.51e-9 | 4.40e-10 | +101.8 |

The two-sided checks use perturbations of 1e-4 and 2e-5 at uncalibrated heterogeneous fields. The table reports the smaller step. The pullback sums conductivity sensitivities and the conductance sensitivity times dC/dT before applying the clipped base-10 transform and transpose interpolation. The full objective check includes regularisation.

## Experimental design

* The uniform start sets log₁₀ T = 3. The contrasting field adds 0.65 cos(π column / 907), expressed through each map. T is bounded to 100 to 10,000 m²/day. The original 10 × 15 multiquadric grid uses 116 adjustable knots and ε = 30 cells. Inactive knots are fixed to neutral 3, avoiding historical calibration information. The comparison uses double precision. The original interpolant reproduces the uniform value approximately between knots.
* The 34 × 51 grid uses 1,012 live bilinear pilots, assigning missing corners to the nearest live knot. The cellwise map smooths independent controls with a Gaussian of SD 1.2 km and adjusts variance near the boundary for approximately 0.30 dex marginal SD. Its penalty is the sum of squared white controls. Hydraulic resolution never changes.
* The objective sums squared residuals divided by max(site SD, 0.2 m)² and the squared adjacent live-pilot differences divided by 0.2² for the pilot cases. For simulations and sketches the intrinsic graph precision is completed by assigning the mean mode a 0.25 dex SD. This makes sampling possible while preserving the historical objective for the deterministic fits. Draws are clipped to bounds. RML centres the graph penalty on each draw. IES uses the same simulated prior but its own ensemble update, so its implicit regularisation differs from explicit MAP regularisation.
* Multiscale fitting uses additive block increments at 25 km and 12 km followed by individual pilots, carrying the accepted field between stages. Continuation scales the data term by 0.002, then 0.05, then 1. The adaptive intermediate weight is 20 times the current penalty to data ratio, clipped to [0.01, 0.5]. Both starts reached its lower clip. This gives limited evidence about adaptation. Selection throughout uses the lowest original objective evaluated.
* The full ablation is on 116 pilots. Baseline and hybrid run at all three levels. The hybrid combines prior-whitened randomised Gauss-Newton probing with structured hopping. Multiscale and continuation offered no clear calibration benefit. After 30 local evaluations, the hybrid probes one leading direction and both signs of a contracted draw, refines the better weak proposal and attempts a geographically tapered prior displacement. Hopping alone starts directly with regional draws. Radius and amplitude shrink on meaningful gains and grow on stagnation. Candidates within 0.01 RMS control units of previous proposals or retained solutions are skipped. Distinct refinements within 2% of the running best are tagged as scenarios. The default stagnation limit is two hops below 0.05% gain. The short budgets permit at most two hops, so long-run basin escape remains untested.
* RML uses the Freyberg randomised decomposition and inverse-square-root contraction for starting fields, then bounded optimisation in physical pilot coordinates. The paired variant evaluates opposite signs of the contracted displacement and refines the lower perturbed objective. This is the covariance and proposal-selection component of the hybrid. Basin solutions never enter the ensemble. PEST++ IES uses 16 members, one damping multiplier, full subsets, 12 updates and parameter-local Gaspari–Cohn weights with 20 km support. Only training targets are written to PEST++. IES was tested on both pilot grids. The paired RML comparison was limited to the original grid. Cellwise ensemble inference was outside this CPU experiment.
* The [solve histories](results) contain the full training objective, fluxes, costs, residuals and predictions. The pilot NPZ files retain trial parameters. Cellwise files retain best parameters and trial head predictions to bound storage. Identical baseline and covariance prefixes were reused where available and charged to every method. The CPU was shared between up to five single-threaded jobs, so small elapsed-time differences have limited significance. One overlapping job exceeded available memory and the interrupted multiscale run was repeated. Only completed runs are included.

## Reproduction and timing

Measured on AMD EPYC 9V45, Linux, Python 3.12, Warp 1.17.0, NumPy 2.3.1, SciPy 1.17.0, pyEMU 1.7.0 and PEST++ IES 5.2.16. Numerical time counts native forward iteration time and derivative calls. Elapsed optimisation time includes parameter mapping, K and GHB updates, solver and derivative setup, independent budgets, line search, and IES request handling where applicable. It excludes process startup, first-time kernel compilation, initial case construction, PEST control file preparation and post-processing. Construction measured 2.19 s, 0.20 s and 0.22 s respectively for the three baseline models. Peak calibration RSS was 1,376 MiB per process or less. PEST child high-water RSS is recorded separately because forked pages may be shared.

From the repository root, install the project test dependencies, matplotlib and pyemu, and put pestpp-ies on PATH. Use an empty directory for new results. The driver runs serially and refuses to overwrite the committed reference.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=.:benchmark_results
python -m pytest -q tests/test_canterbury_hybrid.py tests/test_npf_packed.py tests/test_npf662_adjoint.py benchmark_results/freyberg/test_sketch.py benchmark_results/freyberg/test_rml.py benchmark_results/freyberg/test_localizer.py
DW_CANTERBURY_OUT="$PWD/outputs/canterbury_new" python -m benchmark_results.canterbury_hybrid.benchmark
```

To reproduce tables and figures without solving, run the score and plot modules in that package with the output override unset. Exact wall-clock checkpoints depend on CPU load. Rerun only after changing the experiment or its inputs.

**Next decision.** Use the fine pilot adjoint for fast deterministic investigations and retain covariance probes as a diagnostic. Before considering transfer, test independent flux constraints, additional spatial folds and a defensible model-discrepancy term. Require reproducible head and flux improvements per unit time with adequate predictive coverage. No other repository was modified.
