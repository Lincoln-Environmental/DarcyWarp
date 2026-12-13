# Regional head prediction and flux uncertainty in Canterbury

**Keep the adjoint for calibration and sensitivity analysis. Defer transfer of adjoint RML as a regional uncertainty method.** On three buffered spatial splits, localised IES with 16 members delivered lower pooled head error at about half the cost of eight RML evaluations per member. Most of the improvement over the uncalibrated model came from predicting spatially correlated residuals. Neither ensemble establishes the direction or magnitude of net river exchange.

This is a follow-up to the [historical study](../canterbury_hybrid/README.md) at `d04791ad`. The only regional model used here is the archived 100 m [Canterbury case](../../DARCY_WARP_PACKAGE/canterbury_case_study). The new runs use 1,012 T pilots on the unchanged 628 by 908 grid with 280,836 active cells. No historic fit initialises a new calibration. The [counterfactual](results/history.csv) is the sole use of archived calibrated fields.

## How much of the prediction comes from the groundwater model?

The following scores pool 1,093 distinct withheld observations over 203 distinct 2 km tiles. RMSE is the square root of pooled mean square error. Each tile contributes equal total weight in the balanced columns. All head errors, widths and CRPS are in metres. Raw RMSE uses the hydraulic predictions alone. GP denotes conditional prediction of a Gaussian spatial discrepancy using training residuals. Coverage is for central 80% predictive intervals including the observation error proxy. Time is median serial expenditure per fold.

| Method | Seconds | Raw RMSE | Predicted RMSE | Equal-tile RMSE | CRPS | Equal-tile CRPS | Coverage | Equal-tile coverage | Width |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncalibrated centre | 3 | 4.560 | 4.560 | 6.870 | 2.284 | 4.032 | 52.6% | 29.3% | 3.083 |
| Uncalibrated prior, 64 draws | 93 | 4.651 | 4.651 | 7.027 | 2.242 | 3.978 | 58.2% | 36.4% | 3.673 |
| Uncalibrated hydraulics + GP | 30 | 4.560 | 2.126 | 3.376 | 0.901 | 1.446 | 90.9% | 79.4% | 4.835 |
| Joint MAP + GP | 81 | 5.050 | 3.261 | 5.267 | 0.946 | 1.568 | 92.0% | 82.2% | 4.835 |
| Laplace + GP, 16 | 143 | 5.131 | 3.277 | 5.301 | 0.935 | 1.542 | 91.9% | 81.9% | 4.962 |
| RML + GP, 16, eight evaluations | 388 | 5.107 | 3.293 | 5.332 | 0.932 | 1.537 | 91.9% | 81.3% | 4.963 |
| IES + GP, 16, six updates | 193 | 4.420 | 2.048 | 3.265 | 0.860 | 1.348 | 92.7% | 82.9% | 4.908 |

![Spatial validation by fold](results/heads.png)

The nominal coverage hides large errors. With parameter spread and measurement error alone, RML covered 55.7% of wells and IES covered 57.4%. With the GP both overcover by well count. Giving equal weight to tiles brings average coverage closer to 80%, but tells little about the tails in sparsely monitored areas.

| Fold | Training / buffer / test | Test tiles / largest count | MAP train / test | RML train / test | IES train / test | Uncalibrated + GP test |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1,321 / 139 / 366 | 68 / 79 | 4.40 / 1.48 | 4.47 / 1.49 | 4.64 / 1.46 | 1.51 |
| 1 | 1,332 / 130 / 364 | 68 / 59 | 4.46 / 1.64 | 4.46 / 1.62 | 4.49 / 1.61 | 1.81 |
| 2 | 1,320 / 143 / 363 | 67 / 53 | 4.16 / 5.21 | 4.25 / 5.27 | 4.36 / 2.81 | 2.83 |

Training RMSE uses physical heads and test RMSE includes the GP. In fold 2, tile 89 contains two free cells with a mean nearest-training distance of 6.89 km. Both RML predictions were too low. The tile accounts for 83.2% of RML test squared error, with RMSE 64.78 m compared to 22.74 m for IES and 22.28 m for the uncalibrated model with GP. The estimated conditional discrepancy SD averaged just 3.63 m there. The same failure is already present at MAP. All scores retain both wells. Sparse extrapolation requires attention to the physical model and local data, even with spatial conditioning.

The [splits](results/split.csv) use locations only. Assign whole 20 by 20 cell tiles in descending count to five groups, balancing counts inside 10 km sectors with a small global count weight of 0.07. Evaluate the first three groups separately and remove training sites within 500 m of any test site. The historical 223-well block no longer dominates one split. These are three partial spatial folds with overlapping training sets, not independent replicates. Training, discrepancy estimation, member selection and stopping never access validation targets for that fold. The historical all-site benchmark is excluded from this comparison. [Tile attribution](results/tiles.csv) is post-fit only.

## Prior and likelihood audit

The [historical graph penalty](../canterbury_hybrid/fields.py) used nearest-neighbour log differences scaled by 0.2 dex. Sampling added a rank-one precision giving the regional mean a 0.25 dex SD. A uniform 0.25 dex shift therefore cost zero in the old squared penalty and one under the sampled precision. The historical Laplace construction used the completed prior while RML left the mean unpenalised. Clipping also changed the sampled distribution. A [1,024-draw audit](results/audit.json) found mean-mode SD 0.248 dex, average marginal SD 0.320 dex and 0.21% of pilot values outside the bounds before clipping. The omitted penalty weakens control of the mean. Clipping prior draws alone looks insufficient to explain severe contraction. Posterior saturation, short-range smoothing, treating correlated residuals as independent information and omitted sources of uncertainty are separate concerns. These changes do not isolate a single causal effect.

All new controls are independent standard normals in latent coordinates. Each group has a regional component and centred local components. For pilot covariance K with entries exp(−distance / length), use its symmetric square root B and remove each column mean. The pilot log multiplier is L tanh((regional SD × z₀ + spatial SD × centred B z)/L). Interpolate these bounded log multipliers bilinearly before exponentiating base ten. L is the log10 upper factor. Spatial SD describes the uncentred Gaussian before bounding. Centring removes competition with the pre-transform mean. A redundant white direction has no hydraulic effect and retains its unit prior. The regional control does not prescribe an exact area-weighted mean after the nonlinear transform.

| Property | Reference | Regional / spatial SD, dex | Exponential length | Multiplier range | Pilots |
|---|---|---:|---:|---:|---:|
| T | 1,000 m²/day | 0.25 / 0.30 | 5 km | 0.1 to 10 | 1,012 |
| Recharge | 0.5 times archived base | 0.10 / 0.08 | 12 km | 0.4 to 2.5 | 116 |
| River conductance | 1,000 × width × 2Δx / 300 | 0.45 / 0.35 | 7 km | 0.0316 to 31.6 | 116 |

These are working geological assumptions. T preserves the historical range and allows heterogeneity over several fine pilot spacings. Recharge varies more smoothly and narrowly around the supplied spatial pattern. Effective riverbed resistance is poorly known, so conductance has the widest multiplier range and a separate field. Nearby reaches can covary. Only free river cells respond. Regional north, south and sea boundaries prescribe heads and the west is no flow. Introducing another conductance there would require an external stage and a resistance model. We retained the archive's boundary policy, including the previously documented overlap and missing-stage issues.

The joint model has 1,247 white controls. The MAP objective is half the squared norm of W(h(z) − y) plus half the squared norm of z. RML replaces the two vectors by W(h(z) − y) − ε and z − zᵢ respectively, with independent unit-normal ε and zᵢ. MAP is defined in latent coordinates. The smooth forward transform needs no density Jacobian in that objective. There is no hard pilot clipping. PEST++ has an additional numerical guard at ±12 latent units. We monitor it separately from physical bounds.

### Separating measurement error, parameter variation and discrepancy

* The archived descriptor max(std_gwl, 0.2 m) supplies a fixed observation SD proxy. It can include temporal variability and is not a laboratory estimate of instrument precision.
* For training wells, R is diagonal observation variance plus independent discrepancy variance τ² and a correlated component a² exp(−distance / ℓ). W is the symmetric inverse square root of R. For each fold, minimise Gaussian negative log marginal likelihood including log determinant, using the mean and covariance of 16 prior head fields **at training sites only** plus R. Freeze this common joint-model error estimate for all nested spatial MAP tests and ensemble methods. Using a rank-at-most-15 empirical prior covariance is an approximation.
* The estimated spatial SDs were 7.54, 7.72 and 6.35 m, with lengths 40, 40 and 33.86 km. Two lengths reached the imposed 40 km maximum and all independent nuggets reached the 0.01 m minimum. Independent-only estimates were 3.49, 3.35 and 3.08 m. Spatial training negative log likelihood was lower by roughly 1,200 units per fold. Re-estimating with 64 prior fields as a sensitivity check gave 7.04, 7.23 and 6.07 m and lengths 40, 40 and 32.84 km. These checks never updated calibration. Ranges and variance allocation remain uncertain.
* At each withheld location v and for each physical prediction hᵢ, add Kᵥₜ R⁻¹(yₜ − hᵢₜ) to hᵢᵥ. Its within-member variance is observation variance plus τ² + a² − Kᵥₜ R⁻¹ Kₜᵥ. Between-member variation of the conditional means represents remaining parameter uncertainty. Compute CRPS analytically for the equal-weight Gaussian mixture and invert its CDF for the 10th and 90th percentiles. Raw scores use only physical members and measurement SD. MAP and the fixed hydraulic reference have zero between-member variance. No interval-width calibration used coverage.
* The GP corrects head predictions only. It does not change solved hydraulic heads, restore flux identifiability or justify applying the head correction to river or sea flows. All flux results below are unvalidated scenarios.

## Physical controls and identifiability

The nested comparison below changes one group at a time on fold 0. Each fit starts at the same uncalibrated centre, with the same spatial error model. Net flux is positive towards rivers. All entries are MAP point estimates.

| Adjustable properties | Training RMSE | Raw test RMSE | GP test RMSE | GP CRPS | Geometric T (m²/day) | Recharge (million m³/day) | Net river (million m³/day) |
|---|---:|---:|---:|---:|---:|---:|---:|
| T with historical T-linked conductance | 4.612 | 4.127 | 1.492 | 0.789 | 1,117 | 1.659 | +0.797 |
| T with fixed reference conductance | 4.581 | 4.085 | 1.491 | 0.788 | 1,395 | 1.659 | +0.489 |
| Add regional recharge | 4.570 | 4.073 | 1.491 | 0.789 | 1,358 | 1.502 | +0.368 |
| Add spatial recharge | 4.570 | 4.075 | 1.491 | 0.789 | 1,353 | 1.501 | +0.369 |
| Add separate regional and spatial riverbed conductance | 4.402 | 4.042 | 1.480 | 0.775 | 2,153 | 1.329 | +0.145 |

Recharge flexibility had little incremental predictive value. The river controls reduced training loss from 498 to 476, with total conductance down to 9.3% of reference. The same change moved regional T by 59% and reduced net exchange by more than half for only 0.011 m improvement in GP test RMSE. Head fit cannot discriminate these hydraulic relationships with confidence.

### Mechanism behind the historic flow reversal

The historical 116-pilot IES and local RML final fields had median geometric T of 5,379 and 1,831 m²/day. Median fractions at the hard T maximum were 38.6% and 8.4%. We held each of those 32 fields, recharge and fixed stages unchanged and replaced T-dependent river conductance by the same reference conductance. This required 32 new forwards and no refitting.

| Historic ensemble | Median gross gain / loss before | Median gross gain / loss with fixed C | Median net before / after | Median training head change RMS |
|---|---:|---:|---:|---:|
| IES | 25.24 / 28.20 | 10.73 / 13.28 | −2.972 / −2.553 | 0.444 m |
| RML | 12.49 / 11.99 | 7.05 / 6.44 | +0.491 / +0.596 | 0.478 m |

Flows are million m³/day. Gross gains and losses are positive magnitudes summed separately over cells. Medians need not subtract to the median net flow. The linkage amplified gross turnover. The sign disagreement persisted under identical riverbed conductance, implicating the T fields and their effects on gradients and exchange with fixed heads. There are no observations here that select a correct sign.

As a separate [sensitivity experiment](results/sensitivity.csv), compute the gradient of net exchange including both head response and the direct conductance term. Remove its projection onto the 20 fitted head modes and test both signs of the remaining unit vector at the joint fold 0 MAP. Training heads moved by only 0.132 and 0.188 m RMS while net river exchange ranged from −0.347 to +0.557 million m³/day and coastal discharge from 0.112 to 0.150 million m³/day. The leading head direction at the same step size moved heads by 0.434 and 0.705 m. The remaining direction is weak in this measured comparison, not an exact null space. These probes are sensitivity experiments only.

## Inference and cost accounting

The [native packed CPU path](../canterbury_hybrid/hydraulics.py) uses FP64 K-cycle NPF, independent hydraulic acceptance and a separate face-flux budget on the full grid. We reused the Freyberg randomised decomposition, Gaussian contraction, PEST++ FIFO driver and localisation taper. No basin hopping was used. The historical scripts retain their original defaults.

1. The deterministic fit uses adjoint L-BFGS-B, with physical bounds in the transform, up to 24 objective-gradient evaluations. Save the best evaluated training objective, including line search trials. The robust sensitivity test uses pseudo-Huber loss on symmetrically whitened innovations with cutoff 2. Its post-fit Gaussian conditional is a diagnostic approximation.
2. At each MAP, approximate the whitened observation Jacobian by 20 right singular directions V. Apply the inverse square root of I + JᵀJ by multiplying those coordinates by 1/√(1 + s²) and leaving the complement unchanged. Three independent reverse probes per fold captured just 29%, 37% and 23% of squared probe norm in V. The truncated Laplace covariance can overstate unresolved variation. In fold 0 its regional latent SDs relative to prior were 0.80 for T, 0.99 for recharge and 0.76 for conductance. These are approximate indicators.
3. Start RML at the MAP plus a contracted standard prior draw. Step one is the nonlinear Laplace prediction. Continue in the same preconditioned coordinates, with each member's exact perturbed latent prior and observation target. Use the lowest perturbed training loss so far per member at each evaluation cap. The 16 and 32 members are prefixes of 64 on fold 0. The other folds use 16. Incomplete optimisation, nonlinearity and finite samples preclude an exact posterior interpretation.
4. PEST++ IES uses identical prior vectors, hydraulic mapping, whitening and random observation draws. The observation file contains white noise against simulated W(h − y). Local analysis uses a Gaspari–Cohn taper with 20 km support and unlocalised regional controls. Localising in white coordinates at the original sites is approximate since whitening and the covariance root mix locations. We use actual accepted member indices verified against both parameter and simulated observation files. Different ensemble sizes require distinct updates, but all use cached common initial forwards. Standard IES uses approximate updates with prior scaling off and regularisation factor zero. Its starting prior matches RML, its update and acceptance objective differ. A fold 0 sensitivity with unit latent prior scaling, full updates and regularisation factor one retained the starting ensemble through three attempted updates before PEST++ stopped. We report this separately as IES-reg.
5. Elapsed times are serial equivalents from measured component clocks. Include one model setup per phase, training discrepancy estimation and the first 16 prior forwards where required. IES includes its own initial forwards once, even when cached. RML includes MAP, sketch and every member's cost up to that evaluation, including an adjoint already computed at the Laplace point. Prefix costs describe what a uniformly capped run would cost. Numerical time sums the solver's forward timer and timed linearised products. End-to-end includes parameter maps, budget checks, optimiser work and PEST++ communication. Python startup, offline scoring and benchmark archive writing are separate. Concurrent independent jobs shared an AMD EPYC 9V45 host with one BLAS/OpenMP thread per process. Small timing differences are not significant.

### Error-model comparison

Pooled MAP results use the same starting field, hydraulic controls, bounds and evaluation limit. All three folds use the same fixed alternatives. Only the training sites determined the discrepancy parameters. We extended the fold 0 likelihood checks to the other folds without changing their settings. Each variant used the same hydraulic prior.

| Likelihood | Raw RMSE | Predicted RMSE | Tile RMSE | CRPS | Coverage | Width |
|---|---:|---:|---:|---:|---:|---:|
| Measurement only | 3.381 | 3.381 | 5.277 | 1.535 | 55.5% | 3.083 |
| Independent discrepancy | 4.446 | 4.446 | 7.095 | 1.706 | 90.4% | 9.217 |
| Spatial Gaussian | 5.050 | 3.261 | 5.267 | 0.946 | 92.0% | 4.835 |
| Robust residuals with GP diagnostic | 4.946 | 3.131 | 5.048 | 0.939 | 91.9% | 4.835 |

With measurement error alone, training RMSE was 2.61 to 2.71 m. All positive-recharge cells were near a bound, with total recharge 0.673 to 0.676 million m³/day against a lower limit of 0.664 million. Between 9% and 13% of T cells were near bounds. The fixed measurement model puts too much pressure on these physical parameters. An independent discrepancy widened the intervals but had worse CRPS. The robust Gaussian-conditioning diagnostic has a small advantage over Gaussian MAP, insufficient to establish a reliable robust posterior. There is no robust RML or robust IES comparison here.

### Ensemble expansion and budgets

![Trade-off between cost, head performance and unvalidated net river flux](results/cost.png)

Fold 0 gives the size comparison. F, A and J denote forward, adjoint and tangent solves. Numerical and elapsed times are seconds. Memory is the process high-water mark in MiB. IES reports parent and child separately. The peaks need not coincide.

| Method | F / A / J | Numerical | Elapsed | Peak MiB | Train RMSE | Raw test RMSE | GP test RMSE | GP CRPS | Coverage | Width |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint MAP | 40 / 24 / 0 | 53 | 81 | 1,191 | 4.402 | 4.042 | 1.480 | 0.775 | 92.9% | 4.866 |
| IES 16, update 6 | 112 / 0 / 0 | 123 | 190 | 1,158 + 660 | 4.643 | 4.228 | 1.462 | 0.763 | 94.0% | 4.951 |
| IES 32, update 6 | 224 / 0 / 0 | 238 | 368 | 1,165 + 661 | 4.528 | 4.047 | 1.468 | 0.774 | 92.6% | 4.961 |
| IES 64, update 6 | 448 / 0 / 0 | 507 | 779 | 1,176 + 661 | 4.414 | 4.103 | 1.492 | 0.785 | 92.9% | 4.967 |
| RML 16, step 8 | 169 / 176 / 21 | 292 | 396 | 1,197 | 4.467 | 4.121 | 1.486 | 0.779 | 92.9% | 4.940 |
| RML 32, step 8 | 297 / 304 / 21 | 503 | 679 | 1,197 | 4.450 | 4.066 | 1.481 | 0.778 | 93.2% | 4.932 |
| RML 64, step 8 | 553 / 560 / 21 | 929 | 1,252 | 1,200 | 4.426 | 4.058 | 1.477 | 0.776 | 93.2% | 4.930 |

The fold 0 MAP cost includes 16 prior forwards for the discrepancy model. The optimisation alone took 52.6 s with 24 pairs. The subsequent sketch cost 25.3 s. Cost above MAP was 315 s for 16 refined members and 1,171 s for 64. The [budget table](results/budgets.csv) takes the last complete checkpoint under each ceiling, without maximising validation performance. No method was forced to consume unused time.

* At one minute, fold 0 MAP had reached 1.480 m and the first 16-member IES update 1.494 m. No RML ensemble was ready.
* At five minutes, RML had reached steps 5, 2 and 1 at 16, 32 and 64 members, giving 1.485, 1.477 and 1.476 m. IES had reached updates 8, 4 and 1, giving 1.561, 1.472 and 1.491 m. The extra two IES updates on the primary 16-member run degraded test performance despite further data-fit improvement.
* At 15 minutes, all IES runs and RML 16 and 32 were complete. RML 64 at step 5 gave 1.477 m. The 30-minute ceiling adds three further evaluations per member for RML 64, ending at the same RMSE to three decimals.
* For RML 64, mean marginal physical head SD fell from 0.662 m at the Laplace draw to 0.560 m at step 4 and 0.578 m at step 8. CRPS moved from 0.7754 to 0.7759 to 0.7758 m. Refinement affected spread and physical predictions more than conditional head scores. Across all three folds, IES 16 improved from 2.061 m at update 4 to 2.048 m at update 6 with pooled CRPS 0.860 m at both. Roughly 2 to 3 minutes bought most of the demonstrated IES head benefit. These are retrospective observations, not validated stopping rules.

### Regional uncertainty and physical plausibility

Fold 0 empirical 10th / 50th / 90th percentiles. T is the active-area geometric mean in m²/day. All other quantities are million m³/day. Coastal discharge is the net free-cell flux to the archived sea boundary. Other prescribed head boundaries also exchange water. The net river and coastal terms alone need not balance recharge.

| Ensemble | T | Recharge | River gains | River losses | Net gain | Coastal discharge |
|---|---:|---:|---:|---:|---:|---:|
| Prior 64 | 557 / 977 / 2014 | 1.28 / 1.65 / 2.14 | 2.81 / 4.32 / 6.88 | 1.96 / 3.65 / 6.90 | −0.42 / 0.52 / 1.05 | 0.073 / 0.118 / 0.232 |
| IES 16 | 1761 / 2022 / 2378 | 2.41 / 2.61 / 2.87 | 4.79 / 5.48 / 6.40 | 3.44 / 4.28 / 5.39 | 1.14 / 1.40 / 1.59 | 0.141 / 0.195 / 0.284 |
| RML 16 | 1482 / 1854 / 2403 | 1.12 / 1.32 / 1.56 | 2.42 / 2.60 / 3.00 | 2.21 / 2.55 / 2.95 | −0.16 / 0.01 / 0.43 | 0.110 / 0.121 / 0.135 |
| IES 64 | 683 / 1091 / 1682 | 0.93 / 1.24 / 1.84 | 1.88 / 2.60 / 4.20 | 1.38 / 2.09 / 3.81 | 0.10 / 0.49 / 1.04 | 0.050 / 0.084 / 0.136 |
| RML 64 | 1585 / 2015 / 2791 | 1.15 / 1.33 / 1.65 | 2.47 / 2.80 / 3.15 | 2.31 / 2.61 / 2.99 | −0.13 / 0.10 / 0.47 | 0.107 / 0.132 / 0.204 |

IES median net gain moved from 1.402 to 0.206 to 0.490 as size grew. At 64 members, 2 IES and 20 RML realisations predicted net loss. Across folds, median net gain for 16-member RML was +0.007, −0.021 and −0.376 compared with +1.402, +0.663 and −0.197 for IES. These are empirical scenario frequencies and quantiles. No independent flux targets are available.

Median adjacent-pilot RMS log10 T differences were 0.213 dex in the prior, 0.206 for RML 64 and 0.346 for IES 64. At update 6 the median near-bound T fraction was 1.85% in IES 16, with ten latent values at the numerical guard. RML 16 had zero median near-bound fraction. By update 8 the median IES prior penalty had risen from 622 to 5,983 while median data misfit fell from 627 to 458. The safety limits constrain extreme IES trials. The rough fields and dependence on ensemble size warrant caution even where withheld heads look good. Near-bound means T below 110 or above 9,000 m²/day, or within the outer 5% of either log half-range for recharge or independent C.

At 64 members the correlation of log regional T with log total recharge was 0.46 for IES and 0.02 for RML. Correlation of log recharge with net river gain was about 0.61 and 0.60. The [hydraulic summaries](results/hydro.csv) also give conductance ratios, field percentiles, roughness, correlations and near-bound fractions by step. The physical controls do not separate cleanly from the discrepancy process. The next discriminating evidence would be independent constraints on recharge, reach-scale gains and losses, coastal discharge and the poorly monitored western heads. **The evidence supports rapid adjoint sensitivity analysis. It does not support transferring RML as a reliable regional predictive uncertainty workflow.**

## Verification and reproduction

Centred differences for the [joint](results/check_joint.json) perturbed objective agreed within 2.6 × 10⁻⁹ relative error for each parameter group, 9.3 × 10⁻⁸ for the combined direction and 1.8 × 10⁻¹⁰ for the robust objective. The tangent-adjoint dot test gave 4.8 × 10⁻⁸. The [linked](results/check_linked.json) test includes the T derivative of river conductance. The [net-flux derivative](results/information.json) relative error was 4.5 × 10⁻¹¹. All saved flow trials passed independent packed convergence. The maximum recorded cell residual RMS was 2.34 × 10⁻¹⁰ m³/day and global imbalance relative to recharge was 1.15 × 10⁻¹³ or less. Acceptance limits remain 10⁻⁵ m³/day, 10⁻⁷ relative imbalance and 10⁻¹⁰ m fixed-head error.

From repository root with the DarcyWarp CPU environment, Linux and PEST++ IES 5.2.16 on PATH. This run used Python 3.12, Warp 1.17, NumPy 2.3, SciPy 1.17, pandas 2.3 and pyEMU 1.7. The saved FP64 archives suffice for independent scoring. The [scoring pass](results/scoring.json) took about four seconds. Use a fresh directory when repeating hydraulic runs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=.:benchmark_results
python -m pytest -q tests/test_canterbury_bayes.py tests/test_canterbury_hybrid.py tests/test_npf_packed.py tests/test_npf662_adjoint.py benchmark_results/freyberg/test_sketch.py benchmark_results/freyberg/test_rml.py benchmark_results/freyberg/test_localizer.py
python -m benchmark_results.canterbury_bayes.score
python -m benchmark_results.canterbury_bayes.spatial
python -m benchmark_results.canterbury_bayes.plots

# Optional full serial reproduction, including new solves
DW_BAYES_OUT="$PWD/benchmark_results/canterbury_bayes/outputs/repeat" python -m benchmark_results.canterbury_bayes.benchmark
```

[Per-fold scores](results/predictions.csv) and [pooled results](results/pooled.csv) distinguish raw hydraulic predictions from conditional head forecasts. Pooled step −1 denotes a deterministic endpoint or an uncalibrated reference. Trial CSV files contain costs and objectives. IES loss is the unperturbed MAP diagnostic and RML loss is the member-specific perturbed objective. Their absolute magnitudes cannot rank the methods. PEST++ accepted indices include carried-over members. The first fold 0 IES export was recovered from full trial inputs after accounting for six-significant-figure CSV rounding. Its final time uses the last trial and rounded PEST++ completion log. The original member predictions were verified against exported whitened observations and no hydraulics were rerun. Large IES archives use numbered blocks of 128 trials. RML archives use blocks of 16 members. Keep the accompanying CSV row order for both.
