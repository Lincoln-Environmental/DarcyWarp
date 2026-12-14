# How the Hāwea assessment works

[Results](ASSESSMENT.md) · [Five-year calibration](JOINT.md) · [First 16 draws](HYBRID.md) · [Study report](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/blob/1e76483203312c3666c8fc54b441df96a1f33a8d/Final_report.pdf) · [Independent review](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/blob/1e76483203312c3666c8fc54b441df96a1f33a8d/Peer%20Review_Hawea%20GW%20Models_Final.pdf)

## What the later heads can test

Every fit uses the original 258 transient weeks through 27 June 2020. The [PEST ledger](results/joint/observations.csv) retains the original 1,568 positive-weight heads, six positive-weight river exchanges and 298 zero-weight records. The 1,020 regular monitoring readings form a useful subset for reporting errors in metres. Predictions retain ORC's fifth simulation step of each week and the original sign convention for river leakage. All 1,807 time steps, including the steady state, enter the central calibration.

The [later observations](later_heads.csv) are weekly means of seven valid daily readings at the same five monitoring bores. The simulator starts from its own final state. No later reading enters an objective, prior, model update, stress reconstruction or member selection. We had examined these readings in the earlier [repeated-year experiment](HYBRID.md#later-heads-and-forcing). This is a retrospective time check at known locations. A prospective test, validation at new sites and direct observation of pumping impacts would answer different questions.

The primary comparison uses the first 52 weeks. Later cells without seven valid days are missing. The pooled statistics weight each available reading equally. G40/0041 contributes only 10 readings and G40/0366 contributes 21. Each of the other three contributes 52. Serial and spatial correlation make the effective number of independent observations smaller than 187.

To check [sensitivity to the sampled weeks](results/assessment/paired_errors.csv), draw 10,000 circular block resamples for each of three block lengths, 4, 13 and 26 weeks. Keep 52 weeks, using the same indices at every site for all methods. Retain missing readings and pool the valid squared errors in each replicate before taking the square root. Subtract the 24-member hybrid RMSE. This conditions on the fitted models, random draws and weather history. It gives no replication of other hydrological years.

## Reconstructing boundary conditions

[Source code](assess_source.py) · [Source file hashes](results/assessment/input_hashes.csv) · [Overlap check](results/assessment/overlap.csv) · [Weekly inputs and substitutions](results/assessment/forcing.csv)

The source script reads Git objects from version `1e76483203312c3666c8fc54b441df96a1f33a8d` of the [published model](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model). It verifies the object IDs and records SHA-256 digests. The compressed inputs supplied here are derived from those files.

* Sunday through Saturday means of the historical unlimited-irrigation recharge grids use the original NetCDF timestamp convention. On a 100 m cell, 1 mm/day gives 10 m³/day before the archived factor of 0.5. The archive ends the calibration extraction at Saturday midnight, leaving six samples in the last calibration week. A one-day shift fits the overlap much worse.
* Subtract one third of a metre from the interpolated lake series. Use archived reach stages and Camphill flow for the Hāwea chain, ten times that inflow for the Clutha chain and separate Grandview and John Creek inflows. The high-flow chains use prescribed stages.
* Apply the archived layer moves, exclusions, cell aggregation and 5% thickness pumping taper. The 32 represented pumping records exclude 17 near the river. The source assigns their effect separately to the river targets. Retain the source treatment of missing pumping estimates as zero. The model scales net positive inflow and net negative requests separately after aggregation. This limits what the results say about gross abstraction.
* The source uses 1.2 times hillside inflow and 10% race losses scaled by 1.2. Meters 999 and 1054 reproduce the race intake to within 0.0001 m³/day across the 2,121-day overlap. The original combined series is extended using their sum.

Over the final 52 calibration weeks, maximum absolute lake and river stage differences are under 0.03 mm. The largest sum of absolute cell differences in a week is below 0.002 m³/day for wells and 0.041 m³/day for recharge. This checks bookkeeping where both the DW archive and the source series exist. Missing measurements, estimated pumping, hill inflows and the conceptual model remain sources of error.

| Weeks | Ending dates | Inputs available | Readings |
| --- | --- | --- | ---: |
| 1–52 | 4 Jul 2020 to 26 Jun 2021 | All input groups reconstructed | 187 |
| 53–78 | 3 Jul to 25 Dec 2021 | Later recharge, lake, river stages and main inflows. Repeat well, hill, race and creek inputs | 78 |
| 79–86 | 1 Jan to 19 Feb 2022 | Repeat all inputs | 24 |

The fallback uses the corresponding week of the final 52 calibration weeks. Head predictions are time averages using trapezoids across each step. The end-of-week metric allows a like-for-like check against the earlier forecast.

## Calibration stress tests

[Trials](results/assessment/trials.csv) · [Independent checks](results/assessment/variants.csv) · [Local correlations](results/assessment/correlation.csv) · [Preferred homogeneity sensitivity](results/joint/preference.csv)

We keep the [preferred homogeneity penalty](JOINT.md#preferred-homogeneity) on 61,956 selected neighbouring pairs, the cell-scale and regional K prior and the 31 directions obtained from the five-year adjoint. All 32,436 active cells can change. The 31 independent updates and ten regional controls form a reduced calibration space. Original conductance, recharge and inflow bounds remain in effect unless stated. Regional controls are log multipliers expressed in prior standard deviations.

[The screening optimiser](assess_fit.py) holds the joint Jacobian fixed and proposes up to two bounded Gauss–Newton updates per case. It tries the full step then a half step if necessary. A step must reduce that case's five-year loss including the prior. Candidates use 259 nonlinear solves and the central fine-minus-weekly observation adjustment described below. The continuation, relaxed recharge, zoned recharge and correlated cases are also replayed with 1,807 steps. The variants probe local sensitivity and starting-point dependence. They are short refinements with a shared derivative, so convergence to a common global minimum is unproven.

* **Continuation, published and perturbed starts.** Begin at the joint optimum, the original ORC field, or a reproducible perturbation of 0.65 prior standard deviations with clipping at the bounds.
* **Relaxed recharge.** Let the recharge factor reach 0.25. The original lower limit is 0.50. Report factors relative to the unscaled recharge source.
* **Zoned recharge.** Allow separate factors on irrigated and other land, each with the relaxed floor. Use the archived pre-2020, 2020 and 2021-onward irrigation masks by midweek year. Each factor has its own log-prior penalty. The sensitivity column for irrigated land is subtracted from the whole-grid derivative to form the complementary column.
* **Correlated errors.** Use the zoned case with within-bore correlation 0.7 raised to the separation in weeks and 0.9 equicorrelation for repeated piezometric survey proxies at one site. Whiten both residuals and derivatives with the Cholesky factor. These assumed correlations explore sensitivity to dependence. Compare original weighted data objectives across cases, since loss functions differ.
* **Moraine structure.** Apply a fixed tenfold decrease in middle-layer K throughout the 347 mapped moraine cells or a hundredfold increase only in a 300 m band across zero-based columns 88–90. Refit the remaining controls separately. These are hypothetical structures inspired by section 6 of the study. The penalty is on adjustments relative to each structure. No model probabilities are assigned.
* **Dry observations.** The archive substitutes the bottom of the column minus 5 m. The [alternative](results/assessment/dry.csv) uses the shortest distance from the measured level to the feasible range at or below the dry cell bottom. The derivative stays zero while the observation cell remains dry. This is a lower bound on discrepancy and cannot resolve the physical contradiction by itself.

The [river audit](results/assessment/gaugings.csv) converts each measured stream gain to leakage into groundwater by multiplying by −86,400, then adds the pumping adjustment assigned to the reach. It reproduces all six targets. [Timing checks](results/assessment/exchange_timing.csv) report all seven steps, an interpolated noon estimate, the time-weighted mean and the longer H3 conductance reach group. Noon is an illustrative time of day. The exact within-day observation time is unknown.

## Comparing uncertainty methods

[Member decisions](results/assessment/members.csv) · [Method scores](results/assessment/methods.csv) · [Timing](results/assessment/timing.csv) · [Linear sensitivity study](results/assessment/ies_linear.csv)

1. **Joint point estimate.** The fixed fitted field supplies the central prediction. The [existing joint checks](JOINT.md#numerical-checks) include an independent MODFLOW 6 run, a transpose identity and finite differences.
2. **Bounded Laplace approximation.** Use the local Gaussian defined by the whitened 41-column Jacobian and prior. Sample the ten regional controls by conditional truncated normals after integrating out K, then draw K conditionally. Use 128 chains with 128 burn-in sweeps and one retained sample each. This calculation omits unresolved K directions. See also the [longer regional chains](results/joint/bounded_local.csv).
3. **Hybrid randomised maximum likelihood.** Extend the earlier paired randomisations to 128. For each prior draw, remove the projection on the retained K subspace using the prior precision inner product. The complementary K component stays fixed for that member. Solve a bounded linear problem with perturbed prior and observations, simulate the full five-year weekly trajectory and attempt one further bounded correction. Its length is limited to 0.8 times the proposal or three standardised units, whichever is smaller. Keep the lower perturbed loss for that member. We also score each fit with the unperturbed PEST objective. Starting draws, corrected fits and truncated Laplace draws have different distributions. These procedures approximate posterior uncertainty.
4. **Iterative ensemble smoother.** [This implementation](assess_ies.py) uses two equal ES-MDA updates with observation-error variance inflation of two at each step. It runs 16 paired draws from the bounded prior through three nonlinear weekly evaluations each. The prior K complement is held fixed as in the hybrid. Use the same first noise and fresh second noise. Each control has a local analysis. A Gaussian taper with a 3 km scale is averaged by squared K pattern amplitude and rescaled to its maximum. Riverbed controls use distance to the nearest reach in their group. Other controls are global. An additional global analysis removes the spatial taper and repeats both updates from the same 16 prior trajectories. Only proposed regional values outside their bounds are clipped. The included code implements ES-MDA directly.

Each weekly evaluation recomputes steady state and all 258 weeks at full spatial resolution. The simulated observations receive the central fine-minus-weekly adjustment unless any of the three relevant states is dry. A stalled Newton solve can use shorter implicit durations to initialise a retry. The full step still has to solve the original equations from the same old heads at the same tolerance. Failed draws cannot be silently deleted or replaced.

The first 24 hybrid pairs and each 16-member smoother run cost **48 nonlinear calibration trajectories**. The 16-pair comparison holds ensemble size fixed. The hybrid and both smoothers inherit the same adjoint basis, fitted centre and time-step adjustment. The timing table schedules measured single-process CPU times onto ideal identical workers, including iteration barriers for the smoother. Earlier hybrid draws without process times use the median of later measured pairs. A separate column charges the entire 170-column sensitivity pass to the hybrid. It is a measured wall duration for a pass serving all 128 draws and several other tests. Common calibration, previous basis construction, queueing, startup, postprocessing and validation are outside these schedules. They are cost estimates on this CPU implementation. The linear study varies size, localisation and iteration count at fixed sensitivity. Its results describe a linear approximation, with no additional nonlinear model evaluations.

The [budget comparison](results/assessment/budget_match.csv) takes the lower of the two 48-run smoother schedules for each worker count. Use the longest prefix of the 128 hybrid pairs that fits after charging either zero or the full 627-second sensitivity pass. Each job keeps a pair together on one worker. Missing process times for 17 pairs, including all of the first 16, take the median of the 111 measured pairs. A pass that exhausts the budget gives zero draws and an undefined score. Member counts were determined by cost alone.

## Propagation and reliability

[Forecast check](results/assessment/finite_difference.csv) · [Direct simulations](results/assessment/nonlinear_scores.csv) · [Approximation errors](results/assessment/approximation.csv) · [Residual tests](results/assessment/residual_scores.csv)

The [fine sensitivity pass](assess_tangent.py) propagates 31 K directions, ten regional controls, one irrigation contrast and 128 K complements through 1,807 steps. Its original Jacobian and first 32 complement responses agree with the earlier calculation to better than 2 × 10⁻¹² in absolute units. Propagate final-state derivatives into each separate 86-week [nonlinear central trajectory](assess_response.py) using one implicit step per week. The hybrid and smoother hindcasts use nonlinear weekly trajectories for every member. We add the difference between fine and weekly central predictions to compare with weekly measurements. The raw weekly scores are included. Laplace, linearised fits and the five forcing shifts use tangent departures from the fine centre. Management comparisons use paired weekly means throughout. For reconstructed stresses, the baseline and +20% case use direct nonlinear simulations for all 128 hybrid models. Other demand changes use paired tangent differences added to each nonlinear baseline. Both dry experiments use tangent departures about their own nonlinear centres. These approximations can miss changes in saturation, pumping taper and flow limitation.

Five further directions represent independent, normally distributed, persistent forcing shifts. We assume standard deviations of 15% for recharge, 10% for net positive injection, 10% for pumping demand, 0.10 m for lake level and 0.05 m for the two main river stages. The shifts stay paired across scenarios. They test plausible sensitivity and have no externally calibrated probability. The correlated linear sensitivity case changes the calibration error model only and retains the original recharge bounds and geometry.

The finite-difference check changes the initial state, reduced parameters, residual K, irrigation contrast and all five forcing terms simultaneously. The lake conductance sums to 3.75 × 10¹² m²/day. Subtracting nearly equal heads there magnifies floating-point error in the lake flux. We also check direct nonlinear forecasts for all 128 hybrid and both sets of 16 smoother fields starting from each member's own final weekly state. Each ensemble receives the same centre time-step adjustment for scoring. Every hybrid forecast includes a paired +20% pumping replay. The centre additionally has fine-step baseline and +20% checks.

The [score table](results/assessment/scores.csv) distinguishes physical model spread from predictive intervals for readings. The latter integrate equal-weight Gaussian mixtures using each bore's median original calibration sigma. These sigmas can include measurement and model error. They do not establish independent weekly instrument precision. CRPS evaluates the full predictive distribution in metres. The interval score adds ten times any miss outside the central 80% interval to its width. Smaller scores are better.

A separate residual experiment uses the 138 calibration weeks with all five bores measured. Subtract the mean error at each bore, then resample common circular blocks of 4, 13 or 26 weeks. This preserves cross-bore dependence and some serial dependence. We add the resulting errors to predicted heads without additional Gaussian observation noise. Fitted residuals can understate transfer error and can already contain some forcing error. No residual or observation noise is added to simulated pumping impacts.

For a [common comparison of pointwise intervals](results/assessment/marginal_scores.csv), combine every ensemble member with each of those 138 centred historical errors at its bore. This uses the same residual distribution for all methods, with the original joint fit supplying errors for both smoothers as well as the hybrid. It assumes the error distribution transfers over time independently of the input and parameter draws. Each of the 138 × N combinations has equal weight. Their mean equals the ensemble mean before adding residuals. Compute quantiles directly. For CRPS, subtract half the mean absolute difference of all pairs from the mean absolute error. The implementation uses sorted ranks to avoid a quadratic array. Pointwise scores do not test the duration of misses, so the block experiments remain useful for time series.

## Scenarios and empirical orthogonal functions

[Recharge years](results/assessment/recharge_years.csv) · [Weekly results](results/assessment/weekly.csv) · [Thresholds](results/assessment/thresholds.csv) · [Convergence](results/assessment/convergence.csv)

Each scenario starts from the same final calibration state. Use the later-series reconstruction, the lowest recharge of four contiguous historical 52-week blocks, or that same dry block with the later net withdrawal requests. The dry block repeats for the recovery weeks. The fixed-demand case replaces only negative requests and their cell locations and retains the dry block's positive inputs. Net cell requests cannot identify individual irrigators. The lowest-recharge block and its pumping history are a sensitivity case without a drought return period.

The scale codes 80, 100, 110, 120 and 150 indicate percent of baseline requested withdrawals for 52 weeks, followed by 34 weeks at baseline requests. Code 0 leaves pumping unchanged through week 52, then stops it for the final 34 weeks. A positive drawdown is a decline relative to the paired baseline. Positive net stream change is more water entering groundwater or less groundwater discharging to streams, summed over six groups. One litre per second equals 86.4 m³/day. Mean changes refer to a member's average over the indicated period. The extreme is its largest decline for increases in pumping and largest rise with a negative sign for reductions. Baseline rows of the weekly table are absolute values. Other rows are differences.

Section 5.4.3 of the report describes adequate penetration as the mean level less three times the seasonal range. We use the supplied long-current, long-natural and optimised threshold files at the five monitoring bores. Count any weekly mean below each fixed level, and separately count additional events relative to the paired baseline. These cross-model screens do not establish pump intake depths, legal thresholds or reliability at unmonitored bores. The extra drawdown and stream thresholds are illustrative. Fractions are empirical frequencies under the stated model assumptions.

For each forecast type we centre and standardise each nonconstant site-week column over members before singular value decomposition. The loadings in the compressed files restore physical units. Recover trajectories as `mean + scores @ load.T` and reshape to member, week, variable. We verify reconstruction and marginal variance. [The spectrum](results/assessment/spectrum.csv) reports standardised variance fractions. Contiguous batches of 16, 32 and 64 and the full 128 give a check on the stability of leading modes, quantiles and prediction scores. Large explained variance alone gives no evidence for calibrated uncertainty.

## Reproducing the work

Use the [joint setup](JOINT.md#reproduction) in a clean checkout. The saved-results check needs no expensive solves. The optional source rebuild also needs netCDF4 and openpyxl and a Git clone with the pinned ORC commit. The compressed boundary arrays are already included.

```bash
python check_assessment.py
# Optional source rebuild
python assess_source.py /path/to/Z22031HAW_hawea-model
# Full numerical reproduction from the joint fit
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -std=c++17 -O3 -fPIC -shared front.cpp -o front.so
export HAWEA_FRONT=1
python joint.py calibrate
python assessment.py all --workers 4
```

The stages are `prepare`, `screen`, `ensemble` and `analyse`. Allow several GB free and hours of CPU time. Completed members are reused. Use a fresh checkout after changing seeds, physics, priors or inputs. The reported runs reused the first 16 members. Elapsed times vary with hardware and concurrency.

Adapted from © 2023 Otago Regional Council under [CC BY 4.0](ORC-LICENSE.txt). The modelling changes, experimental assumptions and interpretation are the responsibility of this benchmark.
