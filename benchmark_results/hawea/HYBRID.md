# Hāwea hybrid uncertainty and pumping impacts

The [follow-up assessment](ASSESSMENT.md) extends this 16-member experiment to 128 members, reconstructs later inputs and compares two nonlinear ensemble smoothers. Use that assessment for later head and pumping comparisons.

[Joint calibration](JOINT.md) · [Member scores](results/joint/members.csv) · [Later heads](results/joint/later_scores.csv) · [Pumping impacts](results/joint/impacts.csv) · [EOF variance](results/joint/spectrum.csv)

**All 16 nonlinear corrections improved the five-year calibration. The main limitation for later heads is the assumed forcing.** With the last year repeated, only 55.0% of the 289 later heads fall in the nominal 80% observation intervals. Changing the forcing year makes a much larger difference than the nonlinear correction. The pumping results below describe a paired scenario under specified stresses.

![Later heads and interval coverage by well](results/joint/forecast.png)

## What the data constrain

The five-year fit uses every published positive-weight head and river observation. A holdout is useful for checking intervals. Estimating them requires a prior, an observation error model and a way to propagate uncertainty. Here the prior includes [preferred homogeneity](JOINT.md#preferred-homogeneity). The error model treats the assigned PEST uncertainties as independent Gaussian standard deviations. Repeated survey proxies, serial correlation and uncertain model structure can all make those intervals too narrow.

**Cell K remains weakly constrained over most of the grid.** In the [local analysis](results/joint/cells.csv.gz), the median reduction in log K standard deviation is 0.86%. The 95th percentile is 21.8% and the maximum is 49.2%. These compare the smoothed prior with the local curvature at the joint fit.

The [reduced covariance](joint_covariance.py) is (I + GᵀG)⁻¹ where G is the 1,609 × 41 Jacobian multiplied by PEST weights and divided by the common scale. The 31 retained K patterns are orthonormal in the prior precision metric. Draws outside that space retain prior variance, estimated with 512 separate samples, seed 187266. This calculation holds that remaining variance fixed and omits the bounds. It can miss information in the discarded directions.

### What happens at a bound

A bounded optimiser can repeatedly return exactly the limiting value. For a second view, [joint_bounds.py](joint_bounds.py) integrates out the 31 retained K controls in the linear Gaussian approximation and samples the ten regional parameters inside their bounds. It holds the remaining K component at zero. The Gaussian centre comes from the unconstrained solution of the local normal equations. A Gibbs sampler uses exact one-dimensional truncated normal conditionals, seed 472052, 64 chains, 128 burn-in sweeps and 1,024 retained sweeps per chain. All split R-hat values are below 1.001.

| Quantity | Joint optimum | Local 10th percentile | Median | 90th percentile |
| --- | ---: | ---: | ---: | ---: |
| Recharge multiplier | 0.500 | 0.501 | 0.506 | 0.519 |
| Net positive well multiplier | 1.200 | 1.142 | 1.181 | 1.197 |
| Hāwea 1 conductance (m²/day) | 828 | 716 | 841 | 990 |
| Hāwea 2 conductance (m²/day) | 1,654 | 1,063 | 1,544 | 2,224 |
| Hāwea 3 conductance (m²/day) | 3,411 | 2,284 | 3,406 | 5,082 |
| Clutha conductance (m²/day) | 1,349 | 895 | 1,327 | 1,963 |
| Specific storage factor | 1.018 | 0.653 | 1.024 | 1.596 |

See [all bounded local estimates](results/joint/bounded_local.csv) and [nonlinear ensemble parameters](results/joint/parameter_draws.csv). The first is a truncated local approximation. The second records optima of perturbed fits. Their spreads have different meanings. Neither quantifies uncertainty about the parameter limits themselves.

## Paired randomised fits

The experiment starts from the full-record adjoint fit. Each member pairs a conditional linearised start with a nonlinear randomised maximum likelihood (RML) update. The same prior realisation, observation noise and unresolved spatial field are used for both.

1. [Draw the prior](joint_draws.py) with seed 622017. For Q = I + MᵀM, solve Q u = e + Mᵀf with independent standard normal control and neighbour noises. Split u into the 31 fitted directions and their Q-orthogonal complement. Draw the ten other prior controls and observation noise. Zero-weight observations receive no perturbation.
2. [Propagate the complement](joint_hybrid.py) through the full 1,807-step tangent for 32 draws. The nonlinear pilot takes the first 16 in draw order. Add the complement response to the linearised observation model. Solve the bounded regularised least-squares problem with the perturbed data and prior. Each start retains its full K complement.
3. Recompute the nonlinear history at full spatial resolution, with one implicit seven-day step per week for ensemble screening. Each model solves its own steady state and carries its own transient heads. At calibration targets add the fitted fine prediction minus the fitted weekly prediction to the weekly member. Skip that correction where a target is dry in any of the three runs. This correction applies only to the calibration ledger.
4. Reuse the fitted Jacobian for one more bounded update. Apply at most 80% of that update and cap the step norm at three prior units. Run the nonlinear model again. Keep the update only when the matched sum of squared standardised noisy residuals and squared deviations from the drawn prior decreases. Retain the original member otherwise. The unchanged spatial complement cancels from the comparison.
5. [Advance each end state](joint_forecast.py) under repeated historical stresses. Later heads never enter the fit, the acceptance rule or the prior. These forecasts use unadjusted model states.

This is a small nonlinear ensemble. Its RML updates approximate the parameter distribution under constraints and nonlinearity. The prior complement stays fixed within a member and its likelihood is never used to reweight the ensemble. The bounds can also collapse the spread. Treat the quantiles as screening estimates.

### Did the correction help?

| Across the 16 pairs | Linearised starts run nonlinearly | After correction |
| --- | ---: | ---: |
| Mean calibration φ | 20.889 | 19.332 |
| Mean of individual monitoring RMSEs (m) | 0.338 | 0.303 |
| Later RMSE of ensemble mean, last year repeated (m) | 1.585 | 1.571 |
| Later model-only interval coverage | 12.8% | 6.9% |
| Later observation interval coverage | 54.7% | 55.0% |

All 16 reduced the perturbed objective, the data objective and regular head RMSE. The correction tightened the spread under a single forcing year. That made model-only coverage worse. Recharge stayed on its floor and net inflow on its ceiling in every selected member. All had 32 dry head targets. The [six river predictions](results/joint/calibration_intervals.csv) remain problematic. At period 115 none of the three measurements fall within the corresponding central 80% model interval. In the third reach group the interval is +1,400 to +3,239 m³/day against an observed −49,939.

## Later heads and forcing

The [source daily series](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/blob/1e76483203312c3666c8fc54b441df96a1f33a8d/targets_and_sensitive_sites/base_data/daily_head_obs.csv) continues beyond the [optimisation period](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/blob/1e76483203312c3666c8fc54b441df96a1f33a8d/optimisation/optimisation_period.py). The [later table](later_heads.csv) has 289 complete seven-day means from 28 June 2020 through 19 February 2022. G40/0041 and G40/0366 supply 10 and 21 weeks. Each of the other three sites supplies 86. The scoring compares end-of-week model heads with these means, so short events and timing differences matter.

The converted model ends on 27 June 2020. We used historical stresses in place of a reconstructed forcing record for those later dates. The main scenario repeats the final 52 weeks, periods 207–258, then the first 34 weeks of that block. After inspecting the initial repeat-year forecast, we added an **exploratory forcing sensitivity**. Members cycle through four 52-week blocks starting at periods 51, 103, 155 and 207, with four members per block. Each block starts at the end of the fitted history. This design pairs one forcing year with each parameter draw. It does not estimate a full parameter-by-forcing interaction.

[Model intervals](results/joint/later_predictions.csv) use the empirical 10th and 90th percentiles. Observation intervals use the quantiles of an equally weighted Gaussian mixture around the simulated heads. The added standard deviation is the median historical PEST sigma for each well. No scale was fitted to the later readings. The [scores](results/joint/later_scores.csv) give pooled and site-specific coverage, mean width, bias, RMSE, continuous ranked probability score (CRPS) and interval score. Lower values of the two scores are preferable. Coverage is a share of the available records. Observations are correlated across time and pooled results are dominated by the three complete sites.

| Scenario | RMSE (m) | Bias (m) | Inside 80% observation interval | Mean width (m) | CRPS (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fitted parameters, last year repeated | 1.556 | +0.214 | 159/289 (55.0%) | 1.892 | 0.865 |
| Hybrid, last year repeated | 1.571 | +0.231 | 159/289 (55.0%) | 1.916 | 0.876 |
| Fitted parameters, four forcing years | 1.279 | −0.501 | 236/289 (81.7%) | 2.546 | 0.639 |
| Hybrid, four forcing years | 1.275 | −0.487 | 236/289 (81.7%) | 2.591 | 0.640 |

**Forcing alone gives nearly the same shift in coverage.** The [four fixed-parameter runs](results/joint/reference_scores.csv) start with identical heads. Their RMS spread across all five sites and 86 weeks is 0.656 m. The corresponding [spread](results/joint/spread.csv) of the 16 hybrid runs with the same repeated year is 0.110 m. With varied forcing and parameters it is 0.676 m. These figures use the population variance within each finite set of scenarios.

The [first and last eight members](results/joint/later_split.csv) give 55.0% and 54.7% coverage with the last year repeated, and 82.4% and 81.3% with four years. G40/0415 remains difficult. Even the wider case covers only 61 of 86 readings there, with a mean bias of −1.18 m. Matching the pooled nominal coverage after looking at later data gives weak evidence of reliability. For a predictive assessment, reconstruct the actual later recharge, river and lake stages, inflows and withdrawals, match the observation times and then test on another independent period.

## Pumping and stream depletion

The paired scenario increases requested abstraction by 20% throughout the 86 weeks that repeat the final year. Each hybrid member starts both runs at its own calibrated end state. Positive net well inflow and other stresses stay unchanged. The near-dry taper can reduce realised abstraction. The estimates refer to the five monitors and the simulated horizon.

![Drawdown intervals and cumulative variance by output](results/joint/effects.png)

| Mean rate over 86 weeks | Ensemble mean (m³/day) | 10th–90th percentiles (m³/day) |
| --- | ---: | ---: |
| Extra realised abstraction | 1,535 | 1,523–1,539 |
| Less net aquifer discharge to streams | 896 | 870–915 |
| Additional lake inflow | 198 | 187–209 |
| Additional contribution from storage | 441 | 412–468 |

The aquifer still discharges to streams on balance. Mean net discharge falls from 198,015 to 197,119 m³/day, equivalent to approximately **10.4 L/s less water reaching streams**. This accounts for 58% of the extra abstraction over the simulated interval. The first Hāwea reach group contributes 545 m³/day of the reduction. The paired difference is small relative to the background flow and sensitive to the river representation. Absolute river targets remain poorly matched. The largest absolute closure error across the ensemble screening and scenario runs is 0.047 m³/day.

| Site | Median mean drawdown (mm) | 10th–90th percentiles (mm) | Median peak weekly drawdown (mm) |
| --- | ---: | ---: | ---: |
| G40/0041 | 16.0 | 14.4–16.6 | 30.4 |
| G40/0366 | 4.5 | 3.6–4.9 | 8.4 |
| G40/0367 | 42.8 | 39.6–49.6 | 88.6 |
| G40/0415 | 23.0 | 21.4–24.3 | 41.6 |
| G40/0416 | 15.8 | 14.5–16.6 | 29.8 |

Drawdown equals reference head minus pumped head. First take the temporal mean or maximum for each member, then compute the quantiles. The [changes in rates](results/joint/impacts.csv) use pumped minus reference flow. Storage is positive for accumulation, so the reported storage contribution above reverses that sign. These are conditional estimates under one repeated forcing sequence. The intervals omit different river representations, changes to the dry rule and uncertainty in future demand.

## Empirical orthogonal functions

We centre across members separately for each date and variable and divide by the corresponding sample standard deviation. The singular value decomposition skips effectively constant columns. This gives equal weight to each varying date and variable. The [spectrum](results/joint/spectrum.csv) describes standardised variation across simulations. Its rank is limited to 15 by the ensemble size. The modes summarise the simulations and contribute no additional spread.

| Output | Variance in first three modes | Modes for 90% |
| --- | ---: | ---: |
| [Heads, repeated year](results/joint/heads_modes.npz) | 66.1% | 7 |
| [Heads, varied forcing](results/joint/analogue_modes.npz) | 86.7% | 4 |
| [River exchange](results/joint/stream_modes.npz) | 78.1% | 5 |
| [Budget](results/joint/budget_modes.npz) | 68.4% | 6 |
| [Pumping drawdown](results/joint/drawdown_modes.npz) | 75.2% | 5 |
| [Budget change](results/joint/budget_change_modes.npz) | 69.1% | 7 |

## What changes with the time step

[Independent runs at seven steps per week](results/joint/fidelity.csv) cover the fitted model (−1) and the first two selected perturbed models (0 and 1). Each finer model continues from its own 1,807-step calibration state. The comparison covers 86 weeks under both pumping schedules. The river comparison uses duration-weighted fine rates.

| Weekly approximation error | Fitted | Member 0 | Member 1 |
| --- | ---: | ---: | ---: |
| Regular calibration heads, raw RMS (mm) | 35.75 | 36.75 | 35.06 |
| Regular calibration heads, adjusted RMS (mm) | By construction | 4.01 | 3.90 |
| Forecast heads, RMS (mm) | 58.44 | 62.95 | 63.10 |
| Weekly drawdown, RMS (mm) | 0.53 | 0.61 | 0.50 |
| Maximum error in site mean drawdown (mm) | 0.28 | 0.35 | 0.26 |
| Mean pumping-induced change in net stream inflow, absolute error (m³/day) | 2.07 | 2.37 | 2.24 |

The errors are small for **paired average effects** because much of the timing error cancels. Absolute week-by-week river exchange has a larger RMS discrepancy of 690–740 m³/day across the six groups. These three checks give limited information about extremes or other stresses.

## Reading the files

- [Parameter draws](results/joint/parameter_draws.csv), [paired fit diagnostics](results/joint/members.csv) and [calibration intervals](results/joint/calibration_intervals.csv) use the same 16 members. The intervals are model quantiles for directly simulated records. The 263 zero-weight seasonal summaries remain in the [joint calibration ledger](results/joint/observations.csv).
- [Local arrays](results/joint/local.npz) contain the basis, centre, Jacobian, reduced covariance, weight scale and 32 complement responses. [Paired arrays](results/joint/paired.npz) contain the actual perturbations, log K changes from the published field, candidate controls, calibration responses, heads and budget series. The leading index is the member. [Fixed-parameter runs](results/joint/reference.npz) use the four forcing blocks in chronological order.
- [Weekly summaries](results/joint/weekly_impacts.csv) use m³/day for flows and m for heads. The flux axis follows [joint_run.py](joint_run.py). Recharge, injection, lake and river exchange are positive into the aquifer. Pumping is positive withdrawal and storage is positive accumulation. Closure equals inflows minus withdrawal and accumulation.
- Each EOF file stores the variable names, dates, column means and standard deviations, active column mask, scores and loadings. Flatten variables within dates. Reconstruct the ensemble with `mean + scores @ load.T`, then reshape to members × weeks × variables. Loadings use original physical units.
- [Run instructions and numerical checks](JOINT.md#reproduction) include all commands. To rebuild the later table from the linked source file, run `python -c 'from joint_forecast import extract; extract("daily_head_obs.csv")'` in this folder. The extractor checks the source checksum.

Adapted from © 2023 Otago Regional Council under [CC BY 4.0](ORC-LICENSE.txt). Changes include weekly aggregation, historical forcing scenarios, extra pumping simulations and uncertainty analysis.
