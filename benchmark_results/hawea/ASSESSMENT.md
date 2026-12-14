# Hāwea groundwater calibration, prediction and pumping impacts

[Methods and reproduction](ASSESSMENT_METHODS.md) · [Original study](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/blob/1e76483203312c3666c8fc54b441df96a1f33a8d/Final_report.pdf) · [Joint DarcyWarp model](results/joint/fitted.dw) · [Joint MODFLOW 6 model](results/joint/fitted-mf6.zip) · [Results and arrays](results/assessment)

**The adjoint hybrid fitted the five-year calibration data most closely among the three ensembles at 48 nonlinear runs each. The global ensemble smoother gave the smallest error in the following year.** Both overpredicted groundwater levels. The uncertainty in recharge and the connection between the river and aquifer matter for pumping decisions.

The next year provided 187 weekly readings at five familiar bores with enough source data to reconstruct all input groups. All earlier positive-weight observations remained in the fit. The later readings provide a check on transfer through time. They give little information about locations without monitoring or about how the aquifer would respond to a change in abstraction.

## Calibration and prediction

Data φ is the sum of squared weighted residuals over the original observations, excluding prior penalties. The two φ columns describe a typical member and the mean simulated observations, respectively. RMSE and bias use the ensemble mean. Positive bias means the model predicts heads too high. Coverage counts later readings inside the central 80% of model predictions with inputs fixed.

| Fit | Calibration runs for ensemble | Median φ | φ of mean | Later RMSE (m) | Bias (m) | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint adjoint point estimate | — | — | 18.64 | 0.469 | +0.331 | — |
| Hybrid, 16 members | 32 | 19.30 | 18.73 | 0.480 | +0.342 | 13.4% |
| **Hybrid, 24 members** | **48** | **19.31** | **18.73** | 0.475 | +0.337 | 12.3% |
| Localised ES-MDA, 16 members | 48 | 24.61 | 21.16 | 0.504 | +0.390 | 22.5% |
| Global ES-MDA, 16 members | 48 | 28.30 | 26.14 | **0.395** | **+0.230** | 34.2% |
| Hybrid, 128 members | 256 | 19.27 | 18.72 | 0.477 | +0.340 | 12.8% |

Each method uses the fitted centre, the same 31 adjoint-derived conductivity patterns, ten regional controls, bounds and paired prior draws. Each hybrid member has two nonlinear evaluations. The ES-MDA implementation uses a prior run and two updates per member. The localised version tapers observations over a 3 km scale. The global version removes that taper. The two smoothers share their initial 16 trajectories. The table charges each for a standalone run. This comparison uses the included ES-MDA implementation, distinct from the PEST++ IES executable.

**How consistent was the difference?** The global smoother beat the 24-member hybrid at each bore. Its pooled RMSE was 80 mm lower. In 10,000 paired resamples of 13-week blocks the central 80% of differences ran from 99 to 56 mm lower. It also won every resample with 4- and 26-week blocks. The localised smoother averaged 30 mm higher error on the original record and beat the hybrid in 9.25% of the 13-week resamples. These comparisons reuse one year. We added the global run after inspecting a linear sensitivity test, so this finding needs confirmation on fresh data and other ensemble seeds.

**What changed during optimisation?** Across 128 hybrid draws, all corrections reduced their own perturbed loss and 127 also improved the original data φ. Median φ fell from 20.16 to 19.27. Three stalled solves recovered at the original tolerance. Maximum absolute water balance error across the paired calibrations was 0.050 m³/day or less. The smoothers started at median φ of 131.05. After one update they reached 29.30 with localisation and 29.52 without it.

[Calibration scores](results/assessment/methods.csv) · [Forecasts by bore](results/assessment/scores.csv) · [Paired error differences](results/assessment/paired_errors.csv) · [Member checks](results/assessment/members.csv)

### What fits within the same CPU budget?

At 48 nonlinear runs, the serial estimates were 102.9 minutes for the hybrid, 100.8 for localised ES-MDA and 101.6 for global ES-MDA. Charging the entire 10.5-minute sensitivity pass to the hybrid brings its cost to 113.4 minutes. The pass served all 128 draws and other experiments. The following estimates cap hybrid time at the faster smoother schedule and take members in their original order. Parentheses give later RMSE in metres.

| CPU workers | Time cap (min) | Hybrid members with sensitivities available | Hybrid members including full sensitivity pass |
| ---: | ---: | ---: | ---: |
| 1 | 100.8 | 23 (0.476) | 21 (0.475) |
| 4 | 26.3 | 24 (0.475) | 12 (0.470) |
| 16 | 7.2 | 16 (0.480) | 0, pass alone exceeds budget |

These are simulated worker schedules built from CPU timings. The first 16 hybrid times were unavailable and use the median measured cost. The schedules exclude the shared adjoint setup, later forecasts and system overhead. They support a comparison of incremental effort on this problem. Actual parallel performance and GPU speed remain unmeasured.

[Timing inputs and schedules](results/assessment/timing.csv) · [Budget comparison](results/assessment/budget_match.csv) · [ES-MDA run times](results/assessment/ies_timing.csv)

## Testing the fit across all five years

All 1,574 positive-weight targets remained in the calibration, including all six river exchanges. The [existing joint fit](JOINT.md) uses preferred homogeneity for hydraulic conductivity and adjusts riverbed conductance, recharge, specific yield, specific storage and net positive well inflow. It remains the reference for the ensemble and the downloadable models.

The table uses the original schedule of 1,807 steps, the original data weights and the same 187 later readings. The regular head error is for 1,020 readings in the five-year calibration. The pumping effect is the peak decline in weekly mean level at G40/0367 with requests raised 20% for a year.

| Calibration | Recharge factor | Data φ | Regular RMSE (m) | Later RMSE (m) | Peak decline (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing joint fit | 0.500 | 18.639 | 0.292 | 0.469 | 108 |
| Two further steps | 0.500 | 18.614 | 0.291 | 0.463 | 112 |
| Lower recharge floor | 0.274 | 18.062 | 0.261 | 0.417 | 151 |
| Split recharge | 0.267 / 0.339 | 18.088 | 0.264 | 0.422 | 145 |
| Split recharge with correlated errors | 0.374 / 0.426 | 19.011 | 0.308 | 0.551 | 134 |

**Recharge deserves independent investigation.** Relaxing the lower bound from 0.50 to 0.25 reduced both monitoring and later errors. It raised the peak drawdown estimate by 43 mm and changed mean stream depletion from 12.42 to 12.22 L/s. These factors multiply the unscaled source recharge. The two values in a split case apply to non-irrigated and irrigated cells respectively. The extra spatial freedom added little here. Recharge and the specific-yield control have a [local correlation](results/assessment/correlation.csv) of +0.51 under the original model. Compensating errors in storage or inflow could explain a low fitted recharge factor. The original lower bound still applies to the primary comparison.

The [weekly sensitivity runs](results/assessment/variants.csv) show how much depends on the start and structure. The common two-step procedure reached φ of 18.623 from the fitted field, 18.624 from the original ORC field and 18.662 from a perturbed start. Reducing K tenfold in the 347 middle-layer moraine cells gave φ of 18.913 after refitting and raised later RMSE to 0.573 m. A more permeable band through 15 cells gave φ of 18.611 and later RMSE of 0.478 m. The reference weekly continuation gave 0.484 m. These two hypothetical geometries illustrate sensitivity to the moraine. Neither establishes its actual geometry.

### Two persistent model discrepancies

* **Dry observation cells.** Of 32 flagged readings at four sites, 26 are above the observation-cell bottom. The original fallback accounts for 9.529 of 18.639 in φ. Counting only distance to the feasible dry range reduces this component to 3.986. The two further updates are unchanged because the derivative stays zero while dry. Check screen elevations, layer assignment and local stratigraphy before interpreting the lower penalty as progress. [Dry records](results/assessment/dry.csv)
* **Hāwea River H3, 29 September 2017.** The gauging implies a stream gain of 49,939 m³/day. The fitted model instead loses 1,214 to 2,293 m³/day from the river to the aquifer across all seven steps that week. Using the full conductance group also gives a loss. Reconstructing all six targets from the workbook, including the excluded-pump corrections, rules out a simple sign or unit transcription error. The H3 discrepancy is about 4.7 original standard deviations. Inspect the hydraulic connection, reach grouping and gauging uncertainty before relying on reach-specific forecasts. [Gauging reconstruction](results/assessment/gaugings.csv) · [Timing and reach checks](results/assessment/exchange_timing.csv)

## Reconstructing the later period

Replacing a repeated calibration year with later inputs reduced the **end-of-week** RMSE from 1.356 to 0.441 m over the first 52 weeks with parameters and starting state held fixed. For comparison with measured weekly means, the main analysis uses the time-weighted **mean** simulated level. These scores use the existing joint fit.

| Input record | Weeks | Readings | RMSE (m) | Simulated minus observed (m) |
| --- | ---: | ---: | ---: | ---: |
| All input groups reconstructed | 52 | 187 | 0.469 | +0.331 |
| Well, hill, race and creek inputs repeated | 26 | 78 | 0.842 | +0.808 |
| All inputs repeated | 8 | 24 | 0.765 | +0.693 |
| Whole later record | 86 | 289 | 0.618 | +0.490 |

**The first row is the main check.** The public processed pumping and hillside records end on 30 June 2021. The next full week cannot be reconstructed entirely. The last 34 weeks illustrate the effect of incomplete forcing. We did not fit to any later head. These readings were already examined in the earlier analysis, so they should be treated as retrospective evidence.

[Input overlap](results/assessment/overlap.csv) · [Input substitutions by week](results/assessment/forcing.csv) · [Fixed-model scores by bore](results/assessment/hindcast_scores.csv)

![Later model levels, uncertainty and measured levels](results/assessment/later_levels.png)

## How much uncertainty transfers to later readings?

The [peer review](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/blob/1e76483203312c3666c8fc54b441df96a1f33a8d/Peer%20Review_Hawea%20GW%20Models_Final.pdf) called for parameter and predictive uncertainty analysis. These are separate questions. A spread of fitted aquifer properties describes how much model predictions vary within the assumed parameterisation. A prediction for a measured level must also account for uncertain inputs, unresolved local behaviour and measurement error.

**The 128-member hybrid has very little spread in two influential controls.** Every member reaches the lower recharge bound of 0.50 and the upper net positive inflow bound of 1.20. The original bound choices effectively remove their contribution to the parameter spread. Hāwea 3 riverbed conductance, in contrast, has a 10th to 90th percentile range of 2,236 to 5,466 m²/day per reach. [Parameter distributions](results/assessment/parameters.csv)

For 187 later readings, the bounded Laplace parameter approximation covered 21 and the hybrid covered 24. Five assumed input shifts increased the hybrid count to 34. Adding Gaussian noise using the original calibration standard deviations gave **179 of 187**, but the mean interval width rose to 1.90 m. Treating those calibration weights as independent weekly observation precision gives very wide intervals here.

### Applying the same error distribution to each method

Each member with input uncertainty was combined with all 138 centred weekly calibration errors at its bore from the joint fit. This keeps the predicted mean unchanged and avoids accidental differences between samples of past errors. The continuous ranked probability score (CRPS) measures how closely the distribution matches readings. Lower values are better.

| Ensemble | Inside central 80% | Coverage | Mean width (m) | CRPS (m) |
| --- | ---: | ---: | ---: | ---: |
| Hybrid, 16 | 120 / 187 | 64.2% | 0.901 | 0.276 |
| Hybrid, 24 | 124 / 187 | 66.3% | 0.904 | 0.270 |
| Hybrid, 128 | 121 / 187 | 64.7% | 0.886 | 0.269 |
| Localised ES-MDA, 16 | 122 / 187 | 65.2% | 0.924 | 0.293 |
| Global ES-MDA, 16 | 145 / 187 | 77.5% | 0.921 | 0.219 |

**Global ES-MDA came closest to 80% overall.** Coverage ranged from 6 of 10 at G40/0041 to 21 of 21 at G40/0366. These samples are small. The 128-member hybrid missed 25 of 52 readings at G40/0367, despite using the same error history. Its high bias persists over many consecutive weeks.

The [calibration residuals](results/assessment/residual_source.csv) have lag-one correlations of 0.78 to 0.95. Drawing common blocks of past errors preserves part of that dependence. The 128-member hybrid then covered 66.3%, 64.2% and 61.5% for 4-, 13- and 26-week blocks. The hydrographs above use the 13-week draws. The table and comparison figure use all historical errors at each date. Neither experiment establishes how often a future multi-week shortfall will occur.

[Common error scores](results/assessment/marginal_scores.csv) · [Individual predictions](results/assessment/marginal_predictions.csv) · [Resampled time series](results/assessment/residual_predictions.csv) · [Block scores](results/assessment/residual_scores.csv)

![Coverage, width and prediction scores under different uncertainty assumptions](results/assessment/reliability.png)

### What the larger ensemble and empirical orthogonal functions tell us

The empirical orthogonal functions (EOFs) describe patterns shared across bores, reaches and weeks. We standardised each location and week before calculating the patterns. The results below use all 86 weeks and include the assumed input variation. The baseline heads use reconstructed inputs where available. The other three outputs refer to the 20% pumping increase and subsequent recovery.

| Output | Variance in first mode | Modes for 90% of variance |
| --- | ---: | ---: |
| Groundwater levels | 50.5% | 7 |
| Drawdown | 59.9% | 5 |
| Exchange along six stream groups | 29.0% | 6 |
| Change in stream exchange | 33.5% | 6 |

The leading three groundwater-level modes were more reproducible in larger batches. Median agreement with the full 128-member subspace rose from 0.77 for 16 draws to 0.89 for 32 and 0.93 for 64. The 90th percentile of first-year mean stream depletion ranged from 13.48 to 14.68 L/s across the eight batches of 16, compared with 13.99 to 14.27 L/s across the two halves. These batches share draws with the reference. Increasing ensemble size stabilised the patterns while leaving the bias and narrow intervals largely unchanged.

[Spectrum](results/assessment/spectrum.csv) · [Batch comparisons](results/assessment/convergence.csv) · [Groundwater modes](results/assessment/levels_modes.npz) · [Drawdown modes](results/assessment/drawdown_modes.npz) · [Stream modes](results/assessment/streams_modes.npz) · [Stream change modes](results/assessment/stream_change_modes.npz)

![Variation across batches of 16, 32, 64 and 128 members](results/assessment/stability.png)

## Pumping impacts and recovery

The test changes all represented net pumping requests together for 52 weeks. The following 34 weeks return to baseline demand. Each member is compared with its own baseline. The table gives medians and 10th to 90th percentiles across the 128 paired hybrid models, including assumed input uncertainty. Positive stream depletion means less net water reaching streams. A negative drawdown means a rise in groundwater level.

| Requested change | Mean change in pumping (L/s) | Mean stream depletion (L/s) | Extreme weekly drawdown at G40/0367 (mm) |
| --- | ---: | ---: | ---: |
| −20% | −23.08 | −12.56 [−14.46, −11.07] | −108 [−131, −90] |
| +10% | +11.40 | 6.27 [5.09, 7.04] | 55 [45, 68] |
| **+20%** | **+22.78** | **12.48 [10.78, 14.12]** | **109 [91, 132]** |
| +50% | +56.25 | 30.49 [26.53, 34.53] | 273 [226, 328] |

For the 20% increase, the ensemble **mean** water balance attributes 12.47 L/s of the 22.97 L/s extra pumping to net stream depletion, 2.77 L/s to the lake boundary and 7.73 L/s to storage. At G40/0367 the median decline averaged 56 mm over the year. It was still 12 mm in the final week after 34 weeks back at baseline requests. Input gaps make the recovery period less certain. In a separate test that stopped the original pumping only after week 52, the median rise at that bore reached 347 mm by week 86.

**These ranges are conditional on the original bounds and model structure.** With parameter uncertainty alone the +20% range was 11.83 to 13.31 L/s and 101 to 126 mm. The relaxed recharge case above gave 151 mm, outside even the wider range with input variation. Historical errors were used for comparison with readings only. Adding independent residual noise to both sides of a paired pumping test would obscure the simulated response.

![Weekly net stream depletion and drawdown for a year of increased requests and 34 weeks of recovery](results/assessment/response.png)

### Dry conditions and screening levels

The lowest recharge among the four complete historical blocks was 10.01 million m³ from 3 July 2016 to 1 July 2017. Raising that year's smaller pumping requests by 20% increased simulated pumping by 11.52 L/s, depleted streams by 6.46 L/s and caused 49 mm peak drawdown at G40/0367. Keeping the dry inputs and using the later pumping pattern instead gave 22.74 L/s, 12.57 L/s and 111 mm respectively. Much of the difference follows the demand applied. These are sensitivity cases with no assigned drought return period.

At +20% under the later inputs, 99 of 128 draws exceeded 100 mm peak decline at G40/0367 and 125 exceeded 10 L/s mean net stream depletion. Those are illustrative thresholds. Across all scenarios none crossed the three supplied adequate-penetration levels at the five monitoring bores during the periods screened. That result gives no assurance about other bores, actual pump intakes or allocation limits.

[Scenario statistics](results/assessment/impacts.csv) · [Weekly changes](results/assessment/weekly.csv) · [Paired trajectories](results/assessment/paired.npz) · [Illustrative exceedances](results/assessment/exceedance.csv) · [Study thresholds](results/assessment/penetration.csv)

### Where the simulations are approximate

All hybrid and smoother members had direct nonlinear weekly baseline runs. The later head scores use a common correction from the central model at the original time resolution. The hybrid +20% test also had direct paired runs for all members. Other pumping changes and the dry scenarios use first-order departures from scenario-specific nonlinear reference runs. The assumed input shifts are first-order throughout.

The [finite-difference test](results/assessment/finite_difference.csv) gave relative errors of 0.0044% for weekly mean head sensitivities and 0.14% across fluxes. A local derivative can still be inaccurate over a large parameter change. Across 128 members, the linear approximation differed from direct first-year weekly heads by 0.163 m RMS. For the +20% change it differed by 2.8 mm in paired drawdown and 2.29 L/s in weekly net stream depletion. Using only the linear approximation would have given 38.0% coverage for hybrid parameters alone, compared with 12.8% in direct runs. Use the direct comparisons where available.

[Approximation checks](results/assessment/approximation.csv) · [Nonlinear forecasts](results/assessment/nonlinear.npz) · [Solver checks](results/assessment/response_checks.csv)

## Priorities before using these results for allocation

1. Check unscaled recharge against independent water balances, irrigation, hillslope inflow and storage evidence. The bound choice changes peak drawdown more than enlarging the ensemble.
2. Verify screen elevations and local geology at dry cells. Revisit river gains, reach connectivity and the moraine with field evidence. Follow the study's section 6.1 cautions about extrapolation near the Grandview Fault.
3. Obtain complete pumping, race, creek and hillside records after June 2021. Compare the frozen models against a fresh year and independent sites, with additional ensemble seeds. A monitored pumping change would directly test stream depletion and recovery.

Adapted from © 2023 Otago Regional Council under [CC BY 4.0](ORC-LICENSE.txt). These are experimental DarcyWarp results. The original study and review predate this analysis.
