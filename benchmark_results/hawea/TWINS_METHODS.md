# Paired Hāwea uncertainty experiments

[Findings](TWINS.md) · [How the two starting fields were obtained](BLANK.md) · [Control definitions](BLANK_METHODS.md#physical-parameters) · [Source conversion](METHODS.md) · [Reproduction](#reproduce)

## Question and scope

Can we distinguish two calibrations once we vary both the observations and the aquifer properties? Does it matter which field we use to estimate the effect of more pumping? We carried forward the two most informative fits in the [100-start experiment](BLANK.md). Draw 34 had the lowest five-year data objective. Draw 14 had the lowest RMSE on a later year. This choice used knowledge of that later record, so the comparison is retrospective. No calibration observation was withheld. No later observation was used to generate perturbations, adjust parameters, select a trial or tune the intervals.

Each field gets the same **24 sets of perturbations**. Each pair shares errors in observation, prior and later inputs. The 48 trajectories therefore have 24 independent random seeds. We report the fields separately and give them equal weight in a sensitivity case. The weight does not express the probability that either solution is correct. The two regions may overlap. Other starts and alternative conceptual models could give different responses.

## Calibration physics and weights

The [parameterisation](blank_fit.py) preserves the 58 Hāwea pilot locations, mapped contacts, six river conductance groups and four positive inflow groups. There are 61 HK, 59 Sy, three Ss, six conductance, one recharge and four inflow controls. The [prior](BLANK_METHODS.md#loss-and-derivatives) pulls toward HK of 10 m/day, Sy of 0.1, Ss of 0.0001 per metre and 100% source recharge. The HK penalty favours homogeneity across 62,180 within-zone horizontal neighbours. The same bounds apply throughout, including 50–120% of unscaled source recharge. All fields retain the original 32,436 active DW cells.

Each simulation begins with a steady solve from a lake-level guess followed by all 258 weeks. With one step per week we compute 1,603 head equivalents and six stream exchange equivalents. The original positive PEST weights cover 1,568 heads and all six exchanges. The remaining 35 heads and 263 seasonal summaries have zero weight. Seasonal summaries are omitted from the numerical vectors. The five regular bores contribute 1,020 calibration readings. A dry convertible observation cell returns the bottom of the model column minus 5 m. While it remains dry the local derivative is zero.

We [differentiate the implicit DW equations](twin_sensitivity.py) through every step at each fitted field. The full 1,609 × 134 tangent matrix includes the dependence of steady and transient states, storage, stream leakage and four separate inflows on the controls. The reverse adjoint independently projects 44 directions including the weighted residual. We compare its transpose products to the tangent matrix and check one independent centred [finite difference](twin_fd.py) in a feasible direction per field. See [checks](results/twins/sensitivity.csv) and the archived `jac` and `test` arrays. These tests cover local derivatives. They do not guarantee a good prediction across a change in wet status.

### Randomised maximum likelihood

Let z denote transformed departures from the original uniform reference, c the median positive weight times its target sigma (about 0.118987), W the diagonal matrix of PEST weights divided by c and R the upper triangular square root of the prior precision. The code uses R = Design.L / c. For each integer i from 0 to 23, NumPy's default generator takes a SeedSequence with entropy [1434622, i]. It generates 1,609 independent standard normal variates e (set to zero at zero-weight records), 134 standard normal variates u and five standard normal forcing variates in that order. The two fields use the same values. The [local solver](twin_rml.py) compares trials on

```text
L(z) = ||W (simulated(z) − targets) − e||² + ||R z − u||²
```

The reported data φ uses unperturbed targets and the original PEST weights, with no penalty. Its scale and ordering can differ from L. We retain the original repeated target assignments in L. Independent noise at repeated entries is an assumption that can overweight the underlying surveys.

1. Solve the bounded linearised least-squares problem for a step p. If needed, add a multiple of ||R p||² and search for a multiplier giving ||R p|| ≤ 3. Run the full nonlinear trajectory.
2. Update the weighted Jacobian by a rank-one secant correction in prior coordinates. If the original prediction was G p and the measured nonlinear change is b, add (b − G p)(R p)ᵀR / ||R p||² to G. Start at the better of the first trial and the centre. Solve with radius 1.5 and take 80% of the step. Run the nonlinear trajectory again.
3. Select the lowest evaluated perturbed loss. If neither improves the centre, try 25% of the best displacement, then 6.25% and 1.5625% of the first step as needed. Stop with an error if no proposal improves the centre. Keep a complete [trial record](results/twins/trials.csv) and [selection ledger](results/twins/members.csv).

This is a short, local approximation to randomised maximum likelihood. Each member takes the same number of **initial** proposals, with retries on failure. The common damping and incomplete optimisation restrict parameter spread. The retained trajectories describe a conditional ensemble. They cannot establish full posterior uncertainty.

For a scale check, whiten the weighted Jacobian with the inverse of R. If its singular values are s, the unconstrained local Gaussian covariance in these coordinates has eigenvalues 1/(1+s²). Their sum gives the expected squared distance to the mean under that approximation. Compare its square root with the square root of the sum of the sample variances of R z. The [spread diagnostic](results/twins/spread.csv) also sums s²/(1+s²) for an effective dimension. The [per-control comparison](results/twins/control_spread.csv) transforms both covariances back to the control coordinates. Bounds, nonlinearities, small sample size and damping all affect these comparisons. We apply no inflation factor.

### Does the restricted spread matter for impacts?

The [linear comparison](twin_linear.py) carries the full parameter tangent through the steady, historical and later flows. This includes the state inherited at the end of calibration. It adds the direct conductance derivatives and upstream coupling to the head response when computing stream leakage. A separate centred finite difference repeats the full history and both forecasts in the same direction used for the calibration check. The response derivatives use the weekly model. The constant correction at each centre has zero derivative.

The [forecast spread table](results/twins/linear_spread.csv) holds later inputs fixed. For a forecast derivative row H, the prior SD is the norm of H times the inverse of R. The unconstrained linear SD additionally scales by the square root of the local Gaussian covariance in whitened coordinates. We also solve the first linearised least-squares problem twice with each member’s actual random seed and no trust radius, once without bounds and once with the calibration bounds. We check that the gradients vanish on free variables and have the appropriate signs on active bounds. These [linear solutions](results/twins/linear_steps.npz) are diagnostics only. They were never substituted into the nonlinear ensemble. This comparison separates finite sampling, bounds and the subsequent damping and correction. Finally we project H through the actual retained parameter deviations and calculate the sample SD across nonlinear predictions. For levels we take the root mean variance over the 187 observed site-weeks. For each drawdown derivative we keep the week of maximum adjusted drawdown at the centre, while the nonlinear trajectories can peak in different weeks. Peak weeks in this table are numbered 1–52. Differences between the unconstrained and sampled results can involve both parameter bounds and damping. Large differences between the projected sample and nonlinear result indicate poor local linearity. None of the Gaussian estimates contribute to the reported ensemble percentiles.

## Survey records

The [ORC target preparation](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/blob/1e76483203312c3666c8fc54b441df96a1f33a8d/targets_and_sensitive_sites/head_targets.py#L27-L94) assigns single readings to an indicative month, repeats them within that month and places them in the upper layer. The September 2011 piezometric survey also maps to a representative month and uses a special layer rule. The [processed data](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/blob/1e76483203312c3666c8fc54b441df96a1f33a8d/targets_and_sensitive_sites/processed_data/piezo_targets.csv) provide survey coordinates. These sources allow us to check assigned cells and model elevations. They do not independently confirm the surveyed datum or physical screen intervals.

The [audit](results/twins/survey_audit.csv) groups four dry-sensitive bores by site, source group, zero-based layer, row and column, and measured head. Wet means exclude dry replacements. The [sensitivity table](results/twins/survey_effect.csv) also scores G40/0008 and G40/0013 once per distinct assignment by dividing each group's sum of squared weighted errors by its count. This changes the reported diagnostic only. No observation or parameter has been changed to produce it.

## Time resolution

The [previous MODFLOW 6 comparison](BLANK.md#models-and-checks) covers the two point estimates. The new ensembles run in DarcyWarp. To estimate a fine-step prediction cheaply, add the point estimate's fine-minus-weekly difference to the corresponding weekly member output. Apply this at each target separately. For heads skip the correction whenever the member, weekly centre or fine centre is dry. This offset stays fixed during optimisation. The original fine simulation uses the fifth of seven steps for calibration observations.

For later weeks apply the same principle independently to baseline and increased-pumping heads and fluxes, using the corresponding point estimate at fixed reconstructed inputs. Carry the same two offsets into the uncertain input cases. All archived raw arrays remain available. The offset changes reported responses, never the state used to initialise the next step. The [time-step table](results/twins/time_step_effect.csv) shows raw and corrected errors.

As a check we chose the first perturbation, i = 0, from each field before seeing fine-step results. Each [replay](twin_fidelity.py) repeats all 1,807 historical steps from its own steady solve and four 364-step forecasts from its own final state. Weekly heads use time-weighted averages of the two endpoint heads of each step. Rates use the corresponding time-weighted end-of-step fluxes. [Errors](results/twins/fidelity.csv) compare weekly and adjusted outputs against the direct high-resolution results. Two checks cannot bound the errors of every member, especially near a dry transition.

## Later groundwater levels

The [reconstructed inputs](ASSESSMENT_METHODS.md#reconstructing-boundary-conditions) cover the 52 weeks ending 4 July 2020 through 26 June 2021. The [record](later_heads.csv) has 187 available weekly means at five previously monitored sites. We use every available site-week once. Three sites have complete records. G40/0041 and G40/0366 have ten and 21 readings. The earlier [assessment](ASSESSMENT.md) examined these same readings with a different parameterisation.

The four sources in [scores](results/twins/scores.csv) and [weekly ranges](results/twins/weekly_heads.csv) have these meanings.

| Source | Simulated quantities and additional assumptions |
| --- | --- |
| parameters | Fitted member, own final state, reconstructed later inputs fixed |
| inputs | As above with persistent multiplicative shifts in recharge, positive net well inflow and requested withdrawals. Independent log standard deviations are 0.15, 0.10 and 0.10. Add independent offsets with standard deviations 0.10 m for the lake and 0.05 m shared by the first 373 stream reaches |
| sigma | Input ensemble convolved with a zero-mean Gaussian at the median original target sigma per monitoring site |
| residuals | Input ensemble convolved with centred historical errors at each site from the corresponding fitted field |

The assigned input ranges are scenario assumptions. The sigma and residual cases are alternatives. For residuals we extract 138 complete calibration weeks from each original fine-step fit, subtract each site's average error and combine every member with all 138 historical errors for its site and starting field. This exact marginal mixture preserves the ensemble mean. It assumes the distribution transfers to the later year and can overlap errors already represented in parameter and input variability. It gives pointwise intervals only. It does not simulate runs of consecutive misses. The [historical data](results/twins/historical_errors.csv) contain measured minus modelled values before centring.

Coverage counts measurements inside the 10th to 90th percentile interval. Bias is predicted minus observed. The interval score adds ten times the distance outside the nearest limit to the interval width. The continuous ranked probability score (CRPS) is mean absolute error across predictions less half the mean absolute distance between independent predictions. Lower scores reward distributions that concentrate near the observation. Width matters even when coverage looks adequate.

The [variance partition](results/twins/variance.csv) averages population variances across the 187 measured site-weeks. With equal groups, within-field variance is the mean of the two group variances. Between-field variance is a quarter of the squared difference of the two means. The [paired Monte Carlo check](results/twins/pair_resampling.csv) resamples perturbation indices 3,000 times with replacement, fixing the recorded year. A [separate time check](results/twins/time_resampling.csv) fixes the ensemble and resamples 10,000 sets of circular 4-, 13- or 26-week blocks, preserving site dependence and missing observations. These checks measure different sensitivities. Neither provides replication across hydrological years.

## Pumping impacts and EOFs

For each parameter set and input case run baseline withdrawals and 1.2 times the requested withdrawals from the identical end state. Pumping reductions in cells with low heads remain active. [Member responses](results/twins/member_impacts.csv) include both raw and adjusted summaries. Flux rates convert m³/day to L/s by division by 86.4. Extra net leakage to the aquifer across the six stream groups is positive depletion. Additional lake inflow and increased release from storage are positive. Mean rates average the 52 weeks. Peak drawdown is the maximum of baseline minus increased-pumping weekly mean heads for each member at that site. Quantiles of those maxima need not equal the maxima of [weekly quantiles](results/twins/weekly_impacts.csv). No head error is added to either side of these simulated differences.

[Impact contrasts](results/twins/impact_variation.csv) use the same matched-pair bootstrap to report the central 80% Monte Carlo ranges of estimated percentiles and shifts between the two fields. These describe sampling variability of estimates separately from the [ensemble percentiles](results/twins/impacts.csv). [Prefix comparisons](results/twins/convergence.csv) use the first 8, 16 and 24 matched pairs in seed order.

The empirical orthogonal functions (EOFs) describe variation among the paired model outputs, with input changes active. We centre and standardise each nonconstant site-week column before singular value decomposition. The [spectrum](results/twins/spectrum.csv) records fractions of standardised variance. For each of `heads_modes.npz`, `drawdown_modes.npz` and `depletion_modes.npz`, compute `mean + scores @ load.T` and reshape to member, week and variable. Loadings restore metres, millimetres and L/s respectively. EOFs compress model trajectories. Their explained variance does not measure agreement with data.

## Files and array order

The [output directory](results/twins) contains the raw results needed to check the calculations. All member numbers and array indices start at zero.

* [members.csv](results/twins/members.csv) links each retained member to a row of [trials.npz](results/twins/trials.npz) using `index`. The latter stores transformed controls, adjusted predictions and raw predictions for every attempted trajectory. `chosen` in the member table is the local trial number.
* [ensemble.npz](results/twins/ensemble.npz) stores draw 14 then 34, in perturbation order. It includes transformed controls, perturbations and both raw and adjusted predictions. The four scenarios are fixed baseline, fixed +20%, varied baseline and varied +20%. Head columns are G40/0041, 0366, 0367, 0415 and 0416. Flux columns are recharge, net injection, actual abstraction, lake inflow, storage gain, six stream groups and closure, all in m³/day.
* [Physical controls](results/twins/parameters.csv), [control quantiles and bound counts](results/twins/parameter_ranges.csv) and [HK maps](results/twins/conductivity.csv.gz) use the original units and zero-based grid indices. The HK maps use the median and population standard deviation in log space, converting the median back to m/day.
* [Numerical diagnostics](results/twins/forecast_checks.csv) cover all later trajectories. The two `fine` archives contain the original-time-step replays. The `jac`, `test` and `base` pairs hold derivatives, finite differences and weekly reference trajectories.

## Reproduce

Use the [Python setup](METHODS.md#get-started) and run from this directory. The [tests](check_twins.py) and plots need the released files only.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python check_twins.py
python twin_figures.py
```

To regenerate everything from the two archived fits use a clean checkout. The optional compiled solver accelerates the CPU runs. Without it leave HAWEA_FRONT unset. No original ORC network paths are required.

```bash
g++ -std=c++17 -O3 -fPIC -shared front.cpp -o front.so
export HAWEA_FRONT=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python twin_batch.py all --workers 4
```

The stages `prepare`, `members`, `fidelity`, `linear` and `analyse` also run separately in that order. The member command accepts a zero-based `--start` and exclusive `--stop` for resuming partial batches. The analysis expects all 24 pairs. Per-worker logs and restart files go to `cache/twins/`. Use a fresh cache after changing inputs, seed, solver or settings. The results in `results/twins/` will be replaced. Timing columns reflect wall time per worker under concurrent load.

Adapted from © 2023 Otago Regional Council under [CC BY 4.0](ORC-LICENSE.txt). See the [conversion notes](METHODS.md).
