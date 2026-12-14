# How the Hāwea starting field changes pumping estimates

[Starting models](BLANK.md) · [Methods and reproduction](TWINS_METHODS.md) · [All 48 fitted members](results/twins/members.csv) · [Pumping results](results/twins/impacts.csv) · [Later groundwater levels](results/twins/scores.csv)

**Keep both solutions for pumping decisions.** With a 20% increase in requested pumping, draw 34 gave less stream depletion and less peak drawdown at G40/0415 than draw 14 in **all 24 matched pairs**. The average differences were 0.89 L/s and 36.8 mm. At G40/0367 the mean difference was just 0.8 mm. The choice of starting field matters much more at one bore than at the other.

Draw 34 gave the better five-year calibration. The extra updates improved the calibration scores of all 48 members, yet the resulting ensemble means predicted later heads less accurately than the two original point estimates. **The simulated ranges are too narrow to treat as calibrated probabilities.** Even after adding historical model errors, the nominal 80% intervals captured 134 of 187 later readings (71.7%).

We took draws 14 and 34 from the [100-start experiment](BLANK.md), applied the same 24 sets of prior and observation perturbations to each and ran a short hybrid calibration around each solution. All five years of weighted observations stayed in the fit. For each member we simulated the following 52 weeks with fixed and varied inputs, each at baseline and increased pumping. We report the two groups separately and mix them equally as a sensitivity case. The starting models were chosen after seeing the later data. This is a retrospective comparison.

## What increasing pumping changes

The table shows medians and 10th–90th percentiles across the simulations with varied inputs. Each comparison uses a member's own end state and identical stresses apart from requested pumping. Each bore's peak is its largest **weekly mean** decline in the year. These impacts are simulated differences. We have no observations of the alternative pumping history.

| Impact | Draw 14 | Draw 34 | Equal mix |
| --- | ---: | ---: | ---: |
| Annual mean stream depletion (L/s) | 9.97 (9.04–11.11) | 9.30 (8.30–10.47) | **9.59 (8.47–10.95)** |
| Peak drawdown G40/0367 (mm) | 91.6 (83.2–103.0) | 92.4 (84.1–100.9) | **91.7 (83.6–102.3)** |
| Peak drawdown G40/0415 (mm) | 138.9 (125.3–151.0) | 99.7 (90.5–117.1) | **122.2 (95.5–149.0)** |

![Annual pumping impacts by starting field and weekly responses](results/twins/pumping.png)

The mean extra abstraction actually delivered was **23.84 L/s**. The average balance was 11.75 L/s released from storage, 9.67 L/s from stream depletion and 2.42 L/s extra lake inflow. Pumping reductions remain active as heads fall. These are first-year averages and can change as the aquifer adjusts.

At G40/0415 the two groups' central ranges do not overlap. The starting field accounts for 73% of the simulated variance in peak drawdown there, 23% of the variance in mean stream depletion and only 0.24% of the peak variance at G40/0367. The pooled median at G40/0415 falls between the two groups. Reporting only that median would conceal the difference.

Across 3,000 resamples of the 24 matched pairs, the central 80% of mean reductions from using draw 34 were 35.0–38.6 mm at G40/0415 and 0.76–1.02 L/s for depletion. At G40/0367 the equivalent interval included zero. Those resamples measure finite sampling within this experiment. They cannot establish which model represents the aquifer better.

[Impacts for each member](results/twins/member_impacts.csv) · [Weekly responses](results/twins/weekly_impacts.csv) · [Matched contrasts](results/twins/impact_variation.csv) · [Input assumptions](TWINS_METHODS.md#later-groundwater-levels)

## Did a better fit transfer to the next year?

The calibration objective φ is the sum of squared weighted errors, excluding the prior penalty. The original weights cover 1,568 heads and six river exchanges. The calibration RMSE uses 1,020 regular monitoring levels. Later RMSE uses 187 weekly levels at those same five bores with reconstructed inputs fixed. For ensembles we score the mean simulated values. All RMSE values are in metres.

| Model | Calibration φ | Calibration RMSE | Later RMSE | Later bias |
| --- | ---: | ---: | ---: | ---: |
| Published ORC parameters in DW | 25.166 | 0.429 | 0.650 | +0.541 |
| Original draw 14 fit | 23.479 | 0.488 | **0.456** | +0.082 |
| Original draw 34 fit | 20.846 | 0.378 | 0.463 | +0.193 |
| 24 members around draw 14 | 21.924 | 0.476 | 0.517 | +0.253 |
| 24 members around draw 34 | **18.511** | **0.361** | 0.493 | +0.233 |
| Equal mix | 19.437 | 0.406 | 0.499 | +0.243 |

Draw 34's ensemble mean beat draw 14's by 24 mm on the later record. It won all 3,000 resamples of the matched perturbations. Resampling the monitoring weeks tells a different story. With 13-week blocks, the central 80% of RMSE differences ranged from 72 mm lower to 15 mm higher for draw 34. **One year gives weak evidence for a transferable advantage.** The [earlier global ensemble smoother](ASSESSMENT.md) reached 0.395 m on the same readings. Its starting model, control set and budget differed, so the current experiment cannot establish a general ranking of algorithms.

[Original models](results/blank/hindcast.csv) · [Calibration summary](results/twins/calibration.csv) · [Perturbation resampling](results/twins/pair_resampling.csv) · [Time resampling](results/twins/time_resampling.csv)

## How much uncertainty did the simulations capture?

These scores pool both fields. Coverage is the share of later measurements inside the central 80% range. Lower continuous ranked probability scores (CRPS) indicate a better balance between precision and agreement with observations.

| Source | Inside | Coverage | Mean width (m) | CRPS (m) |
| --- | ---: | ---: | ---: | ---: |
| Parameters only | 34/187 | 18.2% | 0.244 | 0.355 |
| Parameters and uncertain inputs | 41/187 | 21.9% | 0.342 | 0.367 |
| Also add centred historical errors | 134/187 | **71.7%** | 1.278 | **0.290** |
| Use published target sigmas in place of historical errors | 163/187 | 87.2% | 1.905 | 0.321 |

We used the errors from 138 complete five-bore weeks in the calibration record. Adding them widened the ranges and left the mean unchanged. Under varied inputs, mean bias was +0.290 m and RMSE was 0.532 m. Some historical errors may overlap variability already represented by the input assumptions. Neither error treatment enters the pumping differences.

![Measured and predicted levels at five monitoring bores alongside coverage by source](results/twins/heads.png)

The aggregate masks substantial local errors. Historical-error intervals covered **29 of 52** readings at G40/0367 and **49 of 52** at G40/0415. At G40/0041 they covered only three of ten. A constant error allowance cannot repair the missed seasonal cycle at G40/0367.

[Weekly ranges and observations](results/twins/weekly_heads.csv) · [All bore scores](results/twins/scores.csv) · [Calibration errors](results/twins/historical_errors.csv) · [Variance by bore](results/twins/variance.csv)

## Why the two groups differ

![Upper aquifer conductivity and between-field share of variance](results/twins/conductivity.png)

The same 134 controls, bounds and preferred homogeneity give quite different fitted properties. Median HK at the G40/0415 cell was **129 m/day** around draw 14 and **384 m/day** around draw 34. The corresponding values at G40/0367 were 13.0 and 9.8 m/day. Median recharge was 51.8% and 53.9% of the source. Median Hāwea group 1 conductance was 550 and 1,126 m²/day per reach. A single local property cannot explain a response that also depends on storage, pumping, boundaries and neighbouring cells.

The [target audit](results/twins/survey_audit.csv) found that the 16 weighted rows at G40/0008 and G40/0013 represent three distinct assignments. The two G40/0013 values map to adjacent cells. The modelled level at G40/0008 remains about 11 m below the target in both groups. On the remaining targets the mean member φ around draw 34 is 18.64, close to 18.47 for the uniform-start fit. Much of the apparent gain over that fit depends on those survey rows and the dry-cell rule.

One G40/0178 target is 332.14 m in an upper cell with a bottom of 335.00 m. The source assigns another survey at this bore to the third layer. All 24 retained draw 14 members changed between two and six upper-layer predictions at this site from wet to dry. The observation rule substitutes 302.35 m in a dry cell. Confirming the screen and survey datum is a priority. We retained all original assignments and weights.

[Parameter intervals](results/twins/parameter_ranges.csv) · [Cell values](results/twins/conductivity.csv.gz) · [Repeated-value sensitivity](results/twins/survey_effect.csv) · [Survey sources](TWINS_METHODS.md#survey-records)

## What limits the spread?

The initial local step made the perturbed objective worse for all 24 draw 14 members and better for all 24 draw 34 members. Each member kept the second, corrected nonlinear proposal. Median unperturbed φ fell from 29.45 to 22.28 around draw 14 and from 19.38 to 18.72 around draw 34. Every retained member also beat its original point estimate on the calibration objective. This systematic movement suggests the original nine-update fits still had room to improve.

![Changes in calibration scores, between-field variance and EOFs](results/twins/diagnostics.png)

A check with the same random perturbations shows why the uncertainty needs caution. The table gives **standard deviations of peak drawdown in mm with inputs fixed**. The first two columns are linear estimates without step limits. The third projects the actual retained parameter changes through the same linear model. The last uses the direct nonlinear trajectories.

| Bore and starting field | Unbounded | With parameter bounds | Retained parameters, linear | Nonlinear |
| --- | ---: | ---: | ---: | ---: |
| G40/0367, draw 14 | 15.73 | 4.18 | 1.44 | 1.48 |
| G40/0367, draw 34 | 17.76 | 6.91 | 2.94 | 3.49 |
| G40/0415, draw 14 | 30.44 | 24.26 | 2.43 | 2.37 |
| G40/0415, draw 34 | 23.30 | 19.01 | 9.86 | 7.87 |

At G40/0367, imposing bounds accounts for much of the contraction. At G40/0415 the short, damped updates further restrict spread, especially for draw 14. The linear calculations diagnose sensitivity to those choices. Large undamped changes are unverified outside the neighbourhood of each fit. No inflation was applied.

The empirical orthogonal functions (EOFs) summarise the simulated time series with inputs varied. Five modes account for 90% of standardised head variance, three for drawdown and one for stream depletion. With 8, 16 and 24 pairs, median stream depletion was 9.34, 9.63 and 9.59 L/s. The leading head mode's share shifted from 53% to 45% to 43%. The median impact was more stable than the detailed shape of the head distribution.

[Linear checks](results/twins/linear_spread.csv) · [Parameter spread](results/twins/spread.csv) · [EOF spectrum](results/twins/spectrum.csv) · [Sample size checks](results/twins/convergence.csv)

## Numerical checks and next experiment

All 96 full-history nonlinear trials and 192 one-year forecasts completed. Fourteen solver retries recovered at the original tolerance. Maximum absolute closure errors were 0.051 m³/day or smaller. Both five-year Jacobians agreed with the projected adjoints to within 8 × 10⁻¹³ in relative norm. All forecast directional checks were within 0.022%.

We replayed the first member from each group on the original 1,807-step schedule plus seven steps per forecast week. Across those two checks the largest weekly drawdown error fell from 10.0 to 2.23 mm after the time-step correction. The largest remaining error in annual mean depletion was 0.0065 L/s. These two replays leave the other members unchecked at fine resolution.

For the next experiment, continue each point calibration until its loss stabilises, recompute sensitivities, then compare the two-step hybrid with longer, adaptively damped updates using the same perturbations. Keep the G40/0415 and stream depletion contrasts as primary tests. Check the survey metadata first and reserve any newly recovered observations for an independent assessment.

[Derivative checks](results/twins/sensitivity.csv) · [Time resolution check](results/twins/fidelity.csv) · [Forecast diagnostics](results/twins/forecast_checks.csv) · [Reproduction and array guide](TWINS_METHODS.md#reproduce)

Adapted from © 2023 Otago Regional Council under [CC BY 4.0](ORC-LICENSE.txt). See the [conversion notes](METHODS.md).
