# Hāwea adjoint calibration from 100 random starts

[Models](#models-and-checks) · [All 100 starting sets](results/blank/starts.csv) · [Screening results](results/blank/screen.csv) · [Comparison table](results/blank/comparison.csv) · [Methods and reproduction](BLANK_METHODS.md)

**The third-ranked start, draw 34, produced the best five-year calibration.** Its weighted data objective fell 12.7% below the uniform-start fit. Draw 14 gave the smallest error in the following year, just 7 mm below draw 34. Both predicted later levels more accurately than the uniform fit. The order at the start gave little guidance on the final ranking.

I would carry draws **34 and 14** into the next uncertainty analysis. First check the elevations, screen assignments and repeated target values at G40/0008 and G40/0013. Those two bores account for the entire improvement in the calibration objective relative to the uniform start. The comparison below also shows why adopting a model solely on that objective would be risky.

![Weekly loss and original-time-step calibration and prediction errors](results/blank/multistart.png)

## How the starts were selected

The uniform model starts every active cell at HK of 10 m/day, specific yield of 0.10 and specific storage of 0.0001 per metre. Recharge starts at 100% of unscaled source recharge. The six stream conductance groups and four inflow factors start at their neutral values. The original Hāwea zones, 58 pilot locations and pumping schedule are preserved. We raised the buried moraine HK ceiling from 1 to 10 m/day to allow this start.

We drew 100 bounded, spatially correlated starting vectors for all 134 controls around those values. Every run used the same preferred homogeneity penalty and original observation weights. The 50% recharge floor applies throughout the comparison. A separate uniform run tests a 25% floor.

All 100 starts began a transient simulation. Six needed all 258 weeks. The other 94 stopped only after their accumulated error plus penalty exceeded the third-best completed loss. Even their smallest lower bound, **1,329.26**, exceeded the final cutoff of **1,327.85**. Remaining squared errors cannot decrease the loss. This saved 14,320 of 25,800 weekly solves. All three winning scores reproduced within 0.000001 at the tighter calibration tolerance.

| Initial rank | Draw | Initial recharge | Initial weekly loss | Final weekly loss | Accepted / tried |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 14 | 64.8% | 1,256.53 | 26.00 | 9 / 14 |
| 2 | 61 | 91.7% | 1,279.36 | 27.06 | 9 / 14 |
| 3 | 34 | 114.2% | 1,327.85 | 23.10 | 9 / 15 |
| — | Uniform | 100% | 4,369.79 | 25.97 | 9 / 15 |

Each finalist started from its own steady solve and computed its own adjoint. All five years entered every fit, with 1,568 weighted head targets and six river targets. We proposed and evaluated updates with one step per week, then replayed each selected parameter set with the original 1,807 steps and original observation timing. The nine-update budget gives a common stopping point. It does not establish that any fit reached a global optimum.

[Trial decisions](results/blank/trials.csv) · [Trial parameters](results/blank/trial_controls.csv) · [Starting and fitted parameters](results/blank/parameters.csv)

## Fit and transfer to the following year

Lower is better for every error column. Data φ is the sum of squared weighted residuals. Loss adds the penalty. Calibration RMSE uses the 1,020 regular monitoring levels. The later RMSE uses 187 weekly means from the same five bores. The later data played no part in ranking or updating starts.

| Model | Recharge | Data φ | Loss | Calibration RMSE (m) | Later RMSE (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archived ORC MODFLOW-NWT | 50.0% | 20.373 | — | 0.336 | — |
| Published parameters in DW | 50.0% | 25.166 | — | 0.429 | 0.650 |
| Earlier joint DW fit | 50.0% | 18.639 | — | 0.292 | 0.469 |
| Before calibration | 100.0% | 4,324.652 | 4,324.652 | 7.144 | 9.786 |
| Uniform, 50% floor | 50.5% | 23.875 | 26.045 | 0.369 | 0.702 |
| Uniform, 25% floor | 46.9% | 23.657 | 25.849 | 0.360 | 0.702 |
| Draw 14 | 52.1% | 23.479 | 25.824 | 0.488 | **0.456** |
| Draw 61 | 52.6% | 24.391 | 26.973 | 0.375 | 0.549 |
| Draw 34 | 59.1% | **20.846** | **22.864** | 0.378 | 0.463 |

The archived ORC comparison uses [published residuals](CONTINUOUS.md). The [earlier joint fit](JOINT.md) started from an already fitted conductivity field with a different parameterisation. It still has the best five-year fit in this table. The [earlier assessment](ASSESSMENT.md) provides the later score for that fit. Direct comparisons of starting values are strongest within the four new fits at the 50% recharge floor.

**Why did draw 34 win?** The uniform model used the dry-cell fallback for 32 head rows. Draw 34 kept 16 of those wet. The 16 changed rows comprise five assignments of one target value at G40/0008 and eleven assignments of two values at G40/0013. Their combined φ fell from 5.405 to 0.276. On the remaining rows φ **increased** from 18.471 to 20.570. River φ rose from 0.628 to 1.163. At G40/0008 the mean prediction still falls about 14.6 m below the target. The benefit is sensitive to the observation rule and the interpretation of repeated targets.

[Changes in dry status](results/blank/dry_changes.csv) · [All observations](results/blank/observations.csv) · [Scores by group, bore and year](results/blank/scores.csv)

### How reliable is the later ranking?

The 52 weeks ending 26 June 2021 have reconstructed inputs. These measurements had previously been examined. They provide a retrospective test at familiar bores. Both draws 14 and 34 improved on the uniform start at four of five bores. At G40/0367 they reduced error to about 0.59 m from 0.91 m, still above the converted ORC reference of 0.45 m.

In 10,000 paired resamples of 13-week blocks, draws 14 and 34 each beat the uniform fit every time. Draw 34 beat draw 14 in only 39.6% of resamples. The central 80% of the difference, draw 34 minus draw 14, ran from −30 to +40 mm. The fraction also depends on block length. One year of data gives limited evidence for distinguishing the two.

![Weekly mean levels predicted by the four comparable fits](results/blank/selected_later.png)

[Later observations and predictions](results/blank/later_predictions.csv) · [Errors and biases by bore](results/blank/hindcast.csv) · [Paired comparisons](results/blank/paired_later.csv) · [Recharge-floor sensitivity](results/blank/later.png)

## Different fields, different pumping responses

HK differs by more than a factor of two in 33% of active cells between draws 14 and 34. Across the three pairs of random fits, that proportion ranges from 33% to 43%. Closely matching the bore hydrographs leaves substantial latitude in the conductivity field.

![Published and fitted conductivity in the top two layers](results/blank/selected_fields.png)

The scenario increases requested pumping by 20% through the following year. Head-dependent withdrawal limits mean that actual increases vary. Positive depletion means less water in streams. The range describes sensitivity to starting values under a fixed scenario. Three selected fits cannot give a probability distribution for the impacts.

| Model | Extra pumping (L/s) | Mean stream depletion (L/s) | Peak decline G40/0367 (mm) | Peak decline G40/0415 (mm) |
| --- | ---: | ---: | ---: | ---: |
| Uniform, 50% floor | 24.52 | 10.19 | 105 | 88 |
| Uniform, 25% floor | 24.52 | 10.34 | 112 | 92 |
| Draw 14 | 24.52 | 10.07 | 93 | 155 |
| Draw 61 | 22.27 | 8.01 | 75 | 98 |
| Draw 34 | 23.09 | 9.10 | 91 | 116 |

[All active cells](results/blank/cells.csv.gz) · [Properties by zone](results/blank/regions.csv) · [Field differences](results/blank/paired_fields.csv) · [Weekly pumping responses](results/blank/pumping.csv) · [Peak drawdown by bore](results/blank/peak_drawdown_mm.csv)

## Models and checks


Each DW export was reloaded and checked against the fitted properties and 259 sets of boundary data. MODFLOW 6.6.2 independently completed the full 1,807 steps for every export. The head comparison covers five monitoring bores at every step. Balance is the maximum absolute percentage discrepancy reported by MODFLOW 6. The largest absolute DW water-budget closure error in these replays was 0.047 m³/day or less.

| Model | DarcyWarp | MODFLOW 6 | Head difference RMS (mm) | Peak balance discrepancy |
| --- | --- | --- | ---: | ---: |
| Uniform before calibration | [DW](results/blank/start.dw) | [MF6](results/blank/start-mf6.zip) | 0.165 | 0.00059% |
| Uniform, 50% floor | [DW](results/blank/standard.dw) | [MF6](results/blank/standard-mf6.zip) | 0.106 | 0.00501% |
| Uniform, 25% floor | [DW](results/blank/relaxed.dw) | [MF6](results/blank/relaxed-mf6.zip) | 0.104 | 0.00433% |
| Draw 14 | [DW](results/blank/rank1.dw) | [MF6](results/blank/rank1-mf6.zip) | 0.092 | 0.00263% |
| Draw 61 | [DW](results/blank/rank2.dw) | [MF6](results/blank/rank2-mf6.zip) | 0.047 | 0.00398% |
| Draw 34 | [DW](results/blank/rank3.dw) | [MF6](results/blank/rank3-mf6.zip) | 0.023 | 0.00319% |

The file names rank1, rank2 and rank3 describe the initial screen. [Numerical checks](results/blank/verification.csv) · [Uniform optimisation history](results/blank/convergence.png) · [Uniform conductivity maps](results/blank/fields.png) · [Reproduction instructions](BLANK_METHODS.md#reproduce)

Adapted from © 2023 Otago Regional Council under [CC BY 4.0](ORC-LICENSE.txt). See [conversion notes](METHODS.md).
