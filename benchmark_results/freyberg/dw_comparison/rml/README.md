# Adjoint randomized maximum likelihood for Freyberg

[Paired scores](scores.csv) · [Pilot](pilot.csv) · [Optimization traces](fits.csv) ·
[Monthly results](monthly.csv) · [Split ensembles](split.csv) ·
[Additional checks](options.csv) · [Paired fields](paired.npz) · [Early fields](early.npz)

## Results

Eight RML steps reduced forecast RMSE by 72–83% and CRPS by 66–79%
relative to the same 32 Laplace starts. The unadjusted central 80%
intervals then covered over 99% of future heads. This is substantial
overcoverage. The fitted centre gave the lowest point error at 10%
and 25%, and the RML mean gave the lowest at 50%.

| Cells sampled | Single fit RMSE | Laplace RMSE | RML RMSE | Laplace CRPS | RML CRPS | RML fit CPU s |
|---:|---:|---:|---:|---:|---:|---:|
| 10% | 1.48 | 7.08 | 2.00 | 4.24 | 1.42 | 528 |
| 25% | 1.10 | 5.90 | 1.19 | 3.58 | 0.91 | 515 |
| 50% | 1.46 | 5.45 | 0.93 | 3.31 | 0.69 | 539 |

All head errors and scores are in mm. The nonlinear prediction shift
from the fitted centre fell from 5.13–6.04 mm to 1.00–1.55 mm RMS.
The intervals actually narrowed, but the shift decreased much more.
Median absolute field errors remained around 22% for horizontal K,
40% for Kz/Kx and 42% for storage.

![Forecast comparison](forecast.png)

### Choosing a stopping point

With only the original observations, three steps brought coverage closer
to the target at 224–233 CPU-seconds per density. This traded accuracy
for speed. Four steps gave 2.03, 1.41 and 1.36 mm RMSE at 278–292
CPU-seconds and still overcovered. The extra-observation width adjustment
described below gave the best 80% interval score among the RML options
tested at all three densities. It preserved the eight-step mean.

| Cells sampled | Laplace | 3 steps | 8 steps | 8 steps with partial scaling |
|---:|---:|---:|---:|---:|
| 10% | 54.1% | 92.4% | 99.0% | 84.4% |
| 25% | 50.2% | 88.6% | 99.8% | 88.6% |
| 50% | 49.6% | 82.3% | 99.5% | 87.1% |

The table reports empirical coverage for nominal 80% intervals.
Partial scaling multiplied widths by 0.52–0.54. Monthly coverage
still falls to 61–68% at its lowest, with recurring dips around
months 9–10 and 21. Treat the adjustment as exploratory and check
it on other truths before using it for risk estimates.
[Monthly comparison](options_monthly.csv)

![Coverage by forecast month](coverage.png)

## Experiment

This follows the [randomized Laplace experiment](../randomized/README.md).
It uses the same synthetic truth, spatially smoothed log controls and
nested masks at 10%, 25% and 50%. The 6,354 latent controls are horizontal
K, Kz/Kx and storage at each active cell. Each selected head contributes
a simulated observation in months 1, 3 and 6 with a 10 mm error scale.
The actual synthetic targets are noiseless. This distinction matters for
interpreting predictive coverage.

For each mask, take the single adjoint fit at the 200 CPU-second cutoff
and its rank-160 Laplace covariance square root B. Draw a latent prior
vector x with independent unit normal entries (seed 4200). The initial
parameters are z = centre + Bx, exactly the same construction as the
previous Laplace experiment. Add an independent Gaussian perturbation
with 10 mm standard deviation to each target (seed 4201). Minimize

    0.5 || (predicted heads(z) - perturbed targets) / 0.01 ||² + 0.5 || z - x ||²

Use L-BFGS-B in coordinates u with z = centre + Bu, starting at u = x.
Since B is symmetric, multiplying the adjoint gradient by B applies the
chain rule. Unresolved directions keep unit scaling, so optimization can
change all 6,354 variables. We applied no box constraint to u. All retained
latent z values passed the ±6 check. A central directional derivative at
the first 25% start agreed to relative error 5.04e-8 (seed 101, step 1e-4).

### Pilot and confirmation

* Members 0–11 ran twelve accepted steps. For each member compute the
  fraction of the total twelve-step objective reduction achieved at each
  checkpoint. After inspecting the first four trajectories, we chose the
  earliest of 1, 2, 4, 8 and 12 steps reaching a median fraction of at
  least 95% at **all** densities. Eight passed with 99.6%, 98.8% and
  97.2% respectively. This is an early stopping rule. The fits are
  approximate RML samples without a convergence claim.
* Members 12–43 then ran the chosen number of steps. Compare those
  32 members with their own initial Laplace vectors. The seeds are
  disjoint from the pilot by draw index. These are additional realizations
  from the same synthetic case, including starts from the previous
  100-draw benchmark. There is no independent geological truth.
* Re-evaluate each retained parameter field in native MODFLOW 6 for
  all 25 periods. Score the mean forecast and empirical 10th–90th
  percentiles across 38,124 active cell-months in months 7–24. No
  forecast heads enter the objective or the primary stopping rule.
  Lower RMSE and continuous ranked probability score (CRPS) are better.
  Coverage is pooled across correlated heads and times. See the monthly
  table for variability and the two 16-member subsets for sensitivity to
  ensemble size. The prior single fit provides a point reference only.

### Exploratory comparisons

The pilot suggested that eight steps might overcover, so we also
examined three and four accepted steps from the same trajectories.
These cost less and use the original observations. They were chosen
after inspecting pilot forecasts. They are separate from the primary
objective-based selection.

The optional width checks in `options.csv` require **additional** simulated
heads at the same locations in months 2, 4 and 5. These months precede
the forecast window, but they are unavailable in the original observation
set. For each density compute the absolute difference between truth
and ensemble mean, divided by the distance from the mean to the interval
endpoint on the same side. Use the pooled 80th percentile of those
ratios as a scale factor for deviations from the eight-step ensemble
mean. The partial variant takes the square root of the factor, halfway
back to unscaled on a logarithmic scale. We tried it after the full
correction undercovered on the pilot. These are empirical diagnostics,
without a coverage guarantee. No test-period residual is used to
calculate the factors. The 80% interval score is width plus ten times
the distance outside the interval, in mm. Lower is better.

### Cost and reproducibility

`fit_cpu` sums optimizer CPU-seconds for a given checkpoint, including
line searches. `forecast_cpu` records the separate full MF6 replays.
Step zero charges no RML optimizer work. The original centre and shared
SVD are additional sunk costs, about 200 and 143–145 CPU-seconds per
density. Checkpoints share the optimization path and costs must not be
summed across checkpoints. The experiment is not an equal-cost IES
comparison.

Follow the [Freyberg baseline instructions](../../README.md#reproduce)
through `python -m freyberg.baseline` in a fresh directory with one CPU
thread per process. Keep the archived fits and randomized SVD in the
repository. Run

```bash
set -e
python -m freyberg.rml 0 12
python -m freyberg.rml_score 0 12
python -m freyberg.rml_confirm
python -c 'from freyberg.rml_score import batch; batch(range(44), (3,4), "early")'
python -m freyberg.rml_report
python -m freyberg.rml_options
```

The original pilot ran independent members concurrently. The confirmation
script uses four processes. Use a new directory whenever changing any
settings because existing fits are reused. Outputs are in `rml_results/`.
Archive keys use `Laplace_{p}`, `RML_{p}`, `step3_{p}` and `step4_{p}`
for latent arrays in member order. Append `_mean` or `_bounds` for head
summaries in metres over all periods. Recreate RML parameter fields
with `Design.properties` as in the original benchmark.
