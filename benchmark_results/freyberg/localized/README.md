# Spatial localization in Freyberg IES

[Forecast and parameter scores](scores.csv) · [CPU and replay checks](budgets.csv) · [Update history](ies_history.csv) · [Localized latent parameters](ensembles.npz)

## Forecast results

At 5–100% sampling the localized ensemble reduced forecast RMSE by
49–56% compared with global IES at the same update counts. It also
had lower forecast RMSE and CRPS than the archived adjoint at those
densities. At 1% the adjoint performed best.

![Forecast accuracy and uncertainty](forecast.png)

| Cells sampled | Global RMSE (mm) | Local RMSE (mm) | Global 80% coverage | Local 80% coverage | Local CPU s |
|---:|---:|---:|---:|---:|---:|
| 1% | 30.72 | 30.49 | 63.46% | 59.77% | 194.35 |
| 5% | 9.92 | 4.84 | 49.32% | 94.07% | 170.25 |
| 10% | 8.28 | 3.88 | 38.93% | 90.88% | 182.90 |
| 25% | 6.47 | 3.29 | 30.51% | 83.32% | 188.20 |
| 50% | 6.38 | 3.10 | 23.09% | 76.48% | 197.93 |
| 100% | 6.57 | 2.88 | 16.75% | 61.28% | 183.39 |

Both methods completed five updates at 5–50% and four at 100%.
At 1%, the localized fit completed six updates and global IES five.
The [fifth localized update](equal_updates.csv) gave 31.36 mm RMSE
and 54.62% coverage. At this sparse density a tile can have only
two observation cells. The small RMSE advantage in the table disappears
at equal update counts. All six pairs had identical starting ensembles,
target perturbations and initial simulated head CSVs.

Intervals came closest to nominal coverage at 25–50%. At 100% the
average interval widened from 2.64 to 4.81 mm but still missed nearly
four in ten future heads. Accurate heads also left substantial parameter
errors. At full sampling the localized median absolute errors in horizontal
K, Kz/Kx and storage were 22.2%, 39.9% and 30.1%.

PEST++ flagged prior-data conflicts in both runs, including 583 of
6,354 heads at full sampling. All observations were retained. Independent
replay RMSE against the PEST++ CSVs stayed below 0.037 mm. Eight
differences at 25% exceeded 0.2 mm, with a maximum of 0.212 mm.
For the worst member at each density, the seven-period and full simulations
gave identical calibration heads using the same exported parameters.

## Experiment

This is a follow-up to the [matched 100-member benchmark](../matched/README.md).
It uses the same modified Freyberg MF6 model, 6,354 cellwise controls,
seeded prior draws and head perturbations, nested sampling locations,
10 mm observation error and observation months 1, 3 and 6.
We selected one geometry before scoring any forecasts.

* Split the 40 × 20 horizontal grid into 32 tiles of 5 × 5 cells.
  Each group includes the latent controls for horizontal conductivity,
  vertical anisotropy and storage across all active layers in that tile.
  Values remain adjustable individually. The original within-layer
  smoothing still crosses tile boundaries.
* Use PEST++ 5.2.16 local analysis by parameter group. Each column
  of the binary localization matrix gives a Gaspari–Cohn taper based
  on horizontal distance from the tile centre to the observation cell.
  The coefficient is 1 at the centre, 5/24 at 1,250 m and 0 from
  2,500 m (10 grid cells) outward. Use the same taper for all three
  layers and observation months. This allows vertical coupling and
  reduces the influence of distant observations. The grouped analysis
  approximates cell-centred localization and may introduce tile effects.
* Use the previous 200 CPU-second calibration cap and 100-iteration
  ceiling, stopping at a complete ensemble. Time includes the IES
  updates and seven-period MF6 runs. Setup and post-fit validation
  are excluded. Calibration cost varies in increments of 100 solves.
  Compare against the archived global IES and eight adjoint fits.
* Verify the exported matrix, parameter groups, prior, noise and initial
  mean objective. Evaluate each final member over all 25 periods in
  native MF6 and repeat the [calibration replay check](../matched/README.md#calibration-replay-check).
  Score the 38,124 withheld cell-months in months 7–24. Coverage is the
  fraction of true heads within the empirical 10th–90th percentiles.
  Lower RMSE and CRPS are better. Coverage should be near 80%.
  A single synthetic truth and nested sampling design limit generalization.

## Reproduce

In a fresh Linux directory follow the [original setup](../README.md#reproduce)
through `python -m freyberg.baseline`. Use the same single-thread settings
and Linux timing environment as the [matched run](../matched/README.md#reproduce-on-linux).

```bash
set -e
for p in 100 50 25 10 5 1; do
    python -m freyberg.localizer "$p"
    python -m freyberg.validation "$p" ies
done
python -m freyberg.local_report
# Optional equal-update check if the 1% run completed at least five updates
python -m freyberg.control 1 5
cp control1.csv localized_results/equal_updates.csv
```

The archived run overlapped independent densities. Hardware and load
can change the number of updates within budget. Summaries are written
to `localized_results/`. The archive stores the localized latent vectors
as `ies{percent}`, one row per member in the original parameter order.
