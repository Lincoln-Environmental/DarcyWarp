# Full adjoint workflow versus localized PEST++ IES

[Follow-up at 2% and 3% sampling](../sparse/README.md)

[Primary scores](scores.csv) · [Cost sensitivity](matched.csv) ·
[Training-selected IES](best.csv) ·
[IES progress](ies_history.csv) · [Optional scaling](adjusted.csv) ·
[Distance groups](spatial.csv) · [Monthly results](monthly.csv) · [Final fields](fits.npz) · [Earlier RML checkpoints](matched.npz)

## Results

The adjoint workflow gave the lowest forecast error, continuous ranked
probability score (CRPS) and interval score at every density. IES100
came closest to the desired 80% coverage each time. The adjoint
intervals were conservative for this truth, covering over 99% of
future heads. IES32 was consistently overconfident.

| Sample | Method | Calibration CPU s | Forecast RMSE mm | CRPS mm | 80% coverage | Width mm |
|---:|:---|---:|---:|---:|---:|---:|
|10%|RML|871|2.00|1.42|99.0%|11.09|
|10%|IES100|760|3.69|2.06|91.5%|12.36|
|10%|IES32|388|11.37|7.08|34.0%|10.59|
|25%|RML|860|1.19|0.91|99.8%|7.60|
|25%|IES100|760|3.13|1.72|83.4%|8.61|
|25%|IES32|568|10.04|6.27|29.3%|7.19|
|50%|RML|881|0.93|0.69|99.5%|5.64|
|50%|IES100|772|3.19|1.71|73.2%|6.48|
|50%|IES32|576|10.00|6.71|19.9%|4.88|

![Unscaled forecast performance and calibration cost](comparison.png)

At 10%, matching actual calibration costs gives 2.03 mm after six RML
steps (758 CPU s) versus 3.69 mm after four IES100 updates (760 CPU s).
The earlier affordable adjoint checkpoints also had lower RMSE and
CRPS in the other five comparisons. Selecting by training objective
left IES100 unchanged and gave IES32 9.53–11.27 mm across densities.
With three additional dates for spread adjustment, 10% coverage of
the grid gave 84.4% interval coverage for RML, 80.8% for IES100 and
47.9% for IES32.

Accurate heads can coexist with substantial parameter error. At 10%,
median absolute percentage errors for horizontal conductivity and
specific storage were 21.9% and 41.6% for RML versus 20.3% and 28.0%
for IES100. Head forecasts alone cannot establish parameter recovery.

## How sparse is the 10% case?

The 212 sampled cells give 636 heads over three dates. They span 195
of 706 active map locations (28%), with 74, 68 and 70 cells sampled
in successive layers. Even the most distant cell is only 707 m
horizontally from a sampled cell when including samples in other
layers. The distance table groups future predictions by proximity
on the 250 m grid. Vertical separation and hydraulic connectivity
can make horizontal distance a poor guide to how informative a head is.

At the 212 sampled cells, future RMSE was 1.86 mm for RML and 2.62 mm
for IES100. At the 444 cells more than 250 m horizontally from any
sample, these errors rose to 2.15 and 4.73 mm respectively.

This is the sparsest full-workflow case here. It is a favourable
interpolation test. The prior centre also preserves the true spatial
patterns with multiplicative biases. A regional field network may
have clusters, unsampled aquifers, observation errors and uncertain
stresses. A field comparison would benefit from matching the actual
monitoring footprint and withholding whole areas.

## What was compared

Use the modified [transient Freyberg model](../../README.md), one synthetic
truth and the nested masks at 10%, 25% and 50% sampling. The 6,354
latent parameters describe horizontal conductivity, vertical anisotropy
and storage across all 2,118 active cells. Both methods calibrate through
month 6 with the same CPU DarcyWarp forward solver, 10 mm error scale
and the same grid heads at months 1, 3 and 6. The nominal targets are
noiseless. All primary predictions use the original observation set.

* **RML** combines one randomized-start adjoint fit (about 200 CPU-seconds),
  a randomized Gauss–Newton calculation retaining 160 directions, and
  [eight preconditioned randomized maximum likelihood steps](../rml/README.md)
  for each of 32 draws. We reused the archived calibration stages,
  charged their measured CPU time in full, and ran every final field
  through native MODFLOW 6 again. We verified the mean and interval
  endpoints against the saved ensemble. The initial fit was time-limited
  and the randomized fits were stopped early.
* **IES32** pairs the same 32 prior vectors and perturbations as RML,
  using draw indices 12–43 from seeds 4200 and 4201. IES begins at the
  prior vectors. RML contracts them around the single fitted model using
  the approximate posterior covariance. This difference is part of the
  algorithm being tested. We check the prior transformation against the
  archived Laplace starts.
* **IES100** uses the earlier 100-member IES design (seeds 1001 and
  1002). Its first-update parameter and observation CSVs reproduced
  the earlier DarcyWarp experiment byte for byte. This is a second
  practical configuration, with a different random sample. It cannot
  isolate the effect of ensemble size alone.
* Both IES sizes use the same [spatial localization](../../localized/README.md),
  32 groups of latent parameters on 5 × 5 horizontal tiles and a
  Gaspari–Cohn taper out to 2.5 km. We check the actual PEST++ matrix,
  groups, exported prior, target order and target perturbations.
  All six IES trials were run afresh under the larger budgets.

## Budgets and scoring

Each IES run gets its own cap equal to the MAP, randomized decomposition
and 32-member RML cost at that sampling density. Include all three
components once, including the adjoint derivative probes used for the
sketch. The 100-member initial predictions are cached across densities
and charged at their original measured DW solve cost each time. The
32-member runs solve their initial ensembles directly. IES timing also
counts the persistent driver, PEST++ calculations and file handling.
Independent jobs shared four CPU cores. Timings are summed user and
system CPU-seconds, not wall-clock runtimes.

Stop IES at normal PEST++ termination or when the largest batch so far
would no longer fit. Check CPU consumption before each model request
and retain the last completed checkpoint within budget. The scores
distinguish retained work (`cpu`), actual work (`spent`), final
native replays (`forecast_cpu`) and their sum (`total_cpu`).
All methods exclude installation, setup, exploratory development runs,
pilot tuning, independent derivative checks and postprocessing.
The common cap applies to calibration and ensemble construction,
not the independent forecasts. A 100-member forecast needs more solves
than a 32-member one. No forecast is used to select the stopping point.

For a second comparison, subtract the cost of the MAP and decomposition
from the **actual retained IES cost**, then take the last RML step all
32 members could afford together. This uses the measured cumulative
cost of the same trajectories. Step zero denotes an unrefined Laplace
ensemble. If IES stops before the shared setup cost, there is no affordable
checkpoint. The sensitivity table lists RML scores in the unprefixed
columns and the comparator in the IES columns.

As a stopping sensitivity, select the IES checkpoint with the lowest
ensemble mean measurement objective in `case.phi.meas.csv` among
retained iterations. Replay this checkpoint in MF6. Selection uses
only calibration data and leaves the primary stopping rule unchanged.

Independent scoring uses native MF6 for 25 periods, with 38,124
withheld heads across months 7–24. Lower RMSE, CRPS and interval score
are better. The central 80% interval uses empirical 10th and 90th
percentiles. The interval score adds ten times the distance of a missed
head to the interval width. Fair CRPS uses distinct pairs to assess
sensitivity to ensemble size, with approximate independence for IES.
The RML replay error compares mean heads to the archive. IES replay
error compares fitted native heads to the DW calibration CSV, so it
includes solver differences and rounding.

For a separate sensitivity check, give all methods the same additional
simulated heads at months 2, 4 and 5 at their respective sampled cells.
Apply the [partial scaling rule](../rml/README.md#exploratory-comparisons)
to each ensemble. The rule was developed on this synthetic case and
the resulting intervals need independent validation. These heads
do not affect the primary results. Reported coverage is descriptive
for one correlated synthetic field and time series.

## Reproduction

Follow the [baseline setup](../../README.md#reproduce) through
`python -m freyberg.baseline` in a fresh Linux directory. The repository
contains the adjoint, SVD and RML archives. To regenerate those stages
from scratch see the [single fit](../README.md), [randomized derivative
calculation](../randomized/README.md) and [RML](../rml/README.md)
instructions. Timed checkpoints can differ on other machines.

```bash
set -e
python -m freyberg.dw_ies prime
for p in 10 25 50; do
    python -m freyberg.workflow_score 0 "$p"
    for n in 32 100; do
        python -m freyberg.workflow "$n" "$p"
        python -m freyberg.workflow_score "$n" "$p"
        python -m freyberg.workflow_best "$n" "$p"
        python -m freyberg.workflow_match "$p" "$n" "${RML_RUN_DIR:-}"
    done
done
python -m freyberg.workflow_report
```

If the affordable step differs from all archived steps, set `RML_RUN_DIR` to the folder containing the original per-member
`fit_*.npz` trajectories, needed to replay intermediate steps beyond
the published early and final fields. The primary run does not require
that folder. The saved sensitivity archive contains the actual selected
fields for replay. Output files go to `comparison_results/`.
The primary archive stores latent vectors under keys such as `IES100_25`
or `RML_25`. Append `_mean` or `_bounds` for the forecast summaries
in metres over all periods.
