# ORC Hāwea groundwater model

This is a conversion of Otago Regional Council’s published [3d_v1d MODFLOW-NWT model](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/tree/1e76483203312c3666c8fc54b441df96a1f33a8d/optimisation/final_opt_models/3d_v1d) and an independent calibration experiment. The three-layer model covers the Hāwea aquifer and Maungawera Valley on a 100 m grid. It has 32,436 active cells, 419 stream reaches, 534 well records and 375 active lake connections. One steady period and 258 transient weeks make up 1,807 steps.

[MF6 inputs](hawea-mf6.zip) · [DarcyWarp model](model.dw) · [Reproduction and assumptions](METHODS.md) · [Original licence](ORC-LICENSE.txt)

Both inputs retain the published conductivity field. Run the simulation from `model/mfsim.nam` with MODFLOW 6.6.2 or use `python run_dw.py` for the CPU benchmark. The supplied DarcyWarp runner uses a converged MF6 steady solution to initialise Newton iteration.

## Which field should I use?

**Keep the published conductivity field as the reference.** The full adjoint update reduced error on the early monitoring records by 27% but increased error in both annual forecasts. Halving the change in log conductivity improved pooled RMSE by 11% relative to the DarcyWarp baseline. Almost all of that gain came from one well. The archived NWT simulation still had the lowest pooled RMSE. The [full](results/temporal/experimental.dw), [half](results/temporal/experimental_half.dw) and [survey](results/spatial/experimental.dw) updates are experimental DarcyWarp files.

The published NWT model already used this observation archive. Holding out data here tests the incremental benefit of a new field. Independent validation would require new observations. Neither calibration estimates a five-year trajectory jointly.

## Forecasts and calibration

All errors below are root mean square head errors in metres against field records. The baseline is the translated DarcyWarp model with the original K. Both experiments allowed a log K change in each active cell under a spatially correlated prior. Each fit took three robust Gauss–Newton updates with a discrete transient adjoint. The two fits started separately from the same model.

| Experiment | Head readings | Baseline | Full update |
| --- | ---: | ---: | ---: |
| Early monitoring records used for fitting | 28 | 0.365 | 0.267 |
| Later monitoring dates with weekly restarts | 50 | 0.428 | 0.382 |
| Survey and monitoring records used for fitting | 42 | 2.349 | 2.325 |
| Withheld survey locations | 12 | 3.050 | 3.048 |
| Four following weeks at monitoring wells | 20 | 0.509 | 0.380 |

**Time split.** The [monitoring fit](results/temporal/iterations.csv) used ten early windows at up to three wells. [Ten later windows](results/temporal/scores.csv) included two additional wells. Each window starts from the preceding simulated state of the original field. This limits how far a changed K can affect the next reading.

### Did the change last a year?

Each of the two 52-week forecasts starts from the corresponding baseline DarcyWarp state and advances 364 steps without further resets. Every column below is scored against the same weekly measurements. The archived NWT column is a reference from the original continuous simulation. [All annual scores](results/temporal/annual_scores.csv) include signed errors, individual wells and the effect of dropping any one well from scoring.

| Head RMSE in metres | Readings | Archived NWT | DW baseline | DW full | DW half |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Year 1](results/rollout.png), Jan 2018 to Jan 2019 | 260 | 0.347 | 0.449 | 0.455 | 0.391 |
| [Year 2](results/rollout_year2.png), Jan 2019 to Jan 2020 | 260 | 0.355 | 0.448 | 0.487 | 0.408 |
| Both years | 520 | 0.351 | 0.448 | 0.471 | 0.400 |
| G40/0366 alone | 104 | 0.171 | 0.517 | 0.540 | 0.204 |
| Other four wells | 416 | 0.383 | 0.429 | 0.453 | 0.435 |
| Two wells omitted from the time fit | 208 | 0.409 | 0.495 | 0.508 | 0.501 |

In [year 1](results/temporal/rollout_scores.csv), the full change overshot at G40/0366. Average signed error fell from +0.219 to +0.106 m. At G40/0366 it changed from +0.505 to −0.450 m. Despite the lower average bias, RMSE increased slightly in both groups of wells.

After seeing those errors, we tried [half the change in log K](results/temporal/rollout_half_scores.csv). This is the geometric mean of the original and fitted K in each cell. Year 1 RMSE fell by 13% relative to the DW baseline.

We then kept both fields fixed for [year 2](results/temporal/rollout_half_year2_scores.csv). The half update reduced overall RMSE by 9% but increased error at each of the other four wells. The results point to a local correction for the head shift at G40/0366 during conversion. Resolving that bias is a higher priority than further tuning this update. Some annual dates overlap the short-window analysis.

![Weekly observed heads compared with the original field and two updates](results/rollout.png)

### Did it transfer to different sites?

The source assigned a September 2011 survey to August 2019. We used each survey reading once as a proxy and excluded two dry locations. [The site fit](results/spatial/scores.csv) barely moved predictions at the twelve withheld survey locations. The forecast for the next four weeks improved, with only twenty readings. These outcomes give little evidence that conductivity away from monitored sites is well identified.

## What did the observations constrain?

The median reduction in marginal log K standard deviation was 0.102% for the monitoring fit and 0.056% for the survey fit. The strongest local reductions reached 12.5% and 7.0% respectively. The [monitoring](results/temporal/cell_k.csv.gz) and [survey](results/spatial/cell_k.csv.gz) tables contain all three layers. The maps below show the upper layer on identical scales.

![Upper layer conductivity changes, reductions in uncertainty and starting field](results/maps.png)

Four [empirical orthogonal functions](results/temporal/fitted_spectrum.csv) explained **93.3% of standardized head variance** across the 50 later monitoring records. The first alone accounted for 34.8%. These modes summarize how conductivity uncertainty affects several predictions together. The [survey experiment](results/spatial/fitted_spectrum.csv) needed nine modes to exceed 90%. All modes contribute to the prediction intervals.

![Shared variability of later predictions and cumulative EOF variance](results/eofs.png)

At the first later date, [40 posterior samples](results/temporal/paired_draws.csv) propagated through DarcyWarp gave [correlations of 0.963 to 0.971](results/temporal/draw_check.csv) with the matching linearized predictions across the five wells. The RMS differences ranged from 0.028 to 0.084 m. This check tests local linearization at one date.

The [nominal 80% intervals](results/temporal/predictions.csv) included 50 of 50 later readings and averaged 1.96 m wide. On average, the [assumed measurement error](results/temporal/variance_sources.csv) accounted for 91.2% of total predictive variance. The bands look conservative here. A [retrospective rescaling](results/temporal/rescaling.csv) using the first five later dates reduced mean interval width from 1.97 to 1.27 m on the next five dates. Both covered all 25 readings. Five dates per well give too little information to recommend a new error scale.

These are local, conditional uncertainties around the fitted field. They hold the starting state, recharge, storage, boundary forcing and numerical model fixed. Time dependence between records, uncertainty in these inputs and the transfer discrepancies below could materially change longer-term prediction errors.

![Later errors compared with nominal intervals](results/intervals.png)

## Numerical transfer

The two stages of the translation have different error scales. Both CPU runs completed all 1,807 time steps. The maximum absolute MF6 water budget discrepancy was 0.0105%. Full [step diagnostics](results/balance.csv) and [weekly comparisons](results/weekly.csv) are included.

| Head comparison at 259 saved states | Result |
| --- | ---: |
| NWT to MF6, 8,150,830 common wet cell values | 0.848 m RMSE |
| NWT to MF6, absolute difference at median and 95th percentile | 0.230 and 1.241 m |
| MF6 to DW, all active cell values | 0.000376 m RMSE |
| MF6 to DW, maximum absolute error | 0.00566 m |
| MF6 to DW, differences in wet or dry classification | 0 |

NWT and MF6 differed in wet or dry classification at about 23 cells per saved state on average. Those cell values are excluded from their head comparison. In [27 cells](results/large_differences.csv) their heads differed by over 20 m at least once, with a maximum of 30.58 m. Review these locations before local use.

Against [1,020 regular readings](results/head_scores.csv), NWT had 0.336 m RMSE and both translated models had 0.429 m RMSE. The largest shift in mean head occurred at G40/0366, where MF6 averaged 0.568 m above NWT. Across all 1,603 head targets, 32 dry records were excluded. The remaining 1,571 include repeated survey assignments. Their pooled error is less informative for the monitoring wells.

The original budget showed curtailed pumping at one well on six saved dates. Using the requested rates throughout produced a 223.47 m error in the cell below that well at period index 128. Tapering extraction over the bottom 5% of convertible well cells reduced that particular error to 1.17 m. All six [realised pumping rates](results/abstraction.csv) were within 5% of NWT. This taper approximates the archived behaviour.

[Horizontal face flows](results/upw_faces.csv) also show a remaining difference in how the two groundwater formulations weight saturated thickness. The imposed-stage stream conversion preserves exchange conductance. The [six river gain targets](results/river_targets.csv) were reserved for comparison and excluded from calibration. Some have large residuals in both models. For example, the third reach group at period 115 has a target of −49,939 m³/day against +1,303 in NWT and +143 in MF6 under the groundwater budget sign convention.

![Observed heads at five wells and the archived and translated models](results/monitoring.png)

## Adjoint and solver checks

The largest relative discrepancy from central differences was 0.106% over 14 directional checks. These covered [three early windows](results/temporal/derivatives_prior.csv), [three windows with fitted K](results/temporal/derivatives_fitted.csv) and [the five-week site experiment](results/spatial/derivatives_fitted.csv) at two perturbation sizes. A separate [active pumping reduction check](results/reducing_well_gradient.csv) gave a relative error of 2.63 × 10⁻⁸.

To make repeated CPU solves practical, the runner uses a sparse direct solve on the native DarcyWarp operator. A [single-step comparison](results/solver_check.csv) with the standard CPU iterative solve gave an RMSE of 4.54 × 10⁻⁸ m. The repository defaults are unchanged. The three exported fields reproduced the in-memory first-window heads exactly in [the time split](results/temporal/export_check.csv), [the half update](results/temporal/export_check_half.csv) and [the site split](results/spatial/export_check.csv).

## Data credit

© 2023 Otago Regional Council. The inputs and derived data are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include NWT to MF6 and DarcyWarp conversion, stream exchange representation, smoothing of pumping reductions near dry cells, new simulations and statistical analysis. No endorsement by the council or original developers is implied.
