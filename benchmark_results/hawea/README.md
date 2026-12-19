# ORC Hāwea groundwater model

This is a conversion of Otago Regional Council’s published [3d_v1d MODFLOW-NWT model](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/tree/1e76483203312c3666c8fc54b441df96a1f33a8d/optimisation/final_opt_models/3d_v1d) and a DarcyWarp adjoint calibration using the full published observation record. The three-layer model covers the Hāwea aquifer and Maungawera Valley on a 100 m grid. It has 32,436 active cells, 419 stream reaches, 534 well records and 375 active lake connections. One steady period and 258 transient weeks make up 1,807 steps.

[Native Rust run](RUST.md) · [MF6 inputs](hawea-mf6.zip) · [DarcyWarp model](model.dw) · [Conversion details](METHODS.md) · [Original licence](ORC-LICENSE.txt)

Both baseline inputs retain the published conductivity field. Run the simulation from `model/mfsim.nam` with MODFLOW 6.6.2 or use `python run_dw.py` for the CPU benchmark. The supplied DarcyWarp runner uses a converged MF6 steady solution to initialise Newton iteration.

## How much do the starting values matter?

[Uniform and random starting values](BLANK.md) · [Methods and reproduction](BLANK_METHODS.md) · [100 starting sets](results/blank/starts.csv) · [Screening results](results/blank/screen.csv)

The new comparison starts HK at 10 m/day, Sy at 0.10, Ss at 0.0001 per metre and recharge at 100% of the unscaled source. It restores the original 58 pilot locations and geological masks. Three of 100 random starts go through the same five-year adjoint fit. The [results](BLANK.md) distinguish the fit to the five calibration years from performance on 187 later readings.

## How much does the starting field change the pumping response?

[Paired uncertainty study](TWINS.md) · [Methods and reproduction](TWINS_METHODS.md) · [Pumping effects](results/twins/impacts.csv) · [Later levels](results/twins/scores.csv)

The same 24 random perturbations are applied to each of draws 14 and 34. Each member runs a five-year calibration and four later scenarios. The study separates the effect of the starting field from local parameter spread and changes in reconstructed inputs. It checks coverage against the 187 later readings and compares drawdown and stream depletion for a 20% increase in requested pumping.

The [adaptive continuation](ADAPTIVE.md) extends those fits with member-specific adjoints and step limits. It includes the first verified trials and the workflow for a full matched comparison.

## Later groundwater levels and abstraction impacts

[Full assessment](ASSESSMENT.md) · [Methods and reproduction](ASSESSMENT_METHODS.md) · [Study report](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/blob/1e76483203312c3666c8fc54b441df96a1f33a8d/Final_report.pdf) · [Peer review](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/blob/1e76483203312c3666c8fc54b441df96a1f33a8d/Peer%20Review_Hawea%20GW%20Models_Final.pdf)

The assessment uses the original five-year calibration and 289 later readings from five bores. For the first 52 weeks, the source files support reconstruction of all input groups. The 187 measurements in those weeks form the primary check. The later weeks require varying amounts of historical substitution.

**The adjoint hybrid gave the best calibration fit at equal numbers of nonlinear calibration runs. The global ensemble smoother predicted later heads most accurately.** Across the first 52 weeks, RMSE was 0.395 m for the global smoother, 0.475 m for the 24-member hybrid and 0.504 m for the localised smoother. [Timing and fit](ASSESSMENT.md#calibration-and-prediction) distinguish the shared adjoint setup from the trajectories used to update each ensemble.

The [128-member assessment](ASSESSMENT.md) includes parameter and forcing uncertainty, correlated errors, moraine sensitivity, pumping changes and recovery. Its reconstructed-input results supersede the repeated-year scenario below for comparison with later measurements.

## Joint five-year calibration

[Joint DarcyWarp model](results/joint/fitted.dw) · [Joint MF6 model](results/joint/fitted-mf6.zip) · [Calibration method and checks](JOINT.md) · [Hybrid uncertainty and pumping impacts](HYBRID.md)

The joint fit uses all five years of ORC observations. It adjusts conductivity, six riverbed conductances, recharge, specific yield, specific storage and net positive well inflow. Preferred homogeneity favours similar K across 61,956 horizontal neighbours while allowing sharp contrasts at inferred interfaces.

| Measure | K only | Joint |
| --- | ---: | ---: |
| Weighted data objective φ | 19.079 | **18.639** |
| Regular monitoring RMSE (m) | 0.300 | **0.292** |
| RMS neighbour difference in natural log K | 0.2074 | **0.2027** |
| River contribution to φ | 0.655 | 0.665 |

The gain in the overall fit comes from heads. The six river measurements fit slightly worse. Recharge stays at its published lower bound of 0.50 and net positive well inflow at its upper bound of 1.20. An independent MF6 run reproduces the DW heads to 0.223 mm RMS over 259 saved states. Run the joint export with `python run_dw.py --joint`.

![Five-site head errors and riverbed conductance changes](results/joint/joint_fit.png)

### Earlier 16-member test with repeated inputs

The nonlinear correction improved the fit in all 16 pairs. With the last forcing year repeated, the nominal 80% observation intervals captured only **159 of 289 later weekly heads (55%)**. Varying the historical forcing year gave 236 of 289 (82%). The same count occurs with fitted parameters held fixed. The four-year scenario was added after inspecting the initial forecast and uses historical stresses in place of actual later inputs.

A 20% increase in requested abstraction over 86 weeks reduced mean net discharge to streams by **896 m³/day** in the repeated-year scenario. The largest median drawdown among the five monitoring sites was 43 mm at G40/0367. The [paired results and limitations](HYBRID.md#pumping-and-stream-depletion) include budget changes, finer-step checks and uncertainty intervals.

## Five-year conductivity-only calibration

**All 258 weeks enter one fit.** The [observation ledger](results/continuous/observations.csv) matches the names, values, groups and weights in ORC’s PEST file. Of 1,872 records, 1,568 head targets and six river exchanges carry positive weights. The other 35 heads and 263 seasonal summaries retain their original zero weights. There are no withheld dates or sites.

[Download the fitted DW model](results/continuous/fitted.dw) · [Results by group, well and year](results/continuous/scores.csv) · [Trial steps](results/continuous/trials.csv) · [Method and reproduction](CONTINUOUS.md)

| Measure | Archived NWT | DW before fit | DW fitted |
| --- | ---: | ---: | ---: |
| PEST data objective (φ) | 20.373 | 25.166 | 19.079 |
| Regular monitoring heads, 1,020 readings, RMSE (m) | 0.336 | 0.429 | 0.300 |
| Regular monitoring heads, mean simulated minus measured (m) | -0.017 | 0.169 | 0.003 |
| All 1,568 positive-weight heads, RMSE (m) | 4.537 | 4.534 | 4.533 |
| River contribution to φ, six targets | 0.667 | 0.816 | 0.655 |

**The data objective fell 24.2% from the converted baseline.** It is the sum of squared weighted residuals, excluding the separate prior penalty of 0.083. Regular monitoring heads account for 94% of the reduction. G40/0366 alone accounts for 76%, with RMSE falling from 0.521 to 0.139 m. Monitoring RMSE improved at all five wells and in every July-to-June year compared with the DW baseline.

DW accepted two updates. The first reduced φ to 19.259 and the second to 19.079. The second also reduced the prior penalty from 0.122 to 0.083.

These scores measure **in-sample fit**. DW starts from the published conductivity field and adjusts conductivity in 32,436 active cells using 19 spatial patterns selected by the transient adjoint. Other model properties are fixed. ORC’s control file lists 135 parameters. The two calibrations share an observation record and use different parameterisations and optimisers. A lower score here does not demonstrate a better forecast.

![Modelled and observed heads over the full calibration record](results/continuous/hydrographs.png)

### Where the remaining error sits

The same 32 records are dry in all three runs. The published rule assigns each the bottom of the model column minus 5 m. These records contribute **9.53**, or 49.9% of fitted φ. The prediction stays constant while a cell remains dry. Across all positive-weight head records, unweighted RMSE changed by less than 1 mm. The chart counts each record once, separating dry records from the survey and other head groups.

The six river exchanges have a smaller weighted contribution after fitting, but their unweighted RMSE rose from 26,906 to 27,552 m³/day. At period 115 the third reach group has a target of −49,939 m³/day. The fitted simulation gives +2,292 m³/day, still in the opposite direction.

![Contributions to the PEST objective by observation group](results/continuous/contributions.png)

### What the data constrain

The median cell’s log K standard deviation fell by **0.79%**. At the 95th percentile the reduction was 21.4%. Most cells remain close to their prior uncertainty. The first 8 [empirical orthogonal functions](results/continuous/regular_spectrum.csv) explain 93.4% of the standardised monitoring-head variance represented by the 19 directions. Cell uncertainties retain prior variance outside those directions. The reported head uncertainty propagates only those directions and omits structural and forcing errors.

![Spatial changes in log conductivity and standard deviation](results/continuous/conductivity.png)

[Cell values and marginal uncertainties](results/continuous/cell_k.csv.gz) · [Variance by well and EOF](results/continuous/site_modes.png) · [EOF loadings](results/continuous/regular_modes.csv) · [Local sensitivity data](results/continuous/local.npz)

### Numerical checks

The [full-history directional derivative](results/continuous/direction.csv) agreed with central differences to a relative error of 5.4 × 10⁻⁶. The exported DW model passed [native balance and stream checks](results/continuous/balance.csv) for all 1,807 steps using fitted states as Newton guesses. A [separate run](results/continuous/start.csv) from the supplied steady seed through the first week had a maximum active head difference of 0.047 mm.

[Earlier split-window experiments](SPLIT_WINDOWS.md) are separate diagnostics. Their holdouts were introduced for those tests and play no role in this calibration.

## Conversion checks before calibration

The two stages of the translation have different error scales. Both CPU runs completed all 1,807 time steps. The maximum absolute MF6 water budget discrepancy was 0.0105%. Full [step diagnostics](results/balance.csv) and [weekly comparisons](results/weekly.csv) are included.

| Head comparison at 259 saved states | Result |
| --- | ---: |
| NWT to MF6, 8,150,830 common wet cell values | 0.848 m RMSE |
| NWT to MF6, absolute difference at median and 95th percentile | 0.230 and 1.241 m |
| MF6 to DW, all active cell values | 0.000376 m RMSE |
| MF6 to DW, maximum absolute error | 0.00566 m |
| MF6 to DW, differences in wet or dry classification | 0 |

NWT and MF6 differed in wet or dry classification at about 23 cells per saved state on average. Those cell values are excluded from their head comparison. In [27 cells](results/large_differences.csv) their heads differed by over 20 m at least once, with a maximum of 30.58 m. Review these locations before local use.

Against [1,020 regular readings](results/head_scores.csv), NWT had 0.336 m RMSE and both translated models had 0.429 m RMSE. The largest shift in mean head occurred at G40/0366, where MF6 averaged 0.568 m above NWT. The numerical transfer check excluded 32 dry records from the 1,603 head targets. The 1,571 remaining targets include repeated survey assignments. All 32 dry records contribute to the calibration objective above.

The original budget showed curtailed pumping at one well on six saved dates. Using the requested rates throughout produced a 223.47 m error in the cell below that well at period index 128. Tapering extraction over the bottom 5% of convertible well cells reduced that particular error to 1.17 m. All six [realised pumping rates](results/abstraction.csv) were within 5% of NWT. This taper approximates the archived behaviour.

[Horizontal face flows](results/upw_faces.csv) also show a remaining difference in how the two groundwater formulations weight saturated thickness. The imposed-stage stream conversion preserves exchange conductance. The full calibration includes the [six river gain targets](results/river_targets.csv) with their PEST weights. Some have large residuals in both models. For example, the third reach group at period 115 has a target of −49,939 m³/day against +1,303 in NWT and +143 in MF6 under the groundwater budget sign convention.

## Data credit

© 2023 Otago Regional Council. The inputs and derived data are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include NWT to MF6 and DarcyWarp conversion, stream exchange representation, smoothing of pumping reductions near dry cells, new simulations and statistical analysis. No endorsement by the council or original developers is implied.
