# Joint adjoint calibration of the Hāwea aquifer

[DarcyWarp model](results/joint/fitted.dw) · [MODFLOW 6 inputs](results/joint/fitted-mf6.zip) · [All observations](results/joint/observations.csv) · [Parameter values](results/joint/parameters.csv) · [Hybrid uncertainty](HYBRID.md)

The joint fit adjusts hydraulic conductivity (K), riverbed conductance, recharge, specific yield, specific storage and net inflow. It starts from the [conductivity-only fit](CONTINUOUS.md). **The largest improvements in regular heads are at G40/0367 and G40/0415. The fit to the six river measurements gets slightly worse.** These observations alone give limited support for the resulting reach conductances.

## Five years in a single fit

We kept the [ORC PEST observation definitions and weights](CONTINUOUS.md#observation-ledger). All 258 weeks enter. The 1,872 rows include 1,568 positive-weight heads, six positive-weight river exchanges and 298 zero-weight records. Predictions use the fifth of the seven unequal time steps in each week. The steady solve and all 1,806 transient steps are recomputed for the changed field. There are no restarts from observed heads. The [later head check](HYBRID.md) is separate.

| Measure | Archived NWT | DW baseline | DW K only | DW joint |
| --- | ---: | ---: | ---: | ---: |
| PEST data objective φ | 20.373 | 25.166 | 19.079 | **18.639** |
| RMSE of 1,020 regular heads (m) | 0.336 | 0.429 | 0.300 | **0.292** |
| Mean regular head error (m) | −0.017 | 0.169 | 0.003 | −0.002 |
| RMSE of all positive-weight heads (m) | 4.537 | 4.534 | 4.533 | 4.533 |
| River contribution to φ | 0.667 | 0.816 | 0.655 | 0.665 |
| River RMSE (m³/day) | 27,110 | 26,906 | 27,552 | 28,148 |

![Head error by monitoring well and fitted conductance changes](results/joint/joint_fit.png)

Three out of five monitoring wells improve over K only. G40/0041 worsens from 0.306 to 0.323 m RMSE and G40/0416 from 0.316 to 0.321 m. The 32 dry records still receive the published fallback value, the bottom of the column minus 5 m. They contribute 9.529 to φ, or 51.1% of the total, with zero local sensitivity while dry. At period 115 the third Hāwea reach target has the opposite sign to the simulated exchange, −49,939 against +1,903 m³/day into the aquifer. [Scores by site, group and year](results/joint/scores.csv) and the [full ledger](results/joint/observations.csv) retain these misses.

## What can change

The six groups follow the original [river locations and parameter labels](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/blob/1e76483203312c3666c8fc54b441df96a1f33a8d/model_build/processed_input_data/river_loc_data.csv). Positions in the table are zero-based, inclusive. Conductance is in m²/day per reach. The converted SFR model scales bed hydraulic conductivity at fixed bed thickness, width and length. The direct derivative accounts for routed supply limits. Positive exchange means water enters the aquifer.

| Parameter | Positions or definition | Published reference | Joint | Allowed range | Prior log SD |
| --- | --- | ---: | ---: | ---: | ---: |
| Hāwea 1 | 0–43 | 798.54 | 827.98 | 100–10,000 | 0.50 |
| Hāwea 2 | 44–74 | 1,259.91 | 1,654.07 | 100–10,000 | 0.50 |
| Hāwea 3 | 75–153 | 3,804.09 | 3,411.12 | 100–10,000 | 0.50 |
| Clutha | 154–372 | 1,087.94 | 1,349.47 | 100–10,000 | 0.50 |
| Grandview | 373–403 | 50 | 50 | 50–5,000 | 0.50 |
| John | 404–418 | 50 | 50 | 50–5,000 | 0.50 |
| Recharge | Original multiplier | 0.50 | 0.50 | 0.50–1.20 | 0.25 |
| Specific yield | Factor on yield odds | 1 | 1.1153 | 0.30–3.00 | 0.35 |
| Specific storage | Factor on Ss | 1 | 1.0175 | 0.30–3.00 | 0.35 |
| Net positive wells | Combined multiplier | 1.20 | 1.20 | 0.80–1.20 | 0.12 |

- The river measurements sample positions 0–43, 44–74 and 75–136 on two dates. The third measured group covers only part of the third parameter group. The other rivers have no direct gain measurements in this ledger.
- The published model already includes the recharge and inflow multipliers. Each updated array uses the fitted value divided by its reference. For example, keeping recharge at 0.50 leaves the archive's recharge unchanged.
- The source combines fluxes in its WEL records. One factor applies to positive net records as a proxy for hillside inflows and water races. Separate gross sources cannot be recovered from those values. Pumping requests and their near-dry taper stay fixed during calibration. Lake boundary properties, stage, stream inflow, geometry and active cells stay fixed.
- The specific yield factor scales the odds Sy / (0.60 − Sy) in the convertible layer. A factor of 1.1153 means the odds rise by 11.53%. The change in Sy depends on its original value. The 0.60 ceiling, the two storage factor ranges and all prior spreads are modelling choices. The [original control file](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/blob/1e76483203312c3666c8fc54b441df96a1f33a8d/optimisation/optimisation_results/3d_v1d/opt.pst) supplies the conductance, recharge and inflow bounds.

## Preferred homogeneity

The [cell table](results/joint/cells.csv.gz) holds original and fitted K, Sy and Ss for every active cell. The isotropic K field uses the same combination of cell, 500 m and layer-wide Gaussian changes as the [earlier inversion](CONTINUOUS.md#inversion). Let B map its 33,942 unit-variance controls u to changes in natural log K. Let x be the ten standardised log parameters in the table. D takes the difference across each selected pair of neighbours.

```text
log K = log K_ORC + B u
φ     = Σ [weight × (simulated − measured)]²
loss  = φ + s² [ ||u||² + ||D log K / 3||² + ||x||² ]
s     = 0.11898681259
```

The scale s comes from the original PEST weights and observation standard deviations. The preference term penalises differences in **actual log K** across 61,956 horizontal neighbour pairs. It skips vertical connections and original contrasts of a factor of two or greater. That threshold is a proxy for geological contacts. It preserves sharp interfaces while allowing either side to change independently.

The divisor 3 gives each edge a weak penalty because there are many edges. At that strength the prior centre alone moves by a median 0.065 log units. With divisor 0.6 it moves by 0.751. The [sensitivity calculation](results/joint/preference.csv) holds the K-only tangent and search space fixed. Switching from no preference to the selected strength reduces the proposed RMS neighbour contrast from 0.2105 to 0.2027 while increasing projected φ from 18.466 to 18.599. Every setting reaches the recharge floor. Only the selected joint proposal was propagated through the full nonlinear trajectory in this comparison.

The **realised** contrast falls 2.3% from 0.2074 at K only to 0.2027 at the joint fit. Re-evaluating both under the same criterion gives a total loss of 23.353 and 22.986 respectively. See the [penalty breakdown](results/joint/objective.csv).

![Upper-layer conductivity, its change from the archive and local uncertainty reduction](results/joint/joint_maps.png)

## How the optimiser works

1. [Reverse the full history](joint_adjoint.py) at the K-only solution for 29 observation patterns. They span the weighted residual, site and group contrasts, river rows and annual sine and cosine terms for the five regular monitors. K sensitivities propagate through storage back to the steady solve.
2. [Form the joint prior](joint_prior.py). With M = D B / 3, the control precision is Q = I + MᵀM. Solve for the shifted prior centre and apply Q⁻¹ to the projected K gradients. Include the prior centre and earlier solution and orthogonalise in the Q metric. Every active K can move within 31 patterns. The 32,436 cell values are not independently identified.
3. [Propagate the tangent equations](joint_physics.py) for these patterns and ten regional controls, including direct river flux effects. The reduced Jacobian has 1,609 rows and 41 columns. The 263 additional seasonal means have zero weights and are reconstructed for the ledger.
4. [Solve bounded regularised least squares](joint_fit.py) and recompute the whole nonlinear model. The first step reduced the common objective. At the new field the recomputed tangent predicted only a 0.215% further reduction in the loss after dropping the constant from completing the square. That met the 1% stopping criterion. This is a local solution within a restricted search space.

## Recharge and identifiability

![Local recharge trade-off and parameter uncertainty reduction](results/joint/recharge.png)

[Profiling recharge](results/joint/recharge_profile.csv) from 0.50 to 0.55 increases the linearised regularised loss by 1.147 with other parameters fixed, or 0.166 when they can adjust within their bounds. Each comparison starts at its own 0.50 solution. The result is conditional on the ranges, priors and observation error assumptions. A fitted limit alone gives no estimate of a parameter's precision. The [bounded Gaussian and hybrid results](HYBRID.md) address this distinction.

## Numerical checks

- The [full-history transpose check](results/joint/checks.csv) has relative error 1.97 × 10⁻¹³. The [70 centred differences](results/joint/fd.csv) cover the ten new controls at seven steps. The largest relative equation error is 2.84 × 10⁻⁸. The combined [first-week directional test](results/joint/carry.csv) reaches 2.06 × 10⁻⁶ in heads and 2.55 × 10⁻⁸ in stream exchange.
- The exporter [checks all 259 forcing periods](joint_export.py). Native DW replay uses the trial heads as Newton guesses and the previous native head for storage. Across [all 1,807 steps](results/joint/balance.csv), maximum relative cell imbalance is 1.63 × 10⁻⁷. The [water budget](results/joint/budget.csv) records rates in m³/day and actual step durations.
- Unmodified MODFLOW 6.6.2 ran the exported archive to normal termination. Its [259 saved states](results/joint/mf6_checks.csv) differ from DW by 0.223 mm RMS across all active heads. Maximum absolute difference is 22.6 mm with zero wet/dry disagreements. The largest individual reach difference is 0.430 m³/day and maximum absolute MF6 budget discrepancy is 0.00914%. The [MF6 data objective](results/joint/mf6_targets.csv) is 18.63871 compared with 18.63887 for DW. MF6 warns that the inherited SFR UNIT_CONVERSION keyword is deprecated.

## Reproduction

Follow the [Python setup](METHODS.md#get-started) from this directory. The checks run against the saved results in a clean checkout. The two model commands run the joint exports independently.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python check_joint.py
python run_dw.py --joint
python -m zipfile -e results/joint/fitted-mf6.zip dw_output/independent
(cd dw_output/independent/model && mf6)
```

For a full rerun use a working copy with several GB free. Keep the supplied K-only results. The runner rebuilds the previous states from those coefficients if the full history is absent. It writes to `cache/joint/` and `results/joint/`. A rerun reuses completed member files. Start in a fresh working copy after changing the physics, data, prior or random seed. The optional compiler step enables the faster [fixed-grid CPU solver](CONTINUOUS.md#commands). Without it leave HAWEA_FRONT unset for SuperLU.

```bash
g++ -std=c++17 -O3 -fPIC -shared front.cpp -o front.so
export HAWEA_FRONT=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python joint.py all --workers 4
```

The stages can also run separately as `python joint.py calibrate`, `python joint.py mf6` and `python joint.py ensemble --workers 4`, followed by `python joint_figures.py` and `python check_joint.py`. The reported run overlapped independent CPU jobs and reused the earlier K-only states.

Adapted from © 2023 Otago Regional Council under [CC BY 4.0](ORC-LICENSE.txt). See the [conversion notes](METHODS.md) for the source, changes and limitations.
