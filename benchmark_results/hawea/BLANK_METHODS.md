# Starting Hāwea from uniform fields and from random draws

[Results](BLANK.md) · [ORC to MODFLOW 6 conversion](METHODS.md) · [Five-year observation definitions](CONTINUOUS.md#observation-ledger) · [Later input reconstruction](ASSESSMENT_METHODS.md)

## What stays fixed

The Hāwea 3d_v1d grid has 32,436 active cells in three layers. We kept the geometry, cell types, lake connections, 419 reaches, forcing time series, pumping schedule and ORC measurement rules. Each fit starts by solving steady flow from a constant numerical head guess equal to the mean initial lake stage. Its transient history then runs from its own steady solution. The optimisers take no initial heads, calibrated coefficients, sensitivities or residual corrections from any prior fit.

The [zone file](blank_zones.npz) contains locations and masks. [The builder](blank_zones.py) reads these from the [pinned Hāwea repository](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/tree/1e76483203312c3666c8fc54b441df96a1f33a8d). It uses the 58 active pilot points after removing h_flat40 through h_flat44, the terrace, lake, bar and moraine masks, the Sandy Point and Maungawera regions, and the original hillside and race locations.

We checked this mapping independently. [A separate test](blank_reference.py) applies the archived parameter values with the source interpolation rules. The largest relative differences from the published arrays were [below 0.00006%](results/blank/zone_check.csv) for K, specific storage and upper-layer specific yield. Only that test and the comparisons use the archived aquifer properties. The earlier [joint calibration](JOINT.md) used 31 distributed K patterns and ten regional controls. Here the original pilot locations and masks define the 134 controls. Comparing those two protocols mixes the effects of starting values, parameterisation, regularisation and step size. The uniform and three random fits at the 50% floor provide the controlled comparison.

## Physical parameters

We interpreted the requested `as` as specific storage, Ss. The uniform model assigns HK = 10 m/day, Sy = 0.10 and Ss = 0.0001 per metre to every active cell. The source uses isotropic conductivity, so vertical K follows HK. Specific yield affects the convertible upper layer. The confined layers and the lake yield remain at 0.10. The confined moraine yield parameter has no effect on flow and is omitted.

| Controls | Count | Uniform start | Allowed control values | Prior SD in transformed coordinates |
| --- | ---: | ---: | --- | ---: |
| HK at pilot points, m/day | 58 | 10 | 0.01 to 1,000 | 2.30 |
| Lake and upper moraine HK, m/day | 2 | 10 | 0.001 to 1,000 | 2.30 |
| Buried moraine and lake bar HK, m/day | 1 | 10 | 0.0000001 to 10 | 2.30 |
| Upper layer Sy at pilot points and in moraine | 59 | 0.10 | 0.0001 to 0.30 | 1.60 |
| Ss for the two moraine zones and the remainder, 1/m | 3 | 0.0001 | 0.000001 to 0.001 | 1.50 |
| Hāwea 1, 2, 3 and Clutha conductance, m²/day per reach | 4 | 1,000 | 100 to 10,000 | 1.15 |
| Grandview and John Creek conductance, m²/day per reach | 2 | 100 | 50 to 5,000 | 1.15 |
| Recharge factor | 1 | 1.00 | 0.50 to 1.20 | 0.25 |
| Three hillside factors and one race factor | 4 | 1.00 | 0.80 to 1.20 | 0.12 |

We raised the original buried moraine HK ceiling from 1 to 10 m/day to admit the specified initial value. The separate uniform sensitivity case lowers the recharge floor to 0.25. Every random draw uses the 0.50 floor. The neutral river and inlet values use the source starting assumptions. Each parameter can change during calibration.

A recharge factor of 1.00 means **100% of the unscaled source recharge**. The converted ORC package already includes a factor of 0.50. The initial recharge array is therefore twice that package. The neutral inflows undo the archived factor of 1.20 on positive net well flows. A cell with combined pumping and inflow has only its net value in the converted inputs. We scale the positive part by its original inlet group and leave net withdrawals unchanged. [Model export](blank_export.py) reloads each prepared DW model and compares all properties and boundary data across 259 periods.

## Loss and derivatives

The full five-year ledger has 1,872 rows. Of these, 1,568 heads and six river exchanges have positive weight. The 35 other heads and 263 seasonal summaries keep their zero weights. Dry observations use the base of the column minus 5 m and have zero local derivative while dry. Measurements at the five regularly monitored bores form the 1,020-reading RMSE reported for calibration. The objective also sees the survey sites and river targets. It retains repeated entries and weights from the ORC PEST file.

The **data objective φ** is the sum of squared weighted residuals. Each optimiser minimises φ plus a penalty with two terms, the sum of squared standardised deviations from the uniform reference and the sum of squared differences of neighbouring log HK divided by 9. Both terms are multiplied by the square of the common ORC weight conversion, approximately 0.118987². The 62,180 horizontal neighbour pairs connect cells in the same region. Preferred homogeneity therefore allows contacts across mapped zones. The random runs all penalise departure from the same physical reference.

Controls are natural log ratios to the uniform model. For Sy the transformed quantity is the log ratio of Sy / (0.60 − Sy) to its initial value. Multiquadric radial basis functions interpolate transformed HK and Sy independently on the terrace and off it. Zone overrides are applied afterwards. Bounds constrain controls, so interpolation can produce individual cells outside pilot-point limits. The Sy transform keeps cell values between 0 and 0.60. [Fields](results/blank/cells.csv.gz) use zero-based layer, row and column indices.

For proposals we solve the steady period and all 258 weeks with one seven-day step per week, recording week-end predictions. [The adjoint](blank_adjoint.py) differentiates the steady solve and full weekly trajectory, including storage carried between weeks and the direct stream exchange derivative. It propagates a basis containing the current weighted residual, individual river measurements, site and group summaries, and temporal harmonics. This preserves the gradient at a smooth point. The projected Gauss–Newton curvature is approximate.

[Centred finite differences](blank_fd.py) check two randomly chosen directions in the original 134-dimensional control space, setting entries on active bounds to zero. At the uniform state the relative norm error over 44 projections was [8.23 × 10⁻⁷](results/blank/derivatives.csv). After four accepted updates it was [1.27 × 10⁻⁸](results/blank/derivatives_step4.csv), including the buried moraine HK. These tests apply to the weekly adjoint local to those states. They cannot rule out discontinuities as wet cells become dry.

[The optimiser](blank_optimize.py) makes up to nine accepted bounded, damped Gauss–Newton updates. It tries up to five proposals per update. Each proposal has to reduce the nonlinear five-year loss including the penalty. A poor prediction shrinks subsequent steps. [Trial scores](results/blank/trials.csv) include rejected proposals. The final accepted vectors get fresh solves on the **original 1,807-step schedule** with observations extracted on the fifth of each week's seven unequal steps. This replay can change the score. The iteration budget gives no guarantee of convergence or a global minimum.

## Choosing three starts

[The screening code](blank_screen.py) generates 100 independent vectors with NumPy seed 21051983. The Gaussian covariance before truncation is the inverse prior precision including preferred homogeneity. A Gaussian copula maps each component to its bounded, truncated normal marginal. Within-zone HK is spatially correlated. The physical bounds and prior are identical to the main uniform run. [All 100 starting vectors](results/blank/starts.csv) have zero-based draw numbers.

The steady predictions give a cheap estimate for ordering the work queue. The only selection criterion is five-year **weekly loss**, including the prior penalty. The screening tolerance on the largest diagonally scaled head residual is 10⁻⁷ m. A worker may finish early once the penalty plus squared errors accumulated so far exceeds 1.001 times the third-best completed loss. Every remaining contribution is nonnegative. This proves that the draw cannot enter the first three under the screening criterion. A stale threshold only makes a worker solve more weeks.

[The screen](results/blank/screen.csv) distinguishes complete results from lower bounds. A blank loss means the trajectory ended early. The [stored predictions](results/blank/screen.npz) use missing values for unvisited weeks. At the end we reconstruct the three winners and check that all unfinished draws already exceed the final cutoff. Worker scheduling can change where losing runs stop. It cannot change the winners at fixed numerical precision. Each finalist is solved again from a constant head guess at 10⁻⁸ m before its first adjoint. No uniform-start sensitivities enter those runs.

## Later levels and pumping

After calibration, every model continues from its own final heads. The unmodified converted reference resumes from the bundled week 247 checkpoint. Its last 69 direct predictions agree with the archived DW trajectory to within 0.00000008 in model units. The five bores have 187 complete weekly readings in the year ending 26 June 2021. Simulated levels are time-weighted weekly means using the seven time steps. We use [reconstructed stresses](ASSESSMENT_METHODS.md) for those 52 weeks. These later readings had been seen in previous work. They are a retrospective comparison at known sites and play no part in selecting starts or accepting steps.

To assess the stability of differences in RMSE, [the paired comparison](results/blank/paired_later.csv) uses 10,000 circular block resamples for each of 4, 13 and 26 weeks. Blocks begin at a random week, wrap across the year boundary and are concatenated to 52 weeks. All models and bores share the same resampled weeks and observation gaps. The reported differences are the first model minus the reference in metres. These are conditional comparisons within one already examined year.

A second 52-week continuation raises requested pumping by 20%, keeping the other inputs fixed. Delivered pumping can be limited by water level. [Weekly differences](results/blank/pumping.csv) report additional pumping, stream depletion, lake inflow and storage release in L/s and drawdown in mm. Positive stream depletion means reduced discharge to streams or increased leakage into the aquifer. The spread across optimised solutions measures dependence on initial conditions. It does not provide posterior probabilities or uncertainty intervals.

## Reproduce

Follow the [Python setup](METHODS.md#get-started) in this directory. To check results without re-running the models, use the following commands.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python check_blank.py
python blank_compare.py
python blank_figures.py
```

For a fresh run use a clean checkout. The steps below write intermediate files to `cache/blank/` and replace results in `results/blank/`. The optional CPU accelerator uses LP64 BLAS. Without it leave HAWEA_FRONT unset to use SuperLU. The independent MODFLOW 6 check uses the 6.6.2 double-precision shared library.

```bash
python -m pip install modflowapi==1.0.2
g++ -std=c++17 -O3 -fPIC -shared front.cpp -o front.so
export HAWEA_FRONT=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python blank.py all --workers 4 --libmf6 /path/to/libmf6.so
```

The `uniform`, `screen` and `multi` stages also run separately, in that order. Both `uniform` and `multi` use the shared library. The screen reuses existing per-draw files in the cache. Start afresh after changing the inputs, solver or prior. To independently run a specific MF6 export, extract its archive and run `mf6` in its `model` subdirectory. The following optional commands rebuild and check the geometry from a local checkout of the pinned ORC repository.

```bash
python blank_zones.py /path/to/Z22031HAW_hawea-model
python blank_reference.py /path/to/Z22031HAW_hawea-model
```

Adapted from © 2023 Otago Regional Council under [CC BY 4.0](ORC-LICENSE.txt). See [conversion limitations](METHODS.md).
