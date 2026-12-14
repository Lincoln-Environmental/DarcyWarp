# Hāwea conversion and earlier split-window experiments

For the continuous five-year calibration, see [the full-record method](CONTINUOUS.md). The split-window fits documented below were separate diagnostics.

The prepared model represents the Otago Regional Council final **3d_v1d** Hāwea groundwater model. The baseline contains the published optimised hydraulic conductivities. Separate result folders hold fitted fields. All array, layer, row, column, stress period and time step indices in the tables are zero-based.

## Get started

Use Python 3.12, the DarcyWarp checkout containing this folder, and the [model_optimizer revision used for the predictive EOFs](https://github.com/Lincoln-Environmental/model_optimizers/tree/431c19458c12ea8da20bf7e6769d00bd52c97abe). These runs used CPU float64 and MODFLOW 6.6.2. Run the commands from `benchmark_results/hawea`. The CSV and compressed result files are precomputed. Use a working copy for reruns since scripts write to `results/`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e ../..
python -m pip install "git+https://github.com/Lincoln-Environmental/model_optimizers.git@431c19458c12ea8da20bf7e6769d00bd52c97abe"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python check_benchmark.py
python check_results.py
```

The seven benchmark checks cover indexing, time windows, the prior, agreement with dense linear algebra, the input archive, restart states and one real DarcyWarp forward/reverse week. Five additional checks in `check_results.py` verify the saved transfer metrics, derivative checks, EOF reconstruction, exported fields and continuous forecast alignment. They use the completed result tables. The benchmark reuses results in `cache/` keyed by forcing file, starting state, target names, parameters and core solver code. Run each command in its own process. Use a fresh cache after changing dependencies.

### Run the models

```bash
python -m zipfile -e hawea-mf6.zip .
(cd model && mf6)
python run_dw.py
python check_solver.py
python check_reduction.py
```

The MF6 input archive can be run independently. Recompiling `model.dw` assigns a new setup ID. A clean rebuild reproduced all stored values, forcing and step records and all other setup metadata. The `model.dw` file contains all forcing and geometry. The runner uses a converged MF6 pilot steady solution (`steady_seed.npz`) only as an initial guess for DarcyWarp's steady solve. It independently checks convergence, then advances every transient step with no external head updates. `restarts.npz` contains the selected prior DarcyWarp states so the fits can run without a full model rerun. Fresh files in `dw_output/` take precedence. The benchmark verified the pre-event segment up to period index 117 against the original requested-rate trajectory and continued the corrected run from that common fifth-step state. Across 118 saved states the maximum absolute difference was 5.69 × 10⁻¹⁴ m or less. The heads at the join matched exactly. See [the comparison by period](results/before_reduction.csv). The ordinary runner needs no such split. Keep the supplied states with their matching model. If you modify the physical inputs, rerun MF6 and DarcyWarp and regenerate the states before calibration.

### Reproduce the earlier split-window fits and uncertainty

```bash
python fit.py temporal
python uncertainty.py temporal
python check_derivatives.py temporal
python check_derivatives.py temporal fitted
python nonlinear_check.py
python interval_check.py
python rollout.py
python rollout.py --half
python rollout.py --year 2
python rollout.py --year 2 --half
python fit.py spatial
python uncertainty.py spatial
python check_derivatives.py spatial fitted
python export_field.py temporal
python export_field.py temporal --half
python export_field.py spatial
```

The first six commands use the selected DarcyWarp restarts. `rollout.py` uses the preceding full DW run for its initial state and baseline. Each fit starts independently from the original field. The markers `prior` and `fitted` refer to the beginning and end of this experiment. Neither the MF6 archive nor `model.dw` is overwritten by calibration. `export_field.py` makes `results/<experiment>/experimental.dw` with only K changed. It verifies every active K, checks grid and storage, and reruns the first fitted window using the new file. These experimental setups do not have their own continuous five-year calibration runs. For a full alternative run use the selected experimental setup as `model.dw` in a new working copy and keep its results separate from the baseline.

After seeing the full field overshoot at G40/0366, we ran a single sensitivity test using the same starting state, weekly forcings and observations. `--half` applies 50% of the fitted change in log K, so the cell values are the geometric mean of the published and fitted conductivities. The extra runs write `rollout_half*.csv` and the export writes `experimental_half.dw` and `export_check_half.csv`. This is a retrospective check. Neither the fit nor the uncertainty tables use those later errors to adjust conductivity. The covariance and EOF results describe the full updates only.

For the next 52 weeks, the full and half changes were held fixed without any further fitting. The second year starts from the published-field DW trajectory in period 182. Some of these dates also occur in the short-window analyses, and ORC calibrated the original field against this archive. The comparison checks persistence of the adjustment across time. The two annual runs are separate forecasts with matched starts.

Run `python annual.py` after `validate.py` and the four rollout commands to compare both years of predictions with one another and the archived NWT results. The `except_` rows in `results/temporal/annual_scores.csv` omit one well from scoring without changing any model. The `both` rows pool two annual forecasts. Only the 260 distinct weekly observations per year enter that calculation.

### Rebuild from the published files

The prepared benchmark contains everything needed for the forward and inverse runs once dependencies are installed. The following optional commands retrieve the original archives and allow an independent transfer check. They require Git, network access to the public source, MF6 6.6.2 on PATH and several GB of disk space. Start with no `source/` directory. The builder is deliberately specific to this release.

```bash
python fetch.py
python unpack.py
python read_model.py
python targets.py
python build.py
python package_model.py
(cd model && mf6)
python run_dw.py
python snapshots.py
python face_diagnostic.py
python well_check.py
python validate.py
```

`fetch.py` fetches the final model, archived heads and budgets, PEST tables, head-to-cell mapping, river masks and licence at commit `1e76483203312c3666c8fc54b441df96a1f33a8d`. The numbered 7z parts are individually compressed. `unpack.py` checks member names and concatenates their decompressed contents. `targets.py` accepts only the pinned mapping file by SHA-256 and uses a restricted reader for its legacy pandas types. No archived executables are run.

To regenerate the figures after the validation and inverse runs, including all four annual forecasts, execute `python figures.py`. To repeat the pumping diagnostic, use `python build.py --listed-rates` in a separate working copy, followed by the normal packing, MF6, DW and validation commands. `results/listed_rates/` retains those diagnostic summaries. In the preferred run, `python well_check.py --listed-heads /path/to/listed/model/hawea.hds` appends that earlier layer-2 series for comparison. The supplied MF6 version accepts the legacy SFR `UNIT_CONVERSION` option and emits a deprecation warning.

## Conversion choices

- The DIS model uses EPSG 2193, origin (1296251, 5032425), 100 m cells, three layers, 235 rows and 170 columns. There are 10,812 active columns and 32,436 active cells. The first layer is convertible and the remaining layers are confined. The UPW vertical anisotropy ratio is one. K, specific yield, specific storage, top, bottoms, active mask and starting heads come directly from the archived text inputs.
- A one-day steady period precedes 258 weekly periods. Each week has seven steps with multiplier 1.2. Both models save the fifth step of each week, just as the ORC extraction code does. The weekly time series covers July 2015 through June 2020. Original binary NWT times have single-precision accumulation error, so comparison uses the exact period and step indices and checks elapsed time to 0.005 day.
- WEL retains all 534 rate requests per period. The archived NWT budgets show reduced extraction in one upper-layer well at six saved times, despite no explicit reduction setting in the original WEL package. Full demand during dewatering led to an unrealistic 223 m head difference in the underlying layer. MF6 `AUTO_FLOW_REDUCE 0.05` tapers extraction in the bottom 5% of each convertible well cell. This is a numerical approximation. A narrower 1% taper failed the local peak-demand test. The 5% test converged and its realised rates at the six affected times were within 5% of archived NWT flows. `check_reduction.py` also checks the adjoint with a nonzero derivative of extraction with respect to head at period 128. Both DW and MF6 use the same reduction. `results/abstraction.csv` shows the requested and realised values.
- RCHA uses the original recharge over active columns. GHB retains lake stage and the hydraulic conductance of 10¹⁰ m²/day on the 375 active records. The 2,297 inactive records have no groundwater connection. No lake head is substituted as CHD.
- The 419 imposed-stage STR reaches form four chains. SFR uses SIMPLE status, the original headwater inflows, stages, reach order, streambed bottoms and conductances. For this boundary representation the equivalent 100 m × 1 m reach has 0.1 m bed thickness, top 0.1 m above the STR bottom and bed K equal to 0.001 times the STR conductance. This preserves area times bed K divided by thickness. The prescribed stages are above that top. The width, slope and Manning coefficient are computational inputs for this exchange representation. Do not interpret them as calibrated channel geometry or use this conversion for flood routing.
- MF6 uses NEWTON with IMS delta-bar-delta damping, reverse Cuthill–McKee reordering and zero MILU relaxation. The original pilot used default ordering and 0.97 relaxation. Its steady solution converged but the transient linear solve overflowed in period 166, step 6 (one-based). The replacement run starts from the original NWT starting heads. All MF6 checks use the replacement run. The archived wetting physics cannot be reproduced exactly by changing solver tolerances. In layer 1, NWT face fluxes are well approximated by harmonic K times the upstream saturated thickness times the head drop. Standard MF6 Newton instead multiplies harmonic full transmissivity by the upstream saturation fraction. The grid and original physical fields have been retained. `results/upw_faces.csv` quantifies the difference on wet horizontal faces using the same archived steady heads and fluxes. Faces with absolute head difference ≤ 0.003 m or absolute flow ≤ 1 m³/day are excluded from this diagnostic to limit float32 cancellation.
- The CPU runner uses the native NPF 6.6.2 physics, device-routed SFR on the CPU and native NPFLinearization. A process-local context substitutes SuperLU for the iterative linear solve during this benchmark. It reconstructs the seven-point active-cell stencil by graph colouring, checks each new matrix against a separate native operator action, and checks the actual residual for each solve. Transpose factorizations are reused only within a single restored step. This shortcut is specific to the local stencil and fails on unexpected nonlocal routing derivatives. It changes no package defaults. Do not use that context concurrently with another solve in the same Python process.
- Very large GHB conductances amplify floating-point cancellation in boundary fluxes. The DW final relative cell-imbalance tolerance is 2 × 10⁻⁶ with the independent acceptance check retained. `results/balance.csv` records DW relative imbalance and head residual alongside the MF6 signed volumetric budget percentage error. These quantities use different normalizations.

## What the split-window experiments estimated

1. Each active cell has a log multiplier on its isotropic hydraulic conductivity. A sparse matrix B maps 33,942 standard normal controls to natural log K changes. It includes independent cell variation (SD 0.12), a smooth component for each layer (SD 0.45) and one layer-wide component (SD 0.15). Gaussian basis functions have 500 m scale, centres on a 500 m grid and 1,500 m truncation. Each row is normalized for equal marginal variance. These are experiment assumptions. The prior marginal SD is about 0.49 log units. Elevations, lake forcing, recharge, storage and river properties remain fixed.
2. The monitored-well experiment uses every 13th weekly period from index 1. It fits the first ten windows and tests the next ten. Each window starts at the last saved prior DW state, with the first window starting from steady state. Except in the first five-step window, the forward and reverse passes include the two remaining steps of the preceding week and the five steps to the saved head. This measures responses conditional on the baseline state. Two continuous forecasts start at the prior DW states in periods 130 and 182 respectively. Each advances 364 steps with no resets. The second year starts afresh to give all fields identical initial heads.
3. The spatial experiment uses five regular measurements and a single copy of each of the 51 September 2011 piezometer readings mapped by ORC to August 2019. Period 211 is the first mapped period. Every fourth piezometer in alphabetical site order is reserved before excluding the two archived dry locations, G40/0013 and G40/0039. This leaves 42 fit records and 12 withheld sites. Four subsequent weeks add 20 regular measurements without a state reset. The 2011 survey is a proxy in this experiment. Counting repeated assignments to all five weeks as new measurements would inflate the information.
4. The published PEST weights are preserved in the tables. The inverse problem uses `Measurement_sd` from `opt.res` on selected positive-weight head records, treating errors as independent. Every step is checkpointed. The discrete adjoint propagates each head sensitivity through previous heads and sums x, y and z conductivity derivatives before applying the log transform and B transpose. The fit minimizes half the squared control norm plus soft-L1 data loss with threshold two standardized residuals. The iterated Gauss–Newton step solves a small reweighted system in observation space. Each accepted step must decrease the objective on a fresh nonlinear run. The experiment caps fitting at three updates and reports the gradient norm.
5. Let G denote the derivative of the selected heads with respect to the normalized controls. The local Gaussian approximation uses precision I + GᵀWG for fit rows only. At residual r and assumed error SD σ, the soft-L1 curvature weight is (1 + (r / (2σ))²)⁻³ᐟ² / σ². A Woodbury solve gives marginal log K variances and the complete head covariance without a dense cell-by-cell matrix. Empirical orthogonal functions (EOFs) are computed from the forecast correlation matrix. The mode loadings have units of metres. Central 80% intervals use the full marginal head variance plus measurement variance, including modes outside any truncated display.
6. `nonlinear_check.py` uses 40 conditional draws from the same local approximation and propagates each through the nonlinear model at the first later date. It compares paired linear and nonlinear head responses. These conditional posterior checks exclude uncertainty in forcing, boundary conditions, initial conditions and model structure. The published baseline already used these field records. Withheld results measure transfer of the new changes and cannot establish independent field validation.
7. `interval_check.py` separates measurement and model variance. As a retrospective sensitivity test, it fits site-wise split-conformal multipliers on the first five later dates and evaluates the next five. Five calibration dates make the 80% empirical threshold the largest standardized error at each well. Both the small sample and dependence between dates limit interpretation. The mean interval score adds ten times the distance of any reading outside its limits to the interval width. Lower scores indicate a better balance of width and missed observations. This calculation does not change the fit or the primary nominal intervals.

## Credit and use

Otago Regional Council, Hāwea transient groundwater model (2023), developed by Kōmanawa Solutions Ltd, [original release](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/tree/1e76483203312c3666c8fc54b441df96a1f33a8d). The archived inputs and outputs, translated models, extracted targets and derived data are attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [the complete upstream notice](ORC-LICENSE.txt) for the original MIT software terms and data attribution. This benchmark converts the numerical format, reruns the model, fits new K multipliers and computes uncertainty. It is an independent analysis without ORC endorsement.
