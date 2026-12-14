# Reproducing the full-record Hāwea calibration

The benchmark uses the converted Otago Regional Council 3d_v1d model. The complete trajectory starts with a steady solve and advances through 258 weeks of seven original time steps each. The initial Newton guess comes from a converged steady solution. Every changed field has its own steady solve. No transient head is prescribed from the original simulation. There is no temporal or spatial holdout.

## Observation ledger

The inputs `heads.csv` and `other_targets.csv` preserve the 1,872 records from the [original PEST control file](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/blob/1e76483203312c3666c8fc54b441df96a1f33a8d/optimisation/optimisation_results/3d_v1d/opt.pst). The [result ledger](results/continuous/observations.csv) carries the measured value, published weight, archived `opt.res` prediction, DW predictions, dry flags and final weighted residual. The sign convention is simulated minus measured. The archived score uses the printed modelled values in `opt.res` and the measured values and weights in `opt.pst`. Computing it from the separately rounded residual column changes phi by 0.00005. The source residual file uses the opposite sign. Indices are zero-based. The [annual rows](results/continuous/scores.csv) group regular head readings by July to June for reporting only. All dates enter the same calibration.

| PEST group | Contents | Rows | Positive weights |
| --- | --- | ---: | ---: |
| h_hf | Regular heads | 624 | 624 |
| h_hf_riv | Regular heads near the river | 396 | 396 |
| h_piezo | Survey heads | 255 | 255 |
| h_single_1 | Single-site heads | 26 | 26 |
| h_single_3 | Single-site heads | 267 | 267 |
| h_lf | Infrequent heads | 35 | 0 |
| riv | River exchange | 6 | 6 |
| rwh_hf and rwh_hf_riv | Site means by ISO week | 263 | 0 |
| Total | | 1,872 | 1,574 |

We follow the [original output extraction](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/blob/1e76483203312c3666c8fc54b441df96a1f33a8d/targets_and_sensitive_sites/model_output.py#L56-L107). Heads and river exchange use the fifth step of each week. The seasonal rows average the regular head predictions at each site by ISO week. The 51 proxy survey readings assigned by the original project to five weeks in August 2019 contribute all 255 rows with their assigned weights. The repeated records represent 51 sites, so interpreting them as statistically independent measurements is a strong assumption.

The NWT output contains 32 dry head targets. All are in the upper layer. For those cells the source code falls through to the lowest model bottom minus 5 m. All 32 values agree with `opt.res` to its printed precision. The translation uses the same replacement when a convertible target cell is dry. Its local derivative is zero until the cell changes wet or dry state. The six river targets are the net flows into the aquifer in three groups at periods 115 and 134. The source river mask selects reaches 0–43, 44–74 and 75–136 inclusive on the first chain.

## Inversion

The data objective is the sum over all rows of the squared product of PEST weight and residual. We label it **phi**. Zero-weight observations contribute zero as specified by PEST. No robust reweighting or selection by residual is applied.

The original control file describes 135 parameters. This experiment keeps the prior DW calibration choice of one isotropic log conductivity multiplier per active cell. Recharge, storage, boundary properties and pumping requests are fixed. All changes start at the published NWT K field. There are 32,436 cell values. A matrix B combines cellwise, 500 m smooth and layer-wide Gaussian changes with log standard deviations 0.12, 0.45 and 0.15. The [basis construction](linearize.py) uses 33,942 whitened controls. The smoothing prior and reduced solve differ from ORC's parameterisation and optimisation method.

Each nonzero weight multiplied by its archived measurement standard deviation gives a common scale of about 0.118987. The fitted criterion adds this scale squared times the squared control norm to phi. This keeps the published relative weights and expresses a unit Gaussian prior in the same units as the PEST objective. [Trials](results/continuous/trials.csv) report both terms separately.

1. Save all 1,807 DW states. For this run we reused the previous continuous baseline and replayed intermediate steps in four segments. All 258 transient checkpoints matched the saved active heads exactly. The public baseline command obtains the same trajectory in a single run.
2. Build an observation subspace from the full weighted residual, five regular site means, five regular site residuals, three other positive-weight head group residuals and six river indicators. Drop linear dependencies using singular value decomposition. The 19 remaining vectors span the complete weighted residual. A block adjoint sums the cellwise K derivatives back through every step, including the steady solve. It carries derivatives across week and segment boundaries without any restart.
3. Apply the transpose of B and orthogonalize the adjoint directions in prior coordinates. Solve the tangent equations forward in those directions for each target. This gives a reduced Gauss–Newton system that uses the original data objective at every row. All active cells can move, but the update is restricted to this 19-dimensional space. A local fit in that space cannot recover an arbitrary K field.
4. Compare trial steps by recomputing all nonlinear time steps. Recompute the tangent at the accepted field. The exported `fitted.dw` uses the final K and the original geometry, forcing, storage and schedule. The native DW check loads that export, uses nonlinear trial heads only as Newton guesses and retains the preceding native head in storage. It checks the physical residual, cell imbalance and all 419 routed reach exchanges at every step.

### Solver and checks

The CPU implementation packs the active grid, calls DW's double-precision NPF face and storage kernels, and assembles the geometric, well and stream derivatives for this structured grid. The stream calculation is restricted to the four imposed-stage SIMPLE chains. It propagates depleted-supply effects and rejects unexpected coupling at the measured reaches. A sparse direct solve checks every right-hand side against the assembled system. The optional multifrontal solver uses the grid's three-layer structure and SciPy's BLAS functions. It falls back to SuperLU for nonlocal routed edges. Neither path changes DW package defaults.

- [Seven native step comparisons](results/continuous/native_gradient.csv) cover the steady state, a regular transient, both river dates, reduced withdrawal, the proxy survey and the last week. Each checks cellwise conductivity and the previous-head adjoint against DW's NPFLinearization.
- [Central differences](results/continuous/direction.csv) rerun the whole nonlinear trajectory at opposite perturbations of size 0.0001 along a fixed Gaussian direction in prior controls. These runs may warm start Newton with prior states, but storage always uses the last state from the perturbed run.
- [Full-history tests](results/continuous/verification.csv) compare transposed and forward projections and report linear solve residuals. [Step checks](results/continuous/balance.csv) use independent native acceptance. The [startup check](results/continuous/start.csv) runs the export from the supplied steady seed through the first week with no intermediate guesses from the fit.

### Conditional uncertainty

Let J be the unweighted tangent for the 19 fitted directions at the accepted field. Scale each row by its PEST weight divided by the common scale above to form A. The retained local covariance is the inverse of I + AᵀA. Cellwise log K uncertainty retains the prior variance outside these directions. The [cell table](results/continuous/cell_k.csv.gz) lists the field and marginal standard deviations. Output standard deviations propagate the retained directions only. The 80% observation bands also include the archived measurement error variance. They describe the assumed observation model around a fitted trajectory. None is a held-out interval check.

The [regular head EOFs](results/continuous/regular_modes.csv) use the correlation matrix of the projected head responses at the 1,020 monitoring records. Loadings are in metres. Variance fractions concern only the represented conductivity variation. For the [site shares](results/continuous/regular_site_shares.csv) divide each squared loading by the projected variance of the corresponding head, then average across the readings at each well. Individual mode signs have no bearing on these shares.

![Monitoring head variance by well and EOF](results/continuous/site_modes.png)

The analysis omits model structural error, forcing uncertainty, correlation of measurement errors and changes in wet or dry status under large perturbations. [Local arrays](results/continuous/local.npz) store the whitened basis directions, accepted coefficients, unweighted J and common weight scale. J follows the first 1,609 rows of the observation ledger. The remaining 263 are zero-weight derived means.

## Commands

Use the [benchmark Python setup](METHODS.md#get-started) from this folder. The supplied `model.dw`, `steady_seed.npz`, `hawea-mf6.zip` and target CSVs are sufficient for calibration. The checks also use `restarts.npz`. Run in a working copy. Recalculation writes to `cache/continuous/` and `results/continuous/`. Several GB of free disk are useful for storing the intermediate heads. The verification below can be run directly on the saved results in seconds.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python check_continuous.py
```

To run just the fitted model from the steady seed, use `python run_dw.py --fitted`. The runner reads `results/continuous/fitted.dw` and writes to `dw_output/continuous/`, separate from the original field. It uses no cached transient state.

The reference implementation uses SciPy SuperLU. For the faster CPU path used here, compile the optional fixed-grid factorization with a C++17 compiler in the benchmark folder. It uses the LP64 BLAS and LAPACK capsules shipped with SciPy. Run the checks in this environment to exercise the solver and compare residuals. Leave `HAWEA_FRONT` unset to keep SuperLU.

```bash
g++ -std=c++17 -O3 -fPIC -shared front.cpp -o front.so
export HAWEA_FRONT=1
python check_continuous.py
```

To repeat the long calculation, including steady initialization, the reverse and tangent passes, nonlinear perturbations, calibration, native replay and figures, run the commands below. They run in order. The original calculation overlapped independent trials and replay of completed steps on four CPU cores.

```bash
python continuous.py
python check_continuous.py
```

The first proposal is the regularized Gauss–Newton update in the retained subspace. The experiment also evaluates half its length. Both use the full observation record. It picks the lower regularized loss if it improves on the baseline. A further step is tried when the recomputed local system projects a reduction of more than 1% of this loss. The trial budget stops at two updates. The procedure evaluates fit within a limited budget and makes no claim of convergence to a global optimum.
