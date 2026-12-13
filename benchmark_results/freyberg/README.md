# Transient Freyberg cellwise benchmark

[Sparse 2% and 3% comparison](dw_comparison/sparse/README.md)

[Single adjoint and localized IES in DarcyWarp](dw_comparison/README.md)

[Full adjoint workflow versus localized IES](dw_comparison/workflow/README.md)

[Spatial localization with native MODFLOW 6](localized/README.md)

See the [100-member IES rerun with matched CPU budgets](matched/README.md) for the follow-up experiment.

This experiment uses [pyEMU's modified Freyberg MF6 example](https://github.com/pypest/pyemu/tree/880629642ec8b6c7d09940b37a86e95c0ee82d4c/examples/freyberg_mf6).
The example includes a
complete MODFLOW 6 workspace, so this experiment needs no reconstructed
geometry, pilot points, boundary locations or measured groundwater levels.

[Prepared DarcyWarp setup](results/freyberg.dw) · [Forward comparison](results/parity.csv) ·
[Trial scores](results/scores.csv) · [Monthly predictions](results/monthly.csv) ·
[Optimization records](results/fits.csv) · [Ensembles](results/ensembles.npz)

## Results

The prior forecast RMSE was 142.61 mm. The adjoint produced lower forecast
errors at all six densities under these budgets. The largest improvement
from adding observations came between 5% and 10%. Differences between
50% and 100% are small, with only one nested sampling sequence.

![Forecast scores and uncertainty by sampling density](results/forecast.png)

| Cells sampled | Adjoint forecast RMSE (mm) | IES forecast RMSE (mm) | Adjoint range coverage | IES range coverage |
| ---: | ---: | ---: | ---: | ---: |
| 1% | 35.07 | 105.34 | 54.31% | 3.14% |
| 5% | 29.22 | 102.75 | 65.28% | 1.05% |
| 10% | 19.45 | 101.21 | 73.23% | 0.93% |
| 25% | 18.37 | 100.88 | 72.69% | 0.61% |
| 50% | 17.06 | 100.12 | 80.07% | 0.40% |
| 100% | 17.89 | 100.89 | 71.80% | 0.26% |

At 50% density, the adjoint's median absolute parameter errors were 19.4%
for horizontal K, 41.8% for Kz/Kx and 40.0% for storage. The corresponding
IES errors were 28.9%, 44.9% and 53.9%. The adjoint recovered useful head
predictions while leaving the vertical ratio near its initial 41.5% error.
IES spread collapsed, with just 0.38 mm mean forecast standard deviation
at 50% density. Even the adjoint range missed about one in five heads there.

All 48 adjoint optimizations reached their eight-iteration cap. Each density
used 81–83 forward/reverse evaluations across eight members (191–207 summed
worker seconds), compared with 24 full MF6 runs (45–60 elapsed seconds) for
the two IES updates. No convergence or equal-cost comparison is claimed.
A larger, localized IES ensemble and multiple independent sampling masks
would be needed before drawing broader conclusions about the methods.

## What the test measures

The original 3 × 40 × 20 grid has **2,118 active cells**. The published
horizontal conductivity is constant within each layer (3, 0.3 and 30 m/day),
Kz/Kx is 0.1 and specific storage is 10⁻⁶ per metre. Specific yield is
0.01 in the convertible upper layer and zero below. This is a test of
recovering layered properties when the inversion permits spatial variation.
It does not establish recovery of complex within-layer geology.

The unmodified MF6 run supplies the truth. It has one initial steady period
and 24 transient months. Pumping, recharge, general heads and 40 routed
stream reaches remain in the model. Calibration uses simulated grid heads
only. No observation-well or stream-gauge measurements enter the objective.

* One random cell ordering (seed 1003) gives nested samples of 21, 106,
  212, 530, 1,059 and 2,118 cells. Sample the same cells in months 1, 3
  and 6. Use the other cells at those times for spatial validation. At 100%
  there is no spatial holdout. Evaluate all cells in months 7–24 for the
  forecast, giving 38,124 cell-months per member. Month 0 denotes steady state.
* Each cell has three log controls, for horizontal K, Kz/Kx and storage.
  Vertical K follows both K controls. The storage multiplier scales Ss and
  Sy together, preserving the original Sy/Ss ratio. The 6,354 latent
  variables are independent before spatial smoothing. A within-layer
  Gaussian kernel (1.1 cells, truncated at 3.5 cells) has row L2 norm
  0.35, giving equal marginal log standard deviations at edges and inside.
* To prevent the prior mean from giving away the answer, multiply the three
  true fields by 0.75, 1.4 and 1.5 respectively before adding log variations.
  Both methods use the same eight prior draws (seed 1001), bounds of ±6 in
  latent coordinates, and independent Gaussian head perturbations with
  10 mm standard deviation (seed 1002). The central target is noiseless.
  Scores compare predictions against unperturbed native MF6 heads.

## Methods and checks

**DarcyWarp.** Each member minimizes a randomized least-squares objective
using L-BFGS-B. Penalize squared departure from its own latent prior draw
and squared head residuals divided by the observation variance. The
objective and gradient share a factor of 1/(2 × observation count) on
the sum of squares. Each evaluation runs through month 6 and sweeps
backwards through seven accepted NPF/SFR checkpoints. The stream package
has no channel storage. The native adjoint accounts for head-dependent
stream exchange within each step and propagates aquifer head sensitivities
back to steady state. Other routing configurations require separate checks.

**PEST++ IES.** Run two ensemble updates, one lambda candidate per
update, no localization, no extra base realization and one serial MF6
worker. The template writes the latent vector. The Python forward wrapper
transforms it with exactly the same spatial operator, writes external arrays
and executes the full 25-period MF6 model. The scorer verifies parameter
and observation alignment by name, including the noisy targets, against
the PEST++ files. PEST++ warns that eight members may be insufficient
and flags prior-data conflicts. With eight members the sample anomalies
have rank at most seven. This is a deliberately small pilot comparison.

**Scoring.** All final parameters from both methods are run through the same
native MF6 executable. Head RMSE uses the ensemble mean. Parameter error
uses the median across cells of absolute percentage error in the geometric
ensemble mean. Columns with `member` summarize individual errors pooled
across members and cells. Storage error describes the common multiplier.
Range coverage is the fraction of truths between the eight-member minimum
and maximum. It has no prescribed confidence level. Forecast SD averages
sample standard deviations across cell-months. CRPS is the empirical
continuous ranked probability score in mm, averaged across forecasts.
Lower CRPS indicates better combined accuracy and ensemble spread.

Computational work is reported separately from scoring. An adjoint evaluation
is one seven-period forward and reverse calculation. An IES evaluation is
one full MF6 run. Worker seconds sum elapsed optimizer times over adjoint
members, or record the elapsed serial PEST++ process including file and
interpreter overhead. The trials shared a four-CPU environment and the
adjoint ran up to four members concurrently. These are observed costs under
different budgets and implementations. They do not measure a solver speedup.

## Reproduce

The [full adjoint and IES comparison](dw_comparison/workflow/README.md#reproduction)
uses the setup below through `python -m freyberg.baseline`. The remaining
commands below reproduce the initial benchmark. The archived results
came from Riverlands commit `724a97d9da99f16b1dc71b688007b05aa2c0e5ae`.
The install command pins the solver revision used in those runs.
To test the current checkout instead, use `python -m pip install -e '.[mf6]'`
in place of the Git install.

Use a fresh working directory. The test environment used Python 3.12,
NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, FloPy 3.12.0, pyEMU 1.7.0 and
Warp 1.17.0. Put [mf6 6.8.2](https://github.com/MODFLOW-ORG/executables/releases/tag/30.0)
and [pestpp-ies 5.2.16](https://github.com/pestpp/pestpp/releases/tag/5.2.16)
on PATH. From the DarcyWarp repository root in a virtual environment run

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 flopy==3.12.0 pyemu==1.7.0 matplotlib pytest
python -m pip install 'DarcyWarp[mf6] @ git+https://github.com/Lincoln-Environmental/DarcyWarp.git@76834345c6dcf80f527b9609b1b10910031d0ebb'
export PYTHONPATH="$PWD/benchmark_results:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q benchmark_results/freyberg
mkdir -p outputs/freyberg
cd outputs/freyberg
python -m freyberg.baseline
python -m freyberg.adjoint
python -m freyberg.batch
python -m freyberg.ies
python -m freyberg.score
python -m freyberg.report
```

The first command in the run directory fetches the pinned inputs and
checks each Git blob hash. It generates the native reference and compiles
the model. The next command checks three independent parameter blocks with
central differences. Batch and IES skip completed trials. Use a new directory
for changed settings. The final scripts write tables, a figure and a compressed
archive under `scoring/`. The archive contains zero-based cell indices,
sampling order, true natural log fields, native reference heads, and prior
and fitted latent vectors. Use `np.exp(Design("model").properties(z))` to
recover physical K, Kz/Kx and Ss arrays for any saved member z.
The [upstream license](results/PYEMU-LICENSE.txt) accompanies the prepared model.

## Numerical verification

Across the 52,950 active cell-periods, DarcyWarp and native MF6 produced
a head RMSE of 0.0105 mm and maximum difference of 0.0525 mm. The largest
absolute difference in net groundwater exchange over all 40 stream reaches
was 0.0623 m³/day. This compares total exchange each period, not individual
reach discharge. A second clean download and run reproduced the parity table.
The first random prior member had a maximum head difference of 0.0452 mm
over the seven calibration periods.

With the 10% subset and prior member 0, a central difference step of 0.0001
gave relative errors of 3.83e-8 for horizontal K, 3.09e-8 for the vertical
ratio and 1.87e-9 for storage. Each check perturbs only its own block through
the spatial transformation. The reported values test the data gradient
before regularization. The scoring script independently checks the written
PEST++ observation order, targets, perturbations and prior parameter values.
