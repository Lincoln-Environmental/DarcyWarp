# Randomized Laplace uncertainty in transient Freyberg

[Scores](scores.csv) · [Singular vectors and forecast summaries](posterior.npz)

## Findings

Increasing the retained rank reduced ensemble-mean forecast RMSE and
CRPS at each density. It also narrowed intervals. Coverage stayed far
below 80%, and the fitted model remained more accurate than the
nonlinear ensemble mean.

![Forecast errors, coverage and width by rank](forecast.png)

| Sample | Fitted RMSE (mm) | Rank 64 RMSE (mm) | Rank 160 RMSE (mm) | Rank 64 coverage | Rank 160 coverage |
|---:|---:|---:|---:|---:|---:|
| 10% | 1.48 | 8.26 | 7.08 | 53.83% | 54.05% |
| 25% | 1.10 | 7.49 | 5.89 | 52.44% | 51.08% |
| 50% | 1.46 | 7.31 | 5.43 | 51.71% | 50.64% |

At rank 160 the RMS shift from the fitted forecast was 5.13–6.01 mm.
As a diagnostic after scoring, subtract this cell-specific, time-specific
mean displacement from both interval endpoints. Coverage then rises to
99.44–100% at unchanged widths. This shows how strongly interval location
matters here. It would overcover this truth, so the translated intervals
are for diagnosis only. The reported coverage uses the original draws.

Rank 160 captured an estimated 99.2–99.5% of squared sensitivity.
At 50% sampling its last retained singular value was still 0.93,
so the omitted directions may matter. Projected effective dimensions
at rank 160 were 98.0, 121.9 and 135.1. Each decomposition took
143–145 CPU-seconds. Each 100-member forecast ensemble took 55–60
additional CPU-seconds. Tangent versus adjoint and central finite
difference relative errors were below 1e-9 on the tested directions.

## Setup

Use the [200 CPU-second adjoint checkpoints](../README.md) at 10%, 25%
and 50% sampling. These correspond to 636, 1,590 and 3,177 simulated head
targets and 6,354 latent parameters each. They stopped before convergence.
This is a local Gaussian approximation at the saved fits. The model,
latent prior, observation weighting and sampling design match the
[1% pilot](../README.md#uncertainty-pilot-at-1-sampling). That pilot used
the complete 63-row Jacobian at a converged fit, so differences between
the pilot and these runs reflect several changes.

At each fit form the action of A = J / 0.01, where J differentiates the
heads at months 1, 3 and 6 with respect to the independent latent log
controls. Use the same seven DarcyWarp forward checkpoints for tangent
and adjoint sweeps. Use 192 random observation vectors (Gaussian,
seed 503) and a thin QR factorization of their adjoint images to obtain
a parameter basis Q. Compute AQ by tangent propagation and take its
thin SVD. Map its right singular vectors back through Q. Use the first
64 or 160 resulting vectors from that same decomposition.

For each retained singular value s, scale the prior standard deviation
along its vector by 1/sqrt(1+s²). All other directions keep prior variance.
This approximates the inverse of the prior precision plus the Gauss–Newton
data Hessian. It ignores nonlinear curvature and does not correct the
centre for incomplete optimization. The same 100 standard normal vectors
(seed 4200) drive each case. No draw exceeded the latent bounds.

The score table includes the retained sum of s²/(1+s²), a lower estimate
of effective dimension, and the final retained s. Twelve independent
adjoint probes estimate the fraction of squared Jacobian norm captured
by projection (`projected_energy_pct`). A high fraction can coexist with
many informative omitted directions. It does not establish posterior
convergence. Each rank shares one decomposition per density, so count
`sketch_cpu` only once. This includes the derivative dot test and probes,
excluding the independent central difference check. The forecast time
includes native MF6 child processes and input preparation per 100 draws.

Each draw runs all 25 periods in native MODFLOW 6. Evaluate 38,124
withheld active cell-months in months 7–24. Coverage uses empirical
10th and 90th percentiles. The ensemble mean of nonlinear predictions
can move away from the prediction at the fitted parameters. The RMS
size of this movement is `shift_mm`. Lower RMSE and CRPS are better.
These are spatial and temporal summaries for one synthetic truth with
correlated errors, not repeated independent coverage trials.

## Reproduce

Follow the [baseline setup](../../README.md#reproduce) through
`python -m freyberg.baseline` in a fresh working directory. Use the
archived adjoint fits in the repository. Then run

```bash
set -e
for p in 10 25 50; do
    python -m freyberg.sketch "$p"
    for k in 64 160; do
        python -m freyberg.rank_test "$p" "$k"
    done
done
python -m freyberg.rank_report
```

The archive under `randomized/` contains `basis{p}` (vectors as rows),
`s{p}` (singular values), `probes{p}` (independent adjoint checks),
`mean{p}_{k}` and `q{p}_{k}` (mean and interval endpoints in metres for
all periods). Use `rank_test.contract` with the first k components and
seed 4200 to regenerate the perturbations.
