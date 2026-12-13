# Freyberg with 100 IES members and matched CPU budgets

[Scores](scores.csv) · [Calibration costs](budgets.csv) · [IES updates](ies_history.csv) · [Adjoint fits](adjoint_fits.csv) · [Fitted latent parameters](ensembles.npz)

## Forecast results

The 100-member IES had lower mean-head forecast RMSE at four of six
densities. At full sampling it improved from 100.89 mm in the original
eight-member trial to 6.57 mm. Both ensemble size and update count
increased, so this comparison does not isolate either change. Prior
forecast RMSE was 147.03 mm for 100 draws and 142.61 mm for eight.

![Forecast errors and central interval coverage](forecast.png)

| Cells | IES CPU s | Adjoint CPU s | IES RMSE (mm) | Adjoint RMSE (mm) | IES 80% coverage | Adjoint 80% coverage |
|---:|---:|---:|---:|---:|---:|---:|
| 1% | 175.10 | 174.58 | 30.72 | 22.99 | 63.46% | 52.22% |
| 5% | 177.89 | 178.19 | 9.92 | 12.35 | 49.32% | 67.74% |
| 10% | 182.81 | 182.01 | 8.28 | 10.25 | 38.93% | 73.43% |
| 25% | 185.56 | 184.78 | 6.47 | 8.79 | 30.51% | 75.93% |
| 50% | 192.84 | 192.44 | 6.38 | 6.03 | 23.09% | 83.65% |
| 100% | 178.03 | 178.14 | 6.57 | 11.86 | 16.75% | 69.28% |

IES used five updates at 1–50% and four at 100%, totaling 3,500
calibration runs including initial ensembles. The 48 adjoint fits used
9–13 iterations each and 625 forward/reverse evaluations in total.
All pairs differed by less than one CPU-second.

The lowest RMSE and CRPS occurred at 50% sampling with the adjoint.
For IES the average central interval width fell from 37.02 mm to
2.64 mm as density increased. The declining coverage indicates substantial
overconfidence. At 50%, median absolute errors in horizontal K, Kz/Kx
and storage remained 27.9%, 45.3% and 35.7% for IES and 18.5%, 42.2%
and 39.6% for the adjoint. Accurate forecasts still left large errors
in the recovered fields.

## Experimental design

The [original experiment](../README.md) describes the model, observations,
6,354 latent controls and solver checks. This run keeps the sampling masks,
10 mm observation error, prior, bounds and unlocalized IES settings. The
eight adjoint starts match the first eight of 100 IES draws, including
their target perturbations. No holdout heads guide stopping. Each member
uses all selected heads in months 1, 3 and 6.

* Set a ceiling of 100 iterations for each optimizer and target up to
  200 CPU-seconds of calibration per method per density. This approximates
  the scale of the earlier adjoint budget, which used summed elapsed times.
  Linux process CPU time counts user and system time. It excludes time
  waiting to be scheduled on the four shared CPUs.
* Run serial PEST++ IES with 100 members and one lambda candidate per
  update. Each complete batch costs 100 seven-period MF6 runs. Charge
  the initial ensemble, PEST++ computations, wrapper, file handling and
  MF6 child processes. A persistent Python driver reads the parameter
  template output and suspends PEST++ polling while MF6 solves. Stop
  before another batch if the most expensive batch so far would exceed
  the remaining budget. Check time again at every model request. Use
  the last complete checkpoint within budget. Timing at the next request
  includes preparing the next proposal. The budget table records actual
  work separately from retained work.
* Divide the retained IES CPU time across eight sequential DarcyWarp
  L-BFGS-B fits. After each fit divide the remaining time among remaining
  starts. Stop at the accepted step nearest the target using half the
  mean evaluation cost as the stopping margin. A line search can cross
  the target, so the measured times differ slightly. An adjoint evaluation
  includes a forward solve through month 6 and its reverse sweep.
* Exclude setup and independent validation for both methods. Re-run
  every retained member through all 25 periods in native MF6. This costs
  100 additional runs for IES and eight for the adjoint per density,
  plus 100 shared prior runs and six seven-period replay checks. Evaluate the ensemble
  mean on all 38,124 active cell-months in months 7–24.

## Calibration replay check

PEST++ writes six significant digits to the parameter and simulated
head CSVs. The full MF6 validation uses the exported parameters. An
initial maximum difference check of 0.2 mm flagged four heads in the
100% case, with the largest discrepancy at 0.208 mm. For each density
we repeated the member with the largest discrepancy over seven periods
and required identical heads to the first seven periods of its full run.
The CSV differences remain consistent with limited export precision
and numerical sensitivity. Their exact cause is unresolved. The script
records counts above 0.2 mm and stops if replay RMSE exceeds 0.1 mm
or any difference exceeds 0.5 mm. These checks were revised after
investigating the flagged results.

## Reading the uncertainty scores

Coverage uses empirical 10th and 90th percentiles at each cell and time
with linear interpolation. Eight draws give coarse tail estimates and
can depress coverage. The score table also gives interval width, sample
SD, full-range coverage, empirical CRPS and a finite-ensemble correction
to CRPS using distinct member pairs. IES members interact, so the
independent-draw assumption behind that correction is approximate.
All scores use the same single synthetic truth and nested sample sequence.
Errors across cells and months are correlated.

## Reproduce on Linux

Follow the [environment instructions](../README.md#reproduce) through
`python -m freyberg.baseline` in a fresh directory. Use a filesystem that
supports named pipes and a mounted /proc. Then run

```bash
set -e
python -m freyberg.validation 0 prior
for p in 100 50 25 10 5 1; do
    python -m freyberg.budget "$p"
    python -m freyberg.paired "$p"
    python -m freyberg.validation "$p" adjoint
    python -m freyberg.validation "$p" ies
done
python -m freyberg.comparison
```

The archived run overlapped densities. CPU-based stopping can change
iteration counts across machines and runs. To replay the archived fits
independently, load the arrays named `ies{percent}` and `adjoint{percent}`
from `ensembles.npz`. Each row is a latent vector accepted by
`Design.properties`. Use a separate copy of the model for forward runs
to preserve the original reference. The summary outputs are written to
`matched_results/`.
