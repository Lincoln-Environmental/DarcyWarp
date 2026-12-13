# One adjoint fit versus localized IES in DarcyWarp

[Full adjoint workflow versus localized IES](workflow/README.md)

[Adjoint RML from the rank-160 draws](rml/README.md)

[Randomized uncertainty results for 10%, 25% and 50% sampling](randomized/README.md)

[Forecast scores](scores.csv) · [Accepted adjoint steps](trajectory.csv) ·
[IES updates](ies_history.csv) · [Parameters and forecast heads](fits.npz)

## Forecast RMSE in millimetres

Each pair uses the last accepted adjoint step within the cost of the
completed IES ensemble. The middle column also shows what one adjoint
fit achieved under the original 200 CPU-second cap.

| Cells | IES 32 | Adjoint at IES 32 cost | Adjoint at 200 s | IES 100 | Adjoint at IES 100 cost |
|---:|---:|---:|---:|---:|---:|
| 1% | 38.79 | 16.70 | 16.70 | 39.00 | 16.70 |
| 5% | 19.38 | 2.84 | 2.86 | 10.88 | 2.85 |
| 10% | 13.12 | 1.53 | 1.48 | 11.34 | 1.40 |
| 25% | 13.30 | 1.14 | 1.10 | 13.43 | 0.70 |
| 50% | 12.35 | 2.94 | 1.46 | 16.25 | 0.54 |
| 100% | 15.22 | 3.54 | 2.57 | 19.84 | 0.83 |

![Forecast accuracy at comparable CPU costs](forecast.png)

The 32-member runs completed two or three updates for 147–197
CPU-seconds of retained work. At 1% the third update stopped with
31 of 32 solves complete, spending 200.63 seconds overall. The second
update is the last complete result and sets the paired checkpoint.
The 100-member comparison cost 299–322 CPU-seconds for one update.
The 1% adjoint converged after 71 steps and the 5% fit after 138 steps,
so both stopped before using that larger allowance. At densities of
5% and above, 95–97 adjoint steps fit within 200 seconds.

At full sampling the adjoint predicted heads within 0.83 mm RMSE at
the larger budget while median absolute storage error was still 49%.
This is a synthetic case with noiseless central targets, a layered truth
and a smooth prior. Good head predictions alone provide little evidence
of unique field recovery. IES is also estimating uncertainty, which this
single adjoint fit cannot provide.

## What changed

Both methods now use the same CPU DarcyWarp forward calculation through
month 6, including the initial steady solve and stream routing. IES calls
`Inverse.solve` with no targets. Supplying targets also computes the
adjoint gradient. The [original Freyberg experiment](../README.md) describes
the model, MF6 truth, prior, three controls per active cell, spatial
smoothing and gradient checks. We kept the [32 localization tiles and
2.5 km taper](../localized/README.md), all six nested masks, months 1, 3 and
6, and the 10 mm error scale.

Each density gets **one** L-BFGS-B fit. Start from the first seeded prior
draw, also used by both IES ensembles. Minimize half the sum of squared
weighted residuals to the unperturbed heads plus half the squared norm
of the latent vector, all divided by observation count. The penalty
centres the fit on the biased prior centre. This is a deterministic MAP
objective. Previously each of eight fits used its own noisy measurements
and was penalized towards its own random starting draw. Any change from
that benchmark combines more optimization with a different objective.
The single fit produces a point estimate and gives no interval coverage.

## CPU accounting

* At each density use the last accepted step through 200 CPU-seconds
  (the `fixed` rows), and through each corresponding IES cost. All three
  checkpoints come from one trajectory continued for up to 180 steps or
  until the first accepted step past 370 seconds. Selection only uses
  elapsed process CPU time. No forecast is used for tuning or stopping.
* A 100-member initial ensemble alone costs about 146 CPU-seconds in
  DarcyWarp before PEST++ overhead. The original cap cannot fund one
  complete 100-member update. Run 32 members under 200 CPU-seconds
  (up to three updates), and 100 members for one update under a separate
  370-second cap. The larger run measures early performance. It does
  not establish how well IES would do after several updates.
* Cache the initial seven-period outputs once because each mask uses the
  same fields. Check the PEST++ parameter vector against each cached draw
  and charge its measured solve cost to every experiment using it.
  Also count PEST++, the wrapper and subsequent DW solves. Stop before
  another ensemble if its estimated cost exceeds the remaining cap.
  Score the last completed ensemble within budget. The `cpu` and `spent`
  columns distinguish retained cost from total work including termination.
  Timings exclude preparation and independent validation. Parallel runs
  shared four CPU cores and the comparisons use process CPU, not wall time.
* For scoring only, run every fitted field over all 25 periods in native
  MF6. Compare the single prediction and the IES mean of predicted heads
  to the same 38,124 held-out cell-months in months 7–24. The archive
  stores latent vectors and corresponding head arrays (ensemble means
  for IES). The calibration replay differences include solver differences
  and the limited precision of PEST++ CSV files.

## Reproduce on Linux

Use the [pinned environment and baseline](../README.md#reproduce) in a fresh
directory through `python -m freyberg.baseline`. Use one thread per process
as in the [matched experiment](../matched/README.md). Then run

```bash
set -e
python -m freyberg.dw_ies prime
for p in 100 50 25 10 5 1; do
    python -m freyberg.single "$p"
    for n in 32 100; do
        python -m freyberg.dw_ies "$n" "$p"
        python -m freyberg.dw_score "$n" "$p"
    done
done
python -m freyberg.dw_report
```

Results are written to `dw_results/`. Hardware, load and cache state
can change how many iterations fit. Use the archived fields for exact
checkpoint selection. Parameter names in the archive follow
`ies{members}_{percent}`, `adj_ies{members}_{percent}` and
`adj_fixed_{percent}`. Append `_heads` for predictions in metres.

## Uncertainty pilot at 1% sampling

[Scores](pilot.csv) · [Jacobian, singular values, draws and head summaries](pilot.npz)

At the converged 1% MAP fit we reused seven forward checkpoints for
63 unit-seeded adjoint sweeps. This gives the full 63 × 6,354 observation
Jacobian J. One central directional difference (seed 157, step 0.0001)
agreed with J times the direction to relative error 8.52e-9.
With independent latent standard normals and 10 mm head errors, the
Gauss–Newton Laplace covariance is the inverse of I + JᵀJ / 0.01².
The thin SVD applies its square root exactly within this linearization,
leaving the orthogonal complement at prior variance. The effective
dimension was 24.34, the sum of s²/(1+s²) for singular values of J/0.01.

The Jacobian required 15.4 CPU-seconds beyond the 147.4-second fit.
We also ran 100 nonlinear MF6 forecasts, excluded from these timings.
This exploratory extension has no matched total-cost claim. The MAP
head forecast had 16.70 mm RMSE. Averaging forecasts across draws
raised RMSE to 23.87 mm. Central 80% intervals covered 50.40% of
the withheld heads, with mean width 35.96 mm. Local Gaussian uncertainty
was inadequate on this single truth. No interval tuning was applied.
Run `python -m freyberg.laplace` from the prepared baseline directory.
