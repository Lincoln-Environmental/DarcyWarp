# Sparse Freyberg forecasts at 2% and 3% sampling

[Follow-up with uncertain recharge and noisy observations](../robust/README.md)

[Forecast scores](scores.csv) · [Matched CPU costs](matched.csv) ·
[Spatial groups](spatial.csv) · [Monthly forecasts](monthly.csv) ·
[Equal update counts](common.csv) · [Changes across cells](change.csv) ·
[IES history](ies_history.csv) · [Training-selected IES](best.csv) ·
[Extra-data interval adjustment](adjusted.csv) · [Adjoint timing and checks](steps.csv)

## Results

The adjoint workflow gave lower head forecast error and lower continuous
ranked probability score (CRPS) at both densities. The gap to IES100
was small at 3%. At 2%, RML used 57 fewer CPU-seconds than IES100.
At 3%, the six-step RML checkpoint used 713 CPU-seconds versus 718 for
IES100, with RMSE of 5.24 versus 5.52 mm. At four IES100 updates in
both cases, RMSE fell from 9.26 to 5.52 mm. The fifth 2% update reduced
RMSE by just 0.05 mm.

| Sample | Method | CPU s | RMSE mm | CRPS mm | 80% coverage | Width mm |
|---|---|---:|---:|---:|---:|---:|
|2%|RML|799|7.26|3.93|85.1%|20.77|
|2%|IES100|856|9.21|4.67|87.5%|24.60|
|2%|IES32|517|18.07|9.74|56.3%|27.99|
|3%|RML|820|5.19|3.00|90.6%|18.19|
|3%|IES100|718|5.52|3.12|93.8%|20.12|
|3%|IES32|569|13.99|7.50|59.6%|24.41|

IES32 terminated after 11 and 12 updates. Selecting by lowest training
objective improved its RMSE to 14.59 and 12.54 mm. IES100 recovered
specific storage better than RML at both densities, with median absolute
percentage error around 29% versus 42%. The optional width adjustment
reduced 2% coverage to 66% for RML and 63% for IES100. The unadjusted
results above are preferable for assessing the original observations.

![Sparse cases alongside the earlier 10% reference](comparison.png)

Going from 42 to 64 sampled cells reduced time-averaged squared error
in 96% of active cells for RML and 79% for IES100. Among the 177 cells
more than 750 m horizontally from any 3% sample, RML error decreased
from 9.25 to 7.19 mm and IES100 from 11.00 to 8.36 mm. This comparison
uses the same cells at both densities. Each method used a single
nested sampling sequence, so results may depend on which cells were added.

![Forecast error maps with the original and additional sample locations](maps.png)

## Design

This extends the [10%, 25% and 50% experiment](../workflow/README.md).
The percentages refer to active three-dimensional cells with simulated
head observations. All 6,354 latent parameters remain adjustable. We use
the same random permutation (seed 1003) and the same synthetic MF6 truth.
Each smaller mask is contained in the larger masks.

| Sampling | Cells by layer | Total | Map locations out of 706 | Heads at months 1, 3 and 6 |
|---|---|---:|---:|---:|
| 2% | 16, 16, 10 | 42 | 42 | 126 |
| 3% | 25, 24, 15 | 64 | 64 | 192 |
| 10% reference | 74, 68, 70 | 212 | 195 | 636 |

Both sparse masks leave some cells 1.46 km horizontally from the nearest
observation in any layer. We use exact grid heads with a 10 mm assumed
error scale, known stresses and the same biased prior centre as before.
The tests measure interpolation and forecasting on one synthetic model.
They do not capture all sources of error in a field network.

DarcyWarp handles calibration. Each adjoint fit starts at draw zero and
retains the last accepted step within 200 CPU-seconds. The randomized
Gauss–Newton decomposition uses 192 probes plus 12 checks. We keep up
to 160 directions, limited to 126 by the number of observations at 2%.
Both dot product and centred finite-difference checks precede the
randomized maximum likelihood (RML) fits. Each of the same 32 draws
receives eight optimization steps. IES32 uses paired prior vectors and
observation perturbations. IES100 uses the earlier 100-member seeds.
Both localized IES configurations use the original 2.5 km taper.

We fixed the IES cap in advance at 870 CPU-seconds per trial, close to
the 10% reference cost. This allowed concurrent runs. The full RML
cost includes the initial fit, decomposition and 32 refinements.
For a cost comparison, use the latest common RML step affordable at
each retained IES cost. The initial 100-member forward runs were cached
and charged at their measured cost. All scoring uses independent native
MODFLOW 6 replays over 25 periods. Reported future metrics cover 38,124
heads over months 7–24. Replay CPU is separate. The optional interval
adjustment uses additional observations in months 2, 4 and 5.

## Reproduction

Follow the [baseline setup](../../README.md#reproduce) through
`python -m freyberg.baseline` in a clean run directory. Then run

```bash
set -e
python -m freyberg.dw_ies prime
for p in 2 3; do
    python -m freyberg.sparse fit "$p"
    python -m freyberg.sparse score "$p" 0
    for n in 100 32; do
        python -m freyberg.sparse ies "$p" "$n"
        python -m freyberg.sparse score "$p" "$n"
        python -m freyberg.sparse match "$p" "$n"
    done
done
for n in 100 32; do python -m freyberg.sparse common "$n"; done
python -m freyberg.sparse publish
python -m freyberg.sparse_map
```

The report goes to `comparison_results/`. Timed stopping can change on
different hardware. [Posterior inputs](posterior.npz) contain sampled
active-cell indices, fit centres, singular values and directions.
[Final fits](fits.npz) and [matched fits](matched.npz) use the original
workflow's archive layout. The matched keys identify the IES comparator.
