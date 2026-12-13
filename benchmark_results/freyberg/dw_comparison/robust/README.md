# Robust adjoint calibration under sparse observations

[Primary scores](scores.csv) · [Matched costs](matched.csv) ·
[Paired validation](validation.csv) · [Extra iterations](refined.csv) ·
[Derivative checks](checks.csv) · [RML members](members.csv) ·
[Primary fields and predictions](forecasts.npz) · [Validation parameters](validation.npz)

## Results

Allowing regional corrections and a single recharge multiplier gave the
largest improvement on the noisy 2% case. With these controls, least
squares and robust fitting differed by 0.10 mm. With ten gross errors
in the clustered 3% case, switching to robust fitting reduced forecast
RMSE from 16.94 to 7.99 mm. The fixed and joint fits also differ in
their prior, initialization, optimizer and stopping rule.

| Head forecast RMSE in mm | Fixed | Joint least squares | Robust MAP | Robust RML, 32 members |
|---|---:|---:|---:|---:|
| Clean 2% | 6.36 | 1.56 | 1.56 | 2.50 |
| Clean 3% | 4.40 | 0.73 | 0.73 | 2.03 |
| Random 2%, noise | 27.46 | 9.84 | 9.94 | 10.30 |
| Clustered 3%, noise and gross errors | 80.54 | 16.94 | 7.99 | 8.78 |

The clean cases have exact targets and uniform prior biases. The
regional controls fit those biases particularly well. The central 80%
RML intervals covered 100% of clean future heads at both densities.
They were too wide for these truths. The two noisy cases provide a
stronger test of uncertainty.

### Ensemble forecasts within the IES calibration budget

The full RML runs took 471 and 530 CPU-seconds. For a closer cost
comparison, retain as many complete members as the measured IES cost
allows, in the original draw order, charging RML setup in full. This
secondary comparison uses timing alone to determine the cutoff. All
scores use independent native MF6 forecasts.

| Sample | Method | Members | CPU s | RMSE mm | CRPS mm | 80% coverage | Width mm |
|---|---|---:|---:|---:|---:|---:|---:|
| 2% | Robust RML | 26 | 405.4 | 10.16 | 5.30 | 86.0% | 26.74 |
| 2% | Localized IES | 100 | 408.6 | 11.11 | 5.58 | 85.6% | 28.24 |
| 3% | Robust RML | 23 | 424.6 | 8.74 | 4.72 | 78.3% | 22.12 |
| 3% | Localized IES | 100 | 426.3 | 21.64 | 11.17 | 49.6% | 23.35 |

RML estimated recharge multipliers of 1.214 and 0.789 versus true
values of 1.20 and 0.80. The corresponding IES estimates were 1.228
and 0.788. The methods recovered the regional stress more accurately
than individual properties. RML median absolute errors for horizontal
conductivity were 17.2% and 16.6%, and for storage 16.3% and 15.6%.
Good head forecasts alone cannot establish unique parameter recovery.
The ensemble comparison covers only two stress cases. The loss and
the inversion algorithm both change between methods.

### Sensitivity to gross errors

Six more truths (seeds 9201–9206) each have one random or clustered
network at 1%, 2% or 3%, with true recharge multipliers from 0.75
to 1.25. For each truth and network, fit the two adjoint objectives
to the same noisy heads. Then add 100 mm with a random sign to about
5% of those heads and refit both objectives. All 24 single fits use
the same parameterization and a 30-step limit after initialization.
IES was run only on the two main stress cases.

| Error model | Mean RMSE, least squares | Mean RMSE, robust | Lower RMSE with robust loss |
|---|---:|---:|---:|
| Gaussian | 8.05 mm | 8.03 mm | 3 of 6 networks |
| Gaussian plus gross errors | 18.19 mm | 10.42 mm | 6 of 6 networks |

![Paired forecast errors by sampling density and network](paired.png)

The robust loss reduced mean forecast RMSE by 43% with gross errors.
With Gaussian noise alone the difference was negligible. These means
weight each synthetic network equally. The study uses the same governing
equations and spatial correlation model to generate truth and fit the
observations. Unmodelled geology, time-varying recharge errors and
systematic measurement biases remain open tests.

### Numerical checks

The 24 checks span three parameter states, including one with extreme
storage. Each covers the three local property blocks, the four regional
controls and a combined direction. Maximum relative dot-product error
was 1.61 × 10⁻⁸. The maximum relative tangent discrepancy with centred
finite differences was 8.59 × 10⁻⁸ and the maximum scaled discrepancy
for the robust objective gradient was 2.02 × 10⁻⁸. The V-cycle and
K-cycle gradients agreed to within 4.59 × 10⁻¹¹ in relative norm.
The maximum discrepancy at sampled heads between the fitted DarcyWarp
models and their MF6 replays was below 0.14 mm across the main cases.
Replaying all 24 validation fits from their stored parameters in native
MF6 reproduced the reported forecast errors.

Four joint least-squares fits with gross errors reached the 30-step
limit, including the main clustered case. Restarting each from its
checkpoint for up to 60 more steps changed forecast RMSE by at most
0.21 mm and preserved all four rankings. Seed 9203 reached the second
limit. All reported randomized members used the full eight steps, so
their individual optima are approximate. The sensitivity runs are
recorded separately in [refined.csv](refined.csv).

## Design

We retain [Freyberg](../../README.md), the seven-period calibration,
the cellwise spatial transform, the 10 mm assumed measurement error and
all 6,354 local parameters. Only heads at months 1, 3 and 6 enter the
objective. Forecasts use native MODFLOW 6 over all 25 periods. The 38,124
future active heads across months 7–24 are withheld throughout. The
reported RMSE uses the mean head forecast for each ensemble. The central
80% interval uses its empirical 10th and 90th percentiles. Continuous
ranked probability score (CRPS) assesses the full predictive ensemble.
Lower RMSE, CRPS and interval score are better. Coverage is descriptive
on spatially and temporally correlated heads.

| Scenario | Locations by layer | Recharge multiplier | Observations |
|---|---|---:|---|
| Clean 2% | 16, 16, 10 | 1.00 | 126 exact |
| Clean 3% | 25, 24, 15 | 1.00 | 192 exact |
| Random 2%, seed 8172 | 13, 17, 12 | 1.20 | 126 noisy |
| Clustered 3%, seed 8173 | 46, 15, 3 | 0.80 | 192 noisy with 10 gross errors |

The clean cases use the previous masks and truth. The two stress cases
have independent random deviations in log hydraulic conductivity, log
vertical anisotropy and log storage, each drawn at 0.65 times the local
prior standard deviation. Each truth uses a separate native MF6 run.
A single unknown recharge multiplier persists over all periods.
The calibration code receives only sampled cells and observations.
The 10 mm measurement errors are independent Gaussian draws. Each gross
error adds a random sign times 100 mm. Density, truth, location pattern
and error model all change between the two stress cases. Use the paired
validation trials to isolate the effect of outliers.

## How the fits differ

* **Fixed** uses the old local-parameter, fixed-recharge least-squares
  formulation. The clean checkpoints come from the [earlier benchmark](../sparse/README.md).
  The two stress controls start at prior draw zero and use the last
  accepted step within 200 CPU-seconds.
* **Gaussian** and **robust MAP** both add four independent regional log
  offsets. Their standard deviations are 0.35 each for horizontal K,
  vertical ratio and coupled storage, and 0.20 for recharge. Local
  property variation remains adjustable. The original biased centre
  differs from the original truth by uniform factors, so this is a
  particularly favourable prior for the clean cases. The single-fit
  comparison isolates the loss after a shared robust initialization.
  The robust objective uses [soft-L1](../../../../NPF_ADJOINT.md#observation-errors-and-stale-steps)
  at two standard deviations. Both fits use a standard normal prior penalty.
* **Robust RML** starts 32 randomized optimizations from linearized
  conditional estimates around the robust MAP, with independent prior
  vectors and perturbed observations. Each fit takes up to eight
  preconditioned L-BFGS steps. This is an approximate uncertainty
  ensemble. The perturbed data use Gaussian noise even when the objective
  bounds the influence of gross errors. No interval scaling is applied.
* **Localized IES** has 100 members and four full updates on each new
  stress case. The first 32 prior and target draws coincide with RML.
  PEST++ uses its usual quadratic fit, 32 spatial groups with a 2.5 km
  Gaspari–Cohn taper, and a group with unit weights for the four regional
  parameters. Both methods use the same DarcyWarp forward settings. The
  IES comparison changes the estimator and loss together.

For the sparse cases we can form the observation Jacobian by replaying
one adjoint sweep per head. At the prior centre we solve a linearized
problem in observation space, then backtrack on the nonlinear objective.
We recompute the Jacobian for a second proposal and use its thin SVD to
precondition the nonlinear fit. This preconditioner retains unit variance
in unconstrained directions. A third Jacobian at the robust MAP initializes
RML. Storage changes affect specific storage and specific yield together.
The historical proportional rule is unchanged through a raw yield of 0.9.
Above the join a differentiable tail approaches one. The original
fixed-recharge clustered run failed at a trial after 34 accepted steps
when specific yield exceeded one. We reran it with this guard. The
native evaluation and adjoint apply the same physical transformation.

The short V-cycle preconditioner uses the usual independent physical
acceptance criteria and FP64. A failed numerical trial can retry with
the standard K-cycle. An invalid optimization trial triggers up to
12 backtracks from the best feasible point. A successful step restarts
L-BFGS within the original iteration budget. Exhausting the backtracks
returns an explicit stalled status. One clustered RML member triggered
the retry and completed all eight steps.
The original fixed control uses the standard K-cycle. Cost columns are
CPU-seconds. RML includes initialization, MAP, Jacobians and member
updates. IES includes its initial 100 forecasts and PEST++ processing.
`forecast_cpu` records independent replays separately. This is a
fixed-effort comparison with differing actual costs. Installation,
model preparation, exploratory checks and validation experiments are
excluded. The models share four CPU cores.

## Reproduction

From DarcyWarp follow the [baseline setup](../../README.md#reproduce)
through `python -m freyberg.baseline` in a fresh directory.
Use MF6 6.8.2 and PEST++ IES 5.2.16
for this benchmark. The repository solver tests use their own pinned
MF6 6.6.2 build.

```bash
python -m freyberg.stress_report run
```

The serial command runs the full experiment. Each case has its own
folder and can also be run separately. Rebuild summaries from completed
folders with `python -m freyberg.stress_report report`. Outputs are in
`robust_results/`. CPU-limited checkpoints can vary with hardware.
The final parameter vectors are archived to allow exact replay.
Use `c2_8172_rml_z` for example, with active indices under `c2_8172_ix`,
observations under `c2_8172_y`, and validation heads in metres under
`c2_8172_reference`. In the paired archive, suffix 0 denotes the noisy
case and 1 the same case with gross errors. Pass a saved vector to
`freyberg.stress.Native("replay").solve(z)` in a prepared run directory.
