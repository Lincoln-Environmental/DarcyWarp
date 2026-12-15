# Hāwea adaptive calibration continuation

[Two-trial baseline](TWINS.md) · [Verified early trials](results/adaptive/initial_trials.csv) · [Derivative checks](results/adaptive/initial_checks.csv) · [Batch runner](adaptive_batch.py)

**Partial run.** The record below covers the first two additional nonlinear trials of four of the 48 members. Seven proposals lowered their own perturbed loss. All four retained models improved their original five-year data objective φ. This sample cannot establish whether the longer calibration widens the ensemble appropriately, improves later predictions or changes the estimated pumping impact.

| Starting fit | Member | φ after original two trials | φ after two extra trials | Accepted extra trials |
| --- | ---: | ---: | ---: | ---: |
| Draw 14 | 0 | 22.584 | 19.093 | 2 |
| Draw 14 | 1 | 22.251 | 19.124 | 2 |
| Draw 34 | 0 | 18.478 | 17.142 | 2 |
| Draw 34 | 1 | 18.801 | 17.469 | 1 |

The two CSV files preserve the checked numerical values from the run logs, at the precision printed by the solvers. Original φ values come from the [two-trial archive](results/twins/members.csv). The execution connection failed before we could verify a full member and its forecasts. The code here preserves the continuation and analysis workflow for resumption. The end-to-end adaptive analysis and its tests still require a completed run.

## Experimental design

Each member resumes at its own retained [parameter vector](results/twins/ensemble.npz). It uses the same perturbed prior and observation vector, recharge and conductance bounds, 134 controls, preferred homogeneity and five-year objective as the [previous study](TWINS_METHODS.md). We leave all calibration weights in place, including the repeated survey assignments flagged in the [target audit](TWINS_METHODS.md#survey-records). The 187 later readings enter retrospective scores only. They were previously examined when the two fields were chosen.

* **Refresh sensitivities.** Run the full nonlinear model at the mean transformed controls of each 24-member group. Compute the 1,609 by 134 weekly tangent and independently check its projections against a reverse adjoint and its action along a feasible centred finite difference. The largest relative differences were 6.44 × 10⁻¹³ and 1.56 × 10⁻⁵ respectively.
* **Continue each fit.** Start each member from its two-step result with a trust radius of 1.5 in prior units. Solve a bounded linearised problem. Replay the steady period and all 258 weeks. Retain the proposal only if the original perturbed objective falls, with no temporary damping penalty in the decision. The ratio of actual to predicted decrease determines the new radius. A rejection contracts it to 40% of the attempted length. A positive ratio below 0.25 contracts it to 60%. A ratio above 0.70 on a near-boundary step allows 55% growth, up to a radius of four.
* **Use member-specific adjoints.** After the first additional trial, refresh sensitivities at the retained trajectory before proposing another step. The reverse solve projects the active weighted residual, 12 leading prior-scaled sensitivity directions and newly wet heads. A rank-one secant update uses the nonlinear trial outside this subspace. Dry-cell replacement jumps are excluded from that update. Rejected steps keep the current state and preserve any existing adjoint projection.
* **Stop adaptively.** Allow up to five more nonlinear trials per member. Stop early if the next projected gain drops below 0.005% of loss or if two successive accepted reductions each fall below 0.05%. The trial cap limits cost and does not establish convergence. Two deterministic comparisons run up to seven trials directly from the original draw 14 and 34 fits with zero perturbations.
* **Assess the effects.** Repeat each member's fixed and varied input scenarios with baseline and 20% higher requested pumping. The original centre offsets, historical errors and matched input perturbations stay fixed across protocols. The planned checks include a finite difference of a member-specific perturbed gradient and original-resolution replays of member zero in each group. Results use separate within-group estimates and an equal-weight sensitivity case. They are conditional on the two fields and the assumed perturbations.

## Run and resume

Use the [Python setup](METHODS.md#get-started) from this directory. The original two-step results are bundled. The optional compiled solver accelerates CPU runs.

```bash
g++ -std=c++17 -O3 -fPIC -shared front.cpp -o front.so
export HAWEA_FRONT=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python adaptive_batch.py all --workers 4
```

The stages are `prepare`, `members`, `fidelity`, `points` and `analyse`. If the centre and finite-difference archives have already been prepared with the same inputs, run the remaining stages separately.

```bash
python adaptive_batch.py members --workers 4
python adaptive_batch.py fidelity --workers 2
python adaptive_batch.py points --workers 2
python adaptive_batch.py analyse
```

Use one batch driver at a time. The member stage skips existing completed fit and forecast files in `cache/adaptive/`, checks the saved origins and matched inputs and reruns incomplete members. It accepts `--start` inclusive and `--stop` exclusive for the perturbation indices. Use a clean cache after changes to the solver, inputs or random seed. Full analysis requires all 24 pairs. It produces tables, arrays and figures in `results/adaptive/` and runs [independent checks](check_adaptive.py).

The main comparisons are `calibration.csv`, `progress.csv`, `points.csv`, `prediction_comparison.csv`, `rmse_change.csv` and `pumping_change.csv`. Inspect losses, parameter spread, later RMSE and interval scores together. An improved calibration score alone is insufficient evidence of better uncertainty estimates.

Adapted from © 2023 Otago Regional Council under [CC BY 4.0](ORC-LICENSE.txt).
