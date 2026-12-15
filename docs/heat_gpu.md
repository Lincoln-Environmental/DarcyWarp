# Warp heat solver in DarcyWarp

The default `linear_solver="auto"` selects resident FP64 GMRES on CUDA and reference FP64 FGMRES on CPU. Both work with `upwind`, `tvd` and `mf6_tvd`. Pass the same solver options through `DarcyHeat`. Set `device="cuda"` for the heat solve. Conversion of native Darcy water receipts still runs on the host.

## Solver controls

- `linear_solver="resident"` enables the new path explicitly, including on Warp CPU.
- `use_graph=True` requests one reusable conditional graph for the linear iterations and restarts. The solver uses eager launches if conditional nodes are unavailable or capture fails. Inspect `model.graph_status` after a solve or `bridge.heat.graph_status` for the native bridge. Set `use_graph=False` for eager execution.
- `linear_solver="reference"` selects the original flexible solver on either device. Restart length, iteration limits, physical units, water checks and acceptance tolerances are unchanged.

## What runs on the device

Two passes of classical Gram–Schmidt batch the inner products for each column. The second projection also accumulates the squared norm. Givens rotations, back substitution and restart decisions run in Warp. The solver recomputes the true residual at every restart and before accepting the increment. The host still checks water inputs, nonlinear trial residuals, the linear solve report and the final energy budget.

Each heat preconditioner is a fixed linear map within a Newton correction. Applying it to the combined correction saves the preconditioned basis. With restart 24 this reduces basis storage from 49 to 24 FP64 fields, saving 200 MB per million cells for the basis alone. A variable preconditioner would require the flexible path.

Assembly refreshes the device pointers and timestep before graph replay. TVD uses stable scratch storage and updates the limiter derivatives between Newton steps. The six energy sums use two stages of block reductions. Scalar flow and source rates fill cached device arrays on transient steps.

## Measured on Warp CPU

15 December 2026, Warp 1.17.0. One warmed run of 12 steps of 10,000 s on a 48 × 24 × 12 grid with identical initial temperatures and prescribed three-dimensional flow. Wall time covers `HeatSolver.advance` including validation and budgets. It excludes model setup, JIT, graph capture, hydraulic solves and field export. Explicit `wp.array.numpy()` calls were counted on a separate first step after warm-up. CPU graph replay tests control flow. These counts describe host access sites and do not measure GPU time.

| Scheme | Reference reads | Graph reads | Reference s | Resident eager s | Resident graph s | Maximum final difference K |
|---|---:|---:|---:|---:|---:|---:|
| `upwind` | 344 | 3 | 0.986 | 0.648 | 0.557 | 1.78e-15 |
| `tvd` | 132 | 13 | 1.557 | 1.378 | 1.211 | 3.55e-15 |
| `mf6_tvd` | 146 | 13 | 1.552 | 1.398 | 1.233 | 3.55e-15 |

The reference and resident paths used the same total Krylov iterations in each run. The maximum absolute energy imbalance on the resident runs was 2.34 × 10⁻⁸ W.

The heat kernels compiled offline to PTX and assembled for SM 8.6 with CUDA 12.9. CUDA execution, parallel reductions, driver graph capture and hardware performance remain unverified. The CUDA tests exercise eager and graph replay against CPU when hardware is available.

## Accuracy checks on the resident path

- The conduction spatial orders were 2.04 and 2.01. Temporal convergence approached first order. Directional TVD showed orders 2.09–2.34 for smooth one-dimensional flow and 2.20–2.30 for oblique flow. The refined seasonal column had RMS error 0.0106 K.
- Live MODFLOW 6.6.2 and 6.8.2 GWF/GWE comparisons covered 13,654 front temperatures per scheme and version. The largest coupled difference for matching stencils was 3.12 × 10⁻⁷ K. Directional TVD differed by 0.374 K on oblique flow because its upstream choice differs from GWE. Use `mf6_tvd` for that comparison.
- The storage tests with yield equal to porosity differed from GWE by less than 8.8 × 10⁻⁷ K. With yield 0.15 and porosity 0.30, the distinct water inventory conventions give a difference of up to 0.268 K. Each model was checked against its own [storage balance](heat_validation.md). The native result matched its analytical balance within 10⁻⁹ K.

## Reproduce

[Measurements and verification data](heat_gpu.json) include iteration counts, graph status, all accuracy sweeps and per-case errors. Run from the repository root. The benchmark selects CUDA if available. The last command exercises the resident path on CPU with FloPy and an `mf6` executable on the search path.

```sh
python -m pytest -q tests/test_heat*.py
python -m examples.verify_heat_gpu
python -c "from examples.verify_heat_gpu import qualify; print(qualify()['gwe']['upwind']['version'])"
```
