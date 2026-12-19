# Hāwea through the native Rust interface

[Native runner](run_rust.py) · [Rust solver revision](https://github.com/pdurney93/DarcyWarp/commit/1c1afeb496da683714c2d435e6f4164018b6a404) · [Model and data sources](README.md)

The baseline advances the published three-layer model continuously over 1,807 steps. Both DarcyWarp runners start from the same [steady guess](steady_seed.npz), solve the steady problem, then use their own preceding heads for all 258 transient weeks. The 419 SIMPLE reaches keep their prescribed stages, upstream links and supply limits. The model, pumping and forcing files are unchanged.

## Full-run timings

| Workflow | Elapsed (s) | Process CPU (s) | Native solve calls (s) |
| --- | ---: | ---: | ---: |
| MODFLOW 6.6.2 | 637.46 | 611.69 | — |
| Rust with independent checks, 4 threads, first run | 545.60 | 481.84 | 314.02 |
| Rust with independent checks, 1 thread | 507.48 | 496.87 | 289.94 |
| Rust with independent checks, 4 threads, repeat | 499.26 | 491.41 | 287.29 |
| Rust with native checks, 1 thread | 265.74 | 262.78 | 257.94 |
| Rust with native checks, 4 threads | 266.33 | 264.20 | 258.58 |
| Published Warp CPU runner with SuperLU | 1,666.74 | 1,651.47 | — |
| Earlier Rust kernels with SuperLU | 1,481.83 | — | — |
| Rust development kernels with iterative solves | 3,893.69 | — | — |

The [one-thread run](results/rust_cpu/native_1_timing.json) and [four-thread repeat](results/rust_cpu/native_4_repeat_timing.json) each used about 0.98 CPU cores on average. Their elapsed times differed by 1.6%. The grid has 32,436 active cells. The Rust solver starts parallel matrix actions and vector reductions at 65,536 unknowns. Face setup can still use the extra workers.

The [first four-thread run](results/rust_cpu/native_4_timing.json) overlapped compilation and tests. The one-thread run and repeat used the same driver back to back while the other comparisons continued. These are individual measurements under a shared four-core quota. DarcyWarp elapsed time starts after input and seed loading. Native solve calls exclude forcing updates, independent groundwater and reach checks, and snapshot writes. The [MF6 process](results/rust_cpu/mf6_timing.json) includes input, solution and output with the supplied solver settings.

The optional one-thread replay used Rust's own convergence tests during the run. The measured 265.74 s includes forcing updates and output. An exact comparison with the independently checked run took another 1.09 s. All 1,807 step records matched on step lengths, iteration counts, trials, linear residual and relative imbalance. Both saved vectors in each of 259 periods matched exactly. The replay used the same inputs and tolerances.

[Replay timing](results/rust_cpu/native_replay_timing.json) · [Per-step times](results/rust_cpu/native_replay_times.csv) · [MF6 and Warp comparisons](results/rust_cpu/native_replay_comparison.json)

The [four-thread replay](results/rust_cpu/native_replay_4_timing.json) took 266.33 s and averaged 0.99 cores. Its post-run comparison took 1.05 s. The independent runs overlapped the original Warp benchmark. Both replays ran after that benchmark finished. Changes in CPU load may account for part of the timing difference.

The [published Warp CPU benchmark](results/rust_cpu/warp_timing.json) took 2.61 times as long as MF6. Its timer includes 14.52 s of first-use Warp kernel compilation. The process CPU figure also includes Python startup. The [original step diagnostics](results/rust_cpu/warp_steps.csv) reproduced all archived Newton counts, and [all 259 head comparisons](results/rust_cpu/warp_weekly.csv) agree with the archived MF6 differences to reporting precision. The original benchmark uses the SuperLU override in `run_dw.py`. The [stock CPU Krylov check](results/solver_check.csv) in the earlier work covers one transient step.

The [older Rust development path](results/rust_cpu/dev_steps.csv) accepted 1,807 steps, with 0 steps retried and 0 sparse recovery solves. Its [MF6 comparison](results/rust_cpu/dev_weekly.csv) gave 0.3763 mm RMS. The [dispatch counts](results/rust_cpu/dev_kernels.json) record work submitted to Rust by the Python driver. The `direct_batches` counter refers to kernel dispatch. The sparse solve count is in `dev_steps.csv`.

The development path had [one wet or dry disagreement](results/rust_cpu/dev_wet_mismatch.csv) with MF6 at period 98, layer 0, row 68, column 105 using zero-based indices. The development result fell 0.00015 mm below the cell bottom and the MF6 result was 0.00382 mm above it. The native solver and the original Warp CPU run both classified this cell as wet.

## Numerical checks

All three native runs with independent verification reproduced identical step diagnostics apart from elapsed times. The [thread comparison](results/rust_cpu/threads.csv) gives the SHA-256 of the active mask followed by each period's `p` and `end` head vectors in order, using the raw little-endian NumPy array bytes in C order. Each saved head file also matched byte for byte.

[Full native step log](results/rust_cpu/native_4_steps.csv) · [Single-thread step times](results/rust_cpu/native_1_times.csv) · [Four-thread repeat times](results/rust_cpu/native_4_repeat_times.csv)

The native and published Warp CPU trajectories differed by 0.0102 mm RMS and at most 5.378 mm across the same 259 saved states.

All 1,807 native steps passed. The maximum independently evaluated relative imbalance was 1.79e-6 and the maximum head residual RMS was 9.43e-7 m. Across [259 saved states](results/rust_cpu/native_4_weekly.csv) the head differences from MF6 were 0.376 mm RMS and 5.659 mm maximum. All 8,400,924 active-cell comparisons were included. The top-layer wet and dry classifications agreed throughout. The [comparison](results/rust_cpu/native_4_comparison.json) also covers the 23 previously archived DarcyWarp states.

[Environment and input hashes](results/rust_cpu/environment.json) · [MF6 step starts and budgets](results/rust_cpu/mf6_steps.csv) · [Earlier Rust kernel run with SuperLU](results/rust_cpu/previous_direct_steps.csv)

## Reproduce the native run

Use a fresh Python 3.12 environment, a stable Rust toolchain and two checkouts. Start in this directory on the `hawea-mf6-adjoint` branch. Set `DW` to the root of a separate [personal checkout](https://github.com/pdurney93/DarcyWarp/tree/1c1afeb496da683714c2d435e6f4164018b6a404) at `1c1afeb`. Build the extension and import the matching Python source.

```bash
export DW=/absolute/path/to/DarcyWarp-rust
python -m pip install numpy scipy pandas warp-lang==1.17.0 nvtx flopy
python -m pip install "$DW/rust/dw-python"
export PYTHONPATH="$DW"
export DARCY_FLOAT=float64 DARCYWARP_CPU_BACKEND=rust DARCYWARP_CPU_THREADS=4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python run_rust.py --out dw_output/rust --threads 4
```

For the one-thread run, set `DARCYWARP_CPU_THREADS=1` and pass `--threads 1`. The output directory must be new. Each accepted step writes a row to `steps.csv`. The files `p000.npy` through `p258.npy` hold the steady solution and the fifth step of each week to match MF6 output control. Files named `endNNN.npy` hold the last step of each period. All are in NumPy boolean indexing order over `active.npy`.

In the native Krylov solver the unscaled Arnoldi estimate can pass before the true scaled residual is small enough. Reusing the same estimate threshold can end each restart after a single vector. The solver now tightens that threshold after a failed true-residual check. The acceptance tolerances stay fixed.

The native solver uses Newton and FGMRES with a vertical line multigrid V-cycle, current face coefficients, a linear tolerance of 1e-5, restart length 40 and at most 1,500 Krylov iterations. Independent acceptance checks the groundwater equations. A second check compares depth, outflow, exchange and upstream inflow at every reach with the original Python routing calculation on the same heads. The runner blocks SciPy sparse direct factorisation and recovery.

Run [compare_rust.py](compare_rust.py) after both simulations to validate the step sequence and MF6 times and write `weekly.csv` and `comparison.json`. Supply `--warp dw_output` to compare with a completed original run as well.

```bash
python compare_rust.py --run dw_output/rust --model-dir model --pack dw_output/heads
```

[Lossless native snapshots](results/rust_cpu/heads) include both the MF6 output times and true period ends. Each block contains the active mask and float64 vectors keyed by zero-based period. For example, the last block contains `p258` for the MF6 comparison and `end258` for the final state at day 1,807. Reconstruct a grid by assigning the vector to `grid[active]`. The checksums cover the compressed files.

### Time the solver without independent Python checks during the run

Use the optional replay to time native convergence with the same model, tolerances and file outputs. The default runner above performs independent checks every step. Replay reads the archived step log and heads only after the last solve. It requires exact agreement before reporting a successful result. Because floating-point behaviour can vary across platforms, use the default independent run for new systems or solver revisions.

```bash
DARCYWARP_CPU_THREADS=1 python run_rust.py --threads 1 --replay --out dw_output/replay
```

## Other CPU paths

To reproduce the older Rust kernel dispatch path, use a separate environment with [revision 6361c08](https://github.com/pdurney93/DarcyWarp/tree/6361c08d64f9209fc70b9b1558aa8a49555a6e84) and its matching extension on `PYTHONPATH`, the same Python dependencies and CPU settings, and run `python run_rust_dev.py`. This uses the Python Newton driver with Rust kernels, four workers, FGMRES and a five-level vertical line V-cycle. The inexact Newton forcing factor is 1e-5 for steady flow and 1e-8 for transient flow. The log records retries with smaller forcing factors. A direct recovery request stops that attempt before any factorisation.

For the original CPU benchmark, put the root of this repository on `PYTHONPATH`, set `DARCYWARP_CPU_BACKEND=warp` and run [run_dw.py](run_dw.py) from here. That published baseline uses the [SuperLU override](direct.py) for linear solves. For MODFLOW, unpack [hawea-mf6.zip](hawea-mf6.zip) here and run the official MODFLOW 6.6.2 executable from `model/`.

The input and derived output data credit Otago Regional Council. The model was converted to MODFLOW 6 and DarcyWarp and rerun to produce these results. See [original terms](ORC-LICENSE.txt) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
