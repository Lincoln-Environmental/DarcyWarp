# Hāwea through the native Rust interface

[Native runner](run_rust.py) · [Rust solver revision](https://github.com/pdurney93/DarcyWarp/commit/1c1afeb496da683714c2d435e6f4164018b6a404) · [Model and data sources](README.md)

The baseline advances the published three-layer model continuously over 1,807 steps. Both DarcyWarp runners start from the same [steady guess](steady_seed.npz), solve the steady problem, then use their own preceding heads for all 258 transient weeks. The 419 SIMPLE reaches keep their prescribed stages, upstream links and supply limits. The model, pumping and forcing files are unchanged.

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

The output directory must be new. Each accepted step writes a row to `steps.csv`. The files `p000.npy` through `p258.npy` hold the steady solution and the fifth step of each week to match MF6 output control. Files named `endNNN.npy` hold the last step of each period. All are in NumPy boolean indexing order over `active.npy`.

The native solver uses Newton and FGMRES with a vertical line multigrid V-cycle, current face coefficients, a linear tolerance of 1e-5, restart length 40 and at most 1,500 Krylov iterations. Independent acceptance checks the groundwater equations. A second check compares depth, outflow, exchange and upstream inflow at every reach with the original Python routing calculation on the same heads. The runner blocks SciPy sparse direct factorisation and recovery.

## Other CPU paths

To reproduce the older Rust kernel dispatch path, use a separate environment with [revision 6361c08](https://github.com/pdurney93/DarcyWarp/tree/6361c08d64f9209fc70b9b1558aa8a49555a6e84) on `PYTHONPATH`, the same Python dependencies and CPU settings, and run `python run_rust_dev.py`. This uses the Python Newton driver with Rust kernels, four workers, FGMRES and a five-level vertical line V-cycle. The inexact Newton forcing factor is 1e-5 for steady flow and 1e-8 for transient flow. The log records retries with smaller forcing factors. A direct recovery request stops that attempt before any factorisation.

For the original CPU benchmark, put the root of this repository on `PYTHONPATH`, set `DARCYWARP_CPU_BACKEND=warp` and run [run_dw.py](run_dw.py) from here. That published baseline uses the [SuperLU override](direct.py) for linear solves. For MODFLOW, unpack [hawea-mf6.zip](hawea-mf6.zip) here and run the official MODFLOW 6.6.2 executable from `model/`.

The input and derived output data credit Otago Regional Council. The model was converted to MODFLOW 6 and DarcyWarp and rerun to produce these results. See [original terms](ORC-LICENSE.txt) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Saved results

| Workflow | Elapsed (s) | Process CPU (s) | Native solve calls (s) |
| --- | ---: | ---: | ---: |
| MODFLOW 6.6.2 | 637.46 | 611.69 | — |
| Native Rust, 4 threads requested | 545.60 | 481.84 | 314.02 |
| Native Rust, 1 thread | 507.48 | 496.87 | 289.94 |
| Earlier Rust kernels with SuperLU | 1,481.83 | — | — |

The [single-thread run](results/rust_cpu/native_1_timing.json) took 507.48 s including acceptance and routing checks. This was 20.4% less wall time than MF6 on this machine. The [thread comparison](results/rust_cpu/threads.csv) records CPU use and a digest of all saved heads. Rust produced byte-identical snapshots and identical iteration counts for both worker counts. Each digest covers the boolean mask, then the float64 `p` and `end` vectors in period order, concatenated in C order without file headers.

The [four-thread configuration](results/rust_cpu/native_4_timing.json) finished in 545.60 s, including independent checks. The [native solve calls](results/rust_cpu/native_4_steps.csv) account for 314.02 s of that time. The [MF6 process](results/rust_cpu/mf6_timing.json) took 637.46 s. The runs shared a CPU quota with other work. MF6 includes its own input and output. The DarcyWarp timers begin after loading the model and seed. Compare these times as measurements of the supplied workflows.

All 1,807 native steps passed. The maximum independently evaluated relative imbalance was 1.79e-6 and the maximum head residual RMS was 9.43e-7 m. Across [259 saved states](results/rust_cpu/native_4_weekly.csv) the head differences from MF6 were 0.376 mm RMS and 5.659 mm maximum. All 8,400,924 active-cell comparisons were included. The top-layer wet and dry classifications agreed throughout. The [comparison](results/rust_cpu/native_4_comparison.json) also covers the 23 previously archived DarcyWarp states.

[Environment and input hashes](results/rust_cpu/environment.json) · [MF6 step starts and budgets](results/rust_cpu/mf6_steps.csv) · [Earlier Rust kernel run with SuperLU](results/rust_cpu/previous_direct_steps.csv)

Run [compare_rust.py](compare_rust.py) after both simulations to validate the step sequence and MF6 times and write `weekly.csv` and `comparison.json`. Supply `--warp dw_output` to compare with a completed original run as well.

```bash
python compare_rust.py --run dw_output/rust --model-dir model --pack dw_output/heads
```

[Lossless native snapshots](results/rust_cpu/heads) include both the MF6 output times and true period ends. Each block contains the active mask and float64 vectors keyed by zero-based period. For example, the last block contains `p258` for the MF6 comparison and `end258` for the final state at day 1,807. Reconstruct a grid by assigning the vector to `grid[active]`. The checksums cover the compressed files.
