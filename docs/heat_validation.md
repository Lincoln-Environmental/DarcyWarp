# DarcyWarp heat transport verification

15 December 2026 · Solver revision `ca7a53287ddf` · Warp 1.17.0, FP64 CPU

**The largest error against MODFLOW 6 GWE in four saturated tests was 3.00 × 10⁻⁷ °C.** The largest error against the analytical Gaussian on the coarse grid was 3.49 °C. Upstream advection and backward Euler spread a sharp pulse substantially. Changing water storage introduces a separate difference between the two energy equations.

See the [full measurements](heat_validation.json) for all refinements, budgets, worst cell indices, software versions and executable hashes. Temperature differences in K and °C are numerically identical.

## Reproduce

Run from the repository root with the package dependencies and pytest installed. The GWE examples require FloPy and a GWE-capable `mf6` on PATH. The live pytest case skips when those dependencies are absent. The comparison script requires them and fails on a failed simulation, incomplete history or missed tolerance.

```sh
python -m pytest -q tests/test_heat.py tests/test_heat_qualification.py
python -m examples.heat_analytical
python -m examples.verify_heat_stallman
python -m examples.verify_heat_gwe
python -m examples.heat_mf6_matrix
```

The run included 16 passing heat tests with MF6 6.8.2. The full matrix ran independently with 6.6.2 and 6.8.2, using FloPy 3.12.0. Change PATH between runs or pass the absolute executable path to `examples.heat_mf6_matrix.compare`. All GWF/GWE inputs are generated in temporary directories.

## Independent analytical solutions

For saturated tests, $C=(1-n)C_s+nC_w$, $u=qC_w/C$ and $a=k/C$. Here $q$ is Darcy flux. The uniform cases use $n=0.30$, $C_s=2.20$ and $C_w=4.18$ MJ/(m³ K) per phase, with bulk $k=2.2$ W/(m K).

| Test | Coarse RMS (K) | Fine RMS (K) | Last order |
| --- | ---: | ---: | ---: |
| Steady 3D conduction, 6³ to 24³ cells | 0.075298 | 0.004553 | 2.009 |
| Mixed cell at one thermal residence time, 10 to 80 steps | 0.264958 | 0.034310 | 0.993 |
| Simultaneous wetting and extraction, 10 to 80 steps | 0.142157 | 0.017804 | 1.000 |
| Annual saturated Stallman wave, 30 × 120 to 60 × 240 layers × steps | 0.020897 | 0.010630 | 0.975 |

Spatial and temporal orders use $\log_2(e_h/e_{h/2})$. The first three tests isolate space or time. The seasonal test refines both. The mixed-cell error is measured at the endpoint. The accumulating and seasonal tests use every recorded time.

- On the unit cube, set $T=11+f$ with $f=3\sin(\pi x)\sin(2\pi y)\sin(\pi z)$. Apply $6\pi^2 kf$ W/m³ and hold all faces at 11 °C. The discrete sine eigenvalue independently predicts the numerical solution to within 3.1 × 10⁻¹¹ K.
- A six-layer column with nonuniform thickness, two dry layers and prescribed dispersion gives $T_i=T_{top}+F(\sum_{j>i}R_j+R_i/2)$, where $R_i=\Delta z_i/k_i$ and $F=0.12$ W/m². Maximum reconstructed interface flux error was below 2 × 10⁻¹⁴ W/m².
- For mixed-cell heat capacity $B$ in J/K and volumetric inflow $Q_i$, $T-T_i=(T_0-T_i)\exp(-C_wQ_i t/B)$ at fixed inventory. With net accumulation $r=Q_i-Q_o$, the multiplier becomes $[B_0/(B_0+C_wrt)]^{Q_i/r}$. Here $T_i$ is inlet temperature. The latter test increases water from 0.08 to 0.23 m³ with $Q_i/r=3$. Independent cumulative energy discrepancies were below 3 × 10⁻⁸ J.
- The annual wave uses 300 mm/year downward flux and $T=12+6\operatorname{Re}\{\exp(bz+i\omega t)\}$ with depth positive down and $b=(u-\sqrt{u^2+4i\omega a})/(2a)$. The 12 m column starts in the exact periodic state and both end temperatures follow that solution. Maximum saturated error on the finer grid was 0.02525 K.

## Gaussian pulse and numerical spreading

Initial amplitude 10 K, standard deviation 1 m, $q=10^{-5}$ m/s, duration 400,000 s. The infinite-domain solution is a Gaussian displaced 5.98425 m, with $\sigma^2=1+2at=1.62992$ m² and peak rise 7.83279 K. The 40 m domain keeps truncation small. Sampled peaks are cell-centre maxima. Field errors use the analytical solution evaluated at those same centres.

| Cell width (m) | Step (s) | Cell Péclet number | Peak rise (K) | Maximum error (K) | Variance (m²) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5000 | 10,000 | 9.5000 | 4.2994 | 3.4905 | 5.5173 |
| 0.2500 | 5,000 | 4.7500 | 5.3112 | 2.5277 | 3.5736 |
| 0.1250 | 2,500 | 2.3750 | 6.2086 | 1.6294 | 2.6018 |
| 0.0625 | 1,250 | 1.1875 | 6.8781 | 0.9567 | 2.1158 |

Upwinding and backward Euler add $t(|u|\Delta x+u^2\Delta t)$ to the variance on an unbounded uniform grid. All six runs agreed with this prediction to within 4.0 × 10⁻⁷ m². The worst centroid error was below 2.2 × 10⁻⁸ m and the largest relative change in total pulse energy was below 1.2 × 10⁻⁹.

At fixed 0.5 m spacing, quartering the timestep raised the peak to 4.565 K. At fixed 10,000 s, quartering the spacing raised it to 5.560 K. Grid spacing dominated this case. MF6 upstream gave 4.299 K and MF6 TVD gave 5.868 K on the coarse grid. TVD is a comparison of numerical methods only. For peak-sensitive forecasts, refine both spacing and timestep against a project-specific tolerance.

## Matched saturated GWF/GWE runs

For each version the matrix compares 13,654 cell-time temperatures. It checks the heat solver with independently prescribed linear Darcy fluxes and the native flow-to-heat path against separately solved GWF/GWE models. The table shows native errors, rounded to three significant figures. The two versions agree at this precision.

| Case | Cell-time samples | RMS (K) | Maximum (K) |
| --- | ---: | ---: | ---: |
| Advected Gaussian | 3,200 | 6.40 × 10⁻¹² | 2.55 × 10⁻¹¹ |
| Isotropic dispersivity 0.375 m | 1,280 | 2.96 × 10⁻¹² | 1.46 × 10⁻¹¹ |
| 24 layers, vertical reversal | 984 | 3.61 × 10⁻¹⁰ | 2.71 × 10⁻⁹ |
| 9 × 7 × 5 cells, oblique reversal | 8,190 | 3.28 × 10⁻⁸ | 3.00 × 10⁻⁷ |

GWE uses upstream advection, CND with XT3D off, EST and auxiliary injection temperatures through SSM. The dispersion coefficient is $D=0.375|q|/n$ m²/s for the dispersive run. Reversal cases vary porosity, solid heat capacity and conductivity across three materials. The 3D grid uses 1.25 × 0.75 × 0.5 m cells. All three flow components change sign and the inlet changes from 25 to 5 °C.

The native path solves a steady 3D NPF field for each hydraulic period, with the same linear initial and boundary heads as the corresponding analytical field. The thermal history continues through each change of flow. The test exercises conversion from model days to seconds, top-down layers, decreasing row y and non-square cell areas. These cases prescribe steady hydraulic fields. The storage tests below use transient hydraulic solves.

The maximum native versus prescribed-flow temperature difference was below 4.3 × 10⁻¹² K. The gate against MF6 is 10⁻⁶ K. GWF heads matched the prescribed linear fields within 6.2 × 10⁻¹⁰ m. Independently summing $CV(T-T_0)$ and subtracting integrated inlet minus outlet heat at every step gave a worst absolute discrepancy below 0.00022 J for native transport, less than 1.6 × 10⁻¹² of gross heat input. Applying the same prescribed fluxes to MF6 temperatures gave at most 5.61 J, or 5.8 × 10⁻⁹ of gross input. That check includes differences in computed hydraulic fluxes. The separate, original 30-cell warm-front example also matched MF6 6.8.2 within 2.5 × 10⁻¹¹ K.

## Where storage changes the result

Inject 30 °C water for 20 days into an insulated 10 m³ cell initially at 10 °C. Area is 1 m². The convertible GWF head rises from 2 to 8 m. The deliberately large elastic stress case raises confined head from 12 to 16 m with $S_s=0.01$ m⁻¹. Injection is constant within each run and depends on the storage coefficient.

| Case | Warp final (°C) | MF6, 20 steps (°C) | MF6, 80 steps (°C) | Ideal GWE limit (°C) |
| --- | ---: | ---: | ---: | ---: |
| Specific yield 0.30 | 15.916955 | 15.916956 | 15.916956 | 15.916955 |
| Specific yield 0.15 | 13.472081 | 13.204202 | 13.213985 | 13.217244 |
| Confined elastic storage | 11.129272 | 11.163433 | 11.162165 | 11.161743 |

The native 3D NPF solution matched the cumulative heat balance to within 2.2 × 10⁻¹⁴ K. A second calculation used the 2D unconfined Newton solver on a 4 × 5 grid with 2 m cells, 10 m bulk thickness and the same injection per area as recharge. Its largest error across the four convertible histories was below 10⁻¹² K. Both compare the complete temperature histories. The confined elastic test uses 3D NPF only.

Let $B_s=(1-n)VC_s$ and $B_0=B_s+C_w W_0$. Warp tracks water-equivalent inventory $W_0+Qt$, giving

$$
T(t)=\frac{B_0 T_0+C_wQt T_i}{B_0+C_wQt}.
$$

The [GWE EST implementation](https://github.com/MODFLOW-ORG/modflow6/blob/6.8.2/src/Model/GroundWaterEnergy/gwe-est.f90#L228-L240) computes end water from saturation and reconstructs start water using the step storage change. For this injection-only case, with $s_j$ read from GWF DATA-SAT,

$$
T_j=T_{j-1}+\frac{C_w Q\Delta t}{B_s+C_w n V s_j}(T_i-T_{j-1}).
$$

Both MF6 versions match this recurrence within 3.4 × 10⁻¹⁴ K. For a linear, unsmoothed water table the continuous limit is $T_i+(T_0-T_i)(1+gC_wQt/B_0)^{-1/g}$ with $g=n/S_y$. For confined flow $g=0$ and the factor becomes $\exp(-C_wQt/B_0)$. MF6 Newton saturation smoothing shifts the matched case by less than 0.000001 K.

**The difference at $S_y=0.15$ persists under timestep refinement.** The limiting difference is about 0.255 K for this stress case. With elastic storage the limiting difference is about 0.0325 K in the other direction. Use a common storage convention before treating one result as a reference for the other. The tests gate each balance separately and require cross-model storage parity only for matched specific yield and porosity.

## Scope

These are deterministic verification problems for passive sensible heat with local thermal equilibrium. They cover discretisation, coupling and energy conservation within the stated conditions. They provide no field calibration, CUDA verification, phase-change physics or density and viscosity feedback. The coarse pulse and unequal-storage cases remain recorded in the results even when their discrete equations pass.
