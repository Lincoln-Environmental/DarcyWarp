# Higher-order heat advection in DarcyWarp

**Use `advection="tvd"` for sharper thermal fronts.** The directional limiter reduced RMS error by a factor of 17.2 on the 20³ manufactured oblique-flow test. For a comparison with MODFLOW 6 GWE's TVD scheme, choose `advection="mf6_tvd"`. Existing calls continue to use `"upwind"`.

```python
from DARCY_WARP_PACKAGE.heat import HeatProperties, HeatSolver

heat = HeatSolver(grid, HeatProperties(0.3), 10.0, advection="tvd")
```

The same keyword works on the [native bridge](heat.md).

```python
from DARCY_WARP_PACKAGE.heat import DarcyHeat, HeatProperties

bridge = DarcyHeat(water, HeatProperties(0.3), 10.0,
                   time_unit_seconds=86400.0, advection="tvd")
```

The choice applies to transient and steady heat. The flow solution, water-equivalent storage, conductivity and mixing rules are unchanged. The time discretisation remains **first-order backward Euler**. Reduce the thermal timestep as well as the grid spacing when peak temperature matters.

## Reconstruction and solve

For an interior face with upstream neighbour $U$, donor $P$ and receiver $D$, the directional scheme takes the following increments over half the donor width.

$$
a=\frac{w_P(T_P-T_U)}{w_U+w_P},\qquad b=\frac{w_P(T_D-T_P)}{w_P+w_D}.
$$

For like signs, the temperature increment at the face is $2ab/(a+b)$. Its magnitude is bounded by both the downstream jump and $\min(1,|Q_{UP}/Q_{PD}|)|T_P-T_U|$. This limits outgoing antidiffusion at splits or where cell sources increase throughflow. Opposing or zero slopes, a missing upstream cell, masks and reversed upstream flow give a zero correction. Advective inflows use the specified temperature. Outflow and extraction use the donor cell temperature.

The [MF6 TVD rule](https://github.com/MODFLOW-ORG/modflow6/blob/6.8.2/src/Model/TransportModel/InterpolationScheme/TVDScheme.f90#L93-L123) selects the largest incoming internal discharge into the donor across all axes. Its limiter uses the midpoint of the donor and receiver centres, with the two jumps scaled by their respective centre spacings. The `mf6_tvd` option follows that rule. Equal largest inflows here resolve in logical face order, which can differ from MF6 connection order. Neither scheme guarantees a discrete maximum principle on arbitrary multidimensional fields.

Each face has one signed heat correction and two derivatives. Warp kernels evaluate the nonlinear residual and the Jacobian action on the selected device. Damped Newton steps use a [matrix-free Krylov solver](heat_gpu.md) and two Jacobi sweeps with the upwind operator. The residual is recomputed with new limiter values at every trial. A failed solve leaves the committed heat state unchanged. There is no temperature clipping or automatic scheme change.

- `maximum_nonlinear_iterations` defaults to 30 Newton updates. `maximum_iterations` limits each linear solve.
- `HeatBudget.iterations` totals the Krylov iterations. `nonlinear_iterations` counts Newton updates. `residual_w` is the final equation residual norm.
- Extra persistent TVD fields occupy approximately 24 bytes per structured face and 24 bytes per cell, plus 4 bytes per cell for the strongest-inflow index in `mf6_tvd`. Upwind allocates none of these fields.

## Verification on Warp CPU

Measured 15 December 2026 with Warp 1.17.0 in FP64. See the [measurements](heat_tvd.json) and [baseline derivations](heat_validation.md). CUDA parity tests were added and skipped on this CPU-only host.

### Analytical checks

The 1D steady target is $T=-3\cos(\pi x)$ on a unit interval with Darcy flux $10^{-5}$ m/s. The unit cube uses $T=-3\cos(\pi x)-1.5\cos(\pi y)+\cos(\pi z)$ and flux $(8,-4,2)\times10^{-6}$ m/s. Cell power is the exact net outward advective and conductive heat rate. Inflow uses the prescribed face temperatures and the conductive end flux is zero. These cases isolate spatial errors.

| RMS temperature error (°C) | Upwind | Directional TVD | MF6-style TVD |
| --- | ---: | ---: | ---: |
| 1D, 96 cells | 0.034176 | 0.000258 | 0.000258 |
| 3D, 5³ cells | 0.44900 | 0.16775 | 0.19472 |
| 3D, 10³ cells | 0.24450 | 0.03658 | 0.07822 |
| 3D, 20³ cells | 0.12838 | 0.00745 | 0.03874 |

The last directional refinement gave orders 2.09 in 1D and 2.30 in 3D. These are smooth test cases. At extrema and discontinuities the limiter can return to first order.

The Gaussian transect uses a 10 K initial rise, standard deviation 1 m, Darcy flux $10^{-5}$ m/s and duration 400,000 s. The analytical continuous peak rise is **7.8328 K**. Max errors compare individual cell centres with the analytical solution at those centres.

| Width (m) | Step (s) | Upwind peak (K) | TVD peak (K) | Upwind max error (K) | TVD max error (K) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5000 | 10,000 | 4.2994 | 5.8679 | 3.4905 | 1.9145 |
| 0.2500 | 5,000 | 5.3112 | 6.8033 | 2.5277 | 1.0302 |
| 0.1250 | 2,500 | 6.2086 | 7.3149 | 1.6294 | 0.5208 |
| 0.0625 | 1,250 | 6.8781 | 7.5724 | 0.9567 | 0.2617 |

The coarse TVD peak remains 25% low. Its centroid error was 0.0110 m and fell to 0.000014 m on the finest grid. Upwind preserved the centroid more closely on this case. For the 60-layer, 240-step seasonal solution at 300 mm/year, saturated TVD RMS error was 0.01046 °C.

The signed square pulse spans −5 to 15 °C at cell Péclet number 1,045. After six steps the flow reverses for six more steps. At thermal Courant numbers 0.3, 1.5, 4 and 10, the largest excursion outside the initial range was below 4 × 10⁻¹¹ K, the largest single-step increase in total variation was below 1.5 × 10⁻¹⁰ K and the cumulative energy discrepancy was below 0.001 J. This checks stability and conservation. A large Courant number still smears the front in time.

### Live MODFLOW 6

Both MF6 6.6.2 and 6.8.2 ran with FloPy 3.12.0. Each comparison includes 13,654 cell-time values from the native bridge. Results below are maximum temperature differences against GWE TVD in °C.

| Case | Directional TVD | MF6-style TVD |
| --- | ---: | ---: |
| Gaussian | 2.17 × 10⁻¹¹ | 2.17 × 10⁻¹¹ |
| Isotropic dispersion | 2.87 × 10⁻¹¹ | 2.87 × 10⁻¹¹ |
| Vertical reversal | 3.00 × 10⁻⁹ | 3.00 × 10⁻⁹ |
| Oblique 3D reversal | 0.37443 | 3.12 × 10⁻⁷ |

The two definitions of upstream agree for the single-axis examples. The oblique case exposes their difference. The 10⁻⁶ K parity criterion applies to matching stencils. Both options must pass the energy checks and agree with the corresponding prescribed-flow run. The storage stress tests retain the [previously measured GWE inventory difference](heat_validation.md#where-storage-changes-the-result).

### Cost

A single warmed CPU run used 13,824 cells, 12 steps of 10,000 s and identical prescribed 3D flow. Timing covers `HeatSolver.advance`, including input preparation and budget checks. It excludes hydraulic solves, construction, compilation and field export. These measurements describe this grid and host only.

| Scheme | Seconds | Total Krylov iterations | Total Newton updates |
| --- | ---: | ---: | ---: |
| `upwind` | 0.421 | 199 | 0 |
| `tvd` | 0.724 | 211 | 54 |
| `mf6_tvd` | 0.729 | 225 | 54 |

## Reproduce

Run from the repository root with the package dependencies, pytest and FloPy installed. Place the desired MF6 executable on PATH for the live checks and repeat with the second executable.

```sh
python -m pytest -q tests/test_heat*.py
python -m examples.verify_heat_tvd
python -c 'from examples.verify_heat_tvd import transient_cost; print(transient_cost())'
```

```python
from examples.heat_mf6_matrix import compare
from examples.verify_heat_stallman import seasonal_column

for mode in ("upwind", "tvd", "mf6_tvd"):
    print(compare(advection=mode))
for n in (30, 60):
    print(seasonal_column(n, 4*n, advection="tvd"))

```
