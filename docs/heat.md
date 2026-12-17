# Passive heat transport in DarcyWarp

For rectilinear, block and quadtree models, see [solute and heat on
refined grids](grid_refinement.md#solute-and-heat-on-refined-grids).
`DarcyTransport` and `DarcyHeat` consume the accepted groundwater
transfers directly. Local arrays use top-first `(layer, leaf)` order.
The structured interfaces below retain their existing coordinate conventions.

Run `python -m examples.native_heat` for a 20-day warm front driven by a 3D NPF solve. Enable water recording before solving. For a steady 3D model with metre and day units and only CHD inflow, the pattern is

```python
from DARCY_WARP_PACKAGE.heat import DarcyHeat, HeatProperties

model.enable_water_receipts()
head, info = model.solve()
water = model.accepted_water_receipt(head=head, info=info)
bridge = DarcyHeat(water, HeatProperties(porosity=0.3), 10.0,
                   time_unit_seconds=86400.0, device="cpu")
report = bridge.advance(water, duration_s=21600.0,
                        package_temperatures={"chd": 24.0})
print(bridge.heat.temperature, report.error_j)
```

Omit `duration_s` on a steady receipt for a direct steady thermal solve. For transient flow, pass each [accepted receipt](transport-receipts.md) in sequence. Each contributes its own timestep. Use `bridge.checkpoint()` and `bridge.restore(saved)` for replay. Original flow results are read-only. Advancing heat does not rerun groundwater.

## Hydraulic coupling

- The thermal domain is fixed, including the solid matrix above a moving water table. Horizontal 2D requires an explicit uniform total `thickness_m`, including any unsaturated portion. The model resolves a single temperature over that thickness. Orthogonal 3D layers may have nonuniform vertical spacing. Column-dependent interfaces and vertical pass-through connections are rejected.
- The first physical saturated volume times porosity sets the initial water inventory. Each transient step adds the accepted hydraulic accumulation, including elastic storage. This water-equivalent convention keeps the heat budget consistent with the water equation when specific yield differs from porosity. It assumes locally equilibrated storage and constant water heat capacity. It does not resolve capillary retention above the water table. A negative inventory stops the step. Physical saturation controls conductivity independently.
- Use the keys in `water.source_components` for per-package inflow temperatures. Scalars and arrays in native model order are supported. Simultaneous positive flows from different packages are mixed by gross injection rate. Provide the flow-weighted temperature for coincident entries in one package. Alternatively supply `injection_temperature` in thermal order for the combined inflow. Withdrawals leave at cell temperature. This includes the sensible heat carried by ET. Stream exchange can use supplied stream temperatures. Channel energy routing is outside this implementation.
- The converter uses the accepted face, package and storage records on the host. Warp performs the energy solve on the selected device. Set `row_order="decreasing_y"` for north-to-south input rows. Native positive-down vertical flows are reversed on conversion. Thermal arrays increase upwards and towards positive y.

## Heat equation and units

A cell has one temperature for water and solid at local thermal equilibrium. At a reference of 0 °C its sensible energy in joules is

$$
E = [(1-n) V C_s + W C_w] T.
$$

Here $V$ is bulk volume, $W$ is the conservative water-equivalent volume in m³ and $n$ is porosity. The default volumetric heat capacities are $C_s = 2.2$ and $C_w = 4.18$ MJ/(m³ K) per phase. Inputs use J/(m³ K). The effective conductivity in W/(m K) is

$$
k = k_{dry} + (k_{sat}-k_{dry})\theta/n + C_w\theta D.
$$

The defaults are 0.35 dry and 2.2 saturated. The optional isotropic dispersion coefficient $D$ defaults to zero. Supply it in m²/s. The solver does not derive it from velocity. Porosity, solid capacity, both conductivities and dispersion may vary spatially. The default values illustrate the API and need site-specific review.

The implicit finite-volume balance uses harmonic normal resistances and one shared flux per face. An FP64 Krylov solver computes a temperature increment. Each step checks cell water balance, the equation residual and a separate global energy budget before committing. Failed steps leave the committed temperature unchanged. Temperature has no feedback on flow. Phase changes, vapour transport, latent heat and radiative exchange are excluded.

## Warp execution

CUDA selects resident FP64 GMRES and requests conditional graph replay by default. CPU retains reference FGMRES. Set `linear_solver="resident"` to exercise the new path on CPU, `linear_solver="reference"` to select the original solver, or `use_graph=False` to disable capture. See the [benchmark and verification results](heat_gpu.md).

## Choosing heat advection

Pass `advection="tvd"` to `HeatSolver` or `DarcyHeat` for directional van Leer reconstruction. Choose `advection="mf6_tvd"` for the strongest-inflow rule used by MODFLOW 6 GWE. Both use an implicit nonlinear solve with backward Euler time integration. The default `advection="upwind"` retains the original first-order linear scheme. See the [TVD examples, accuracy and CPU timings](heat_tvd.md).

## Direct heat solver

Use `HeatSolver(grid, properties, initial_temperature, device="cpu")` from the heat module with the native transport grid. Call `advance(duration_s, ...)` for transient heat or `advance(None, ...)` for a steady solution. Each connected component needs an inflow or fixed temperature for steady heat. The direct solver takes scalar or broadcastable cell fields in ascending `(z, y, x)` order. Masked output cells are zero.

| Argument | Meaning |
| --- | --- |
| `water_start`, `water_end` | Water inventory in m³/cell. Initially saturated by default. Later steps default to unchanged committed inventory. |
| `theta_end` | Physical water fraction for conductivity. Defaults to end inventory divided by bulk volume. |
| `qx`, `qy`, `qz` | Face discharges in m³/s with one extra entry along the normal axis. Positive towards increasing indices. |
| `injection`, `extraction` | Separate nonnegative cell rates in m³/s. |
| `injection_temperature` | °C required at positive cell inflows. |
| `inflow_temperatures` | Advective inflow temperatures by side, in °C. Outflow carries cell temperature. |
| `temperature_boundaries` | Conductive face temperatures by side, independent of advective inflows. |
| `heat_flux` | Inward heat flux by side in W/m². All unassigned sides are thermally insulated. |
| `power_w` | Signed heat source per active cell in W. |

Side names are `xmin`, `xmax`, `ymin`, `ymax`, `zmin`, `zmax`. Side arrays omit the normal axis. A side accepts either prescribed temperature or prescribed heat flux. Native bridges supply the water quantities automatically and accept thermal forcing only.

The returned budget gives rates in W. The residual is storage minus advective inflow plus advective outflow minus inward conductive heat and applied power. Multiply by step seconds for joules or use `error_j` on transient steps. The solver rejects an imbalance larger than 1e-8 W plus 1e-9 times the sum of absolute cell budget terms.

## Reproduce the checks

See the [analytical and MODFLOW 6 verification report](heat_validation.md) for refinement studies, transient storage differences and the limits of upstream advection.

From the repository root with its dependencies installed, run

```sh
python -m pytest -q tests/test_heat*.py
python -m examples.verify_heat_tvd
python -m examples.native_heat
python -m examples.verify_heat_stallman
python -m examples.verify_heat_gwe
```

The last command additionally needs FloPy and an `mf6` executable on PATH. The measurements below used Python 3.12, Warp 1.17.0 on CPU, FloPy 3.12.0 and MODFLOW 6.8.2. CUDA was unavailable.

| Check | RMS temperature error | Maximum absolute error |
| --- | ---: | ---: |
| Native flow and heat against GWF/GWE | 6.252e-12 °C | 2.424e-11 °C |
| Seasonal solution, 30 layers and 120 steps | 0.02090 °C | 0.04903 °C |
| Seasonal solution, 60 layers and 240 steps | 0.01063 °C | 0.02525 °C |

The GWE case compares every cell at all 80 six-hour steps of a 30 m saturated transect. Inlet water is 24 °C, the initial temperature is 10 °C and the Darcy flux is 2e-6 m/s. The maximum absolute heat imbalance was below 6.7e-10 W. The matched upstream schemes share numerical diffusion. This comparison tests implementation agreement on a uniform saturated grid.

The seasonal case uses the Stallman harmonic solution with 300 mm/year downward flux, a 12 m column and a 12 ± 6 °C surface cycle. Exact profiles initialise the column and prescribe both end temperatures. Errors include every layer and step of one annual period. The test checks refinement against a continuous solution. Additional tests cover a Fourier mode, an advected Gaussian, dry conduction, rewetting, overlapping sources and sinks, and failed solves.
