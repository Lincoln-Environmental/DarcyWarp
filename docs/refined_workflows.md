# Advanced refined-grid workflows

The [validation report](refined_validation.pdf) compares three refinement
methods on Warp CPU in FP64. The [input grids](grid_refinement.md) use metres.
Groundwater rates use model time units. The transport API uses seconds.

## Choose a transport scheme

The native-order solvers use `(layer, row, column)` for DIS and
`(layer, leaf)` for DISV. They take the same accepted water receipt.
Layer zero is the top layer. `DarcyHeat` retains its original ascending
coordinate convention on structured grids. Use `RefinedHeat` for a single
native-order API on all three meshes.

```python
from DARCY_WARP_PACKAGE import DarcyTransport, RefinedHeat
from examples.refined_transport import layout, DAY, THERMAL, CONCENTRATION, TEMPERATURE

case = layout("quadtree")
water = case.water("cpu")
options = dict(time_unit_seconds=DAY, device="cpu", advection="muscl")
salt = DarcyTransport(water, 0.30, 0.1, dispersivities_m=(0.15, 0.015), **options)
heat = RefinedHeat(water, THERMAL, 10., **options)

mass = salt.advance_many(water, steps=6, duration_s=10800.,
                         package_concentrations=CONCENTRATION)
energy = heat.advance_many(water, steps=6, duration_s=10800.,
                           package_temperatures=TEMPERATURE)
print(salt.concentration.max(), heat.temperature.max())
print(mass[-1].mass_error, energy[-1].error_w)
```

| Option | Use |
|---|---|
| Default | Backward Euler with upstream advection and XT3D face gradients. Use this for matching MF6 discretisations. |
| `bounded=True` | A monotone two-point predictor and a limited, conservative XT3D correction on transient intervals. |
| `advection="muscl"` | Also reconstruct the transported value at the donor face with a least-squares slope. The shared limiter is automatic. |
| `dispersion_m2_s` | Isotropic diffusivity in m²/s. For heat this goes in `HeatProperties`. |
| `dispersion_tensor_m2_s` | Add a symmetric positive semidefinite 3 × 3 tensor, constant or broadcast over the grid. |
| `dispersivities_m=(aL, aT)` | Compute mechanical dispersion from each receipt's seepage velocity, instead of supplying a tensor. |
| `conductivity_tensor_w_m_k` | Add a conductivity tensor to the scalar bulk thermal conductivity, in W/(m K). |

Tensor axes point east, north and up, including on DIS grids with decreasing
row coordinates. Velocity reconstruction averages opposite sides after
summing all subfaces. Advection uses the actual signed subface rates.
The mechanical dispersion tensor is
`aT |v| I + (aL − aT) vvᵀ / |v|`, with zero contribution at rest.
Fixed scalar boundaries use the normal material coefficient.

The limiter computes how much each cell can gain or lose within the old and
predicted neighbour extrema. Each subface uses the smaller allowance from
its two cells. The two balances therefore receive exactly opposite
corrections. Simple clipping would change the global mass. The limiter
trades accuracy for bounds near sharp transitions. Use a finite timestep
for the correction. A steady bounded heat solve uses the monotone predictor.
For a steady rotated tensor use the default implicit scheme.

## Water storage and dry cells

- `storage="mobile"` is the solute default. The change in mobile inventory
  must account for groundwater storage. For a gravity-only unconfined
  aquifer set effective porosity to the specific yield. The mobile
  inventory uses the same Newton saturation as STO-SY. Conductivity uses
  physical saturation. Incompatible porosity or elastic storage still
  raises an error.
- `storage="equilibrated"` accumulates hydraulic storage over time. This is
  the native heat default. Use it when the extra stored water participates
  in mixing.
- `storage="mf6"` implements the interval convention in
  [GWT MST](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterTransport/gwt-mst.f90#L243)
  and [GWE EST](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterEnergy/gwe-est.f90#L230).
  The starting volume is the final pore volume minus accepted uptake
  during the interval. With elastic storage, consecutive interval
  inventories can differ at the shared time boundary.

Solute leaving a drying cell is counted in the exit flux. New mass added
to an isolated dry cell remains in `salt.retained_mass`, contributes to
the mass budget and dissolves on rewetting. Checkpoints include retained
mass. A dry heat cell still has solid heat capacity.

## Channel transport

`StreamTransport` couples a native-order scalar solver to one or more
SFR networks in the accepted receipt. Use one instance per scalar. Inflow
values can be scalar or in the reach order of
`water.package_entries["sfr"].identifiers`.

```python
from DARCY_WARP_PACKAGE import StreamTransport

# For a water receipt recorded with SFR, build salt and heat as above.
stream_solute = StreamTransport(water, salt, initial=0.1)
stream_heat = StreamTransport(water, heat, initial=10.)
sm = stream_solute.advance(water, duration_s=300., inflow=1.,
                            packages={"chd": 0.2})
se = stream_heat.advance(water, duration_s=300., inflow=20.,
                          packages={"chd": 12.})
print(stream_solute.state, stream_heat.state, sm.error, se.error)
```

The example assumes CHD is the only other inflow. Omit `duration_s` for
transient water. See [the complete routed MF6 case](../examples/refined_mf6.py)
for channel construction. The channel solve mixes upstream flow, external
inflow, rainfall, runoff and gaining reaches, then iterates with the aquifer
until the exchange balances. The channel and aquifer commit together.
The routing inventory follows the endpoint water transfers. Supply
`initial_volume` in m³ if the initial channel water volume is known.
Negative channel inventories cause a failed step.

The new routing models dissolved solute and sensible heat. Evaporation
carries sensible heat and leaves solute behind. `loading_rate` adds
mass/s or W per reach and can represent specified surface heat exchange.
The MF6 SFE comparison used zero streambed conduction. The channel model
does not calculate atmospheric fluxes, reactive chemistry or conductive
exchange through a streambed.

## Moving between grids

Call `adapt_grid` at an accepted period boundary to mark cells using the
solution. It refines the marked footprint and allows the rest to coarsen.
Map the previous head and material fields to the new flow grid. Re-intersect
wells and streams from their physical coordinates. Solve the next groundwater
interval using that remapped starting head.

```python
from DARCY_WARP_PACKAGE.refined_transfer import adapt_grid, transfer_state

new_grid = adapt_grid(old_grid, salt.concentration, threshold=0.2,
                      base_size=10., cell_size=2.5, buffer=5., method="quadtree")
start = new_grid.remap(water.head_end, source=old_grid)
# Build the new hydraulic model and record its next interval as new_water.
new_salt = DarcyTransport(new_water, 0.30, 0., **options)
transfer_state(salt, new_salt, old_grid=old_grid, new_grid=new_grid, receipt=new_water)
```

Use the same call for heat with a fresh `RefinedHeat`. Overlap weights
transfer extensive water, dissolved plus retained mass, and water plus
solid energy. The new solver inherits the clock. The extent and vertical
layer count must stay fixed. A transfer that loses inventory to inactive
cells or violates the new mobile pore volume fails before commit.
This API remaps aquifer state. A changed SFR network needs its own
reach initialisation.

## Particles and adjoints

```python
from DARCY_WARP_PACKAGE import LocalParticleTracker

tracker = LocalParticleTracker(case.grid, water, porosity=0.30, device="cpu")
paths = tracker.track([[6.1, 4.2, 1.5]], duration=0.1)
print(paths.position, paths.cell, paths.status)
```

The local tracker integrates the linear Pollock velocity between opposite
face averages. At a split face the exit coordinates select the neighbour.
Time uses the flow model's units. `backward=True` reverses the signed flow.
`sink` means a particle entered an extracting cell, `blocked` means no wet
outgoing subface was available and `limit` marks the crossing cap. A
particle that finishes its interval has status `active`. Check these
flags where opposite flows share a coarse side.

- `model.adjoint(result, dJ_dhead)` returns source, recharge, previous head,
  prescribed head and log conductivity gradients. Conductivity has a
  leading x, y, z axis. The flow adjoint keeps active sets fixed. SFR uses
  centred differences of the channel operator for each coupled groundwater
  cell, including downstream effects.
- `salt.adjoint(dJ_dc)` or `heat.adjoint(dJ_dt)` returns gradients for the
  previous field, additive source rate and oriented water flux on a wet
  implicit upwind step. The inventory and material coefficients are fixed.
  Save a checkpoint for each backward step. Limited or dry steps lack a
  differentiable linear map and reject this call.

## Device execution

`advance_many` processes repeated equal steps on one steady receipt with
constant inflows and no exterior scalar boundaries. It supports both
upwind and limited transport. The first step is independently audited on
the host. Subsequent steps reconstruct and reduce flux residuals on the
device. A failure restores the original checkpoint. Ordinary `advance`
supports changing, drying or boundary-driven problems.

For changing confined flow on a local grid, use
`DARCY_WARP_PACKAGE.resident_series.solve_series` with a sequence of
`PumpingPeriod` records. It accepts fixed CHD heads, changing WEL and
GHB lists, confined specific storage and one inflow value per package.
It uses native MF6 storage, upstream advection and isotropic diffusion.
Only sparse stresses, small convergence reports and requested outputs
cross the device boundary during the run. The result contains final
fields and optional observation histories indexed by period, cell and
quantity. See `changing_resident` in the [coupled example](../examples/refined_mf6.py).
The general path for other packages retains its independent host audit.

## Reproduce the validation

Install the validation extras in a checkout. Put a pinned USGS MF6 6.6.2
binary and NVIDIA's `ptxas` on PATH for the respective checks. The
numerical cases and compilation are independent. The published report
includes the [measured arrays and metrics](validation/refined).

```sh
python -m pip install -e '.[test,validation]'
DARCY_FLOAT=float64 DARCYWARP_TEST_CPU_ONLY=1 python -m pytest -q \
  tests/test_refinement_validation.py tests/test_refined_transport.py \
  tests/test_refined_extensions.py
python -m examples.refined_validation results --device cpu
python -m examples.benchmark_refined_transport --device cpu --size .125 --output results/timing.json
python -m examples.compile_refined_cuda --arch 80 --output results/cuda.json
python -m examples.refined_report results refined_validation.pdf
```

The assembly log for SM80 showed register spills in existing hydraulic
SFR routing kernels. The newly added particle, limiter, pumping series
and repeated-step kernels assembled without spills. A GPU profiler is
needed to determine their impact on runtime.

The plotting command can also read `docs/validation/refined` directly.
To run the numerical suite on an NVIDIA GPU, select `--device cuda:0`
and set `WARP_DEVICE=cuda:0` for pytest with the CPU override disabled.
CUDA compilation checks generated code. It cannot establish GPU accuracy,
runtime, memory usage or graph capture on a particular driver.
