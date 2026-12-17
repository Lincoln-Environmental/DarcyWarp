# Refining a grid around wells and streams

For a layered groundwater model, start with **rectilinear DIS**. A well can
sit in a small cell while the rest of the domain uses progressively larger
cells. Every narrow row and column crosses the whole domain. A long diagonal
stream can therefore make most of a DIS grid fine. Use [blocks or a
quadtree](#blocks-and-quadtree) for local refinement along a reach. Check
the cell count before constructing layer arrays.

![A fine uniform mesh, a stretched rectangular mesh, blocks and a quadtree around the same well and stream](grid_refinement.png)

## Build and solve

Install `python -m pip install -e ".[grid,mf6]"` from a checkout. Shapely 2 is
needed for the feature builder, local geometry and polygon overlays. Importing
a DIS workspace or passing widths directly to the solver needs no GIS library.

The following example uses metres, days and one 10 m confined layer.
The pumping rate is a signed volume per day. The bed conductance per metre is
bed conductivity times channel width divided by bed thickness.

```python
import numpy as np
from DARCY_WARP_PACKAGE import GridBuilder, Model3DInputs

well = (835., 525.)
stream = [(150., 420.), (750., 580.), (1450., 650.)]
builder = GridBuilder(extent=(0., 0., 1600., 1200.), base_size=50.)
builder.refine_points([well], cell_size=10., radius=75.)
builder.refine_lines([stream], cell_size=20., buffer=25.)
grid = builder.build(max_growth_ratio=1.5, max_cells=100_000)
print(grid.summary(layers=1))

shape = (1, grid.ny, grid.nx)
k = np.full(shape, 20.)
fixed = np.zeros(shape, dtype=bool)
fixed[:, :, [0, -1]] = True
z = np.broadcast_to(np.array([10., 0.])[:, None, None], (2, *shape[1:]))
wells = grid.well_entries([(*well, 0, -500.)])
model = Model3DInputs(dx=grid.delr, dy=grid.delc, z_interfaces=z,
    active=np.ones(shape), bc_mask=fixed, bc_values=np.full(shape, 12.),
    initial_head=np.full(shape, 12.), kx=k, ky=k, kz=k, wel_entries=wells)
rivers = grid.line_entries(stream, layer=0, conductance_per_length=0.4,
                           levels=lambda s: (12. - 0.0001*s, 8.))
with model.build_solver(device="cpu") as solver:
    solver.update_riv_entries(rivers)
    head, info = solver.solve(acceptance_mode="independent")
    if not info["converged"]:
        raise RuntimeError(info["stop_reason"])
    print(head[wells[0][0]])
```

Use `device="cuda:0"` on a CUDA machine. For existing array-based code,
pass `**grid.solver_kwargs` to `WarpDarcySolver3D` along with `nz`,
`formulation="mf6_6_6_2_npf"` and `implementation="fast"`. Call
`build_from_layers` with explicit interfaces. Scalar widths and old
uniform `.dw` setups still work. The legacy Cartesian builder and the
standalone 2D solver keep their original uniform-grid requirements.

## Spatial conventions and transfer

- Use projected coordinates in one length unit. The extent is
  `(xmin, ymin, xmax, ymax)`. The origin is at the lower left, column zero
  is west and row zero is north, as in MF6 DIS. `delr` has one width per
  column and `delc` one height per row. `world_to_cell(x, y)` returns
  zero-based row and column. Points exactly on an interior edge go east
  or south. Use `row_order="decreasing_y"` for transport or heat receipts
  in this orientation. Native imports preserve row order and the DIS
  origin and angle. The spatial helper `imported_model.grid` requires
  unrotated coordinates.
- `refine_points`, `refine_lines` and `refine_polygons` accept iterables of
  coordinate pairs, polylines and polygon rings respectively, or corresponding
  Shapely objects. Requests are clipped, projected onto both axes and combined
  by minimum size. The builder pads each projection by one target width and
  limits adjacent growth by integrating a piecewise linear spacing function.
  It attempts to centre one finest well, breaking ties by x then y. Domain
  edges and the growth limit take precedence. With a growth limit of one,
  the finest requested spacing applies across the domain.
- `summary(layers=..., bytes_per_cell=...)` reports total cells, maximum
  plan aspect ratio and an optional byte estimate. Use bytes per cell measured
  on your own solver, precision, history length and device. `max_cells` caps
  cells per layer. The builder warns above four times the base grid count.
- Use `grid.remap(field, source=old_grid)` for a conservative area mean
  such as recharge depth, or `extensive=True` to partition a distributed
  total by area. Both grids must cover the same extent. Supply finite
  fields in (..., row, column) order. Reconstruct geology, IDOMAIN, CHD,
  screen assignments and barriers from their physical definitions. An area
  mean of K need not preserve effective transmissivity.
- Relocate wells from coordinates and preserve each screened volumetric
  rate. For DRN and RIV use `line_entries` with a function of distance from
  the original upstream end returning `(elevation,)` or `(stage, bottom)`.
  For GHB sum conductances and conductance-weighted external heads per cell.
  Imported list conductances are already integrated and stay unchanged.
  `intersect_polygon` gives row, column and overlap area arrays.
- For a single directed channel use `grid.stream_network(stream, layer=0,
  upstream_bed=10., slope=.001, width=3., bed_k=.1, bed_thickness=.5,
  manning_n=.035)` to create a chain of native SFR reaches. Recompute
  downstream routing and forcing from the original network for confluences,
  diversions or gaps. A clipped line retains upstream chainage. Multiple
  visits to a cell remain separate reaches. No feature positions can be
  recovered automatically from coarse MF6 cell IDs alone.

## Numerical implementation

Across an x face of span W the full-thickness conductance is
`W / (dx_left/(2 Kx_left b_left) + dx_right/(2 Kx_right b_right))`.
The y direction uses both row heights and the column width. Vertical faces
and pass-through links use the shared plan area. The two cells see equal
and opposite fluxes. Existing NPF saturation, HFB, STO and active-cell
rules still apply.

Assembly computes the reciprocal face arrays once per geometry or K update.
The seven-point operator and K-cycle keep their structured indices. Stretched
storage coefficients absorb area on upload, allowing the existing Warp kernel
to use the scalar time multiplier. Scheduled recharge uses one persistent area
per receiving column. The adjoint uses one-dimensional widths for conductivity
and physical storage derivatives. The packed and dense solvers share the
same physical faces. Very high aspect ratios can increase Krylov iterations.
Compare accepted budgets and iteration counts before committing to a large run.

## Blocks and quadtree

Use `builder.build(method="blocks", block_size=2)` to refine whole tiles of
2 by 2 base cells, or `builder.build(method="quadtree")` to split individual
cells. Both maintain at most one level of difference across each shared
edge. A split halves each horizontal dimension. All layers share the same
plan geometry. `builder.build_local(...)` remains available.

`LocalFlowSolver` accepts arrays in **(layer, leaf)** order. Scalars apply
everywhere. For constants per layer, use a column such as `[[1], [0]]`.
The first index starts at zero at the top. `z_interfaces` accepts a list of
descending levels or a field of shape `(nlay+1, grid.n)`. Enter conductivity
in length per time. Conductivity may differ along each grid axis.

This example uses a convertible upper layer and a confined lower layer.
The second step changes the pumping rate. Each solve starts with the last
accepted head. Changing `method` to `"blocks"` runs the same model on tiles.

```python
import numpy as np
from DARCY_WARP_PACKAGE import GridBuilder, LocalFlowSolver

well = (62.1, 41.5)
stream = [(22., 28.), (51., 54.), (99., 68.)]
builder = GridBuilder(extent=(0., 0., 120., 100.), base_size=10.)
builder.refine_points([well], cell_size=2.5, radius=6.)
builder.refine_lines([stream], cell_size=5., buffer=3.)
grid = builder.build(method="quadtree", block_size=2)
x = grid.centres[:, 0]
fixed = (x < 10.) | (x > 110.)
model = LocalFlowSolver(grid, z_interfaces=[12., 5., 0.],
                        kx=[[4.], [6.]], kz=.6, cell_type=[[1], [0]],
                        fixed=fixed, device="cpu")
river = grid.line_entries(stream, layer=0, conductance_per_length=.2,
                          levels=lambda s: (9.4 - .001*s, 8.))
h = np.full(model.shape, 9.)
for dt, rate in [(.4, -95.), (.8, -10.)]:
    step = model.solve(prescribed=9., head_prev=h, dt=dt, ss=.0001, sy=.15,
                       recharge=.001, riv_entries=river,
                       wel_entries=grid.well_entries([(*well, 1, rate)]))
    h = step.head
    print(h[1, grid.world_to_cell(*well)], step.budget["RIV"].sum(),
          np.max(np.abs(step.residual)))
```

- Omit `head_prev`, `dt`, `ss` and `sy` for a steady solve. Use
  `initial_head` to supply a starting estimate. For partially saturated
  systems, start with heads that leave a hydraulic connection to a
  boundary or storage in each component. The solver rejects ungrounded
  components and raises on non-convergence.
- `idomain=0` excludes a cell. Negative values pass a vertical connection
  through the interval. Excluded cells have zero output head. Use
  `model.active` when selecting results. `recharge` is an areal rate
  applied to the first active cell in each column, skipping recharge
  where that cell has prescribed head. `source` and `wel_entries` are
  volumetric rates. Put these and GHB, DRN and RIV entries on free cells.
- Use `grid.stream_network` as above to build SFR reaches. Pass a tuple of
  `SFRPackage` objects in `sfr_packages`. The solver reroutes the stream
  at trial heads. For channel storage, pass `sfr_states=step.sfr_states`
  on the next step in the same package order. Use `step.sfr_results` for
  reach stages and exchange. A positive reach exchange is a gain to the
  stream. The groundwater SFR budget carries the opposite sign. Use one
  representation per stream segment to avoid counting the exchange twice.
- `step.budget` contains signed per-cell rates into groundwater, including
  CHD reactions and release from storage. `step.face_flow` is positive
  from `model.faces.left` to `model.faces.right`, using flattened indices.
  The axes 0, 1 and 2 point east, north and down. `atol` bounds the
  Euclidean norm of free-cell water imbalances in volume per time.
- `grid.remap` supports transfers between DIS, blocks and quadtree grids
  covering the same extent. Local arrays end in the leaf index.
  Use `grid.intersect_polygon` for leaf IDs and overlap areas. Rebuild
  wells and reaches from their original coordinates after any grid change.

### Local equations and device execution

The face reconstruction follows the axis-aligned case of the USGS
[XT3D formulation](https://doi.org/10.3133/tm6A56). At a split face,
other connected cells supply the transverse gradient. Equating the two
half-face flows gives one conservative exchange per subface. The Newton
formulation uses the average full thickness across a horizontal face and
scales flow by upstream saturation. Vertical connections retain full
conductance. In DISV with XT3D, a skipped interval lengthens the path
between cell centres. The DIS two-point calculation uses the two owning
half thicknesses. This matters for nonzero pass-through thickness.

Build one `LocalFlowSolver` per mesh and reuse it across time steps. The
host builds the face stencils and the mapping from each contribution to a
matrix entry. Warp FP64 kernels keep heads, subface rates, storage, boundary
exchange and line-search corrections on the selected device. The confined
operator reuses its off-diagonal coefficients. The convertible operator
updates flux and saturation derivatives in the same face pass.
`LocalConfinedSolver` uses this path with unit thickness and preserves its
flat arrays and original reaction sign.

Each trial returns four scalars for the residual and validity checks. A dry
face can split a connected component, in which case the host rechecks
connectivity using the current face and storage data. The final step
returns heads and a packed result per stream network. The host independently
reconstructs face flows and checks each free-cell balance against `atol`.
Reuse the same immutable SFR packages to keep the uploaded reach data.
Selecting CPU routing on a CUDA model adds reach transfers on each trial.

### CUDA execution and timing

Pass `device="cuda:0"` to `LocalFlowSolver`. The default
`matrix_layout="auto"` selects CSR on CPU. On CUDA the solver stores the
common part of each row in column-major ELL format, so adjacent threads
read adjacent values and column indices. Extra split-face entries remain
in CSR order. The prefix width is at most eight. It shrinks until padding
including pitch alignment fits within 10% of the nonzero count. Small
matrices may use pure CSR. Check `model.matrix_layout` for the actual choice.

The right-preconditioned BiCGSTAB solver folds Jacobi scaling into vector
updates and combines matrix products with their dot products. CUDA blocks
reduce FP64 partial sums in two stages. The mesh owns the work vectors and
a reusable graph. On systems with conditional graph support, the device
controls the iteration loop. Other CUDA drivers replay up to eight guarded
iterations before the host checks the stop flag. Both paths enforce the
requested iteration limit and use each solve's tolerance.

The following benchmark repeats a two-layer pumping step with a routed
stream. It warms up once and synchronizes the chosen device at each timing
boundary. Measurements include the accepted budget and exclude mesh setup,
compilation and initial graph capture. The scale factor divides all target
cell widths. Compare layouts with the same method, scale and device.

```sh
python -m examples.benchmark_local_flow --device cpu --repeats 9
python -m examples.benchmark_local_flow --device cuda:0 --method quadtree --scale 8 --layout csr
python -m examples.benchmark_local_flow --device cuda:0 --method quadtree --scale 8 --layout hybrid
```

Use `--method blocks` for the tiled grid. The report includes the matrix
size, padding, graph mode, iteration counts, head, stream loss and residual.
On Warp CPU the two layouts gave the same reported minimum head, stream
loss and iteration counts at scales 1, 4 and 8. At scale 8, the ELL prefix
held 93.4% of the quadtree entries and 94.6% of the block entries, with
less than 0.6% padding for either mesh. These figures describe storage.
Measure CUDA runtime on the target GPU.

The local solver covers extruded rectangular cells and diagonal conductivity.
Rotated tensors, general polygon meshes, separate nested GWF models and
automatic DISV import are outside this implementation. Use
`**grid.disv()` for FloPy geometry, `NEWTON` for groundwater and `XT3D`
for the matching NPF calculation. The structured solver retains its own
K-cycle, package support, transport and adjoint interfaces.

## Solute and heat on refined grids

See the [validation report](refined_validation.pdf) for numerical fits
and [advanced examples](refined_workflows.md) for the limiter, full
dispersion tensors, stream routing, mesh changes and CUDA execution.

Run `python -m examples.refined_transport` for all three layouts. The example
uses a stream with prescribed stage (GHB), west and east head boundaries
and a well in a second layer. It records one accepted steady flow solution
and advances concentration and temperature for six three-hour intervals.
To run just the quadtree case on CUDA, use
`from examples.refined_transport import layout, run` followed by
`run(layout("quadtree"), device="cuda:0")`.

### Record water once

The following example uses metres and days for flow. It assumes the wells
and stream have already been mapped onto the selected grid. Here the
example's `layout` function supplies that mapping and the layered properties.

```python
from DARCY_WARP_PACKAGE import DarcyTransport, LocalFlowSolver
from DARCY_WARP_PACKAGE.heat import DarcyHeat, HeatProperties
from examples.refined_transport import layout

case = layout("blocks")
model = LocalFlowSolver(case.grid, z_interfaces=case.z, kx=case.k,
                        fixed=case.fixed, device="cpu")
model.enable_water_receipts()
step = model.solve(initial_head=case.start, prescribed=case.start,
                   wel_entries=case.wells, ghb_entries=case.ghb)
water = model.accepted_water_receipt(step)

salt = DarcyTransport(water, effective_porosity=0.30,
                      initial_concentration=0.10, dispersion_m2_s=3e-7,
                      time_unit_seconds=86400., device="cpu")
heat = DarcyHeat(water, HeatProperties(porosity=0.30), 10.,
                 time_unit_seconds=86400., device="cpu")
for _ in range(6):
    mass = salt.advance(water, duration_s=10800.,
                        package_concentrations={"chd": 0.2, "ghb": 1., "wel": 0.7})
    energy = heat.advance(water, duration_s=10800.,
                          package_temperatures={"chd": 12., "ghb": 22., "wel": 17.})
print(salt.concentration, heat.heat.temperature)
print(mass.mass_error, energy.error_j)
```

For a transient flow solve, pass each accepted receipt in chronological
order and omit `duration_s`. To solve steady heat on steady water, omit
`duration_s` from the heat call. Solute always needs an interval. Both
solvers support `checkpoint()` and `restore(saved)`. Failed steps leave
the committed state and clock unchanged.

| Groundwater model | Receipt | Solute fields | Heat fields |
|---|---|---|---|
| Rectilinear 3D DIS | `model.accepted_water_receipt(head=head, info=info)` | Native `(layer, row, column)` | Ascending `(z, y, x)`. Use `row_order="decreasing_y"` on a grid from the builder. |
| Blocks or quadtree | `model.accepted_water_receipt(step)` or `step.water_receipt` | Native `(layer, leaf)` | Native `(layer, leaf)` |
| `LocalConfinedSolver` | `step.water_receipt` | `(1, leaf)` | `(1, leaf)` |

Use `enable_water_receipts()` before the solve in each case. Set
`thickness_m` on `LocalConfinedSolver` for the physical aquifer thickness.
The default is one metre. The flow model preserves the supplied
transmissivity by dividing it by this thickness to obtain conductivity.

### Sources, storage and budgets

- Use the names in `water.source_components`. Local names include
  `chd`, `wel`, `ghb`, `riv`, `drn`, `volumetric`, `recharge` and `sfr`
  when routed reaches are present. Inflows need a value. Outflows take
  the current aquifer value. Injections and extractions at the same cell
  are summed separately. Supply the flow-weighted mean for multiple
  injectors in the same package and cell, or pass a single mixed
  `injection_concentration` or `injection_temperature` field. Package
  values use native cell order on all layouts.
- `mass_loading` adds mass per cell over the whole interval. Solute
  concentrations use mass per m³ and `dispersion_m2_s` is isotropic.
  `TransportBudget` gives the mass account for that interval. Use
  `dispersion_boundaries` for external face concentrations. The default is
  zero diffusive flux. The solute face flux is mass per second.
- The default `storage="mobile"` requires hydraulic uptake to match the
  change in saturated mobile pore volume computed with the same smoothed
  saturation as STO-SY. Physical saturation sets conductance. Choose
  `storage="equilibrated"` to accumulate accepted elastic storage or
  `storage="mf6"` to use the GWT/GWE interval convention. The native-order
  `RefinedHeat` defaults to equilibrated water with a fixed solid matrix.
  Solute stores undissolved loads in dry cells until water returns.
  Use `transfer_state` to move the accepted inventory to a new mesh.
- Local heat accepts `power_w` per cell, `temperature_boundaries` in °C
  and inward `heat_flux` in W/m². Side keys are `xmin`, `xmax`, `ymin`,
  `ymax`, `zmin` and `zmax`. Local boundary values can be scalars or
  fields broadcastable to the full native shape. Only exterior owners
  contribute. Each connected component needs an inflow or a prescribed
  temperature for a steady solve. See the [heat guide](heat.md) for phase
  capacities and conductivity. Use `heat.heat.face_flux` for local watts.
- A local receipt stores a single oriented rate per subface, including
  vertical pass-through connections. The corresponding transport flux
  points from `water.mesh.left` to `water.mesh.right`. A skipped layer
  contributes distance and has no inventory. Routed SFR supplies the
  groundwater exchange. Prescribe incoming concentrations and temperatures
  or couple `StreamTransport` to route them along the channel.

### Numerical checks

The local scheme uses FP64 backward Euler, upstream advection and the
axis-aligned XT3D gradient across split faces. The same oriented flux
enters the two cell balances with opposite signs. Warp assembles the
matrix and solves the increment with preconditioned GMRES. Repeated
steps reuse the graph and retain matrix coefficients while the face
rates, conductivities and diagonal stay fixed. The host checks the
accepted water balance and independently reconstructs the scalar fluxes
and budget. Native-order solvers also offer bounded MUSCL advection,
dispersion tensors and a device-resident loop for repeated forcing.
`LocalParticleTracker` follows flow across split faces. The
[structured solvers](transport.md) retain their existing interfaces.

The example was checked against a live, coupled MODFLOW 6.6.2
GWF/GWT/GWE simulation. Values below are maximum absolute differences over
all cells and all six output times on Warp CPU. The analytical column is
a separate zero-flow test with a cosine concentration and temperature
profile. It reports the volume-weighted RMS error as a fraction of the
initial amplitude, after 24 steps with decay factor `exp(-0.25)`.

| Layout | Head (m) | Concentration (mass/m³) | Temperature (°C) | Cosine RMS |
|---|---:|---:|---:|---:|
| Rectilinear | 1.61e-10 | 2.01e-10 | 7.10e-9 | 0.179% |
| Blocks | 5.94e-11 | 4.11e-11 | 5.97e-10 | 0.193% |
| Quadtree | 2.72e-11 | 5.16e-11 | 6.23e-10 | 0.166% |

Run `python -m pytest -q -s tests/test_refined_transport.py` with the pinned
MF6 binary on PATH. The tests also cover a reversed flow direction,
constant-throughput flushing, vertical resistance, heat flux, gross well
rates, SFR, transient storage, rollback and the existing structured
solute interface. CUDA kernels were compiled for SM80. The numerical
measurements above use Warp CPU.

## Reproduce the checks

Run `python -m examples.grid_refinement` from a checkout. Recreate the plot
with `from examples.grid_refinement import plot_layouts` followed by
`plot_layouts("docs/grid_refinement.png")`.

The example pumps 500 m³/day beside a constant-stage, fully connected
stream. It uses 200 m²/day transmissivity and the same physical side
boundaries on all grids. Every layout resolves 1,533.89 m of channel.
Warp CPU results for this synthetic case follow.

| Layout | Cells | Well cell drawdown (m) | Stream loss (m³/day) | Iterations |
|---|---:|---:|---:|---:|
| Uniform fine | 12,288 | 2.256 | 207.60 | 19 |
| Rectilinear | 9,204 | 2.254 | 207.60 | 30 |
| Blocks | 3,000 | 2.257 | 207.67 | 223 |
| Quadtree | 1,875 | 2.259 | 207.68 | 182 |

Iteration costs differ between the structured K-cycle and sparse Jacobi
solvers. These counts do not predict CUDA runtime. The fine grid is a
discretisation comparison. Well cell head also depends on cell dimensions.

### Pumping beside an ideal stream

Run `python -m examples.refined_stream_depletion` to pump 200 m³/day from
a homogeneous confined aquifer for half a day. The well is 406.25 m from
a straight constant-stage stream. Transmissivity is 100 m²/day and
storativity is 0.001. A GHB conductance of `2 T dy / dx` on every west
boundary face locates the stream at the same physical coordinate on each
grid. Selecting a single column of cell centres can miss part of the
boundary where a block changes size.

The analytical drawdown at an observation cell is the Theis solution for
the well minus the solution for its reflected image across the stream.
For time `t`, pumping magnitude `Q`, distances `r` and `r_image` from
the two wells, and well-to-stream distance `d`, the equations are

```text
u(r) = r² S / (4 T t)
drawdown = Q / (4 π T) × [E1(u(r)) − E1(u(r_image))]
stream depletion = Q × erfc(d √(S / (4 T t)))
```

The depletion equation is the [Glover–Balmer solution](https://doi.org/10.1029/TR035i003p00468).
It gives **39.7812 m³/day** at half a day. Both equations assume a
semi-infinite aquifer. The numerical domain has distant no-flow boundaries.
Compare at observation cells because the analytical head is singular at
the well.

The table shows the largest absolute relative error among four observation
centres near 50 m east, west, north and south of the well. Each calculation
uses the actual modelled well and observation centres. The 25 m local
meshes place the pumping cell centre 6.25 m east and north of the requested
point. All the 12.5 m layouts centre it at the requested point.

| Layout | Cells at 12.5 m target | Drawdown error, 25 m target | Drawdown error, 12.5 m target | Stream loss at 12.5 m (m³/day) |
|---|---:|---:|---:|---:|
| Rectilinear | 3,564 | 1.159% | 0.077% | 39.0183 |
| Blocks | 2,392 | 0.973% | 0.321% | 38.9917 |
| Quadtree | 1,087 | 2.157% | 0.832% | 38.9390 |

These runs use 20 equal backward Euler steps. Halving the target spacing
near the well reduced the drawdown error for each method. Reducing the
time step separately improved stream depletion on all three grids.
Spatial and time errors can partially cancel in a drawdown observation.

| Layout, 12.5 m target | Depletion error, 20 steps | Depletion error, 80 steps | Drawdown error, 80 steps |
|---|---:|---:|---:|
| Rectilinear | 1.918% | 0.597% | 0.591% |
| Blocks | 1.985% | 0.653% | 0.229% |
| Quadtree | 2.117% | 0.845% | 1.358% |

To repeat either sensitivity check, call
`examples.refined_stream_depletion.run(method, steps=80, well_size=12.5)`
or set `steps=20, well_size=25.`. Use `result.analytical()` to obtain
the numerical and analytical drawdown histories and analytical depletion.
The numerical stream loss is in `result.depletion`.

### Live MODFLOW 6.6.2 comparisons

The tests run the USGS executable and read its binary heads, budgets and
grid adjacency. The following maximum absolute differences cover every
endpoint of the 20-step, 12.5 m pumping case on Warp CPU, in FP64.
The local models use DISV, NEWTON and XT3D. The structured model uses DIS.
Face comparisons include every internal connection.

| Layout | Head (m) | Face flow (m³/day) | Total stream loss (m³/day) |
|---|---:|---:|---:|
| Rectilinear | 1.85e-10 | 1.39e-8 | 3.41e-8 |
| Blocks | 1.29e-11 | 1.60e-10 | 5.91e-10 |
| Quadtree | 4.61e-12 | 9.28e-11 | 4.02e-11 |

At 80 steps the largest discrepancies across the layouts were 1.89e-10 m
in head and 1.38e-8 m³/day in face flow. These comparisons measure agreement
on the same mesh. The analytical checks also detect errors that both models
can share, such as gaps in a prescribed boundary.

A separate two-layer test couples an upper convertible aquifer to a
confined pumped layer. It runs a steady period followed by two transient
periods with changing well rates, anisotropic K, recharge, RIV, DRN and a
routed SFR channel with storage. Maximum differences across all three
meshes were below 5.3e-11 m in head, 8.8e-11 m in stage and 4.8e-11 m³/day
in reach exchange. The local runs also compare every face and per-cell
CHD, RCH, WEL, DRN, RIV, SFR, STO-SS and STO-SY budget. A vertical column
case checks the two flow paths against resistances in series and MF6.

Run the focused suite from a checkout with the pinned `mf6` executable
on PATH. The native checks skip when it is unavailable.

```sh
DARCYWARP_TEST_CPU_ONLY=1 DARCY_FLOAT=float64 python -m pytest -q -ra \
  tests/test_grid_refinement.py tests/test_local_refinement.py \
  tests/test_refinement_validation.py tests/test_refined_transport.py tests/test_refined_extensions.py \
  tests/test_native_parity.py \
  tests/test_mf6_import.py tests/test_sfr_port.py
```

See the MF6 [DIS](https://modflow6.readthedocs.io/en/latest/_mf6io/gwf-dis.html)
and [DISV](https://modflow6.readthedocs.io/en/latest/_mf6io/gwf-disv.html)
input guides, [XT3D comparison](https://modflow6-examples.readthedocs.io/en/latest/_examples/ex-gwf-u1disv.html)
and [nested stream example](https://modflow6-examples.readthedocs.io/en/latest/_examples/ex-gwf-lgr.html).
