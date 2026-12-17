# Native solute transport and particle tracking

For rectilinear, block and quadtree models, see [solute and heat on
refined grids](grid_refinement.md#solute-and-heat-on-refined-grids).
`DarcyTransport` and `DarcyHeat` consume the accepted groundwater
transfers directly. Local arrays use top-first `(layer, leaf)` order.
The structured interfaces below retain their existing coordinate conventions.

DarcyWarp installs its own finite-volume advection–dispersion solver, ordinary
particle tracker, mass-carrying random walks and SFR channel marker tracker.
The implementations live inside `DARCY_WARP_PACKAGE`; no separate universal
solver installation, checkout or import is needed. The existing groundwater
solvers retain their formulations, convergence checks and timestep acceptance.

## Install and public API

From this repository's `dev` branch:

```bash
python -m pip install .
```

The native package pins `warp-lang==1.17.0`. NumPy and Warp CPU execution are
covered by the native transport checks. CUDA execution paths are retained, but
this integration has not been qualified on actual CUDA hardware.

| Import | Purpose |
| --- | --- |
| `DARCY_WARP_PACKAGE.transport` | Eulerian solvers, geometry, precision, flow packets, coupled exchange, and all tracking APIs |
| `DARCY_WARP_PACKAGE.transport.native` | Accepted DarcyWarp receipt conversion and labelled package exchanges |
| `DARCY_WARP_PACKAGE.particles` | Ordinary forward/backward groundwater markers |
| `DARCY_WARP_PACKAGE.random_walk` | Mass-carrying advection–dispersion random walks |
| `DARCY_WARP_PACKAGE.channel_particles` | Ordinary markers along accepted SFR networks |

`TransportSolver`, `TransientTransportSolver`, `ParticleTracker`,
`RandomWalkTransportSolver` and `ChannelParticleTracker` are also lazy exports
from the top-level package. The private `_transport_core` directory is an
implementation detail. Native callers should use the public imports above.

## Supply actual accepted groundwater flow

Enable recording **before** the native solve. Each accepted hydraulic equation
owns a receipt containing its applied face transfers, gross sources and sinks,
physical endpoint geometry, storage and package identities. It is never
reconstructed from a final head snapshot. The [receipt guide](transport-receipts.md)
describes accepted transient histories, ownership, signs and exact fields.

Both `WarpDarcySolver` and `WarpDarcySolver3D` provide these conveniences:

```python
model.enable_water_receipts()
head, info = model.solve(...)
grid = model.transport_grid(head=head, info=info)
interval = model.particle_interval(
    grid,
    head=head,
    info=info,
    effective_porosity=0.25,
    start_time=0.0,
    time_unit_seconds=86400.0,
    steady_duration=86400.0,
    saturated_thickness=4.0,
)
```

This example assigns one day to a steady, metre/day, confined horizontal 2D
field. A confined 2D transmissivity does not identify aquifer thickness, so the
caller must supply the physical thickness. Three-dimensional receipts already
include it. Transient intervals use the receipt's accepted `dt`; omit
`steady_duration` for them. Effective mobile porosity is independent input and
is never inferred from `Ss` or `Sy`.

The model helpers validate ownership of `head` and `info` before conversion.
`particle_interval`, `solute_interval` and `random_walk_interval` accept the
corresponding free converter's additional keyword arguments. `channel_network`
and `channel_interval` expose the model's accepted SFR route. The free
`darcywarp_*` converters remain useful for copied receipts after a model closes.

### Chronological transient steps

For 3D NPF use the first `history["accepted_steps"]` entries from
`solve_transient_npf`: pair `heads[index]` with `history["periods"][index]`.
For adaptive 2D unconfined flow iterate `history["water_receipt_steps"]`, using
each step's owned `head` and the step itself as `info`. Preserve every accepted
step, including changes in flow direction; rejected trials supply no transport
interval. `start_time` is the previous interval's `end_time`, in seconds.

Input porosity, concentrations, direct loading and tensor fields use native
array order: `(row, column)` for 2D, `(layer, row, column)` for 3D. The converters
map these to transport order `(z, y, x)`, physical positive x/y/z face signs,
and SI seconds. Native 3D layers are top first. `row_order="decreasing_y"`
handles north-to-south row ordering; use the same convention for the grid,
intervals and release positions. Model lengths must be metres for these native
SI converters. Concentration is solute mass per mobile-water volume, and a
full dispersion tensor uses physical x/y/z components in m²/s. Scalar 2D
`dispersion` acts horizontally.

## Eulerian solute transport

`TransientTransportSolver` advances a chronological sequence of accepted water
intervals with conservative finite-volume advection and tensor dispersion.
`TransportSolver` covers a fixed-water `TransportProblem`. The transient solver
supports explicit SSPRK2 with MUSCL/upwind advection and backward Euler with
upwind advection. Concentration precision is configurable through
`PrecisionPolicy`; authoritative cell mass and budget reductions use FP64.

```python
from DARCY_WARP_PACKAGE.transport import TransientTransportSolver

solute_interval = model.solute_interval(
    grid,
    head=head,
    info=info,
    effective_porosity=0.25,
    saturated_thickness=4.0,
    start_time=0.0,
    time_unit_seconds=86400.0,
    steady_duration=86400.0,
    dispersion=1.0e-7,
    injection_concentration=0.05,
)
solute = TransientTransportSolver(grid, backend="warp", device="cpu")
solute.reset(0.0, water_volume=solute_interval.water_volume_start)
report = solute.advance(solute_interval)
print(report.budget.mass_error)
state = solute.snapshot()
```

Use `run(initial_concentration, intervals, output_times=...)` for an offline
history, or `reset`/`advance`/`snapshot` for a live workflow. Selected fields and
the complete mass account can be written with the result's `write_npz` and
`write_budget_json` methods. Checkpoints belong to their originating live
solver; `restore` restores accepted state and ledgers. Failed interval advances
roll back as one transaction.

A native Eulerian interval requires a fixed orthogonal transport grid and
hydraulic accumulation equal to physical mobile-water-volume change. Horizontal
2D unconfined flow can meet this contract while its thickness changes; the
horizontal grid stays fixed. The native example uses `Ss=0` and `Sy` equal to
mobile porosity. Three-dimensional native Eulerian conversion currently
requires fixed saturated bounds and excludes layered/pass-through geometry.
Confined transient elastic storage generally fails the mobile-water closure
and is rejected explicitly. A steady confined field can pass regardless of its
configured storage coefficient.

Do not change hydraulic or mass tolerances to make an inconsistent interval
pass. The broader independent-storage random-walk convention below is a
different, explicit transport model. It does not change the strict Eulerian
closure.

## Ordinary groundwater markers

`ParticleTracker` follows the accepted affine within-cell finite-volume flow,
with exact face crossing times, fixed physical clocks and configurable sink
handling. It supports forward and backward tracking, 2D and 3D grids, changing
flow, layered DIS geometry, moving saturated bounds and nonlocal vertical
pass-through links. Backward paths invert the specified accepted flow history;
they do not invert hydraulic time integration.

```python
from DARCY_WARP_PACKAGE.particles import ParticleTracker

tracker = ParticleTracker(grid, backend="warp", device="cpu", sink_policy="pass")
tracker.reset([[3.2, 1.0, 0.5]], start_time=interval.start_time)
tracker.advance(interval)
print(tracker.snapshot().positions)
```

`darcywarp_particle_positions(receipt, native_cells, local_coordinates=...)`
places releases at explicit physical fractions of wet active cells. In a
horizontal 2D model z is a plotting coordinate. A dry or pass-through cell
cannot be made into a release cell by adding a numerical water floor.

Ordinary markers carry path identity, not a conserved solute inventory. The
default sink policy can terminate a marker in a source/sink cell; `"pass"`
follows the advective field through it. Hydraulic storage is not a capture
package. `darcywarp_capture_candidates` returns the actual applied package
entries and their stable identifiers, including SFR and reduced pumping rates.
Coincident injection and extraction retain separate gross rates.

## Mass-carrying random walks

`RandomWalkTransportSolver` carries explicit parcel masses. Its native
converter requires the caller to select the storage convention:

```python
from DARCY_WARP_PACKAGE.random_walk import RandomWalkTransportSolver

packet = model.random_walk_interval(
    grid,
    head=head,
    info=info,
    effective_porosity=0.25,
    storage_convention="mobile_pore_volume",
    saturated_thickness=4.0,
    start_time=0.0,
    time_unit_seconds=86400.0,
    steady_duration=86400.0,
    dispersion=1.0e-7,
    injection_concentration=0.05,
)
walk = RandomWalkTransportSolver(grid, backend="warp", device="cpu", seed=2026)
walk.reset([[3.2, 1.0, 0.5]], [1.0], water_volume=packet.water_volume_start)
report = walk.advance(packet)
print(report.budget.mass_error)
```

The convention is `M = W * C`, with `W` equal to physical saturated mobile pore
volume, independent of hydraulic accumulation. It supports transient elastic
flow, layered/moving geometry and pass-through connections while retaining the
native hydraulic storage as a separate diagnostic. It does not invent an
elastic-water concentration or claim to solve a coupled compressible-solute
constitutive law.

The solver combines deterministic advection, tensor random-walk dispersion,
weighted source releases, extraction, and direct loading. Its diffusion step
uses the validated mobile-volume equilibrium correction, including the
layered logical-coordinate metric. Reproducible parcel identities and seeded
random streams survive output subdivision and checkpoint/restore. Dry parcels
retain their mass and can reactivate after rewetting. Invalid steps roll back
positions, masses, clocks, ledgers and random state together. Particle count
and diffusion timesteps still control sampling and discretisation error;
conservation alone does not establish dispersion accuracy.

## SFR channel markers

Use `model.channel_network(head=..., info=...)` once for accepted SFR topology,
then `model.channel_interval(network, head=..., info=..., start_time=...,
time_unit_seconds=...)` for each accepted routing step. The
`ChannelParticleTracker` advances ordinary markers in distance along each
reach. Accepted upstream/downstream discharges and physical wetted area define
its velocity; actual connection allocations define junction choices. Stable
reach/edge identities and seeded crossing choices preserve reproducibility.

Groundwater exchange candidates preserve opposing gaining/losing reaches even
when their net exchange in a cell is zero. `darcywarp_channel_handoff_candidates`
and `channel_exchange_candidates` return labelled possibilities; the caller
must choose a physical release distance or groundwater location. Receipts do
not contain stream polylines or a unique streambed contact point, so the
tracker does not fabricate a spatial handoff.

This is ordinary channel path tracking. Channel dispersion, channel solute
mass, sediment and automatic groundwater–channel mass transfer are outside
this native channel interface. Physical wetted cross-sectional area is kept
separate from numerical channel-storage weighting. The maintained transient
SFR integration case uses routed rectangular reaches, a prescribed-stage
tabulated-section outlet and an inactive reach; it does not qualify every
native transient tabulated-section inversion.

## Coupling between native packages

The public `FlowInterval`, `StructuredGrid3D` and `ExchangeLinks` expose
`transport_payload()` with a versioned schema. `import_flow_interval`,
`import_transport_grid` and `import_exchange_links` validate these envelopes
and construct DarcyWarp-owned objects. `CoupledTransportSolver` performs this
conversion before validating exchanged water and advancing the paired mass
ledgers. Native FloodWarp and RichardsWarp can therefore exchange compatible
packets while each retains its own installed implementation. Only explicit
signed accepted exchange volumes connect the domains; two independent flow
histories do not establish a coupled water balance by themselves.

## Examples and verification

From the repository root:

```bash
python -m examples.run_native_solute_transport
python -m examples.run_native_darcywarp_particles
python -m examples.run_native_darcywarp_layered_particles
python -m examples.run_native_darcywarp_layered_random_walk
python -m examples.run_native_sfr_channels
```

These examples write fields, paths and budget reports under `outputs/`.
They cover actual accepted 2D transient Eulerian flow, analytical steady
pathlines, transient elastic storage, Gaussian moments, layered changing
saturation, explicit pass-through links, labelled package capture, random-walk
mass and checkpoint replay, and actual transient SFR diversion/merge routing.

The focused native suite comprises `test_transport_receipts*.py`,
`test_native_transport_conversion.py`, `test_native_transport_integration.py`,
`test_native_channel_transport.py` and `test_native_transport_core.py`.
The native transport CI builds and installs a wheel and runs this suite from
an isolated directory with no universal solver available. The shared core
suite checks analytical transport, wet/dry inventory, rollback and the
versioned cross-package packet contract. This CPU gate is separate from the
repository's existing groundwater/MODFLOW qualification.

Attribution and component licence texts are shipped inside the wheel; see
[the third-party notices](../THIRD_PARTY_NOTICES.md) and
[component provenance](../DARCY_WARP_PACKAGE/_transport_core/PROVENANCE.md).
