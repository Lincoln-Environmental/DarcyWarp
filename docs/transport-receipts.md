# Accepted water receipts for particle tracking

For rectilinear, block and quadtree models, see [solute and heat on
refined grids](grid_refinement.md#solute-and-heat-on-refined-grids).
`DarcyTransport` and `DarcyHeat` consume the accepted groundwater
transfers directly. Local arrays use top-first `(layer, leaf)` order.
The structured interfaces below retain their existing coordinate conventions.

The opt-in receipt API exposes DarcyWarp's accepted finite-volume equation for
native passive pathlines and solute transport solvers. Version 2 covers confined and
unconfined groundwater, moving saturated thickness, conventional layered DIS
geometry, vertical pass-through connections, and the package exchanges applied
by the selected native solver. Recording leaves the hydraulic formulation,
solver selection, convergence gates and accepted timestep sequence unchanged.
It adds owned snapshots and readback; it does not advance groundwater again.

```python
model.enable_water_receipts()
head, info = model.solve(...)
receipt = model.accepted_water_receipt(head=head, info=info)
```

Both `WarpDarcySolver` and `WarpDarcySolver3D` provide these methods. Call
`enable_water_receipts(False)` to stop recording subsequent solves. Retain the
solve's `info` object until its receipt has been copied: the opaque token in
that object owns the model's historical record. Closing the model releases its
retained records. Receipts already returned by the getter remain independent.

The getter checks model ownership, acceptance, endpoint heads and timestep
metadata. Every returned array is an independent read-only copy. Making that
copy writable cannot modify the retained historical equation. Rejected solver
candidates do not receive water receipts.

## Consume actual accepted timesteps

### Three-dimensional NPF histories

`solve_transient_npf` records each accepted backward-Euler step before restoring
the original source configuration. The returned head history can include a
final rejected candidate for diagnostics; consume the accepted prefix:

```python
heads, history = model.solve_transient_npf(...)
receipts = []
for index in range(history["accepted_steps"]):
    receipts.append(model.accepted_water_receipt(
        head=heads[index], info=history["periods"][index]
    ))
```

This preserves each period's recharge, ordinary well schedule, nonlinear
boundary rates and routed stream exchange. Later source or boundary updates do
not rewrite earlier receipts.

### Two-dimensional unconfined histories

`solve_transient_2d_unconfined` can accept several smaller timesteps within one
nominal stress period. Its `water_receipt_steps` list contains the actual
accepted chronological steps:

```python
heads, history = model.solve_transient_2d_unconfined(...)
receipts = []
for step in history["water_receipt_steps"]:
    receipt = model.accepted_water_receipt(head=step["head"], info=step)
    receipts.append(receipt)
    print(step["start_time"], step["end_time"], receipt.dt)
```

Each record contains `converged`, `dt`, an owned `head`, native elapsed
`start_time` and `end_time`, and its receipt token. Times are relative to the
start of that history call. Per-period diagnostics also expose their
`water_receipt_steps`. A period with exactly one accepted step has a convenient
`water_receipt_id` alias; the chronological list is the general interface.

The fast Picard driver publishes provisional substep receipts only when the
whole enclosing period passes its acceptance checks. Its rejected period
contributes none. The alternate Newton/FAS controller publishes each physical
timestep only after its own component-water-balance acceptance, retaining any
accepted progress according to that controller's existing contract. Rejected
attempts and discarded retries are excluded. A nominal-period final flow rate
multiplied by the whole period duration cannot replace this chronology.

## Fields and units

`AcceptedWaterReceipt` has `api_version=2`. `source_revision` identifies the
DarcyWarp dev base `84114daa18ab2c2bb8509b715c4d49e29f5fa913`. This field is
provenance. Native converters validate the receipt API and geometry/units/flow
schema; they do not reject a compatible receipt because its producer revision
has advanced. The current native converters accept API versions 1 and 2 for
groundwater; SFR channel tracking requires the additional versioned metadata.

| Field | Meaning |
|---|---|
| `dimension`, `shape`, `dx`, `dy` | Native structured dimensions and horizontal spacings |
| `z_interfaces` | Full top-first 3D interfaces, including different elevations in each column; `None` in 2D |
| `active`, `prescribed`, `pass_through` | Equation-owning cells, fixed-head cells and skipped vertical cells |
| `cell_type` | Zero for confined cells; nonzero for convertible cells |
| `cell_bottom`, `cell_top` | Cell elevations; absent for confined 2D, with optional absent top for steady unconfined 2D |
| `head_start`, `head_end` | Physical endpoint heads; identical for a steady receipt |
| `saturated_thickness_start`, `saturated_thickness_end` | Physical saturated thickness, with no artificial minimum water depth |
| `hydraulic_thickness_start`, `hydraulic_thickness_end` | Thickness used by the native flow formulation, including its smoothing or minimum-thickness approximation |
| `dt` | Actual native timestep duration, or `None` for a steady equation |
| `qx_rate`, `qy_rate`, `qz_rate` | Volumetric nearest-neighbour face discharges, positive towards increasing native array indices |
| `link_from_cell`, `link_to_cell`, `link_rate` | Explicit nonlocal vertical connections and their signed volumetric flows |
| `injection_rate`, `extraction_rate` | Separate nonnegative external cell discharges |
| `storage_uptake_rate` | Actual hydraulic accumulation, positive into storage |
| `cell_residual_rate` | Injection minus extraction, connection divergence and storage |
| `source_components` | Read-only package mapping to separate injection and extraction fields |
| `package_entries` | Applied individual package exchanges, identifiers and optional reach metadata |

Lengths, times and rates use the model's units. A consumer using SI seconds
must convert explicitly. Arrays preserve native ordering: `(row, column)` in
2D and `(layer, row, column)` in 3D. Three-dimensional layers are top first, so
positive native `qz_rate` points downward. Horizontal 2D has `qz_rate=None`.

Face arrays contain one extra slot along their normal axis, including zero
exterior slots. CHD, GHB, wells, rivers and other external exchanges are cell
sources and sinks. The hydraulic equation does not assign each package to a
particular subcell crossing point.

An ordinary internal face occurs once in its face array. A connection across
pass-through layers occurs once in `link_rate`, and does not also appear in
`qz_rate`. Link endpoints are flat C-order indices in the native cell array;
positive link flow goes from `link_from_cell` to `link_to_cell`. For the native
DIS pass-through convention these endpoints are the upper and lower owning
cells. Skipped cells have no mobile volume or groundwater equation.

The cell balance is

```text
residual = injection - extraction - divergence - storage_uptake
```

where divergence includes both nearest-neighbour faces and explicit links. A
link adds its signed rate to its from-cell divergence and subtracts the same
rate from its to-cell divergence.

For backward Euler, each accepted rate multiplied by that receipt's `dt` is
the discrete water transfer. A steady receipt can be held for a duration chosen
by its consumer. Preserve individual receipts through changes in flow direction.

## Geometry and hydraulic storage

Confined 3D cells expose their full physical thickness independently of head.
Convertible cells expose the physical water depth between bottom and head,
clipped by the cell top where a top exists. Fixed-head cells retain their true
supplied previous heads for the physical start geometry even when native STO
normalises its previous equation heads to the new boundary value. Their native
storage contribution remains zero.

Confined 2D transmissivity does not identify aquifer thickness; the consumer
must supply it. Unconfined 2D supplies bottom and physical saturated thickness.
Its steady native formulation may omit an aquifer top, in which case
`cell_top=None` and saturation is not clipped to an invented ceiling.

Physical thickness and hydraulic thickness serve different purposes. NPF uses
its native smooth saturation function in horizontal face flow. Legacy paths
may retain positive hydraulic transmissivity through a physically dry cell
using a minimum saturated thickness. The receipt preserves that accepted flow
and reports physical thickness zero. Consumers must not convert the numerical
floor into pore water or a fabricated particle travel capacity.

Mobile porosity is independent input. A particle tracker can form mobile
pore-water volume from effective porosity, plan area and physical saturated
thickness. Ss, Sy and the selected hydraulic storage equation remain separate.
Elastic storage does not identify a well or a particle capture package.
Mass-carrying random walks and concentration transport require an explicit
constitutive treatment when hydraulic accumulation differs from mobile
pore-water-volume change; the receipt does not invent a concentration for
water released from elastic storage.

## Applied packages and stream reach identity

`WaterSourceRates` contains nonnegative `injection_rate` and `extraction_rate`
arrays. Each value of `package_entries` is a `WaterPackageEntries` object with:

- `cells`: flat native groundwater indices; -1 for an unconnected SFR reach.
- `rates`: signed volumetric exchange **into groundwater**.
- `identifiers`: stable entry-slot labels within the native package ordering.
- `metadata`: optional immutable per-entry descriptive records.

Opposing entries are split by sign before cell accumulation. Thus coincident
injection and pumping, or gaining and losing river reaches, retain their gross
throughput even when their net cell rate is zero. Raw volumetric forcing and
wells on CHD cells remain visible with their compensating CHD reaction.

NPF DRN, RIV, reducing WEL and EVT use actual accepted package outputs. A
reducing well records its applied withdrawal after head-dependent reduction,
not its requested maximum. HFB effects are already present in the accepted
connection flows. EVT is labelled separately, allowing a consumer to distinguish
water removal from its chosen solute-transmission policy.

SFR records the actual accepted routed exchange of every reach. Its rate sign
is opposite to native `NetworkResult.exchange`, which is positive from aquifer
to stream. Reach identifiers include package order, the network fingerprint
and reach index. Metadata includes the effective reach geometry, downstream
reach indices, accepted stage/depth, upstream and downstream discharges,
external outlet discharge and channel storage. Rates on disconnected reaches
are zero, with `cells=-1`.

### Additive SFR channel metadata

Receipts remain API version 2. Per-reach
`channel_tracking_metadata_version=1` identifies additional owned channel data
for along-reach consumers. Recording is still optional and does not change the
native flow equations or acceptance checks.

| Metadata | Definition in native length/time units |
|---|---|
| `connection_indices` | Native connection indices for this reach's outgoing edges |
| `downstream_reaches` | Target reach indices aligned with the outgoing connections |
| `connection_rates` | Actual accepted `NetworkResult.connection_flows` allocations, after diversion priority and supply limits |
| `connection_kinds` | `ordinary` or `diversion:<priority>` labels aligned with those allocations |
| `external_inflow_rate` | Actual active upstream package inflow; excludes distributed rainfall and runoff |
| `rainfall_rate`, `runoff_rate`, `evaporation_rate` | Separate actual surface rates; runoff is signed into the channel and evaporation is nonnegative removal |
| `reach_status` | Native inactive, active or prescribed-stage status |
| `wetted_area` | Physical wetted cross-sectional area at the accepted midpoint depth |
| `channel_storage_rate` | Native numerical channel storage release, positive into the channel |
| `channel_balance_residual_rate`, `courant` | Accepted native routing diagnostics |
| `routing_timestep`, `routing_storage_weight` | Accepted routing timestep and native storage weighting, when applicable |

Both endpoint allocation identities can be checked without rerouting: upstream
discharge equals external upstream inflow plus incoming connection allocations;
downstream discharge equals outgoing allocations plus external outlet flow.
The snapshots retain the actual allocations rather than requiring a consumer
to apply diversion settings again.

For a rectangular reach, `wetted_area = width * depth`. For a tabulated section,
it is the native wetted trapezoid area integral. It is not generally
`storage_volume / length`: native reported storage volume uses its wetted
surface-width convention, and numerical kinematic storage release has its own
time weighting. Consumers should keep physical velocity area and numerical
storage diagnostics distinct.

These records support labelled groundwater capture/release and ordinary
distance-along-reach tracking in `DARCY_WARP_PACKAGE.channel_particles`. Stable reach
and connection identifiers permit chronological routing, including actual
diversion and merge flows. The records do not supply reach polylines, a physical
streambed contact point or a channel dispersion model. A consumer must explicitly
choose any release location when transferring a marker between groundwater
and a reach. Older API2 records without the channel metadata remain valid for
their original groundwater receipt use.

## Supported native paths

| Native path | Receipt coverage |
|---|---|
| Confined horizontal 2D | Steady PCG/K-cycle and accepted transient K-cycle equations |
| Unconfined horizontal 2D | Accepted Picard, semismooth Newton and native experimental FAS equations; steady solves, BE steps and chronological histories |
| Legacy Cartesian 3D | Confined and unconfined steady/BE equations; exact selected `secant_sy`, `phreatic_sy` or `confined_volume` storage treatment |
| 3D NPF/STO | Confined/convertible cells, steady/BE/history equations, horizontal or varying-column DIS elevations, variable layer thickness and vertical pass-through links |
| Packages | Native-supported CHD, recharge, ordinary WEL, GHB, DRN, RIV, reducing WEL, EVT, HFB and SFR combinations |

The native solver's geometry and package restrictions still apply. For example,
legacy Cartesian 3D requires its flat uniform layer geometry; varying-column
DIS belongs to NPF. Receipt recording does not switch formulations to bypass
those checks. The receipt API also does not turn experimental native backends
into production-qualified hydraulic solvers.

Receipts are optional host snapshots, with corresponding memory and transfer
costs. They do not claim device-only downstream coupling. DarcyWarp's existing
Warp 1.17.0 requirement remains in force.

## Verification

The focused native checks are in:

- `tests/test_transport_receipts.py`
- `tests/test_transport_receipts_2d.py`
- `tests/test_transport_receipts_unconfined_3d.py`
- `tests/test_transport_receipts_sfr_channels.py`

They exercise actual native solves: confined and nonlinear equations, every
legacy 3D storage mode, accepted NPF fluxes, varying-column geometry,
pass-through connections, physical dry geometry, changed CHD heads, ordinary
and reducing wells, EVT, opposing river/stream entries, immutable histories,
adaptive 2D chronology and exclusion of rejected candidates. NPF histories also
check reversing SFR exchange with each period's own preserved reach metadata.
The channel metadata regression independently checks actual diversion
allocations, surface components, inactive reaches, physical tabulated-section
area and isolation from later mutation of returned SFR results.

The [native transport integration](transport.md) adds analytical pathlines,
forward/backward recovery, NumPy/Warp comparisons, transient Eulerian solute,
mass-carrying random walks and actual SFR channel routing driven by these
receipts. All implementations and their tests are maintained in this repository.
