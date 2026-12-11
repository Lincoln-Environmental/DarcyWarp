# Accepted water receipts for particle tracking

An opt-in receipt API exposes the accepted finite-volume equation for passive
pathlines and external transport solvers. It preserves the actual face flows,
gross external sources and hydraulic storage separately. It does not supply
effective porosity, reconstruct a velocity field, or change the hydraulic solve.

```python
model.enable_water_receipts()
head, info = model.solve(...)
receipt = model.accepted_water_receipt(head=head, info=info)
```

Both `WarpDarcySolver` and `WarpDarcySolver3D` support this interface. Call
`enable_water_receipts(False)` to stop recording subsequent solves. Keep the
solve's `info` object until its receipt has been copied; it owns the retained
record. Closing the model releases its retained records. Already returned
receipts remain independent of the model.

For an NPF history, consume only the accepted prefix:

```python
heads, history = model.solve_transient_npf(...)
receipts = []
for index in range(history["accepted_steps"]):
    receipts.append(model.accepted_water_receipt(
        head=heads[index], info=history["periods"][index]
    ))
```

The history can include a final rejected candidate for diagnostics. It has no
water receipt. Accepted histories retain each timestep's applied forcing before
the driver restores the model's original source configuration.

## Fields and units

`AcceptedWaterReceipt` has `api_version=1` and records the base source revision
`9e7b6286a89c31ca140fb7ccb716d1df13c6ee71`. The extension commit itself is pinned
by downstream users separately.

| Field | Meaning |
|---|---|
| `dimension`, `shape`, `dx`, `dy` | Native structured cell geometry |
| `z_interfaces` | Top-first layer elevations; `None` for horizontal 2D |
| `active`, `prescribed` | Native cell masks |
| `head_start`, `head_end` | Accepted endpoint heads; identical for steady flow |
| `dt` | Native timestep duration; `None` for a steady equation |
| `qx_rate`, `qy_rate`, `qz_rate` | Volumetric face discharges, positive towards increasing array indices |
| `injection_rate`, `extraction_rate` | Separate nonnegative external cell discharges |
| `storage_uptake_rate` | Signed hydraulic accumulation, positive into storage |
| `cell_residual_rate` | Injection minus extraction, face divergence and storage |
| `source_components` | Read-only package mapping with separate injection/extraction arrays |

All lengths, times and rates use the model's units. A consumer must convert
explicitly if it uses SI seconds. Three-dimensional layers are top first, so
positive native `qz_rate` points down. `qz_rate=None` for horizontal 2D.
Exterior face slots are zero. CHD, GHB, wells and other external exchanges are
cell sources/sinks; assigning them to a particular physical face would require
an additional subcell boundary model.

Each interior face has one discharge. The same discharge contributes with
opposite signs to its neighbouring cells. Steady receipts can be held for a
consumer-selected tracking duration. For backward Euler, endpoint rates times
`dt` give the accepted discrete water transfers. Preserve one receipt per
accepted timestep through flow reversals.

The getter verifies that the supplied head and metadata belong to the same
accepted solve. Returned arrays are read-only copies. Making a returned array
writable does not modify the model-owned receipt.

## Mobile porosity and hydraulic storage

Hydraulic storage is not a mobile porosity. A standard particle tracker should
use user-supplied effective porosity and physical aquifer thickness for its
velocity, while checking hydraulic storage in the water budget separately.
Elastic storage must not become a particle capture source or sink.

Mass-carrying random walks or concentration transport require a further
constitutive choice when hydraulic accumulation differs from the change in
mobile pore-water volume. The receipt reports that difference honestly; it does
not invent solute concentrations for water released from elastic storage.

Gross source terms remain distinct even where their net water rate is zero.
Opposing well or river entries are split by sign before cell accumulation. Raw
volumetric forcing in a CHD cell remains visible together with its compensating
CHD exchange. Accepted NPF DRN, RIV and EVT outputs use the native package state.

## Supported scope

Supported: confined fixed-transmissivity 2D, confined legacy Cartesian 3D and
confined NPF 3D, including horizontal DIS layers of different thicknesses.
Individual backward Euler steps and accepted NPF histories are included.
The 2D caller must supply physical aquifer thickness independently.

Unsupported models fail before recording a new flow solve: convertible or
unconfined cells, sloping/nonorthogonal layer geometry, pass-through cells,
preassembled `storage_diag`, SFR and reducing wells. The 2D path supports CHD,
GHB, recharge and ordinary wells. The 3D NPF path additionally supports DRN,
RIV and EVT.

Receipts are optional host snapshots. This extension does not claim device-only
transport coupling or a particle crossing point between aquifer and channel.
DarcyWarp's existing Warp 1.17.0 requirement remains in force.

## Verification

`tests/test_transport_receipts.py` contains nine focused CPU checks using real
DarcyWarp solves. They cover steady/transient legacy and NPF equations, 2D
coincident wells, raw-source/CHD compensation, immutable historical ownership,
scheduled histories, opposing river entries, horizontal layered vertical flow,
unsupported inputs and exclusion of a rejected history candidate.

The downstream `universal_fd_fv_fe_solver_gpu` integration adds independent
analytical path tests, forward/backward NumPy/Warp parity and physical-mass
random walks driven by these receipts.
