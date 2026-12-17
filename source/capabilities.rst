Model capabilities
==================

DarcyWarp provides structured 2D and 3D solvers and a layered local-grid solver. The 2D solver represents
horizontal groundwater flow in a single thickness-integrated layer. Its
fields have shape ``(ny, nx)`` and require square cells.

Model representation
--------------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Capability
     - Representation in the public 2D solver
   * - Confined flow
     - A spatial transmissivity field and a linear, five-point flow operator.
   * - Unconfined flow
     - Hydraulic conductivity and aquifer elevations; transmissivity changes
       with saturated thickness as head changes.
   * - Transient storage
     - Backward-Euler time integration. The unconfined workflows include
       specific yield and specific storage with aquifer bottom/top crossings.
   * - Sources and sinks
     - Signed recharge depth rates and explicit sparse WEL entries. WEL uses
       volumetric rates, divided by cell area internally; negative is
       abstraction and positive is injection.
   * - Prescribed heads
     - A mask and head values for fixed-head cells.
   * - General-head boundaries
     - Head-dependent exchange through the model's conductance
       parameterisation.
   * - Drains and rivers
     - Fixed-conductance DRN and RIV cell packages for semismooth Newton
       unconfined solves, including transient storage and accepted fluxes.
   * - Domain masks
     - Active and inactive cells; unconnected grid faces do not transmit flow.
   * - Repeated scenarios
     - In-place updates of recharge, transmissivity and boundary heads, with
       reusable solver resources.
   * - Execution
     - Warp CPU and NVIDIA CUDA devices. GPU-specific graph and mixed-precision
       paths have additional requirements.

A general-head boundary can represent exchange with an external water body
whose head is prescribed. A conducting GHB requires a finite stage with
absolute value below ``1e20``. A stage of zero metres is valid. The solver
does not evolve the external water body's flow or stage.
Similarly, a 2D thickness-integrated model does not resolve vertical gradients
between multiple aquifer layers or variably saturated soil-water flow.

Use ``use_drn=True`` or ``use_riv=True`` when constructing a 2D model.
Pass ``drn_mask``, ``drn_elev`` and ``drn_cond``, or ``riv_mask``,
``riv_stage``, ``riv_rbot`` and ``riv_cond``, to ``build_from_fields()``.
Select ``solver="unconfined_semismooth_newton_kcycle"`` with
``formulation="unconfined"``. Conductance is an integrated cell value
in area per unit time. DRN discharges only above the drain elevation.
RIV can exchange in either direction and uses the river bottom in the
flux law when the aquifer head falls below that bottom.

The river stage must be at or above the river bottom in every enabled cell.
Use ``update_riv_boundary_2d()`` for changing river stages or conductance.
``accepted_drn_discharge_2d()`` and ``accepted_riv_discharge_2d()``
return rates for a converged head and its matching solve diagnostics.
Positive rates leave the aquifer. The Newton multi-period driver retains
GHB, DRN and RIV fields from ``build_from_fields()`` and reports their
time-weighted mean rates over each stress period. With DRN or RIV enabled,
timestep retries use Newton because Picard cannot assemble those packages.
Use ``wel_entries`` for explicit wells and ``update_wel_in_place()`` to replace
them without changing recharge. ``wel_budget()`` and ``accepted_wel_rates()``
retain gross/net and entry rates for the accepted state. Supported transient
drivers accept independent recharge and WEL schedules.

Use consistent units
--------------------

The solver accepts numerical arrays; it does not infer or convert their units.
A convenient SI convention is:

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Quantity
     - Unit
   * - Grid spacing, head and aquifer elevations
     - m
   * - Hydraulic conductivity
     - m/s
   * - Transmissivity
     - m²/s
   * - Recharge or distributed withdrawal
     - m/s
   * - WEL rate and raw 3D source
     - m3/s
   * - Integrated boundary conductance
     - m2/s
   * - Time step
     - s
   * - Specific yield and confined storativity
     - Dimensionless
   * - Specific storage
     - m⁻¹

Existing benchmark scripts use their own consistent length/time conventions.
Convert all forcing, parameters and durations together when adapting them.
For a withdrawal of magnitude ``Q`` in m³/s spread over one cell, the
corresponding source rate is ``-Q / dx**2`` in m/s.

Solver choices
--------------

The authoritative capability definitions are in
`solver_capabilities.py <https://github.com/Lincoln-Environmental/DarcyWarp/blob/main/DARCY_WARP_PACKAGE/solver_capabilities.py>`_.
The names below can be selected through the public factory and solve API.

.. list-table::
   :header-rows: 1
   :widths: 43 17 17 23

   * - Backend
     - Formulation
     - Time mode
     - Role
   * - ``confined_kcycle``
     - Confined
     - Steady, transient
     - Default confined K-cycle backend.
   * - ``confined_pcg``
     - Confined
     - Steady only
     - Alternative linear solver.
   * - ``unconfined_picard_kcycle``
     - Unconfined
     - Steady, transient
     - Default unconfined backend.
   * - ``unconfined_semismooth_newton_kcycle``
     - Unconfined
     - Steady, transient
     - Explicitly selected nonlinear alternative.
   * - ``unconfined_fas``
     - Unconfined
     - Steady, transient
     - Experimental; selected explicitly.

Legacy names ``kcycle``, ``multigrid`` and ``mg`` select the confined K-cycle
backend for confined solves and the Picard/K-cycle backend for unconfined
solves. ``pcg`` remains an alias for confined PCG. A transient PCG request is
rejected because that backend does not support storage.

The multi-period unconfined driver defaults to Picard. Newton and FAS use the
alternate driver with timestep retries, recorded fallback behaviour and
per-period diagnostics. FAS remains experimental even though it supports
multiple periods. Backend status describes implementation maturity; model
accuracy still requires checks appropriate to the application.

Picard, Newton and FAS use the selected ``min_saturated_thickness`` for each
period, including retries and supported Picard fallbacks. Storage-rate and
storage-coefficient maps are zero on prescribed-head and inactive cells.
The head history still records changes to prescribed heads.

The transient Picard budget checks the water balance of each hydraulically
connected group of free cells. Positive face conductance defines connectivity.
Prescribed heads supply external exchanges to each adjacent group. The
period diagnostics report the group count and the largest absolute percentage
discrepancy alongside the signed domain balance.

Newton and FAS also compare each free-cell residual with its local source,
face, boundary and storage rates before accepting a steady or transient
solution. When head rounding obscures an internal exchange, the check sums
adjacent affected cells and cancels the shared face. A large throughflow
elsewhere in the model therefore cannot supply the local tolerance. Absolute
flow-residual tolerances have units of volume per model time and should be
converted alongside the rates when changing time units. Head tolerances
are in model length units.

For Newton and FAS, requesting ``return_info=False`` retains the head for
each stress period and omits the optional diagnostic head and storage histories.

Precision and performance
-------------------------

The shared configuration defaults to ``DARCY_FLOAT=float32``. DarcyWarp also
contains a fast confined FP64 path and a mixed-precision confined steady path
that retains a FP64 master solution while using FP32 corrections.

Mixed precision is an explicit execution choice, separate from the backend
names above. The ensemble command-line runners currently default to their
``mixed`` implementation; this does not make mixed precision the default for
every call to the public solver. The mixed implementation builds its model
under ``DARCY_FLOAT=float32`` and must run in a separate process from an
already-imported FP64 implementation. This process requirement describes the
confined steady mixed implementation.

The transient unconfined device path has a separate mixed correction option,
``transient_mixed_precision_enabled``. It runs under ``DARCY_FLOAT=float64``
and retains FP64 heads, storage and acceptance with FP32 inner corrections.
With ``DARCY_FLOAT=float32``, a device fast-path request uses the classic
operator for models without GHB. An FP32 model with GHB uses host Picard
when operator and device-only iteration settings are left at their defaults.
Explicit face, face-graph and mixed requests require FP64 model fields.
Device-side GHB also requires FP64 faces. The :doc:`release_2d` documents the explicit
runtime profile, unchanged 1e-6 m head-residual gate and GHB-specific damping;
its benchmarks require matching MF6 timesteps as well as heads and budgets.

See :doc:`benchmarking` for the ``--warp_impl`` options and
:doc:`validation` for precision and backend comparison tests. Compare
performance only after checking convergence, head error and water balance
under the same model and forcing.

Inspecting a result
-------------------

Keep the returned head array and solver ``info`` together. For a transient
run, retain the period histories, convergence information, storage terms and
water-budget diagnostics. An available result array alone is not evidence of
convergence.

The public solver owns its device arrays and cached hierarchy. Use it as a
context manager or call ``close()`` in a ``finally`` block, as the quickstart
example does.


Grid refinement
---------------

Use ``GridBuilder`` for wells, stream polylines and polygons. The default
``build()`` method grades complete rows and columns. Choose
``build(method="blocks")`` for rectangular tiles or
``build(method="quadtree")`` for individual leaf cells. Use
``LocalFlowSolver`` for the two local layouts. The common footprint
repeats down the layers and fields have shape ``(nlay, ncpl)``.
The solver uses axis-aligned XT3D connections and handles confined and
convertible cells, Ss/Sy storage, CHD, WEL, recharge, GHB, RIV, DRN and
SFR. Its accepted result includes head, face flows and signed per-cell
package rates. See the
`refinement guide <https://github.com/Lincoln-Environmental/DarcyWarp/blob/dev/docs/grid_refinement.md>`_
for the input conventions and validation data.

Structured 3D flow
------------------

Use ``WarpDarcySolver3D`` or ``create_solver(dim=3, ...)`` from
``DARCY_WARP_PACKAGE``. Fields use ``(nz, ny, nx)`` order. Legacy Cartesian
models use uniform layer thickness. The explicit ``mf6_6_6_2_npf`` formulation
supports both uniform grids and conventional layered DIS interfaces, with
confined or convertible cells and backward Euler Ss/Sy storage. As in 2D,
pass surface recharge as ``R_field`` in length per unit time, positive into
the aquifer. In 3D a scalar specifies uniform recharge and a ``(ny, nx)``
array specifies spatial recharge. The solver applies the horizontal cell area.
Use the optional ``(nz, ny, nx)`` volumetric ``rhs`` for additional cell
sources or sinks. Explicit screened wells use sparse ``wel_entries`` with
signed volumetric rates. Multiple wells may occupy one cell. Use
``update_wel()``, ``wel_budget()``, ``accepted_wel_rates()`` and
``physical_source_budgets()`` for updates and accepted-state extraction.
``Model3DInputs`` and supported transient histories accept explicit wells;
``wel_rates`` schedules replace the built WEL component without replacing
recharge or raw sources.

The native 3D NPF formulation supports MF6 ``AUTO_FLOW_REDUCE`` for
convertible-cell abstraction. The MF6 importer resolves each entry's bottom
and upper reduction thresholds. Direct NPF builds accept
``reducing_wel_entries`` with records ``(cell, withdrawal, upper, lower)``,
where withdrawal is positive and expressed in L³/T. Use
``update_reducing_wel_entries()`` for stress-period changes and
``accepted_boundary_entry_rates(package="reducing_wel", ...)`` for realised
outflows. The same formulation supports single-layer DIS models.

Both formulations also support cell-based general-head boundaries through
``ghb_conductance`` and ``ghb_head`` build inputs and ``update_ghb()``.
Active prescribed heads must be finite with absolute value below ``1e20``
at construction and on update.
The :doc:`native_3d_ghb` page covers steady/transient GHB, budgets, the
Cartesian FGMRES option, explicit FP64 roundoff checks and MF6 benchmarks.

The fast ``mf6_6_6_2_npf`` formulation additionally supports native 3D DRN
and RIV for confined or convertible, steady or transient flow. Dense fields
and sparse entries are accepted by ``build_from_K_fields()`` and
``build_from_layers()``; multiple entries in one cell retain their individual
properties. ``update_drn()``, ``update_riv()``, ``update_drn_entries()`` and
``update_riv_entries()`` replace or remove packages. Accepted cell and entry
rates are available through ``accepted_drn_discharge()``,
``accepted_riv_discharge()`` and ``accepted_boundary_entry_rates()``.
Conductance is integrated [L2/T], and positive exchange leaves the aquifer.

Accepted source/boundary states retain physical inputs, matching heads,
package rates and timestep duration. Gross inflow/outflow, net exchange and
integrated volumes exclude rejected trials. Configured WEL rates,
prescribed-head compensation and realised MF6 cell-budget exchange are
separate reported quantities.

K-cycle-preconditioned FGMRES is the default for nonlinear 3D NPF solves.
Explicit diagonal preconditioning remains available. Eligible uniform
confined cases retain direct fast Cartesian dispatch. The qualified mixed path
uses FP64 heads, residuals and outer FGMRES with an FP32 K-cycle
preconditioner. The MF6 importer selects mixed-fast by default; pass
``precision="float64"`` for a full FP64 preconditioner. The fast NPF backend
owns its numerical precision independently of the global configuration.

The `3D guide <https://github.com/Lincoln-Environmental/DarcyWarp/blob/main/docs/3D_CARTESIAN_NPF.md>`_
describes the public API, the layered example and CPU FP64 validation.
The :doc:`npf_gpu_native` page summarises the current accelerated
multi-step NPF history, strict and confined performance control files,
independent MF6 checks and timing boundaries. The fast history is
opt-in, and its measured runtime is not a library-default guarantee.
Transformed terrain is archived research outside the maintained solver tree.

The layered 3D NPF formulation supports MF6 EVT and EVTA groundwater
evapotranspiration, HFB barriers, DIS vertical pass-through cells and native
MF6 SFR routing. HFB supports confined and NEWTON convertible cells.
The SFR solver couples
individual reach fluxes to groundwater, supports optional kinematic-wave
channel storage, and reports accepted reach budgets. NPF Newton solves
check groundwater and stream conservation on the execution device.
The CPU physical reference can be enabled for every step or at a specified
timestep interval.
The separate ``run_sfr2`` driver supports one convertible LPF or UPW
layer and instantaneous legacy SFR2 routing, including delayed recharge
beneath the bed. See the
`legacy SFR2 documentation <https://github.com/Lincoln-Environmental/DarcyWarp/blob/dev/docs/SFR2.md>`_.
UZF and transport remain outside this groundwater import contract.
See the `SFR verification report <https://github.com/Lincoln-Environmental/DarcyWarp/blob/dev/docs/SFR_PORT.md>`_
for supported inputs and the results of native comparisons.
Historical 2D regional comparisons
did not all meet the preferred ``1e-6 m`` maximum head-error target, and
particular Chebyshev configurations have known convergence limitations on
heterogeneous regional models. See :doc:`package_audit` for the concise
current release summary.
