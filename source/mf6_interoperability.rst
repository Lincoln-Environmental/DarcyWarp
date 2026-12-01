MODFLOW 6 and coupled streamflow
================================

Installation and execution
--------------------------

Install the checkout with ``python -m pip install '.[mf6]'`` on the machine reading MODFLOW input. Install the base package with ``python -m pip install .`` on a machine running prepared models. The base install includes Warp, NumPy, SciPy, pandas and NVTX. A supported NVIDIA driver is required for CUDA. CPU execution is available with ``device="cpu"``.

Run the following from the checkout. The first command reads an existing workspace containing ``mfsim.nam``, creates the prepared file and runs it. The second executes the same file in a separate output directory.

.. code-block:: bash

   python examples/run_mf6_model.py basin.dw runs/first --compile-from path/to/workspace --device cuda:0
   python examples/run_mf6_model.py basin.dw runs/second --device cpu

The corresponding Python entry points are
``DARCY_WARP_PACKAGE.mf6_setup.prepare_mf6_setup(model_directory=..., setup_file=...)``
and ``DARCY_WARP_PACKAGE.mf6_import.run_mf6_model(model_directory=..., output_directory=...)``.
The latter accepts either an original workspace or a ``.dw`` file. Use a separate output directory per run. Overwriting previous output requires an explicit option.

Groundwater and streams
-----------------------

The importer handles a single structured DIS groundwater model with IC and NPF, steady or transient STO, CHD, GHB, WEL including AUTO_FLOW_REDUCE, DRN, RIV, RCH/RCHA, EVT/EVTA, HFB and supported SFR packages. It preserves negative-IDOMAIN vertical pass-through connections, named time series, supported auxiliary multipliers and the original TDIS schedule. WEL and boundary exchange use volumetric rates in both the 2D and 3D APIs. Positive WEL denotes injection. Areal recharge uses length per time and is integrated over cell area.

MF6 import targets the supported DIS and NPF options. Multiple coupled models, DISV, DISU, transport, UZF, XT3D and adaptive time stepping are outside this importer. Unsupported packages and options produce an exception identifying the feature. Excluded list-boundary cells are rejected by default. The explicit ``ignore_inactive_boundaries`` option records omitted entries in the import report.

Native SFR supports connected networks, reach status, runoff, evaporation, diversions, channel storage and tabular cross-sections. Eligible rectangular networks use the parallel CUDA router. Complex networks use the general route. Final stream continuity, groundwater exchange and grounding are checked on accepted endpoints. Native 2D uses ``physics.sfr_2d``; 3D NPF uses the same SFR network definitions. Legacy SFR2 unsaturated wave propagation is outside this release.

Solver controls and acceptance
------------------------------

Models start with packaged qualified controls for confined groundwater, steady or transient convertible groundwater, and coupled groundwater and streams. Models with head-dependent boundaries can share the qualified five-level hierarchy. The resolved numerical settings, profile family and resource name appear in the report. K-cycle is the default across model families. For an explicit V-cycle pass ``solver_options={"npf_cycle_kind": "v"}``. The solver option ``npf_use_cuda_graph=False`` disables multigrid application, coefficient refresh and associated FGMRES graphs. The run argument ``use_cuda_graphs=False`` disables every capture and replay, including Newton accepted-state commits, ordered SFR routing and parallel inlet routing. A run-wide disable takes precedence over individual graph options. Ordinary CUDA remains available when conditional execution is unsupported. These switches preserve the other profile settings. The MF6 importer precision argument accepts ``mixed_fast`` (default) and ``float64``. Mixed-fast retains double-precision physical and acceptance calculations while using a single-precision preconditioner.

``closure="qualified"`` is the physical stopping policy. ``closure="mf6"`` enables interoperability stopping at the published outer head-change limit. ``outer_head_change_limit`` overrides that limit in the original model length units. A threshold override leaves the authored steady continuation transition in place. The stream case also checks ordered stage and inflow changes. An IMS completion records a head-change result, physical residuals and budget diagnostics. Strict head parity and independent physical qualification require their own evidence. Select additional verification with ``acceptance_mode="independent"`` or ``acceptance_mode="periodic", acceptance_interval=N``. Grounding and endpoint safety checks can trigger verification independently of that schedule.

Prepared data, output and restart
---------------------------------

A version-1 ``.dw`` file is a SQLite database with a DarcyWarp application identifier, schema version, setup identifier, compressed typed arrays and deduplicated forcing records. Payloads are checked against SHA-256 keys on read. Numeric arrays use the NumPy format with pickle disabled. The setup identifier binds prepared checkpoints to the compiled inputs. Copy the file to the run host. Older version-1 files may omit the optional authored IMS limit. Supply the known native-unit override or recompile if that metadata is needed.

The default writes every accepted head in MF6 double-precision binary format. CUDA resident history uses a bounded output buffer (four steps by default). Intermediate results use a partial head file. A completed run produces ``darcywarp.hds`` and ``darcywarp_report.json``. Detailed diagnostics and periodic resident checkpoints are optional. Request ``checkpoint_interval=N`` for a resident run and ``resume=True`` with the same setup, output directory and policy to restore its accepted state. The checkpoint validates its version, model identity, saved head shape and recorded output position. Restart restores groundwater and channel state. Respect the public driver's diagnostic and restart restrictions for each execution mode.

Independent comparisons
-----------------------

Run ``python -m DARCY_WARP_PACKAGE.validation.mf6_heads --help`` for streamed double-precision head comparisons. Run ``python -m DARCY_WARP_PACKAGE.validation.mf6_budgets --help`` to compare GWF listing inflow and outflow by package with DarcyWarp accepted rates and independently reconstructed storage. With FloPy installed, pass ``--binary`` and the native double-precision cell-budget file to sum the recorded package exchanges at each saved time. These tools compare matched times. Native listing totals support package-level verification. Cellwise comparison requires matching native cellwise records.

Rate receipts identify the prepared setup, run report, accepted sequence and selected history. Incremental head comparisons store input identity, grid, units, geometry and a digest for each compared record alongside the CSV. Unchanged files use their filesystem identities. After growth or modification the reader verifies the consumed prefix before reusing it. Incomplete final records are deferred. A missing or damaged comparison CSV can be regenerated from the atomic receipt.

Model identity and accepted output
----------------------------------

New raw-workspace and prepared runs report the same versioned SHA-256 physical identity for equivalent translated inputs. It covers the grid, active and pass-through cells, initial conditions, hydraulic and storage properties, period lengths, stream geometry and the ordered package forcing. External array, list and time-series values contribute after translation. The raw route performs this identity pass during import. Prepared files use their content-addressed input tables.

Version-2 checkpoints bind this identity and the output stride to the saved state. On resume the driver validates the entire committed head and journal prefixes, timestep chronology, active heads and stream storage states before discarding either uncommitted tail. A copied prepared file can resume at a different path. Version-1 checkpoints predate this verification and require a fresh run. An explicitly supplied historical head prefix has dimensions and timestamps checked. Its report records the available origin verification.

Completed runs publish a head-history SHA-256 and byte count. A restored complete history must match the original report before its results can be reused. Historical reports with a matching prepared UUID support a weaker setup-identity check. A historical raw-workspace report without a physical identity cannot certify reconstructed budgets. Earlier prepared files may already have combined opposing GHB or recharge contributions. Recompile from original inputs to retain individual gross rates.

Optional native-head comparison happens after accepted solver output is published. The report records common numerical cells and times, maximum and RMS differences, jointly wet statistics and one-sided active-cell sentinels. Partial coverage, an unreadable reference and zero common times have separate statuses. A one-sided active sentinel prevents strict head qualification. An omitted native binary budget term has blank native amounts and a coverage label. A recorded zero retains numeric zero. Whole-model discrepancy requires complete coverage of expected package instances.
