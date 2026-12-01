# DarcyWarp v0.5.0 release review

## Migration checklist

| Component | Implementation and evidence | Status |
|---|---|---|
| Branch provenance | Created from `3bbbabbd9e7279293ccdfd7f7276340c70b69176`; production source `84114daa18ab2c2bb8509b715c4d49e29f5fa913`. The source comparison covered 195 development commits, one main-only commit, and 695 differing paths. | Integrated on `release/0.5.0` |
| 3D groundwater | Active-cell FGMRES, device conditional graphs, V/K multigrid, vertical pass-through line factors, mixed-fast and FP64, persistent hierarchies and transient storage, hydraulic grounding, checked recovery and endpoint acceptance. | CPU and CUDA exercised |
| Physical packages | Original 2D and 3D APIs, volumetric rates, WEL AUTO_FLOW_REDUCE, DRN, RIV, GHB, EVT/EVTA, recharge, HFB, STO, vertical pass-through, SFR and time-series forcing. | Analytical, imported and coupled regression coverage |
| Stream routing | Parallel rectangular CUDA path, ordered endpoint checks, general routing, tabular cross-sections, storage, evaporation, diversions, status and accepted channel state. | Includes failed independent reach evaluation under IMS |
| MF6 and prepared models | Validated structured GWF importer, portable setup v1, bounded output, restart, diagnostics, head and package-budget audits. | Installed wheel ran a prepared 100-step well fixture without FloPy |
| Production defaults | Packaged profile resources; qualified physical policy, mixed-fast, supported CUDA graphs, K-cycle, resident CUDA transient state and bounded head buffers. Explicit cycle, precision, graph and policy overrides. | Numerical and reporting tests |
| Regional checks | Full Humboldt and Long Island; Zell 0414_0415; official three-layer transient, well reduction and confined shared-start. | Complete, including all 181 native Long Island head and listing records |
| Documentation and licensing | README, CHANGELOG, CITATION, Sphinx, installation, runnable example and USGS attributions. | Review branch only |
| Review and publication | Merge, tag, reconcile dev and remove temporary branch. | Requires explicit approval |

## Main-only changes and conflicts

The v0.4.1 backport is part of the release ancestry. Its release notes identify the upstream implementations at `6e878a0`, `e1d3556` and `37a11b8`. A three-way merge preview identified overlapping changes in the 3D adapter, FGMRES, K-cycle, kernels, Newton, four reference/metrics modules, and two test modules. These were resolved by subsystem.

- In `npf662_3d.py`, `npf662_fgmres.py`, `npf662_kcycle.py`, `npf662_kernels.py` and `npf662_newton.py`, the later qualified implementations retain the saturation contribution, true-residual stagnation detection, same-Jacobian preconditioner retry and unshifted dry-cell verification. Newer transient state, grounding and sparse recovery depend on these versions.
- The matrix-free, metrics, reference and transient reference modules use the corresponding later physical residual and connectivity definitions. Native multilayer, exact dry zero row, preconditioner retry and true-residual stagnation regressions exercise the backport. The multilayer native test moved from `test_native_parity.py` to `test_mf6_import.py`.
- Versioned metadata and documentation were updated on top of main's v0.4.1 text. Existing 2D public solvers, legacy 3D entry points and release history remain available.

## Exclusions

The SFR2 unsaturated wave modules, eight-point allocation, legacy infiltration kernels and SFR2-only tests remain on dev. Their CPU/device primitives and upstream attribution exist, but the development audit records outstanding coupled native Sfr2weltab verification. The MF6 channel routing implementation is independently qualified. The unsuccessful outer Newton graph prototype, experimental alternative multigrid backends, profiling databases, repeated benchmark dumps, diagnostic patches and regional binary histories are outside the release. The conditional **linear** solver graph and host-controlled Newton pathway remain in production. Two small MF6 profiling patches are retained to reproduce the matched native clock.

## Numerical and timing evidence

The performance comparison clock includes synchronized solver preparation, preconditioner construction, dynamic forcing, necessary state transfers and production convergence checks, including mandatory grounding and roundoff verification. Input preparation, static construction, disk output and separate post-processing are outside this clock. Iteration-only and full-run observations have independent labels. A native process interrupted for CUDA comparisons can supply a numerical reference; its elapsed time includes those pauses.

- **Humboldt.** Release V-cycle, maximum Krylov budget 128, strict closure, warm kernels and all 661 outputs. The release took 47.82 s in numerical iterations and 76.79 s full prepared with a concurrent native process. All 661 completed with zero sparse recoveries. Worst timestep RMS was 0.0018985 mm; maximum was 0.94620 mm against the saved tight MF6 history. The isolated development qualification reported 71.22 s full prepared, 87.76 s from the original workspace, 47.68 s in numerical iterations and 6.43 s in SFR. Native binary budgets only permit cellwise checks for the terms actually saved. [Original detailed receipt](../release_evidence/v0.5.0/humboldt-4997033.json)
- **Long Island.** The release completed all 181 original periods at the published 3 ft limit with K-cycle, restart 24, 729 Newton and 2,947 Krylov iterations and zero sparse recoveries. All 181 binary head records were identical to the saved matched development run. Release computation took 206.49 s with native MF6 running concurrently, including 78.80 s in iterations. Isolated post-construction timings were 161.07 s (K) and 169.77 s (V) at 3 ft, and 190.82 s (K) and 205.17 s (V) at 0.1 m. The old prepared archive required an explicit native-unit limit equivalent to the authored 3 ft. No forcing was recompiled. [Isolated four-way comparison](../release_evidence/v0.5.0/long-island-cycles.json)
- **Zell and Sanford.** The retained DEM-start table covers all 74 historical K-cycle qualifications. The release reran 0414_0415 with the same DEM-start setup, five-level K-cycle and 240-update limit. Its accepted head file was byte-identical to the qualified run, reproducing 0.05059 mm RMS and 2.5283 mm maximum head error, 14 Newton and 83 Krylov iterations and zero sparse recoveries. Its post-construction time was 27.54 s, including the mandatory 1.76 s physical safeguard. The other 73 entries are historical qualification measurements. [DEM-start evidence](../release_evidence/v0.5.0/zell-dem-reference.csv)
- **Other transient references.** The original official transient and shared-start comparisons retain their measured head, budget and balance gates. Release coverage includes all 50 three-layer and all 11 large confined shared-start head records. [Official transient evidence](../release_evidence/v0.5.0/transient-reference.csv) · [Shared-start evidence](../release_evidence/v0.5.0/shared-start-reference.csv)

The solution and source archives are external. Reviewers can invoke the [example](../examples/run_mf6_model.py), [MF6 guide](../source/mf6_interoperability.rst), historical qualification tables and the selected scripts in `working_tests/`. An installed wheel contains the standalone head and native listing/binary budget comparison modules. Native budget file contents and time coverage are recorded separately from observed head parity.

## Local release checks

The migration baseline at `cf0ee8f` passed 266 CUDA checks and 250 CPU checks. The CPU run skipped 16 GPU-specific cases. The seven historical high-memory checks have a separate test marker; four additional CUDA truth comparisons, including the 1,000-square to 3,000-square grids, passed. An isolated 742 KiB wheel installed its base dependencies and ran the original 100-step well-reduction fixture on CPU without FloPy or checkout modules. Both installed audit command lines loaded; pip dependency checking and the Sphinx HTML build passed. [Machine-readable local results](../release_evidence/v0.5.0/regressions.json)

Humboldt passed the gross native listing-package comparison for all 661 budget times, including reconstructed storage. All 661 SFR endpoints passed. Maximum reach continuity residual was 5.96e-8 cubic feet/day; maximum groundwater/network exchange mismatch was 2.91e-11 cubic feet/day. Across 882 wet/dry cell-timestep disagreements the largest disputed saturated thickness was 0.00572 mm. The saved native cellwise binary evidence is limited by its recorded terms and times. Three-layer and confined shared-start native binary package comparisons passed all 50 and 11 saved times. [Release-run scopes, results and acceptance gates](../release_evidence/v0.5.0/regional-checks.json)

## Release corrections and source identity

The tested production files are pinned to `5677b03`. SHA-256 hashes cover every installed module and numerical profile. The earlier manifest records its historical source snapshot. [Current wheel and source manifest](../release_evidence/v0.5.0/source_manifest.json) · [Historical manifest](../release_evidence/source_manifest.json)

| Defect | Correction | Evidence |
| --- | --- | --- |
| An existing rates file could be reused for a different run. | Cache identity includes the prepared file, run, report, accepted sequence and selected history. Stale results are reconstructed. | Reuse, changed report, changed setup, alternative heads and truncation tests. |
| An interrupted comparison CSV or a rewritten prefix could supply incorrect head statistics. | Atomic receipts retain results, options and per-record hashes. Changed files require prefix verification. The CSV is regenerated from the receipt. | Interrupted write, append, rewrite, truncation, unit change and original report sequence tests. |
| Relative setup paths failed during read-only SQLite access. | Prepared input and comparison paths are expanded and resolved before opening files. | Relative paths, absolute paths, home expansion and filenames containing spaces. |
| The NPF graph switch left additional graph users active. | A run-wide switch governs Newton commits, SFR routing including parallel inlets, FGMRES and multigrid application and refresh. The narrower NPF option remains available. | Coupled CUDA comparison with capture and replay entry points instrumented to fail. |
| Current capability descriptions and checkout-based CI did not cover the installed release. | The guide identifies importer-specific defaults and the supported package set. A separate CI job downloads only the wheel, model, native heads and smoke script. | Four accepted steps, maximum native head error 3.88e-9 m, fixed heads and local/global balance checks. |

The corrections change verification and opt-in execution controls. With the default graph setting the same Newton, FGMRES, multigrid and stream calculations are selected on the qualified GPU. The platform check selects ordinary ordered routing on drivers without conditional graphs. Regional qualifications retain their original source and timing provenance.

### Completed Long Island native reference

Stock MF6 6.6.2 completed all 181 original periods at the authored 3 ft limit. It took 870 outer and 39,147 inner iterations. Active process CPU time was 3 h 42 min 43 s. Elapsed wall time was 4 h 13 min 4 s, including a requested pause. A matched native post-construction clock is unavailable for this reference. The release K-cycle run had a worst timestep RMS head difference of 2.411 mm, raw maximum of 2.116 m and jointly wet maximum of 0.517 m. Both raw-head and gross-package strict gates failed. Signed cumulative water-balance discrepancies were −0.000241% for MF6 and −0.002436% for DarcyWarp. This is a full interoperability result at the published closure. The largest gross package difference was specific-yield storage inflow at 34,328 m³/day. [Native completion and four-cycle comparisons](../release_evidence/v0.5.0/long-island-native.json) · [Per-package differences](../release_evidence/v0.5.0/package-differences.json)

## Review procedure

Review the release branch against `main`. Verify that the qualification records refer to the reviewed production sources and that the branch still contains the v0.4.1 base. After explicit approval, merge the reviewed head into `main` using a merge commit and tag the approved merge as `v0.5.0`. Reconcile `dev` separately, retaining its research-only history. Keep the release branch until the merge, tag and reconciliation have been verified and deletion has been authorized.
