# SFR development port (not yet a supported groundwater package)

This is the initial isolated translation of selected USGS stream-routing
routines into Python and FP64 NVIDIA Warp. It does not enable SFR in
the MF6 importer, change the existing NPF/STO operator or advertise
full MODFLOW SFR/SFR2 compatibility.

## Source map

The MF6 reference is the same version already pinned by the DarcyWarp
NPF/STO formulation, MODFLOW 6.6.2.

- [gwf-sfr.f90](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterFlow/gwf-sfr.f90):
  sfr_calc_reach_depth, sfr_calc_qman, sfr_calc_cond, sfr_calc_qgwf.
  The initial port supports the original one-point cross-section
  interpretation: area = width * depth and wetted perimeter = width.
  It retains the groundwater-head clamp at the streambed bottom,
  conductance, direction of exchange and wetting multiplier.
- [SmoothingFunctions.f90](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Utilities/SmoothingFunctions.f90):
  sChSmooth.
- [gwf-sfr-steady.f90](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterFlow/submodules/gwf-sfr-steady.f90):
  steady midpoint discharge and available-flow leakage limit.
  The root finder in this initial port is a bracketed bisection, not a
  literal translation of MF6's hybrid Newton/bisection iterations.
  Consequently, native numerical edge-case parity is not established.
- [GwfSfrCommon.f90](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/ModelUtilities/GwfSfrCommon.f90):
  kinematic_residual and kinematic_storage are translated directly in
  Python and as device functions. The native storage helper's
  branch-dependent sign is intentionally retained, not reinterpreted.
  The [transient reach solver](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterFlow/submodules/gwf-sfr-transient.f90)
  has not yet been ported.
- SFR2 is the legacy MODFLOW-2005/NWT SFR package, not a separate
  MODFLOW 6 package. The equations in CALCUNSATFLOBOT and the
  rectangular ICALC=1 part of CALC_UNSAT_INFIL were read from the
  [MODFLOW-2005 source mirror, gwf2sfr7.f](https://github.com/jdhughes-dev/modflow-2005-upcg/blob/7b7dc999372ed8eb855c789558bb336d2bb2e61b/code/src/gwf2sfr7.f).
  The code translates the bed-bottom infiltration capacity, the
  wave-allocation guard and rectangular seepage supply limit. These
  functions do not compute groundwater recharge through the unsaturated
  zone. The wave state and its propagation remain to be ported.

USGS MF6 6.6.2 declares CC0-1.0 subject to its licence qualifications.
The Python/Warp adaptations in this repository are AGPL-3.0-or-later.
See THIRD_PARTY_NOTICES.md. No endorsement is implied.

## Current callable interface

The host reference has no Warp import. For example:

    import numpy as np

    from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork

    reaches = [
        Reach(length=100.0, width=2.0, bed_top=10.0,
              bed_thickness=0.5, bed_k=0.001, slope=0.001,
              manning_n=0.03, cell=(0, 0, 0)),
        Reach(length=100.0, width=2.0, bed_top=9.9,
              bed_thickness=0.5, bed_k=0.001, slope=0.001,
              manning_n=0.03, cell=(0, 0, 1)),
    ]
    network = SFRNetwork(reaches, [(0, 1, 1.0)])
    heads = np.array([[[9.0, 10.2]]])
    result = network.solve_steady(
        heads, inflow=[1.0, 0.0], lateral=[0.0, 0.1],
        unit_conversion=1.0, device=None)
    print(result.stage, result.outflow, result.exchange)
    print(result.groundwater_rhs)

Use device="cpu" or device="cuda:0" for the FP64 Warp counterpart.
All volumes and rates must use model length/time units. Set the Manning
unit conversion appropriately, e.g. 86400 for metre/day with Manning n
expressed in seconds per metre^(1/3).

Explicit directed connection fractions are normalised by the caller:
the outgoing fractions of each non-terminal reach must sum to one.
The graph is sorted into dependency levels; each level gathers
upstream discharges using CSR adjacency. Confluences, splits and
multiple reaches in one groundwater cell are retained.

Exchange is positive from the aquifer to the stream, and negative for
stream leakage into the aquifer. The returned groundwater_rhs has the
opposite sign and sums all reaches in a cell. Pass active and fixed
masks to suppress exchange on inactive and prescribed-head cells.
The result is an exchange evaluation at supplied heads, not a coupled
groundwater solve. Do not add it alongside equivalent RIV, WEL or
recharge terms.

The present Warp path allocates/uploads the network and downloads
the result on each call. It is not yet a resident GPU operator.

## Remaining implementation

1. Port the complete steady native iteration, including dry/wet cases,
   source adjustment, rainfall, evaporation and negative runoff.
   Add tabulated irregular cross sections, diversions, constant/inactive
   reach states, native USTRF semantics and stress-period scheduling.
2. Port sfr_calc_transient, its previous-time reach states, Picard/Newton
   iterations and storage budgets. Advance state only after acceptance.
3. Integrate the reach exchange into the native 3D NPF residual,
   Jacobian/preconditioner and independent physical audit. Preserve
   existing groundwater and stream equations, source ownership, individual
   exchange budgets and accepted/rejected timestep semantics.
   Include nonlocal upstream coupling in the solver design; a single
   stale RIV stage or leakage evaluation is not a coupled SFR solve.
4. Implement the native MF6 importer, fail closed for unsupported options,
   and preserve native period inheritance/explicit clearing.
5. Port legacy SFR2 unsaturated state, ROUTWAVESIT, ROUTWAVESST, UZFLOW,
   LEADWAVE, TRAILWAVE, UZMASSBAL, channel routing and legacy segment inputs
   from pinned USGS source. Validate wave travel times and water content,
   unsaturated storage, delayed recharge and restart behaviour against
   legacy native executables before integrating it with NPF.
6. Persist the reach topology, state, device buffers and budgets across
   groundwater iterations and timesteps. Benchmark CPU/CUDA on representative
   branching and long-chain networks after numerical qualification.

## Verification

    python -m pytest -q tests/test_sfr_port.py

The tests cover analytical Manning discharge, smoothing, groundwater-head
clipping, water-limited losses, gaining reaches, split/confluence continuity,
duplicate-cell exchange accumulation, CHD/inactive suppression, CPU/Warp
agreement, native transient residual/storage branch equations and the
legacy rectangular infiltration primitives.

The matched-head native test builds a small structured MF6 model and
compares stage, GWF exchange and external outflow from the SFR budget.
It is deliberately not a test of coupled DarcyWarp groundwater/SFR
convergence. It requires the repository's pinned MF6 executable and FloPy.

At the initial commit, neither the Python tests nor the Warp/MF6 comparison
tests have been executed in the authoring environment. The GitHub CI
workflow currently targets main only; adding tests is not evidence
they pass. Do not enable this implementation in the production importer
until the CPU and CUDA tests and the native comparisons have passed.
