# Third-party attributions and licences

DarcyWarp is developed by Patrick Durney and Jaco Fourie at Lincoln Agritech Ltd
and is distributed under **AGPL-3.0-or-later**, except where a source file
explicitly carries a different SPDX licence identifier. The project licence
is in [LICENSE](LICENSE).

## USGS MODFLOW 6: scientific formulation and validation reference

The DarcyWarp `mf6_6_6_2_npf` option independently implements selected
groundwater-flow and storage equations and numerical conventions specified by
the USGS **MODFLOW 6** Groundwater Flow Model, including the **NPF (Node
Property Flow)** and **STO (Storage)** packages. DarcyWarp implements these
methods using Python, NumPy and NVIDIA Warp. The implementation is not an
official MODFLOW 6 distribution, a wrapper of its Fortran solver, or a claim
of exact support for every MODFLOW 6 package or option.

Scientific / software reference:

> Langevin, C. D., Hughes, J. D., Provost, A. M., and contributors (2025).
> *MODFLOW 6 Modular Hydrologic Model*, version 6.6.2, released 12 May 2025.
> U.S. Geological Survey software release.
> https://doi.org/10.5066/F76Q1VQV

The [MODFLOW 6.6.2 software citation](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/CITATION.cff)
is authoritative for the full contributor list and software DOI.
The official [NPF](https://modflow6.readthedocs.io/en/6.6.2/_mf6io/gwf-npf.html)
and [STO](https://modflow6.readthedocs.io/en/6.6.2/_mf6io/gwf-sto.html)
input specifications document the referenced packages.

MODFLOW 6.6.2 declares **CC0-1.0** (with the USGS public-domain statement and
an "unless otherwise noted" qualification) in its
[licence](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/LICENSE.md).
DarcyWarp's independent NPF/STO implementation remains subject to DarcyWarp's
declared AGPL-3.0-or-later licence. MODFLOW 6 and FloPy are used for independent
comparison workflows; no MODFLOW 6 Fortran implementation or executable is
included as a part of the DarcyWarp solver distribution.

This acknowledgment does **not** imply USGS endorsement, verification or
certification of DarcyWarp. Validation against MODFLOW 6 is limited to the
documented cases and numerical options.

## NVIDIA Warp: adapted GMRES code (Apache-2.0)

`DARCY_WARP_PACKAGE/solvers/terrain_gmres_3d.py` contains an adaptation of
`GMRES._run` from
[NVIDIA Warp 1.17.0, `warp/_src/optim/linear.py`](https://github.com/NVIDIA/warp/blob/v1.17.0/warp/_src/optim/linear.py).

Upstream copyright notice:

> Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

Upstream SPDX identifier: **Apache-2.0**.

The DarcyWarp version modifies the original code for persistent GPU restart
graphs and Krylov arrays, reduced scalar readbacks between restarts,
short final restart blocks and buffer-handling changes. The adapted file
retains its **Apache-2.0** SPDX identifier and source attribution.

The complete upstream NVIDIA Warp Apache-2.0 licence, including the upstream
licence-file copyright notice, is preserved verbatim in
[third_party_licenses/NVIDIA-Warp-Apache-2.0.txt](third_party_licenses/NVIDIA-Warp-Apache-2.0.txt),
taken from [NVIDIA Warp v1.17.0 LICENSE.md](https://github.com/NVIDIA/warp/blob/v1.17.0/LICENSE.md).

The remainder of the DarcyWarp package does not acquire the Apache-2.0
identifier merely by importing or using the adapted class. NVIDIA Warp itself
is an external dependency installed by the environment, not vendored into
DarcyWarp.

NVIDIA does not sponsor, endorse or certify DarcyWarp.


## Streamflow routing and evapotranspiration translations

`physics/sfr.py`, `physics/sfr_kernels.py`, and `physics/sfr_xsections.py`
adapt SFR routines from USGS MODFLOW 6.6.2, including the steady, constant-stage
and transient reach submodules, `GwfSfrCommon.f90`, `SfrCrossSectionUtils.f90`,
and `SmoothingFunctions.f90`. `physics/evt_3d.py` and the corresponding NPF
kernels adapt the groundwater EVT equations in `gwf-evt.f90`.
`physics/hfb_3d.py` follows `condsat_modify` in `gwf-hfb.f90`, and
`physics/npf662_layers.py` follows the DIS vertical connection geometry in
`Connections.f90`. Array auxiliary stress-period resets follow
`bndgrid_reset` in `Mf6FileGridInput.f90`. These adaptations
carry the AGPL-3.0-or-later licence. The upstream CC0-1.0 attribution and USGS
licence qualifications are described above.

The legacy SFR2, UZF1 and LAK3 drivers and tests reference the USGS MODFLOW-2005 1.12.00
[SFR, UZF, LAK and LPF sources](https://github.com/MODFLOW-ORG/mf2005/tree/72ea18a0b5bca0a08409a307be64e5e50676bd37/src)
and the USGS MODFLOW-NWT 1.3.0
[SFR, UZF, LAK, WEL, UPW, BAS and NWT sources](https://github.com/MODFLOW-ORG/mfnwt/tree/d21872ae899b2401680a7213211f774443521853/src).
These include the bed infiltration, eight-point compartment allocation,
unsaturated waves, root uptake, lakebed and bank exchange, release ramps,
tabulated forcing and pumping reduction calculations.
The NWT repository declares [CC0](https://github.com/MODFLOW-ORG/mfnwt#disclaimer).
[Legacy SFR2 validation](docs/SFR2.md) and the [UZF1 and LAK3 report](docs/UZF_LAK.md)
identify the original USGS
examples and the numerical outputs generated by the reference programs.


## Native transport and tracking components

`DARCY_WARP_PACKAGE/_transport_core` is a repository-owned port of the
validated transport/particle implementation from the development repository
`pdurney93/universal_fd_fv_fe_solver_gpu` at revision
`f24af278a8cb1e77d95db9c2ccedc9e9a6564b65`. That repository is not a runtime
or installation dependency. Its independent transport and tracking algorithms
are now maintained and packaged natively here.

The Warp transport stage/spatial/coupling implementation retains its FloodWarp
adaptation notices and **AGPL-3.0-only** grant. The Warp FGMRES implementation
retains its DarcyWarp Krylov adaptation notices and **AGPL-3.0-or-later** grant.
These component grants are preserved separately from the pre-existing native
DarcyWarp files. See the bundled
[component provenance](DARCY_WARP_PACKAGE/_transport_core/PROVENANCE.md) and
[licence directory](DARCY_WARP_PACKAGE/_transport_core/licenses); both are
included in the installed wheel.

## Integrated hydrology components

The optional integrated driver bundles the following source subsets under
`DARCY_WARP_PACKAGE/integrated/_vendor`. No other checkout is needed.

* Lincoln-Environmental/irrigation_demand, 398470a035eac889a07decae20a19d73dc05e64a,
  crop profiles and irrigation controller. AGPL-3.0-only, see irrigation_demand/LICENSE.
* Lincoln-Environmental/rushton_recharge, ba17f294f1936a2d3a8da6b16520bbb67ed0abed,
  soil and surface coupling modules and their dependencies. AGPL-3.0-only,
  see rushton_recharge/LICENSE.
* Lincoln-Environmental/Overlander, 5495f523f6d62a9682c80a02325d9b06a2dddfbc,
  kinematic surface routing and required shared hydraulics. Contributed
  by the repository owner for inclusion under the DarcyWarp licence.

Only the functions, types and constants used by the coupled path are
included. Imports are relative and package initialisers are local. The
CPU routing loop adapts the kinematic scheme to the shared volume ledger.
Source modules retain their original notices. No external executable,
datasets, trained models or validation binaries are bundled.
