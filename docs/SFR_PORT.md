# Coupled streamflow routing

DarcyWarp couples native MF6-style SFR to the 3D NPF and 2D groundwater solvers. Applications can construct `Reach`, `SFRNetwork` and `SFRPackage` from `DARCY_WARP_PACKAGE.physics.sfr` or import a supported SFR package from a structured MF6 workspace. The public groundwater methods accept SFR packages during model construction and through `update_sfr_packages(packages=...)`. Specify reach cells in layer, row, column order for 3D. The 2D adapter maps its cell references into the groundwater grid.

The package routes directed reach connections, tributaries, diversions, runoff and evaporation. It supports tabular cross-sections, specified stages, changing reach status and transient channel storage. Network and storage histories follow accepted groundwater state. Rejected Newton trials use separate state. The optimized rectangular CUDA route retains an ordered endpoint verification and a general router for networks outside the optimized hydraulic conditions.

Use the independent or periodic acceptance modes to re-evaluate selected endpoints with the reference equations. Reports retain reach convergence, exchange and water balance where available. Missing native reach or cell-budget records limit what can be verified against MF6. The legacy SFR2 unsaturated wave implementation remains on the development branch pending a coupled native qualification.

USGS source files and licence information are recorded in the [third-party notices](../THIRD_PARTY_NOTICES.md). The [MF6 guide](../source/mf6_interoperability.rst) covers execution and restart.
