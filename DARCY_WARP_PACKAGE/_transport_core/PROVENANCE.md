# Native transport component provenance

This repository owns and ships this numerical implementation. It is adapted
from `pdurney93/universal_fd_fv_fe_solver_gpu` at revision
`f24af278a8cb1e77d95db9c2ccedc9e9a6564b65`, following the owner's instruction to
integrate transport and tracking natively on 11 December 2026. No installation,
source checkout or import of that development package is required at runtime.

Physical transport and path algorithms were independently developed in that
repository. Its Warp transport spatial/stage/coupling implementation adapted
FloodWarp components distributed under **AGPL-3.0-only**. The transport Warp
FGMRES implementation adapted DarcyWarp components distributed under
**AGPL-3.0-or-later**. Their source-file notices remain and both component
licence texts accompany this package. This does not change the grants on the
native repository's pre-existing code; distributing the combined components
must respect the included AGPL version 3 grants.

References, numerical restrictions and validation for this port are documented
in the native repository's transport guide. Native hydraulic receipt hooks
remain in their owning hydraulic package and retain its existing provenance.
No native RichardsWarp implementation is copied into another repository.
