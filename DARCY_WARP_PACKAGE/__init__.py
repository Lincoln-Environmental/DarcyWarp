# SPDX-License-Identifier: AGPL-3.0-or-later
"""
DarcyWarp groundwater flow solvers and benchmarks.
"""

from __future__ import annotations

__version__ = "0.4.0"

# Lazy exports: importing the package must not require optional dependencies
# such as warp or MODFLOW 6 to be installed until a solver is actually created.

__all__ = [
    "ChannelParticleTracker",
    "DarcyTransport",
    "GridBuilder",
    "GroundwaterConvergenceError",
    "LakeBudget",
    "LocalFlowSolver",
    "LocalParticleTracker",
    "Model3DInputs",
    "NPF662KCycleControls",
    "NPF662NewtonControls",
    "ParticleTracker",
    "RandomWalkTransportSolver",
    "RectilinearGrid",
    "RefinedHeat",
    "SFR2Lake",
    "SFR2Step",
    "StreamTransport",
    "TransientTransportSolver",
    "TransportSolver",
    "UZFBudget",
    "WarpDarcySolver",
    "WarpDarcySolver3D",
    "create_solver",
    "run_sfr2",
]


def __getattr__(name: str):
    if name in ("LakeBudget", "SFR2Lake"):
        from . import sfr2_lakes
        return getattr(sfr2_lakes, name)
    if name == "UZFBudget":
        from .uzf import UZFBudget
        return UZFBudget
    if name in ("run_sfr2", "SFR2Step"):
        from . import sfr2
        return getattr(sfr2, name)
    if name == "RefinedHeat":
        from .heat import RefinedHeat
        return RefinedHeat
    if name == "LocalParticleTracker":
        from .refined_particles import LocalParticleTracker
        return LocalParticleTracker
    if name == "StreamTransport":
        from .refined_stream import StreamTransport
        return StreamTransport
    if name == "LocalFlowSolver":
        from .local_flow import LocalFlowSolver
        return LocalFlowSolver
    if name == "GridBuilder":
        from .refinement import GridBuilder
        return GridBuilder
    if name == "RectilinearGrid":
        from .grid import RectilinearGrid
        return RectilinearGrid
    if name in {
        "DarcyTransport", "TransportSolver", "TransientTransportSolver",
        "ParticleTracker", "RandomWalkTransportSolver", "ChannelParticleTracker",
    }:
        from importlib import import_module

        module = import_module("DARCY_WARP_PACKAGE.transport")
        return getattr(module, name)
    if name == "GroundwaterConvergenceError":
        from DARCY_WARP_PACKAGE.solvers.acceptance import GroundwaterConvergenceError

        return GroundwaterConvergenceError
    if name == "create_solver":
        from DARCY_WARP_PACKAGE.factory import create_solver

        return create_solver
    if name == "WarpDarcySolver":
        from DARCY_WARP_PACKAGE.model import WarpDarcySolver

        return WarpDarcySolver
    if name == "WarpDarcySolver3D":
        from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

        return WarpDarcySolver3D
    if name == "Model3DInputs":
        from DARCY_WARP_PACKAGE.model_3d_inputs import Model3DInputs

        return Model3DInputs
    if name == "NPF662NewtonControls":
        from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls

        return NPF662NewtonControls
    if name == "NPF662KCycleControls":
        from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls

        return NPF662KCycleControls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
