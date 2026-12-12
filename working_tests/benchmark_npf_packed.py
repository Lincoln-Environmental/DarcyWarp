# SPDX-License-Identifier: AGPL-3.0-or-later
"""Single matched solves, in fresh processes for independent peak RSS.

Run from a checkout with python -m working_tests.benchmark_npf_packed.
The first small case populates the Warp cache outside measured processes.
"""
import json
import multiprocessing
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls
from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D


def build(shape, fraction, device):
    nz, ny, nx = shape
    z, y, x = np.indices(shape)
    k = np.exp(.6*np.sin(x*.14)*np.cos(y*.09) + .25*z)
    top = 15. + .3*np.sin(.09*x[0])
    interfaces = top[None] - 7.*np.arange(nz+1)[:, None, None]
    # Connected, variable-width strip, spanning both fixed ends.
    width = np.round(ny*(fraction + min(.1, fraction*.4, 1.-fraction)*np.cos(2*np.pi*x/nx)))
    start = np.floor((ny-width)*(.5+.32*np.sin(4*np.pi*x/nx)))
    active = (y >= start) & (y < start+width)
    if nz > 1:
        active[:, ny//2, nx//3:nx//3+2] = False
    fixed = active & ((x == 0) | (x == nx-1))
    free = active & ~fixed
    h = 13.2 - 1.4*x/(nx-1)
    conductance = np.where(free & (x % 23 == 5) & (y % 7 == 0), .8, 0.)
    s = WarpDarcySolver3D(nx=nx, ny=ny, nz=nz, dx=5., dy=5., device=device,
                          formulation="mf6_6_6_2_npf", implementation="fast", solver="kcycle")
    s.build_from_layers(z_interfaces=interfaces, kx_field=k, ky_field=k*.7, kz_field=k*.15,
                        active=active, bc_mask=fixed, bc_values=h, initial_head=np.broadcast_to(top, shape).copy(),
                        rhs=np.where(free & (z == 0), .0002, 0.),
                        ghb_conductance=conductance, ghb_head=h-.1)
    return s, active, free, h, conductance, k, z


def measure(shape, fraction, mixed, layout, device, path, pipe=None):
    wp.init()
    start = perf_counter()
    s, active, free, h, c, k, z = build(shape, fraction, device)
    wp.synchronize_device(device)
    build_time = perf_counter()-start
    options = dict(npf_layout=layout, npf_preconditioner="kcycle",
                   npf_newton_controls=NPF662NewtonControls(inner_forcing=.01 if mixed else 1.e-7),
                   npf_final_relative_tolerance=1.e-10, acceptance_mode="independent",
                   unconfined=mixed, npf_cell_type=(z == 0)*int(mixed), krylov_restart=10)
    start = perf_counter()
    head, info = s.solve(**options)
    wp.synchronize_device(device)
    public = perf_counter()-start
    assert info["npf_layout"] == layout and info["converged"], info["stop_reason"]
    rng = np.random.default_rng(732)
    direction = rng.normal(size=shape)*free*.002
    weight = rng.normal(size=shape)*free
    residual = np.where(free, head-h, 0.)
    start = perf_counter()
    op = NPFLinearization(s, restart=10)
    wp.synchronize_device(device)
    bind = perf_counter()-start
    start = perf_counter()
    cost, g = op.objective_gradient(residual, weight, fields=("conductivity", "source", "ghb_conductance"))
    adjoint = perf_counter()-start
    reverse = op.diagnostics
    start = perf_counter()
    v = op.jvp(dict(source=direction))
    tangent = perf_counter()-start
    lhs = np.sum(v*weight**2*residual)
    rhs = np.sum(g["source"]*direction)
    mg = info["multigrid"]
    result = dict(device=device, layout=layout, shape=shape, active=int(active.sum()),
                  free=int(free.sum()), mixed=mixed, method=info["krylov_method"],
                  build=build_time, public=public, setup=info["numerical_setup_seconds"],
                  solve=info["seconds"], audit=info["independent_acceptance_seconds"],
                  peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
                  iterations=info["krylov_iterations"], outer=info["outer_iterations"],
                  mg_bytes=mg["allocated_device_bytes"], applications=mg["applications"],
                  pc_s=mg["preconditioner_enqueue_seconds"], levels=mg["actual_levels"],
                  physical_rms=info["physical_acceptance"]["physical_rms"],
                  imbalance=info["physical_acceptance"]["relative_cell_imbalance"],
                  signed=info["physical_acceptance"]["signed_imbalance"],
                  sparse=info["sparse_recovery_attempts"], gradient_time=public+bind+adjoint,
                  bind=bind, adjoint=adjoint, tangent=tangent, objective=cost,
                  dot_relative=abs(lhs-rhs)/max(abs(lhs), abs(rhs), 1.e-30),
                  reverse_iterations=reverse["iterations"], tangent_iterations=op.diagnostics["iterations"],
                  reverse_relative=reverse["true_residual"]/reverse["initial_residual"],
                  graph_solves=info["fgmres_graph_solves"])
    op.close()
    fields = dict(head=head, ghb=c*(head-h+.1), tangent=v, gradient=g["conductivity"])
    if path is not None:
        # Second evaluation changes conductivity, keeping original initial heads.
        start = perf_counter()
        s.update_K_fields(kx_field=k*1.05, ky_field=k*.68, kz_field=k*.145)
        update_k = perf_counter()-start
        start = perf_counter()
        changed, update = s.solve(**options)
        assert update["converged"]
        result.update(update_k=update_k, update_s=perf_counter()-start, update_solve=update["seconds"],
                      reuse=update["multigrid"]["hierarchy_reused"])
        fields["updated_head"] = changed
        if layout == "dense":
            np.savez(path, **fields)
        else:
            with np.load(path) as dense:
                result["max_diff"] = {name: float(np.max(abs(value-dense[name]))) for name, value in fields.items()}
            path.unlink()
            if max(result["max_diff"].values()) > 1.e-6 or result["dot_relative"] > 1.e-7:
                raise AssertionError(result)
    s.close()
    if pipe is not None:
        pipe.send(result)
        pipe.close()


def sweep(device, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for layout in ("dense", "packed"):
        measure((2, 6, 12), 1., True, layout, device, None)
    ctx = multiprocessing.get_context("spawn")
    cases = [((1, 160, 192), fraction, False) for fraction in (1., .75, .50, .25)]
    cases.extend([((1, 352, 512), .35, False), ((3, 64, 112), .5, False),
                  ((3, 64, 112), .5, True)])
    for idx, (shape, fraction, mixed) in enumerate(cases):
        for layout in ("dense", "packed"):
            rx, tx = ctx.Pipe(duplex=False)
            args = shape, fraction, mixed, layout, device, folder/"reference.npz", tx
            process = ctx.Process(target=measure, args=args)
            process.start()
            tx.close()
            process.join()
            if process.exitcode:
                raise RuntimeError((args[:-1], process.exitcode))
            result = rx.recv()
            rx.close()
            print(result, flush=True)
            path = folder/f"{idx}_{layout}.json"
            path.write_text(json.dumps(result, default=float, indent=2)+"\n")


if __name__ == "__main__":
    sweep("cpu", Path("packed_results/cpu"))
    if wp.is_cuda_available():
        sweep("cuda:0", Path("packed_results/cuda"))
