# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproduce the 250 m NPF comparison using an independently supplied forward_final.npz.

Set CANTERBURY_FORWARD to the archive. Timings exclude archive decoding.
Populate the Warp cache first. The two K perturbations check gradients.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from scipy.ndimage import distance_transform_edt
import warp as wp

from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls
from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D


def inputs(path):
    hasher = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            hasher.update(block)
    digest = hasher.hexdigest()
    if digest != "d9af7d3e74031507cbce820753010e75ad59d59b6afdb8dfc096593440a7bcad":
        raise ValueError("Expected the issued 250 m forward_final.npz")
    with np.load(path) as archive:
        d = dict(archive)
    active = d["active"] > 0
    top = d["dem_min"].astype(float)
    # Reproduce the study's terrain() for the seven missing DEM pixels.
    missing = ~np.isfinite(top)
    ii, jj = distance_transform_edt(missing, return_distances=False, return_indices=True)
    fill = active & missing
    top[fill] = top[ii[fill], jj[fill]]
    top[~active] = 0.
    d["top"] = top
    return d


def build(d, device):
    active = d["active"] > 0
    fixed = active & (d["bc_mask"] > 0)
    b = np.where(active, d["aq_thickness"], 1.).astype(float)
    k = (np.where(active, d["transmissivity"].astype(float), 1.)/b)[None]
    conductance = np.nan_to_num(d["mass_balance_ghb_conductance"]).astype(float)
    ny, nx = active.shape
    start = perf_counter()
    model = WarpDarcySolver3D(nx=nx, ny=ny, nz=1, dx=250., dy=250., device=device,
                              formulation="mf6_6_6_2_npf", implementation="fast", solver="kcycle")
    model.build_from_layers(z_interfaces=np.stack([d["top"], d["top"]-b]),
        kx_field=k, ky_field=k, kz_field=k, active=active[None], bc_mask=fixed[None],
        bc_values=d["bc_values"][None], initial_head=d["top"][None],
        rhs=np.where(active & ~fixed, d["recharge"].astype(float)*250.**2, 0.)[None],
        ghb_conductance=conductance[None], ghb_head=d["gh_head"][None])
    wp.synchronize_device(device)
    return model, k, b, perf_counter()-start


def solve(model, layout, levels):
    controls = NPF662KCycleControls(levels=levels) if levels is not None else None
    if layout == "cached":
        layout = "dense"
        controls = NPF662KCycleControls(levels=5, cached_line_factors=True,
                                         coarse_sweeps=2, device_hierarchy_build=True)
    start = perf_counter()
    h, info = model.solve(npf_layout=layout, max_outer=20, max_cycles=160, krylov_restart=10,
        npf_newton_controls=NPF662NewtonControls(max_head_change_m=5000., inner_forcing=1.e-7),
        npf_preconditioner="kcycle", npf_kcycle_controls=controls, acceptance_mode="independent")
    elapsed = perf_counter()-start
    assert info["converged"] and info["independent_acceptance"]["independent_accepted"]
    assert layout == "auto" or layout == info["npf_layout"], info["layout_reason"]
    mg = info["multigrid"]
    physical = info["physical_acceptance"]
    metrics = dict(solve_s=elapsed, numerical_s=info["seconds"], setup_s=info["numerical_setup_seconds"],
                   acceptance_s=info["independent_acceptance_seconds"], method=info["krylov_method"],
                   layout=info["npf_layout"], levels=mg["actual_levels"], reused=mg["hierarchy_reused"],
                   mg_bytes=mg["allocated_device_bytes"], iterations=info["krylov_iterations"],
                   recovery=info["sparse_recovery_attempts"], physical_rms=physical["physical_rms"],
                   imbalance=physical["relative_cell_imbalance"], signed=physical["signed_imbalance"],
                   peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
    return h, metrics


def measure(d, device, layout, levels=6, check_gradient=False, reference=None):
    model, k, b, build_s = build(d, device)
    h, result = solve(model, layout, levels)
    result["build_s"] = build_s
    if reference is not None:
        delta = (h[0]-reference)[d["active"] > 0]
        result.update(head_max=float(np.max(abs(delta))), head_rms=float(np.sqrt(np.mean(delta**2))),
            ghb_max=float(np.nanmax(abs(d["mass_balance_ghb_conductance"]*(h[0]-reference)))))
    start = perf_counter()
    op = NPFLinearization(model, rtol=2.e-11, restart=10)
    wp.synchronize_device(device)
    result["bind_s"] = perf_counter()-start
    cells = d["obs_i"], d["obs_j"]
    start = perf_counter()
    residual = (h[0][cells]-d["obs"])/d["sigma"]
    forcing = np.zeros_like(h)
    np.add.at(forcing[0], cells, residual/d["sigma"])
    result["objective"] = float(.5*residual@residual)
    g = op.vjp(forcing, fields=("conductivity", "source", "ghb_conductance"))
    gt = g["conductivity"][0].sum(axis=-1)/b
    result.update(reverse_s=perf_counter()-start, reverse_iterations=op.diagnostics["iterations"])
    result["objective_gradient_s"] = result["solve_s"] + result["bind_s"] + result["reverse_s"]
    dt = np.nan_to_num(d["transmissivity"].astype(float))*np.random.default_rng(2026).normal(size=b.shape)
    start = perf_counter()
    dk = np.where(d["active"] > 0, dt/b, 0.)[None]
    v = op.jvp(dict(conductivity=np.repeat(dk[..., None], 3, axis=-1)))
    result.update(tangent_s=perf_counter()-start, tangent_iterations=op.diagnostics["iterations"])
    op.close()
    tangent = float(np.sum(v*forcing))
    reverse = float(np.sum(gt*dt))
    result["dot_error"] = abs(tangent-reverse)/max(abs(tangent), abs(reverse))
    assert result["dot_error"] < 1.e-7
    if check_gradient:
        costs = []
        updates = []
        step = 1.e-4
        for sign in (1., -1.):
            trial = k + sign*step*dk
            start = perf_counter()
            model.update_K_fields(kx_field=trial, ky_field=trial, kz_field=trial)
            update_s = perf_counter()-start
            state, update = solve(model, layout, levels)
            updates.append(dict(update, update_k_s=update_s))
            r = (state[0][cells]-d["obs"])/d["sigma"]
            costs.append(.5*r@r)
        fd = (costs[0]-costs[1])/(2.*step)
        result.update(updates=updates, fd=fd, adjoint=reverse, fd_error=abs(fd-reverse)/abs(reverse))
        assert result["fd_error"] < 1.e-5
    result["process_peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.
    model.close()
    return h[0], result


if __name__ == "__main__":
    wp.init()
    archive = inputs(Path(os.environ["CANTERBURY_FORWARD"]))
    device = "cpu"
    layout = os.environ.get("CANTERBURY_LAYOUT", "packed")
    baseline = os.environ.get("CANTERBURY_DENSE_HEAD")
    head, stats = measure(archive, device, layout, levels=None if layout == "auto" else 6,
                          check_gradient=layout in ("packed", "auto"),
                          reference=np.load(baseline) if baseline else None)
    if layout == "dense":
        np.save("canterbury_dense.npy", head)
    print(json.dumps(stats, indent=2, default=float))
