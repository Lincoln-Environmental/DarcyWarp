"""Real layered DIS test case and single-run CPU timing for NPF derivatives."""
from time import perf_counter

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization


def run(nx=8, ny=4, *, convertible=True, transient=True, perturb=0., device="cpu", gradients=False, restore=False):
    wp.init()
    start = perf_counter()
    shape = (2, ny, nx)
    rng = np.random.default_rng(732)
    layer, row, col = np.indices(shape)
    k = rng.uniform(.6, 1.3, (*shape, 3)) * [12., 7., .85]
    active = np.ones(shape, dtype=bool)
    active[:, -1, nx//2] = False
    fixed = (col == 0) | (col == nx-1)
    h = 7.5 - 1.4*col/(nx-1)
    src = np.where(layer == 0, .003, 0.)
    src[1, 1, nx//2] = -.04
    boundary = (row == 0) & ~fixed & active
    d = dict(conductivity=k*rng.normal(size=k.shape)*.4,
             fixed=.1*rng.normal(size=shape), previous=.06*rng.normal(size=shape),
             ss=rng.normal(size=shape)*.0002, sy=.03*rng.normal(size=shape),
             ghb_head=boundary*.1*rng.normal(size=shape),
             ghb_conductance=boundary*.03*rng.normal(size=shape),
             source=.01*rng.normal(size=shape)*active*~fixed)
    s = WarpDarcySolver3D(nx=nx, ny=ny, nz=2, dx=2., dy=3., device=device,
                          formulation="mf6_6_6_2_npf", implementation="fast", solver="kcycle")
    k += perturb*d["conductivity"]
    z = np.broadcast_to(np.array([10., 4., 0.])[:, None, None], (3, ny, nx)).copy()
    z[1] += .04*np.sin(col[0]*.3)
    s.build_from_layers(z_interfaces=z, kx_field=k[..., 0], ky_field=k[..., 1], kz_field=k[..., 2],
                        active=active, bc_mask=fixed, bc_values=h+perturb*d["fixed"], initial_head=h,
                        rhs=(src+perturb*d["source"])*active*~fixed,
                        ghb_conductance=.3*boundary+perturb*d["ghb_conductance"],
                        ghb_head=6.9+perturb*d["ghb_head"])
    options = dict(unconfined=convertible, npf_cell_type=(layer == 0).astype(int)*int(convertible),
                   npf_final_relative_tolerance=1.e-11, acceptance_mode="independent", return_info=True)
    if transient:
        options.update(transient=True, dt=.25, head_prev=h+.08+perturb*d["previous"],
                       ss=.0009+perturb*d["ss"], sy=.15+perturb*d["sy"])
    else:
        for key in ("previous", "ss", "sy"):
            del d[key]
    wp.synchronize_device(device)
    prep = perf_counter()-start
    start = perf_counter()
    heads, info = s.solve(**options)
    forward = perf_counter()-start
    if not info["converged"]:
        raise RuntimeError(info["stop_reason"])
    w = s._session._npf662_workspace_holder["workspace"]
    fluxes = w.q.numpy().copy().reshape((*shape, 3))
    y = np.concatenate([heads[active], fluxes.ravel()])
    if not gradients:
        s.close()
        return y
    start = perf_counter()
    op = NPFLinearization(s)
    if restore:
        snapshot = op.checkpoint()
        op.restore(snapshot)
        assert snapshot.memory_bytes <= 7*heads.nbytes
    setup = perf_counter()-start
    weight = rng.normal(size=shape)*active
    flow_weight = rng.normal(size=fluxes.shape)*.01
    start = perf_counter()
    v, q = op.jvp(d, face_flows=True)
    tangent = perf_counter()-start
    start = perf_counter()
    g = op.vjp(weight, face_forcing=flow_weight, fields=d)
    adjoint = perf_counter()-start
    lhs = np.sum(weight*v)+np.sum(flow_weight*q)
    rhs = sum(np.sum(d[key]*g[key]) for key in d)
    np.testing.assert_allclose(lhs, rhs, atol=2.e-9, rtol=5.e-9)
    print(dict(shape=shape, convertible=convertible, transient=transient, controls=sum(a.size for a in d.values()),
               prepare=prep, forward=forward, setup=setup, tangent=tangent, adjoint=adjoint,
               total=forward+setup+adjoint, iterations=op.diagnostics["iterations"],
               relative_residual=op.diagnostics["true_residual"]/op.diagnostics["initial_residual"],
               transpose_error=abs(lhs-rhs)), flush=True)
    op.close()
    s.close()
    return y, np.concatenate([v[active], q.ravel()])


if __name__ == "__main__":
    run(gradients=True)
    for width in (32, 96):
        for convertible in (False, True):
            run(width, width//2, convertible=convertible, gradients=True)

