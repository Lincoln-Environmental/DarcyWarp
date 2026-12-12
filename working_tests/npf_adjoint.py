"""Real layered DIS test case and single-run CPU timing for NPF derivatives."""
from time import perf_counter

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization


def run(nx=8, ny=4, *, convertible=True, transient=True, perturb=0., device="cpu", gradients=False, restore=False, packages=False, streams=False):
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
    stresses = {}
    if packages:
        d["hfb"] = np.array([.012, -.07])
        d["riv"] = np.array([[.007, .04, .05], [.01, .02, -.03]])
        d["drn"] = np.array([[.003, -.08], [.015, .01]])
        d["evt"] = np.array([[.008, -.1, .07, .025], [.005, .05, -.06, .03]])
        barriers = [.15, -.6]+perturb*d["hfb"]
        drn = [[.1, 6.], [.04, 8.]]+perturb*d["drn"]
        riv = [[.2, 7.3, 5.8], [.07, 8.5, 8.]]+perturb*d["riv"]
        evt = [[.09, 7.6, 2., .85], [.12, 7.9, 1.9, 1.]]+perturb*d["evt"]
        stresses.update(hfb_entries=[((0, 1, 2), (0, 1, 3), barriers[0]),
                                     ((1, 0, 4), (1, 1, 4), barriers[1])],
                        drn_entries=[((0, 1, 3), *v) for v in drn],
                        riv_entries=[((1, 1, 3), *v) for v in riv],
                        evt_entries=[((0, 1, 2), *evt[0, :3], [.6], [.45], evt[0, 3]),
                                     ((0, 1, 5), *evt[1, :3], [], [], evt[1, 3])])
    if streams:
        from DARCY_WARP_PACKAGE.physics.sfr import SFRNetwork, SFRPackage, Reach
        n = nx-2
        # Two upstream arms merging at a common reach. A second reach
        # exchanges with the same groundwater cell below the confluence.
        reach_ids = np.arange(n)
        d["sfr"] = rng.normal(size=(n, 5))*[.06, .03, .012, .012, .002]
        inputs = np.broadcast_to([.1, .06, .02, .09, .03], (n, 5))+perturb*d["sfr"]
        inputs[:2, 0] += 1.8
        reaches = [Reach(2., 1.7, 6.85-.8*i/n, .5, inputs[i, 3], .002, inputs[i, 4],
                         (0, 1, 1+i-int(i == 3))) for i in reach_ids]
        links = [(0, 2, 1.), (1, 2, 1.)]+[(i, i+1, 1.) for i in range(2, n-1)]
        network = SFRNetwork(reaches=reaches, connections=links)
        package = SFRPackage(network=network, inflow=inputs[:, 0], lateral=inputs[:, 1],
                             rainfall=inputs[:, 2], depth_tolerance=1.e-12)
        stresses.update(sfr_packages=(package,))
    s.build_from_layers(z_interfaces=z, kx_field=k[..., 0], ky_field=k[..., 1], kz_field=k[..., 2],
                        active=active, bc_mask=fixed, bc_values=h+perturb*d["fixed"], initial_head=h,
                        rhs=(src+perturb*d["source"])*active*~fixed,
                        ghb_conductance=.3*boundary+perturb*d["ghb_conductance"],
                        ghb_head=6.9+perturb*d["ghb_head"], **stresses)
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
    exchanges = {}
    if packages:
        exchanges = dict(drn=w.drn_entry_rate.numpy().copy(), riv=w.riv_entry_rate.numpy().copy(),
                         evt=w.evt_entry_rate.numpy().copy(),
                         ghb=(w.ghb_conductance.numpy()*(w.head.numpy()-w.ghb_head.numpy())).copy())
    if streams:
        if not packages:
            exchanges["ghb"] = (w.ghb_conductance.numpy()*(w.head.numpy()-w.ghb_head.numpy())).copy()
        router = w.sfr_routers[0]
        exchanges["sfr"] = np.column_stack((router.depth.numpy(), router.outflow.numpy(), router.exchange.numpy()))
    y = np.concatenate([heads[active], fluxes.ravel(), *[a.ravel() for a in exchanges.values()]])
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
    output = {}
    if packages or streams:
        v, q, output = op.jvp(d, face_flows=True, boundary_flows=True)
    else:
        v, q = op.jvp(d, face_flows=True)
    tangent = perf_counter()-start
    start = perf_counter()
    stress_weights = {key: rng.normal(size=a.shape) for key, a in output.items()}
    g = op.vjp(weight, face_forcing=flow_weight, boundary_forcing=stress_weights, fields=d)
    adjoint = perf_counter()-start
    lhs = np.sum(weight*v)+np.sum(flow_weight*q)
    lhs += sum(np.sum(stress_weights[key]*values) for key, values in output.items())
    rhs = sum(np.sum(d[key]*g[key]) for key in d)
    np.testing.assert_allclose(lhs, rhs, atol=2.e-9, rtol=5.e-9)
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except ImportError:
        rss = None
    print(dict(shape=shape, convertible=convertible, transient=transient, controls=sum(a.size for a in d.values()),
               free_cells=int((active & ~fixed).sum()), maxrss=rss,
               prepare=prep, forward=forward, setup=setup, tangent=tangent, adjoint=adjoint,
               total=forward+setup+adjoint, iterations=op.diagnostics["iterations"],
               relative_residual=op.diagnostics["true_residual"]/op.diagnostics["initial_residual"],
               transpose_error=abs(lhs-rhs)), flush=True)
    op.close()
    s.close()
    return y, np.concatenate([v[active], q.ravel(), *[a.ravel() for a in output.values()]])


def check_network(nx=256, ny=128, step=1.e-4):
    """Warm the smaller test case before measuring. Run full independent perturbations."""
    run(8, 4, streams=True, gradients=True)
    _, tangent = run(nx, ny, streams=True, gradients=True)
    hi = run(nx, ny, streams=True, perturb=step)
    lo = run(nx, ny, streams=True, perturb=-step)
    fd = (hi-lo)/(2.*step)
    count = 3*(nx-2)
    error = np.linalg.norm(fd-tangent)/np.linalg.norm(fd)
    stream_error = np.linalg.norm((fd-tangent)[-count:])/np.linalg.norm(fd[-count:])
    print(dict(reaches=nx-2, step=step, joint=error, stream=stream_error))
    if not (error < 1.e-5 and stream_error < 1.e-5):
        raise ArithmeticError("Investigate the stream or groundwater directional derivative")


if __name__ == "__main__":
    run(gradients=True)
    for width in (32, 96):
        for convertible in (False, True):
            run(width, width//2, convertible=convertible, gradients=True)
    run(96, 48, streams=True, gradients=True)
