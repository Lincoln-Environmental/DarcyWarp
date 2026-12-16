"""Real layered DIS test case and single-run CPU timing for NPF derivatives."""
from time import perf_counter

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization


def run(nx=8, ny=4, *, convertible=True, transient=True, perturb=0., device="cpu", gradients=False, restore=False, packages=False,
        streams=False, storage=False, structures=False, dt=.25, advance=False, dry_start=False, tabular=True,
        dry_reaches=False, depth_control=None, multiple=False, layout="dense", stretched=False):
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
    s = WarpDarcySolver3D(nx=nx, ny=ny, nz=2, dx=np.linspace(1., 3., nx) if stretched else 2.,
                          dy=np.linspace(4., 2., ny) if stretched else 3., device=device,
                          formulation="mf6_6_6_2_npf", implementation="fast", solver="kcycle")
    if depth_control:
        for direction in d.values():
            direction.fill(0.)
    k += perturb*d["conductivity"]
    z = np.broadcast_to(np.array([10., 4., 0.])[:, None, None], (3, ny, nx)).copy()
    z[1] += .04*np.sin(col[0]*.3)
    stresses = {}
    if packages:
        d["hfb"] = np.array([.012, -.07])
        d["riv"] = np.array([[.007, .04, .05], [.01, .02, -.03]])
        d["drn"] = np.array([[.003, -.08], [.015, .01]])
        d["evt"] = np.array([[.008, -.1, .07, .025], [.005, .05, -.06, .03]])
        # Duplicate-cell withdrawals below, within, and above the reduction interval.
        d["reducing_wel"] = np.array([[.03, .04, -.1], [.02, -.03, .08], [-.02, .09, .06]])
        wells = [[.1, 9., 8.], [.13, 8., 6.], [.05, 6., 5.]]+perturb*d["reducing_wel"]
        barriers = [.15, -.6]+perturb*d["hfb"]
        drn = [[.1, 6.], [.04, 8.]]+perturb*d["drn"]
        riv = [[.2, 7.3, 5.8], [.07, 8.5, 8.]]+perturb*d["riv"]
        evt = [[.09, 7.6, 2., .85], [.12, 7.9, 1.9, 1.]]+perturb*d["evt"]
        stresses.update(hfb_entries=[((0, 1, 2), (0, 1, 3), barriers[0]),
                                     ((1, 0, 4), (1, 1, 4), barriers[1])],
                        reducing_wel_entries=[((0, 1, 3), *v) for v in wells],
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
        if depth_control:
            d["sfr"].fill(0.)
        inputs = np.broadcast_to([.1, .06, .02, .09, .03], (n, 5))+perturb*d["sfr"]
        inputs[:2, 0] += 1.8
        reaches = [Reach(2., 1.7, 6.85-.8*i/n, .5, inputs[i, 3], .002, inputs[i, 4],
                         (0, 1, 1+i-int(i == 3))) for i in reach_ids]
        links = [(0, 2, 1.), (1, 2, 1.)]+[(i, i+1, 1.) for i in range(2, n-1)]
        routing = {}
        diversions = ()
        if storage:
            routing["storage_weight"] = 1. if depth_control == "wet_inlet" else .65
            d["sfr_previous"] = rng.normal(size=(n, 2))*.09
            if depth_control:
                d["sfr_previous"].fill(0.)
            previous = np.full((n, 2), 3.)+perturb*d["sfr_previous"]
            if depth_control:
                # Endpoint storage uses _depth, whose wide inverse takes
                # unsmoothed Manning flow. Perturb the *implied* depth.
                d["sfr_previous_depth"] = np.zeros((n, 2))
                d["sfr_previous_depth"][0] = [.45, .22]
                multiplier = 1.7*np.sqrt(.002)/.03
                baseline = np.array([1. if depth_control == "wet_inlet" else 0., 0.])
                previous[0] = multiplier*(baseline+perturb*d["sfr_previous_depth"][0])**(5./3.)
            if dry_start:
                previous[0, 0] = 0.
        if structures:
            from dataclasses import replace
            table = ((0., 3., 1.), (.5, 0., 1.), (1.1, 0., 1.2), (1.7, 3., 1.))
            if tabular:
                reaches[0] = replace(reaches[0], cross_section=table)
            d["sfr_evaporation"] = rng.normal(size=n)*.005
            d["sfr_stage"] = np.zeros(n)
            d["sfr_stage"][1] = .12
            status = np.ones(n, dtype=int)
            status[1] = -1
            diversions = ((0, 3, "fraction"), (0, 4, "upto"))
            d["sfr_diversion"] = np.array([-.07, .02])
            routing.update(evaporation=.01+perturb*d["sfr_evaporation"], reach_status=status,
                           constant_stage=7.6+perturb*d["sfr_stage"],
                           diversion_values=[.1, .2]+perturb*d["sfr_diversion"])
        if dry_reaches:
            # The first reach stays dry, the second loses its entire
            # supply. Reach 2 rewets from runoff with zero inlet. The next
            # two have stages below the bed and in its smoothing interval.
            reaches[0] = replace(reaches[0], bed_top=8.7)
            reaches[1] = replace(reaches[1], bed_top=9.5)
            inputs[0, :3] = 0.
            d["sfr"][0, :3] = 0.
            inputs[1, 0] -= 1.8
            inputs[2, 0] = 0.
            d["sfr"][2, 0] = 0.
            inputs[2, 1] += 1.
            if storage:
                previous[0] = 0.
                previous[2, 0] = 0.
                d["sfr_previous"][0] = 0.
                d["sfr_previous"][2, 0] = 0.
            status[3:5] = -1
            stage = routing["constant_stage"]
            stage[1] += 2.9
            d["sfr_stage"][3:5] = [.1, 2.e-6]
            stage[3] = reaches[3].bed_top-.45+perturb*d["sfr_stage"][3]
            stage[4] = reaches[4].bed_top+5.e-6+perturb*d["sfr_stage"][4]
        network = SFRNetwork(reaches=reaches, connections=links, diversions=diversions)
        package = SFRPackage(network=network, inflow=inputs[:, 0], lateral=inputs[:, 1],
                             rainfall=inputs[:, 2], depth_tolerance=1.e-12, **routing)
        networks = [package]
        if multiple:
            # A steady-only tributary and a second transient stream share
            # groundwater cells with the original six-reach network.
            for count in (2, 3):
                delta = rng.normal(size=(count, 5))*[.03, .01, .01, .002, .001]
                source = [.4, .05, .02, .018, .025]+perturb*delta
                d["sfr"] = np.vstack((d["sfr"], delta))
                evap = rng.normal(size=count)*.001
                d["sfr_evaporation"] = np.r_[d["sfr_evaporation"], evap]
                d["sfr_stage"] = np.r_[d["sfr_stage"], np.zeros(count)]
                tributary = [Reach(1., 1.2, 6.8-.07*i, .4, source[i, 3], .005, source[i, 4],
                                   (0, 1, 1+i)) for i in range(count)]
                edges = [(j, j+1, 1.) for j in range(count-1)]
                branch = SFRNetwork(reaches=tributary, connections=edges)
                networks.append(SFRPackage(network=branch, inflow=source[:, 0], lateral=source[:, 1],
                                           rainfall=source[:, 2], evaporation=.01+perturb*evap,
                                           storage_weight=.8 if count == 3 else None,
                                           depth_tolerance=1.e-12))
            dhistory = rng.normal(size=(3, 2))*.05
            d["sfr_previous"] = np.vstack((d["sfr_previous"], dhistory))
            history = 1.+perturb*dhistory
        stresses.update(sfr_packages=tuple(networks))
    s.build_from_layers(z_interfaces=z, kx_field=k[..., 0], ky_field=k[..., 1], kz_field=k[..., 2],
                        active=active, bc_mask=fixed, bc_values=h+perturb*d["fixed"], initial_head=h,
                        rhs=(src+perturb*d["source"])*active*~fixed,
                        ghb_conductance=.3*boundary+perturb*d["ghb_conductance"],
                        ghb_head=6.9+perturb*d["ghb_head"], **stresses)
    options = dict(npf_layout=layout, unconfined=convertible, npf_cell_type=(layer == 0).astype(int)*int(convertible),
                   npf_final_relative_tolerance=1.e-11, acceptance_mode="independent", return_info=True)
    if storage:
        from DARCY_WARP_PACKAGE.physics.sfr import ChannelState
        initial = ChannelState(upstream=previous[:, 0], downstream=previous[:, 1], network_id=network.fingerprint)
        states = [initial]
        if multiple:
            extra = ChannelState(upstream=history[:, 0], downstream=history[:, 1],
                                 network_id=branch.fingerprint)
            states.extend((None, extra))
        s.restore_sfr_state(states=states)
    if transient:
        options.update(transient=True, dt=dt, head_prev=h+.08+perturb*d["previous"],
                       ss=.0009+perturb*d["ss"], sy=.15+perturb*d["sy"])
    else:
        for key in ("previous", "ss", "sy"):
            del d[key]
    wp.synchronize_device(device)
    prep = perf_counter()-start
    start = perf_counter()
    heads, info = s.solve(**options)
    if layout == "packed":
        assert info["npf_layout"] == layout, info["layout_reason"]
    forward = perf_counter()-start
    if not info["converged"]:
        raise RuntimeError(info["stop_reason"])
    # Differentiate two actual accepted steps across a steady/transient
    # switch. A single saved endpoint supplies the earlier transpose solve.
    final_direction = d
    if advance:
        from dataclasses import replace
        if not storage or transient:
            raise ValueError("The transition test starts with a steady channel storage step")
        if gradients:
            op = NPFLinearization(s)
            snapshot = op.checkpoint()
            v0, output0 = op.jvp(d, boundary_flows=True)
            final_direction = dict(d, previous=v0, sfr_previous=output0["sfr_state"])
        changed = replace(package, lateral=package.lateral+.06, inflow=package.inflow+.3,
                          bed_k_values=inputs[:, 3]+.005, evaporation=package.evaporation+.001)
        s.update_sfr_packages(packages=(changed,))
        if packages:
            changed_wells = [((0, 1, 3), *(v+[.03, .2, -.1])) for v in wells]
            s.update_reducing_wel_entries(entries=changed_wells)
        heads, info = s.solve(**options, transient=True, dt=dt, head_prev=heads, ss=.0009, sy=.15)
        if not info["converged"]:
            raise RuntimeError(info["stop_reason"])
    w = s._session._npf662_workspace_holder["workspace"]
    fluxes = w.q.numpy().copy().reshape((*shape, 3))
    exchanges = {}
    if packages:
        exchanges = dict(drn=w.drn_entry_rate.numpy().copy(), riv=w.riv_entry_rate.numpy().copy(),
                         evt=w.evt_entry_rate.numpy().copy(),
                         reducing_wel=w.reducing_wel_entry_rate.numpy().copy(),
                         ghb=(w.ghb_conductance.numpy()*(w.head.numpy()-w.ghb_head.numpy())).copy())
    if streams:
        if not packages:
            exchanges["ghb"] = (w.ghb_conductance.numpy()*(w.head.numpy()-w.ghb_head.numpy())).copy()
        router = w.sfr_routers[0]
        exchanges["sfr"] = np.vstack([
            np.column_stack((route.depth.numpy(), route.outflow.numpy(), route.exchange.numpy()))
            for route in w.sfr_routers])
        if dry_reaches:
            stream = exchanges["sfr"]
            np.testing.assert_array_equal(stream[0], 0.)
            np.testing.assert_array_equal(stream[1, :2], 0.)
            assert stream[1, 2] < 0. and stream[2, 0] > 0.
            assert stream[3, 0] == 0. and 0. < stream[4, 0] < 1.e-5
        if storage:
            channel = s.sfr_state()[0]
            exchanges["sfr_state"] = np.vstack([
                np.column_stack((state.upstream, state.downstream))
                for state in s.sfr_state() if state is not None])
            print("Courant", router.diagnostics.numpy()[:, 2].min(), router.diagnostics.numpy()[:, 2].max())
    y = np.concatenate([heads[active], fluxes.ravel(), *[a.ravel() for a in exchanges.values()]])
    if not gradients:
        s.close()
        return y
    start = perf_counter()
    if advance:
        op.refresh(conductivity_changed=False)
    else:
        op = NPFLinearization(s)
    if storage:
        np.testing.assert_array_equal(channel.upstream, router.channel.upstream.numpy())
        np.testing.assert_array_equal(channel.downstream, router.channel.downstream.numpy())
    if restore:
        snapshot = op.checkpoint()
        op.restore(snapshot)
        if not streams and not packages:
            assert snapshot.memory_bytes <= 7*heads.nbytes
        print("Checkpoint bytes", snapshot.memory_bytes)
    setup = perf_counter()-start
    weight = rng.normal(size=shape)*active
    flow_weight = rng.normal(size=fluxes.shape)*.01
    start = perf_counter()
    output = {}
    if dry_start:
        try:
            op.jvp(d)
        finally:
            op.close()
            s.close()
        raise AssertionError("Expected rejection of a nonzero dry history direction")
    if packages or streams:
        v, q, output = op.jvp(final_direction, face_flows=True, boundary_flows=True)
    else:
        v, q = op.jvp(d, face_flows=True)
    tangent = perf_counter()-start
    start = perf_counter()
    stress_weights = {key: rng.normal(size=a.shape) for key, a in output.items()}
    g = op.vjp(weight, face_forcing=flow_weight, boundary_forcing=stress_weights, fields=final_direction)
    if advance:
        op.restore(snapshot)
        g0 = op.vjp(g["previous"], boundary_forcing={"sfr_state": g["sfr_previous"]}, fields=d)
        for key in d:
            if key == "sfr_previous":
                g[key] = g0[key]
            else:
                g[key] += g0[key]
        np.testing.assert_array_equal(channel.upstream, router.channel.upstream.numpy())
        np.testing.assert_array_equal(channel.downstream, router.channel.downstream.numpy())
    adjoint = perf_counter()-start
    lhs = np.sum(weight*v)+np.sum(flow_weight*q)
    lhs += sum(np.sum(stress_weights[key]*values) for key, values in output.items())
    rhs = sum(np.sum(d[key]*g[key]) for key in d)
    np.testing.assert_allclose(lhs, rhs, atol=2.e-9, rtol=5.e-9)
    if restore and packages:
        # Device-resident least squares must include prescribed and free heads.
        residual = np.where(active, heads-7., 0.)
        precision_root = wp.array(weight.reshape(-1), dtype=wp.float64, device=device)
        cost, gradient = op.objective_gradient(residual, precision_root, fields=("source",), device=True)
        reference = op.vjp(weight*weight*residual, fields=("source",))
        np.testing.assert_allclose(cost, .5*np.sum((weight*residual)**2), rtol=1.e-12)
        np.testing.assert_allclose(gradient["source"].numpy(), reference["source"].ravel(), atol=1.e-10)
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


def check_network(nx=256, ny=128, step=1.e-4, *, storage=False):
    """Warm the smaller test case before measuring. Run full independent perturbations."""
    options = dict(streams=True, storage=storage)
    run(8, 4, **options, gradients=True)
    _, tangent = run(nx, ny, **options, gradients=True)
    hi = run(nx, ny, **options, perturb=step)
    lo = run(nx, ny, **options, perturb=-step)
    fd = (hi-lo)/(2.*step)
    count = (5 if storage else 3)*(nx-2)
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
