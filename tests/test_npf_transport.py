"""Full accepted NPF receipts, native transport and independent forward perturbations."""
import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
from DARCY_WARP_PACKAGE.transport import TransientTransportSolver
from DARCY_WARP_PACKAGE.transport_adjoint import NPFTransportStep


def case(method, order, eps=0.0, *, flow_branch=False, hydraulic_only=False, streams=False, subcycles=False, stretched=False):
    wp.init()
    rng = np.random.default_rng(775)
    shape = (2, 4, 8)
    nz, ny, nx = shape
    layer, row, col = np.indices(shape)
    active = np.ones(shape, dtype=bool)
    active[:, 2, 6] = False
    fixed = (col == 0) | (col == nx-1)
    free = active & ~fixed
    ghb = (row == 0) & free
    h = 9.2 - 0.9 * col / (nx-1) + 0.04 * row + (0.0 if flow_branch else 0.07) * layer
    k = rng.uniform(0.8, 1.3, shape + (3,)) * [1.2, 0.6, 0.3]
    d = {
        "conductivity": k * rng.normal(size=k.shape) * 0.12,
        "source": 0.01 * rng.normal(size=shape) * free,
        "recharge": 0.002 * rng.normal(size=(ny, nx)),
        "wel": np.array([0.01, -0.015]),
        "fixed": 0.04 * rng.normal(size=shape),
        "ghb_head": ghb * 0.08 * rng.normal(size=shape),
        "ghb_conductance": ghb * 0.04 * rng.normal(size=shape),
        "drn": np.array([[0.01, 0.03]]),
        "riv": np.array([[0.02, -0.1, 0.05], [0.01, 0.03, 0.06]]),
        "effective_porosity": rng.normal(size=shape) * 0.03,
        "initial_concentration": rng.normal(size=shape) * 0.04,
        "injection_concentration": rng.normal(size=shape) * 0.1,
        "mass_loading": rng.normal(size=shape) * 0.005 * active,
        "evaporation_fraction": rng.normal(size=shape) * 0.1,
    }
    if hydraulic_only:
        for name in ("effective_porosity", "initial_concentration", "injection_concentration",
                     "mass_loading", "evaporation_fraction"):
            d[name].fill(0.0)
    if flow_branch:
        for field in d.values():
            field.fill(0.0)
        # Native downward flux becomes negative. Transport's upward flux
        # becomes positive and therefore uses its owner at the zero-flow tie.
        d["fixed"][1] = 0.04
    packages = ()
    if streams:
        from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage

        d["sfr"] = rng.normal(size=(5, 5)) * [0.06, 0.03, 0.012, 0.012, 0.002]
        d["sfr_evaporation"] = rng.normal(size=5) * 0.005
        d["sfr_stage"] = np.array([0., 0.02, 0., 0., 0.])
        for key in d:
            if not key.startswith("sfr"):
                d[key].fill(0.0)
        rates = np.array([.2, .06, .02, .09, .03]) + eps * d["sfr"]
        rates[:2, 0] += 1.8
        cells = [(0, 1, 1), (0, 1, 2), None, (0, 1, 3), (0, 1, 3)]
        reaches = [Reach(2., 1.7, 8.4 - .07*i, .5, rates[i, 3], .002, rates[i, 4], cell)
                   for i, cell in enumerate(cells)]
        network = SFRNetwork(reaches=reaches, connections=[(0, 2, 1.), (1, 2, 1.), (2, 3, 1.), (3, 4, 1.)])
        package = SFRPackage(network=network, inflow=rates[:, 0], lateral=rates[:, 1],
                             rainfall=rates[:, 2], evaporation=.01 + eps * d["sfr_evaporation"],
                             reach_status=np.array([1, -1, 1, 1, 1]),
                             constant_stage=8.95 + eps * d["sfr_stage"], depth_tolerance=1.e-12)
        packages = (package,)
    k += eps * d["conductivity"]
    wells = np.array([0.08, -0.12]) + eps * d["wel"]
    river = np.array([[0.05, 9.5, 6.0], [0.1, 8.1, 5.0]]) + eps * d["riv"]
    drain = np.array([[0.07, 7.0]]) + eps * d["drn"]
    solver = WarpDarcySolver3D(
        nx=nx, ny=ny, nz=nz, dx=np.linspace(1.5, 2.5, nx) if stretched else 2.0,
        dy=np.linspace(2., 4., ny) if stretched else 3.0, device="cpu",
        formulation="mf6_6_6_2_npf", implementation="fast", solver="kcycle",
    )
    solver.enable_water_receipts()
    solver.build_from_layers(
        z_interfaces=np.broadcast_to(np.array([8.0, 5.0, 0.0])[:, None, None], (3, ny, nx)).copy(),
        kx_field=k[..., 0], ky_field=k[..., 1], kz_field=k[..., 2],
        active=active, bc_mask=fixed, bc_values=h + eps * d["fixed"], initial_head=h,
        rhs=(0.002 + eps * d["source"]) * free, R_field=0.001 + eps * d["recharge"],
        wel_entries=[((0, 2, 3), rate) for rate in wells],
        ghb_conductance=ghb * 0.1 + eps * d["ghb_conductance"],
        ghb_head=8.6 + eps * d["ghb_head"], drn_entries=[((1, 1, 2), *drain[0])],
        riv_entries=[((0, 1, 5), *entry) for entry in river], sfr_packages=packages,
    )
    head, info = solver.solve(npf_cell_type=0, unconfined=False, return_info=True,
                              npf_final_relative_tolerance=1e-12, acceptance_mode="independent")
    assert info["converged"]
    options = dict(
        effective_porosity=0.32 + eps * d["effective_porosity"],
        injection_concentration=0.7 + eps * d["injection_concentration"],
        mass_loading=0.02 * active + eps * d["mass_loading"],
        evaporation_fraction=0.3 + eps * d["evaporation_fraction"],
        time_unit_seconds=86400., steady_duration=6000., row_order=order,
    )
    grid = solver.transport_grid(head=head, info=info, row_order=order)
    packet = solver.solute_interval(grid, head=head, info=info, start_time=0.0, **options)
    initial = (rng.uniform(0.1, 0.9, size=shape) + eps * d["initial_concentration"])[::-1]
    if order == "decreasing_y":
        initial = initial[:, ::-1]
    tracer = TransientTransportSolver(
        grid, backend="warp", method=method, advection="upwind" if method == "backward_euler" else "muscl",
        linear_relative_tolerance=1e-13, linear_absolute_tolerance=1e-14,
        maximum_time_step=1600. if subcycles else np.inf,
    )
    tracer.reset(initial, water_volume=packet.water_volume_start)
    if eps:
        tracer.advance(packet)
        assert tracer.accepted_steps == (4 if subcycles else 1)
        solver.close()
        output = tracer.snapshot()
        output["head"] = np.where(active, head, 0.0)
        return output
    return solver, NPFTransportStep(solver, tracer, head=head, info=info, transport_checkpoint_budget=2, include_head=subcycles, **options), d


def test_npf_transport(subtests):
    for stretched in [False, True]:
        for method, order, streams, subcycles in [
            ("ssprk2", "increasing_y", False, False),
            ("backward_euler", "decreasing_y", False, False),
            ("ssprk2", "decreasing_y", True, False),
            ("ssprk2", "increasing_y", False, True),
            ("backward_euler", "decreasing_y", False, True),
        ]:
            with subtests.test(
                stretched=stretched,
                method=method,
                order=order,
                streams=streams,
                subcycles=subcycles,
            ):
                _check_npf_transport(method, order, streams, subcycles, stretched)


def _check_npf_transport(method, order, streams, subcycles, stretched):
    options = dict(stretched=stretched, hydraulic_only=method == "backward_euler", streams=streams, subcycles=subcycles)
    solver, op, d = case(method, order, **options)
    try:
        rng = np.random.default_rng(767)
        weights = {key: rng.normal(size=op.n) for key in op.values}
        grad = op.vjp(weights)
        tangent = op.jvp(d)
        left = sum(value.numpy() @ weights[key] for key, value in tangent.items())
        right = sum(grad[k].numpy().ravel() @ value.ravel() for k, value in d.items())
        np.testing.assert_allclose(left, right, atol=1e-10, rtol=1e-10)
        if subcycles:
            assert op.transport.diagnostics["steps"] == 4
            assert op.transport.diagnostics["peak_saved"] == 2
            assert op.transport.diagnostics["prefix_replays"] == 4
            assert op.transport.solver.current_time == 0.
        for step in (1e-4, 1e-5):
            plus = case(method, order, step, **options)
            minus = case(method, order, -step, **options)
            for key in op.values:
                field = "solute_mass" if key == "mass" else key
                fd = (plus[field] - minus[field]).ravel() / (2.0 * step)
                error = np.linalg.norm(tangent[key].numpy() - fd) / np.linalg.norm(fd)
                print(method, step, key, error)
                assert error < 1e-5
    finally:
        op.close()
        solver.close()


def test_selected_upwind_branch_at_zero_fixed_head_flux():
    method, order = "backward_euler", "increasing_y"
    solver, op, d = case(method, order, flow_branch=True)
    try:
        tangent = op.jvp(d)["concentration"].numpy().copy()
        base = op.values["concentration"].numpy().copy()
        eps = 1.e-5
        positive = case(method, order, eps, flow_branch=True)["concentration"].ravel()
        negative = case(method, order, -eps, flow_branch=True)["concentration"].ravel()
        error = np.linalg.norm(tangent - (positive - base) / eps) / np.linalg.norm(tangent)
        print("one-sided flow switch relative error", error)
        assert error < 1.e-5
        assert np.linalg.norm((positive - negative) / (2 * eps) - tangent) > 0.01 * np.linalg.norm(tangent)
    finally:
        op.close()
        solver.close()
