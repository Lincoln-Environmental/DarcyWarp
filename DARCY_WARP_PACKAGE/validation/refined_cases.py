# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproducible tests of transport on varying-resolution groundwater grids."""

from dataclasses import replace

import numpy as np

from .. import DarcyTransport, GridBuilder, LocalFlowSolver, WarpDarcySolver3D
from ..heat import HeatProperties, RefinedHeat

DAY = 86400.0
METHODS = ("rectilinear", "blocks", "quadtree")
THERMAL = HeatProperties(0.3, saturated_conductivity=2.0)


def recharge_grid(method, d):
    return (
        GridBuilder(extent=(0.0, 0.0, 12 * d, 10 * d), base_size=d)
        .refine_points([(6.21 * d, 4.15 * d)], radius=0.6 * d, cell_size=0.25 * d)
        .build(method=method, block_size=2)
    )


def recharge_case(method, size=10.0, device="cpu", steps=2, porosity=0.3):
    grid = recharge_grid(method, size)
    k = np.ones((1, *grid.cell_areas.shape))
    if method == "rectilinear":
        model = WarpDarcySolver3D(
            **grid.solver_kwargs,
            nz=1,
            device=device,
            implementation="fast",
            formulation="mf6_6_6_2_npf",
        )
        model.build_from_layers(
            z_interfaces=np.stack((10 * k[0], 0 * k[0])),
            kx_field=k,
            ky_field=k,
            kz_field=k,
            active=k,
            bc_mask=k == 0,
            bc_values=5 * k,
            initial_head=5 * k,
            R_field=0.01 * k[0],
        )
    else:
        model = LocalFlowSolver(grid, z_interfaces=[10.0, 0.0], kx=1.0, cell_type=1, device=device)
    model.enable_water_receipts()
    h = 5 * k
    records = []
    try:
        for j in range(steps):
            if method == "rectilinear":
                h, info = model.solve(
                    unconfined=True,
                    npf_cell_type=k,
                    acceptance_mode="independent",
                    transient=True,
                    head_prev=h,
                    dt=1.0,
                    sy=0.3,
                    ss=0.0,
                )
                if not info["converged"]:
                    raise RuntimeError(info["stop_reason"])
                w = model.accepted_water_receipt(head=h, info=info)
                model.update_initial_head(initial_head=h)
            else:
                flow = model.solve(head_prev=h, dt=1.0, sy=0.3, ss=0.0, recharge=0.01)
                h, w = flow.head, flow.water_receipt
            if j == 0:
                solute = DarcyTransport(w, porosity, 0.4, time_unit_seconds=DAY, device=device)
                heat = RefinedHeat(w, THERMAL, 10.0, time_unit_seconds=DAY, device=device)
            b = solute.advance(w, injection_concentration=1.0)
            e = heat.advance(w, injection_temperature=20.0)
            added = 0.01 * (j + 1)
            cap = 1.5 + 7 * THERMAL.solid_capacity / THERMAL.water_capacity
            expected = np.array(
                [
                    5 + added / 0.3,
                    (0.4 * 1.5 + added) / (1.5 + added),
                    (10 * cap + 20 * added) / (cap + added),
                ]
            )
            arrays = np.stack([h, solute.concentration, heat.temperature])
            records.append((expected, arrays.reshape(3, -1), b.mass_error, e.error_w))
    finally:
        if method == "rectilinear":
            model.close()
    return records


def pulse_case(method, device="cpu"):
    from examples.refined_transport import layout

    case = layout(method)
    case = replace(
        case, start=np.full_like(case.start, 4.0), wells=[], conductance=np.zeros_like(case.start)
    )
    water = case.water(device)
    x = 9.875 if method == "blocks" else 8.875
    j = case.grid.world_to_cell(x, 4.125)
    init = np.zeros(water.shape)
    init[(0, *np.atleast_1d(j))] = 1.0
    result = []
    for mode in (False, True):
        opts = {"time_unit_seconds": DAY, "device": device, "bounded": mode}
        solute = DarcyTransport(water, 0.3, init, dispersion_m2_s=1.0e-6, **opts)
        heat = RefinedHeat(water, THERMAL, 10.0 + 10 * init, **opts)
        mass = solute.advance(water, duration_s=3600.0)
        energy = heat.advance(water, duration_s=3600.0)
        result.append((solute.concentration, heat.temperature, mass.mass_error, energy.error_w))
    return case, init, result


def corridor(method, device="cpu", size=0.5):
    """One m/day seepage through two resolution transitions."""
    grid = (
        GridBuilder(extent=(0.0, 0.0, 16.0, 4.0), base_size=size)
        .refine_points([(8.0, 2.0)], cell_size=size / 4, radius=1.4)
        .build(method=method, block_size=2)
    )
    structured = method == "rectilinear"
    if structured:
        x, y = np.meshgrid(grid.x_centres, grid.y_centres)
    else:
        x, y = grid.centres.T
    h = (10.0 - 0.3 * x)[None, ...]
    fixed = (x == x.min()) | (x == x.max())
    if structured:
        with WarpDarcySolver3D(
            **grid.solver_kwargs,
            nz=1,
            device=device,
            implementation="fast",
            formulation="mf6_6_6_2_npf",
        ) as model:
            k = np.ones_like(h)
            model.build_from_layers(
                z_interfaces=np.stack([k[0], 0.0 * k[0]]),
                kx_field=k,
                ky_field=k,
                kz_field=k,
                active=k,
                bc_mask=fixed[None, ...],
                bc_values=h,
                initial_head=h,
            )
            model.enable_water_receipts()
            head, info = model.solve(acceptance_mode="independent")
            water = model.accepted_water_receipt(head=head, info=info)
    else:
        model = LocalFlowSolver(grid, z_interfaces=[1.0, 0.0], kx=1.0, fixed=fixed, device=device)
        model.enable_water_receipts()
        water = model.solve(initial_head=h, prescribed=h, atol=1.0e-10).water_receipt
    return grid, x, y, water


def plume(method, device="cpu", size=0.5, steps=160):
    """Volume-integrated errors against the translating Gaussian on an infinite strip."""
    grid, x, y, w = corridor(method, device, size)
    sigma = 0.85
    d = 0.012
    duration = 7.0
    start = np.exp(-0.5 * ((x - 4.0) / sigma) ** 2)
    width = np.sqrt(sigma**2 + 2 * d * duration)
    exact = sigma / width * np.exp(-0.5 * ((x - (4.0 + duration)) / width) ** 2)
    states = []
    errors = []
    for adv in ("upwind", "muscl"):
        s = DarcyTransport(
            w,
            0.3,
            start,
            time_unit_seconds=DAY,
            device=device,
            advection=adv,
            dispersion_m2_s=d / DAY,
        )
        for j in range(steps):
            s.advance(w, duration_s=duration * DAY / steps, injection_concentration=0.0)
        states.append(s.concentration[0])
        errors.append(np.sqrt(np.average((states[-1] - exact) ** 2, weights=grid.cell_areas)))
    return x, y, exact, states, errors


def anisotropic(method, device="cpu", size=0.5, steps=20):
    """Rotated Gaussian diffusion, plus a two-material slab in series."""
    grid = (
        GridBuilder(extent=(0.0, 0.0, 16.0, 12.0), base_size=size)
        .refine_points([(9.0, 6.0)], cell_size=size / 2, radius=2.0)
        .build(method=method, block_size=2)
    )
    if method == "rectilinear":
        x, y = np.meshgrid(grid.x_centres, grid.y_centres)
    else:
        x, y = grid.centres.T
    from examples.refined_transport import Case

    k = np.ones((1, *x.shape))
    case = Case(grid, np.stack((k[0], 0.0 * k[0])), (x < 0.6)[None, ...], 4.0 * k, [], 0.0 * k)
    w = case.water(device)
    opts = {"time_unit_seconds": DAY, "device": device}
    # Initial normal distribution with isotropic variance. At time t
    # the covariance grows by twice the physical diffusion tensor times t.
    d = 1.0e-6 * np.array([[2.0, 0.9, 0.0], [0.9, 1.0, 0.0], [0.0, 0.0, 0.7]])
    xy = np.stack((x - 7.0, y - 6.0), axis=-1)
    total = 2.0 * DAY

    def exact(t):
        cov = np.eye(2) + 2 * t * d[:2, :2]
        r2 = np.einsum("...i,ij,...j->...", xy, np.linalg.inv(cov), xy)
        return np.exp(-0.5 * r2) / np.sqrt(np.linalg.det(cov))

    solute = DarcyTransport(w, 0.3, exact(0.0), dispersion_tensor_m2_s=d, **opts)
    material = HeatProperties(0.3, saturated_conductivity=1.0)
    capacity = 0.3 * material.water_capacity + 0.7 * material.solid_capacity
    heat = RefinedHeat(
        w,
        material,
        10.0 + 10.0 * exact(0.0),
        conductivity_tensor_w_m_k=capacity * d - np.eye(3),
        **opts,
    )
    solute.advance_many(w, duration_s=total / steps, steps=steps)
    heat.advance_many(w, duration_s=total / steps, steps=steps)
    fields = [solute.concentration[0], (heat.temperature[0] - 10.0) / 10.0]
    error = [np.sqrt(np.average((f - exact(total)) ** 2, weights=grid.cell_areas)) for f in fields]
    # Composite slab with piecewise diagonal conductivity and no side loss.
    interface = grid.x_edges[abs(grid.x_edges - 8.0).argmin()] if method == "rectilinear" else 8.0
    extra = np.zeros((*x.shape, 3, 3))
    extra[..., 0, 0] = np.where(x < interface, 0.0, 2.0)
    extra[..., 1, 1] = np.where(x < interface, 1.0, 4.0)
    steady = RefinedHeat(w, material, 13.0, conductivity_tensor_w_m_k=extra, **opts)
    steady.advance(w, temperature_boundaries={"xmin": 20.0, "xmax": 10.0})
    resistance = np.minimum(x, interface) + np.maximum(x - interface, 0.0) / 3.0
    expected = 20.0 - 10.0 * resistance / (interface + (16.0 - interface) / 3.0)
    return x, y, exact(total), fields, error, expected, steady.temperature[0]


def regional_grid(method, base):
    line = [(900.0, 1100.0), (4200.0, 3400.0), (9200.0, 4800.0)]
    points = [(2900.0, 1800.0), (5450.0, 3700.0), (7400.0, 4500.0)]
    builder = GridBuilder(extent=(0.0, 0.0, 10000.0, 6000.0), base_size=base)
    builder.refine_points(points, cell_size=base / 4, radius=250.0)
    builder.refine_lines([line], cell_size=base / 2, buffer=120.0)
    grid = builder.build(method=method, block_size=2)
    return grid, line, points


def regional(method, device="cpu", base=200.0, steps=5, reference=None):
    """10 by 6 km domain with a diagonal stream and three well clusters."""
    from ..physics.sfr import SFRPackage

    grid, line, points = regional_grid(method, base)
    structured = method == "rectilinear"
    x, y = np.meshgrid(grid.x_centres, grid.y_centres) if structured else grid.centres.T
    h = np.stack([34.0 - 0.0005 * x] * 2)
    fixed = (x < base) | (x > 10000.0 - base)
    k = np.stack((3.0 + x * 0.0002, 8.0 + y * 0.0003))

    channel = grid.stream_network(
        line,
        layer=0,
        upstream_bed=33.6,
        slope=0.0004,
        width=5.0,
        bed_k=0.008,
        bed_thickness=0.5,
        manning_n=0.035,
    )
    n = len(channel.reaches)
    sfr = SFRPackage(
        network=channel,
        inflow=np.r_[30000.0, np.zeros(n - 1)],
        lateral=np.zeros(n),
        unit_conversion=DAY,
        depth_tolerance=1.0e-10,
        max_iterations=200,
    )
    rates = [-400.0, -750.0, -900.0]
    wells = grid.well_entries([(*p, 1, r) for p, r in zip(points, rates, strict=True)])
    if structured:
        with WarpDarcySolver3D(
            **grid.solver_kwargs,
            nz=2,
            device=device,
            implementation="fast",
            formulation="mf6_6_6_2_npf",
        ) as m:
            m.build_from_layers(
                z_interfaces=np.stack([x * 0.0 + z for z in (25.0, 12.0, 0.0)]),
                kx_field=k,
                ky_field=0.8 * k,
                kz_field=0.1 * k,
                active=np.ones_like(h),
                bc_mask=np.broadcast_to(fixed, h.shape),
                bc_values=h,
                initial_head=h,
                wel_entries=wells,
                sfr_packages=(sfr,),
            )
            m.enable_water_receipts()
            head, info = m.solve(acceptance_mode="independent")
            if not info["converged"]:
                raise RuntimeError(info["stop_reason"])
            w = m.accepted_water_receipt(head=head, info=info)
    else:
        m = LocalFlowSolver(
            grid,
            z_interfaces=[25.0, 12.0, 0.0],
            kx=k,
            ky=0.8 * k,
            kz=0.1 * k,
            fixed=fixed,
            device=device,
        )
        m.enable_water_receipts()
        result = m.solve(
            prescribed=h, initial_head=h, wel_entries=wells, sfr_packages=(sfr,), atol=5.0e-8
        )
        w = result.water_receipt
    opts = {"time_unit_seconds": DAY, "device": device}
    salt = DarcyTransport(w, 0.3, 0.1, dispersion_m2_s=1.0e-6, **opts)
    heat = RefinedHeat(w, THERMAL, 11.0, **opts)
    budgets = salt.advance_many(
        w, steps=steps, duration_s=30.0 * DAY, package_concentrations={"sfr": 1.0, "chd": 0.15}
    )
    energies = heat.advance_many(
        w, steps=steps, duration_s=30.0 * DAY, package_temperatures={"sfr": 20.0, "chd": 12.0}
    )
    diff = {}
    if reference is not None:
        ref = reference(grid, h, fixed, k, wells, sfr)
        diff["mf6_head"] = float(abs(ref - w.head_end).max())
    return dict(
        cells=h.size,
        reaches=n,
        residual=np.linalg.norm(w.cell_residual_rate),
        **diff,
        solute_error=max(abs(b.relative_mass_error) for b in budgets),
        energy_error=max(abs(b.error_w) for b in energies),
        min_head=w.head_end.min(),
        max_c=salt.concentration.max(),
        max_t=heat.temperature.max(),
    )
