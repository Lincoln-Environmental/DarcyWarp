# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare refined DarcyWarp solutions with live MODFLOW 6 GWF/GWT/GWE."""

from dataclasses import replace

import numpy as np

from DARCY_WARP_PACKAGE.heat import RefinedHeat
from examples import refined_transport as ex


def reference(
    case, path, binary, steps, *, schedule=None, pulse=None, ss=0.0, channel=None, recharge=False
):
    """Independent MODFLOW discretization and flow/solute/energy solutions in metres, days and MJ."""
    from flopy import mf6 as m

    sim = m.MFSimulation(sim_name="coupled", sim_ws=path, exe_name=str(binary), verbosity_level=0)
    sim.simulation_data.float_precision = 17
    sim.simulation_data.float_characters = 25
    dt = ex.DT if pulse is None else 3600.0
    if channel is not None:
        dt = 0.001 * ex.DAY
    if recharge:
        dt = ex.DAY
    periods = (
        [(steps * dt / ex.DAY, steps, 1.0)] if schedule is None else [(dt / ex.DAY, 1, 1.0)] * steps
    )
    m.ModflowTdis(sim, time_units="DAYS", nper=len(periods), perioddata=periods)
    flow = m.ModflowGwf(sim, modelname="flow", newtonoptions="NEWTON", save_flows=True)
    solute = m.ModflowGwt(sim, modelname="solute", save_flows=True)
    heat = m.ModflowGwe(sim, modelname="heat", save_flows=True)
    grid = case.grid
    for model, dis, disv in (
        (flow, m.ModflowGwfdis, m.ModflowGwfdisv),
        (solute, m.ModflowGwtdis, m.ModflowGwtdisv),
        (heat, m.ModflowGwedis, m.ModflowGwedisv),
    ):
        ims = m.ModflowIms(
            sim,
            filename=model.name + ".ims",
            linear_acceleration="BICGSTAB",
            outer_maximum=400,
            inner_maximum=500,
            outer_dvclose=1.0e-11,
            inner_dvclose=1.0e-12,
            rcloserecord=[(1.0e-11, "STRICT")],
        )
        sim.register_ims_package(ims, [model.name])
        geom = {
            "nlay": len(case.start),
            "top": case.z[0],
            "botm": case.z[1:],
            "length_units": "METERS",
        }
        if case.structured:
            dis(model, nrow=grid.ny, ncol=grid.nx, delr=grid.delr, delc=grid.delc, **geom)
        else:
            disv(model, **grid.disv(), **geom)
    m.ModflowGwfic(flow, strt=case.start)
    m.ModflowGwfnpf(
        flow,
        k=case.k,
        icelltype=int(recharge),
        save_specific_discharge=True,
        save_saturation=True,
        xt3doptions=None if case.structured else "XT3D",
    )
    chds = [(p, case.start[p]) for p in zip(*np.nonzero(case.fixed))]
    if schedule is not None:
        m.ModflowGwfsto(flow, iconvert=0, ss=ss, sy=0.0, transient={0: True})
    records_by_package = {}
    for period, (layout, concentration, temperature) in enumerate(
        schedule or [(case, ex.CONCENTRATION, ex.TEMPERATURE)]
    ):
        for name, records in [
            ("chd", chds),
            ("wel", layout.wells),
            ("ghb", [(p, s, c) for p, c, s in layout.ghb]),
        ]:
            if records:
                records_by_package.setdefault(name, {})[period] = [
                    (*r, concentration[name], temperature[name]) for r in records
                ]
    if recharge:
        m.ModflowGwfsto(flow, iconvert=1, ss=0.0, sy=0.3, transient={0: True})
        records_by_package["rch"] = {
            0: [(p, 0.01, 1.0, 20.0) for p in np.ndindex(case.start.shape)]
        }
    for key, data in records_by_package.items():
        ctor = getattr(m, "ModflowGwf" + key)
        ctor(flow, pname=key, auxiliary=["CONCENTRATION", "TEMPERATURE"], stress_period_data=data)
    if channel is not None:
        add_channel(m, flow, channel)
    m.ModflowGwfoc(
        flow,
        head_filerecord="flow.hds",
        budget_filerecord="flow.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )
    m.ModflowGwtic(solute, strt=(0.4 if recharge else 0.1) if pulse is None else pulse)
    m.ModflowGwtadv(solute, scheme="UPSTREAM")
    m.ModflowGwtmst(solute, porosity=ex.PHI)
    m.ModflowGwtdsp(
        solute, diffc=(ex.DIFFUSION if pulse is None else 1.0e-6) * ex.DAY, xt3d_off=case.structured
    )
    m.ModflowGwtssm(solute, sources=[(name, "AUX", "CONCENTRATION") for name in records_by_package])
    m.ModflowGwtoc(
        solute,
        concentration_filerecord="solute.ucn",
        budget_filerecord="solute.cbc",
        saverecord=[("CONCENTRATION", "ALL"), ("BUDGET", "ALL")],
    )
    m.ModflowGwfgwt(sim, exgmnamea="flow", exgmnameb="solute")
    m.ModflowGweic(heat, strt=10.0 if pulse is None else 10.0 + 10.0 * pulse)
    m.ModflowGweadv(heat, scheme="UPSTREAM")
    t = ex.THERMAL
    m.ModflowGweest(
        heat,
        porosity=ex.PHI,
        density_water=1000.0,
        heat_capacity_water=t.water_capacity / 1.0e6 / 1000.0,
        density_solid=2500.0,
        heat_capacity_solid=t.solid_capacity / 1.0e6 / 2500.0,
    )
    m.ModflowGwecnd(
        heat,
        ktw=t.saturated_conductivity * ex.DAY / 1.0e6,
        kts=t.saturated_conductivity * ex.DAY / 1.0e6,
        xt3d_off=case.structured,
    )
    m.ModflowGwessm(heat, sources=[(name, "AUX", "TEMPERATURE") for name in records_by_package])
    m.ModflowGweoc(
        heat,
        temperature_filerecord="heat.ucn",
        budget_filerecord="heat.cbc",
        saverecord=[("TEMPERATURE", "ALL"), ("BUDGET", "ALL")],
    )
    m.ModflowGwfgwe(sim, exgmnamea="flow", exgmnameb="heat")
    if channel is not None:
        sft = m.ModflowGwtsft(
            solute,
            flow_package_name="channel",
            pname="channel",
            packagedata=[(i, 0.1) for i in range(len(channel.network.reaches))],
            reachperioddata={0: [(0, "INFLOW", 1.0)]},
            concentration_filerecord="sft.ucn",
            save_flows=True,
        )
        sfe = m.ModflowGwesfe(
            heat,
            flow_package_name="channel",
            pname="channel",
            packagedata=[(i, 10.0, 0.0, 0.5) for i in range(len(channel.network.reaches))],
            reachperioddata={0: [(0, "INFLOW", 20.0)]},
            temperature_filerecord="sfe.ucn",
            save_flows=True,
        )
    sim.write_simulation()
    ok, log = sim.run_simulation(silent=True, report=True)
    assert ok, "\n".join(log[-35:])
    result = []
    for reader in (flow.output.head(), solute.output.concentration(), heat.output.temperature()):
        with reader:
            np.testing.assert_allclose(reader.get_times(), dt / ex.DAY * np.arange(1, steps + 1))
            result.append(reader.get_alldata().reshape(steps, *case.start.shape))
    if channel is not None:
        for reader in (sft.output.concentration(), sfe.output.temperature()):
            with reader:
                result.append(reader.get_alldata().reshape(steps, -1))
    return result


def schedule(case):
    """A pumping cycle with stage changes and a warm solute pulse."""
    records = []
    for pump, stage, c, t in [
        (-0.4, 3.95, 0.4, 15.0),
        (-1.2, 4.15, 1.0, 24.0),
        (-2.0, 4.3, 1.0, 25.0),
        (-0.8, 3.85, 0.8, 20.0),
        (-0.1, 3.6, 0.3, 13.0),
        (-0.4, 3.95, 0.2, 12.0),
    ]:
        wells = [(case.wells[0][0], pump), case.wells[1]]
        records.append(
            (
                replace(case, wells=wells, stage=stage),
                dict(ex.CONCENTRATION, ghb=c),
                dict(ex.TEMPERATURE, ghb=t),
            )
        )
    return records


def changing(case, device="cpu", ss=0.0001):
    grid = case.grid
    prev = case.start
    if case.structured:
        m = ex.WarpDarcySolver3D(
            **grid.solver_kwargs,
            nz=len(prev),
            device=device,
            formulation="mf6_6_6_2_npf",
            implementation="fast",
        )
        k = np.full_like(prev, case.k)
        m.build_from_layers(
            z_interfaces=case.z,
            kx_field=k,
            ky_field=k,
            kz_field=k,
            active=np.ones_like(k),
            bc_mask=case.fixed,
            bc_values=prev,
            initial_head=prev,
            wel_entries=case.wells,
            ghb_conductance=case.conductance,
            ghb_head=case.stage,
        )
    else:
        m = ex.LocalFlowSolver(
            grid, z_interfaces=case.z, kx=case.k, fixed=case.fixed, device=device
        )
    m.enable_water_receipts()
    records = []
    try:
        for j, (step, cin, tin) in enumerate(schedule(case)):
            kwargs = {"head_prev": prev, "dt": ex.DT / ex.DAY, "ss": ss, "sy": 0.0}
            if case.structured:
                m.update_wel(step.wells)
                m.update_ghb(ghb_conductance=case.conductance, ghb_head=step.stage)
                prev, info = m.solve(transient=True, acceptance_mode="independent", **kwargs)
                if not info["converged"]:
                    raise RuntimeError(info["stop_reason"])
                water = m.accepted_water_receipt(head=prev, info=info)
                m.update_initial_head(initial_head=prev)
            else:
                flow = m.solve(
                    prescribed=case.start,
                    initial_head=prev,
                    wel_entries=step.wells,
                    ghb_entries=step.ghb,
                    atol=1.0e-10,
                    **kwargs,
                )
                water = flow.water_receipt
                prev = flow.head
            if j == 0:
                opts = {"device": device, "time_unit_seconds": ex.DAY, "storage": "mf6"}
                solute = ex.DarcyTransport(water, ex.PHI, 0.1, dispersion_m2_s=ex.DIFFUSION, **opts)
                heat = RefinedHeat(water, ex.THERMAL, 10.0, **opts)
            solute.advance(water, package_concentrations=cin)
            heat.advance(water, package_temperatures=tin)
            records.append((prev.copy(), solute.concentration, heat.temperature))
    finally:
        if case.structured:
            m.close()
    return np.stack(records, axis=1)


def routed(method, device="cpu", steps=6, *, mixed=False):
    from DARCY_WARP_PACKAGE.physics.sfr import SFRPackage
    from DARCY_WARP_PACKAGE.refined_stream import StreamTransport
    from DARCY_WARP_PACKAGE.validation.refined_cases import corridor

    grid, x, _y, _ = corridor(method, device, 1.0)
    start = np.full((1, *x.shape), 4.0)
    case = ex.Case(
        grid,
        np.stack((start[0] * 0.75, start[0] * 0.0)),
        (x < 1.0)[None, ...],
        start,
        [],
        0.0 * start,
        k=3.0,
    )
    net = grid.stream_network(
        [(2.12, 1.4), (10.7, 1.4)],
        layer=0,
        upstream_bed=4.2,
        slope=0.045 if mixed else 0.001,
        width=0.5,
        bed_k=0.06,
        bed_thickness=0.5,
        manning_n=0.035,
    )
    n = len(net.reaches)
    package = SFRPackage(
        network=net,
        inflow=np.r_[50.0, np.zeros(n - 1)],
        lateral=np.zeros(n),
        unit_conversion=ex.DAY,
        depth_tolerance=1.0e-12,
        max_iterations=300,
    )
    if case.structured:
        with ex.WarpDarcySolver3D(
            **grid.solver_kwargs,
            nz=1,
            device=device,
            implementation="fast",
            formulation="mf6_6_6_2_npf",
        ) as model:
            k = np.full_like(start, case.k)
            model.build_from_layers(
                z_interfaces=case.z,
                kx_field=k,
                ky_field=k,
                kz_field=k,
                active=np.ones_like(k),
                bc_mask=case.fixed,
                bc_values=start,
                initial_head=start,
                sfr_packages=(package,),
            )
            model.enable_water_receipts()
            head, info = model.solve(acceptance_mode="independent")
            w = model.accepted_water_receipt(head=head, info=info)
    else:
        model = ex.LocalFlowSolver(
            grid, z_interfaces=case.z, kx=case.k, fixed=case.fixed, device=device
        )
        model.enable_water_receipts()
        w = model.solve(
            prescribed=start, initial_head=start, sfr_packages=(package,), atol=1.0e-10
        ).water_receipt
    if mixed:
        exchange = w.package_entries["sfr"].rates
        if not exchange.min() < 0.0 < exchange.max():
            raise AssertionError("Expected both gaining and losing reaches")
    opts = {"time_unit_seconds": ex.DAY, "device": device}
    solute = ex.DarcyTransport(w, 0.3, 0.1, dispersion_m2_s=ex.DIFFUSION, **opts)
    heat = RefinedHeat(w, ex.THERMAL, 10.0, **opts)
    stream = StreamTransport(w, solute, 0.1)
    energy = StreamTransport(w, heat, 10.0)
    history = []
    for i in range(steps):
        stream.advance(w, duration_s=0.001 * ex.DAY, inflow=1.0, packages={"chd": 0.2})
        energy.advance(w, duration_s=0.001 * ex.DAY, inflow=20.0, packages={"chd": 12.0})
        history.append(
            (w.head_end, solute.concentration, heat.temperature, stream.state, energy.state)
        )
    return case, package, [np.stack(data) for data in zip(*history)]


def add_channel(m, flow, channel):
    data, links = [], []
    reaches = channel.network.reaches
    for i, r in enumerate(reaches):
        neighbours = ([i - 1] if i else []) + ([-(i + 1)] if i + 1 < len(reaches) else [])
        data.append(
            (
                i,
                r.cell,
                r.length,
                r.width,
                r.slope,
                r.bed_top,
                r.bed_thickness,
                r.bed_k,
                r.manning_n,
                len(neighbours),
                1.0,
                0,
            )
        )
        links.append((i, *neighbours))
    m.ModflowGwfsfr(
        flow,
        nreaches=len(data),
        pname="channel",
        packagedata=data,
        connectiondata=links,
        perioddata={0: [(0, "INFLOW", channel.inflow[0])]},
        time_conversion=channel.unit_conversion,
        maximum_depth_change=channel.depth_tolerance,
        maximum_iterations=channel.max_iterations,
        save_flows=True,
    )


def regional_reference(grid, h, fixed, k, wells, sfr, *, path, binary):
    """Independent heterogeneous, two-layer pumping and stream model."""
    from flopy import mf6 as m

    sim = m.MFSimulation(sim_ws=path, exe_name=str(binary), verbosity_level=0)
    sim.simulation_data.float_precision = 17
    sim.simulation_data.float_characters = 25
    m.ModflowTdis(sim, time_units="DAYS", perioddata=[(1.0, 1, 1.0)])
    m.ModflowIms(
        sim,
        linear_acceleration="BICGSTAB",
        outer_maximum=250,
        inner_maximum=1000,
        outer_dvclose=1.0e-9,
        inner_dvclose=1.0e-10,
        rcloserecord=[1.0e-7, "STRICT"],
    )
    model = m.ModflowGwf(sim, modelname="regional", newtonoptions="NEWTON")
    structured = isinstance(grid, ex.RectilinearGrid)
    if structured:
        m.ModflowGwfdis(
            model,
            nlay=2,
            ncol=grid.nx,
            nrow=grid.ny,
            delr=grid.delr,
            delc=grid.delc,
            top=25.0,
            botm=[12.0, 0.0],
        )
    else:
        m.ModflowGwfdisv(model, **grid.disv(), nlay=2, top=25.0, botm=[12.0, 0.0])
    m.ModflowGwfic(model, strt=h)
    m.ModflowGwfnpf(
        model,
        k=k,
        k22=0.8 * k,
        k33=0.1 * k,
        icelltype=0,
        xt3doptions=None if structured else "XT3D",
    )
    m.ModflowGwfchd(
        model,
        stress_period_data=[(p, h[p]) for p in zip(*np.nonzero(np.broadcast_to(fixed, h.shape)))],
    )
    m.ModflowGwfwel(model, stress_period_data=wells)
    add_channel(m, model, sfr)
    m.ModflowGwfoc(model, head_filerecord="regional.hds", saverecord=[("HEAD", "ALL")])
    sim.write_simulation()
    ok, log = sim.run_simulation(silent=True, report=True)
    if not ok:
        raise RuntimeError("\n".join(log[-12:]))
    with model.output.head() as reader:
        return reader.get_data().reshape(h.shape)


def changing_resident(case, device="cpu", ss=0.0001, observations=()):
    from DARCY_WARP_PACKAGE.resident_series import PumpingPeriod, solve_series

    m = ex.LocalFlowSolver(
        case.grid, z_interfaces=case.z, kx=case.k, fixed=case.fixed, device=device
    )
    periods = [
        PumpingPeriod(ex.DT / ex.DAY, step.wells, step.ghb, cin, tin)
        for step, cin, tin in schedule(case)
    ]
    return solve_series(
        m,
        case.start,
        periods,
        ss=ss,
        thermal=ex.THERMAL,
        initial_concentration=0.1,
        initial_temperature=10.0,
        dispersion_m2_s=ex.DIFFUSION,
        time_unit_seconds=ex.DAY,
        observations=observations,
    )


def recharge_reference(method, size, steps, path, binary):
    from DARCY_WARP_PACKAGE.validation.refined_cases import recharge_grid

    grid = recharge_grid(method, size)
    k = np.ones((1, *grid.cell_areas.shape))
    case = ex.Case(grid, np.stack((10 * k[0], 0 * k[0])), k == 0, 5 * k, [], 0 * k, k=1.0)
    return np.stack(reference(case, path, binary, steps, recharge=True), axis=1).reshape(
        steps, 3, -1
    )
