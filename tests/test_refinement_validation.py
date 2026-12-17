# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise all three refinement methods against analytical and native solutions."""

import numpy as np
import pytest
from scipy import sparse

from DARCY_WARP_PACKAGE import (
    GridBuilder,
    LocalFlowSolver,
    RectilinearGrid,
    WarpDarcySolver3D,
)
from DARCY_WARP_PACKAGE.physics.sfr import SFRPackage
from examples import refined_stream_depletion as pumping

pytest.importorskip("shapely")


def _model(
    grid,
    directory,
    binary,
    *,
    top,
    bottom,
    start,
    k,
    fixed,
    prescribed,
    periods,
    ky=None,
    kz=None,
    cell_type=0,
    idomain=1,
):
    """Write independent USGS DIS or DISV input from the physical case."""
    import flopy

    m = flopy.mf6
    sim = m.MFSimulation(sim_name="run", sim_ws=directory, exe_name=str(binary), verbosity_level=0)
    sim.simulation_data.float_precision = 17
    sim.simulation_data.float_characters = 25
    m.ModflowTdis(sim, time_units="DAYS", nper=len(periods), perioddata=periods)
    m.ModflowIms(
        sim,
        linear_acceleration="BICGSTAB",
        outer_maximum=200,
        inner_maximum=500,
        outer_dvclose=1.0e-11,
        inner_dvclose=1.0e-12,
        rcloserecord=[1.0e-10, "STRICT"],
    )
    gwf = m.ModflowGwf(sim, modelname="aquifer", save_flows=True, newtonoptions="NEWTON")
    geometry = {"nlay": fixed.shape[0], "top": top, "botm": bottom, "idomain": idomain}
    disv = not isinstance(grid, RectilinearGrid)
    if disv:
        m.ModflowGwfdisv(gwf, **geometry, **grid.disv())
    else:
        m.ModflowGwfdis(gwf, **geometry, ncol=grid.nx, nrow=grid.ny, delr=grid.delr, delc=grid.delc)
    m.ModflowGwfic(gwf, strt=start)
    m.ModflowGwfnpf(gwf, icelltype=cell_type, k=k, k22=ky, k33=kz, xt3doptions=disv or None)
    values = np.broadcast_to(prescribed, fixed.shape)
    if fixed.any():
        m.ModflowGwfchd(gwf, stress_period_data=[(p, values[p]) for p in zip(*np.nonzero(fixed))])
    m.ModflowGwfoc(
        gwf,
        head_filerecord="aquifer.hds",
        budget_filerecord="aquifer.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )
    return sim, gwf


def _run(sim):
    sim.write_simulation(silent=True)
    ok, lines = sim.run_simulation(silent=True, report=True)
    assert ok and not any("failed to converge" in s.lower() for s in lines), "\n".join(lines[-40:])


def _face_rates(grid, directory, budget, left, right):
    """Read the native adjacency, independent of DarcyWarp connection order."""
    import flopy

    tag = "dis" if isinstance(grid, RectilinearGrid) else "disv"
    grb = flopy.mf6.utils.MfGrdFile(directory / f"aquifer.{tag}.grb")
    lookup = sparse.csr_matrix((np.arange(1, len(grb.ja) + 1), grb.ja, grb.ia))
    positions = np.asarray(lookup[left, right]).ravel()
    assert (positions > 0).all()
    # FLOW-JA-FACE uses positive flow *into* the row.
    return np.stack([-record.ravel()[positions - 1] for record in budget.get_data(text="FLOW-JA-FACE")])


@pytest.fixture(scope="module", params=pumping.METHODS)
def well_run(request, solver_device):
    return pumping.run(request.param, solver_device)


def test_well_drawdown_and_convergence(subtests, well_run, solver_device):
    with subtests.test("image_well_and_stream_depletion"):
        _check_image_well_and_stream_depletion(well_run)
    with subtests.test("smaller_well_cells_reduce_drawdown_error"):
        _check_smaller_well_cells_reduce_drawdown_error(well_run, solver_device)


def _check_image_well_and_stream_depletion(well_run):
    drawdown, exact, target = well_run.analytical()
    # Ignore the near-zero early depletion when measuring relative error.
    # The absolute test covers the full history, including arrival time.
    print(
        "drawdown, depletion, peak absolute stream error, balance",
        np.max(np.abs(drawdown[-1] / exact[-1] - 1)),
        abs(well_run.depletion[-1] / target[-1] - 1),
        np.max(np.abs(well_run.depletion - target)),
        well_run.residual.max(),
    )
    np.testing.assert_allclose(drawdown[-1], exact[-1], rtol=0.02)
    np.testing.assert_allclose(well_run.depletion[-1], target[-1], rtol=0.03)
    np.testing.assert_allclose(well_run.depletion, target, atol=0.02 * pumping.RATE)
    assert well_run.residual.max() < 1.0e-7


def _check_smaller_well_cells_reduce_drawdown_error(well_run, solver_device):
    """Compare the same four offsets from each discretised source centre."""
    method = getattr(well_run.grid, "method", "rectilinear")
    coarse = pumping.run(method, solver_device, well_size=25.0)

    def worst_error(result):
        drawdown, exact, _ = result.analytical()
        return np.max(np.abs(drawdown[-1] / exact[-1] - 1.0))

    assert well_run.conductance.size > coarse.conductance.size
    assert worst_error(well_run) < worst_error(coarse)


def test_pumping_history_mf6(well_run, tmp_path, pinned_mf6):
    import flopy

    r = well_run
    sim, model = _model(
        r.grid,
        tmp_path,
        pinned_mf6,
        top=10.0,
        bottom=0.0,
        start=0.0,
        k=pumping.T / 10.0,
        fixed=np.zeros_like(r.conductance, dtype=bool),
        prescribed=0.0,
        periods=[(pumping.DURATION, len(r.heads), 1.0)],
    )
    flopy.mf6.ModflowGwfsto(model, iconvert=0, ss=pumping.S / 10.0, sy=0.0, transient={0: True})
    flopy.mf6.ModflowGwfwel(model, stress_period_data=r.wells)
    ghb = [(p, 0.0, r.conductance[p]) for p in zip(*np.nonzero(r.conductance))]
    flopy.mf6.ModflowGwfghb(model, stress_period_data=ghb)
    _run(sim)
    with model.output.head() as reader, model.output.budget() as budget:
        heads = reader.get_alldata().reshape(r.heads.shape)
        flow = _face_rates(r.grid, tmp_path, budget, r.left, r.right)
        ghb = np.array([a["q"].sum() for a in budget.get_data(text="GHB")])
        storage = np.array([a.sum() for a in budget.get_data(text="STO-SS")])
    print(
        "native head, face, stream",
        np.max(abs(r.heads - heads)),
        np.max(abs(r.face_flow - flow)),
        max(abs(ghb - r.depletion)),
    )
    np.testing.assert_allclose(r.heads, heads, atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(r.face_flow, flow, atol=1.0e-7, rtol=0.0)
    np.testing.assert_allclose(r.depletion, ghb, atol=1.0e-7, rtol=0.0)
    np.testing.assert_allclose(pumping.RATE - r.depletion, storage, atol=1.0e-7, rtol=0.0)


def _channel(model, package):
    import flopy

    reaches = package.network.reaches
    n = len(reaches)
    data, links = [], []
    for i, r in enumerate(reaches):
        neighbours = ([i - 1] if i else []) + ([-(i + 1)] if i + 1 < n else [])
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
    flopy.mf6.ModflowGwfsfr(
        model,
        nreaches=n,
        packagedata=data,
        connectiondata=links,
        storage=True,
        initialstages=list(enumerate(package.initial_stage)),
        perioddata={0: [(0, "INFLOW", package.inflow[0])]},
        time_conversion=package.unit_conversion,
        maximum_depth_change=package.depth_tolerance,
        maximum_iterations=package.max_iterations,
        stage_filerecord="channel.stg",
        budget_filerecord="channel.cbc",
        save_flows=True,
    )


def _cell_rates(budget, name, shape):
    steps = []
    for record in budget.get_data(text=name):
        if record.dtype.names is None:
            steps.append(record.reshape(shape))
        else:
            values = np.zeros(shape)
            np.add.at(values.ravel(), record["node"] - 1, record["q"])
            steps.append(values)
    return np.array(steps)


def test_layered_flow_and_vertical_resistance(
    subtests, pinned_mf6, solver_device, tmp_path_factory
):
    for method in pumping.METHODS:
        with subtests.test("layered_stream_well_mf6", method=method):
            _check_layered_stream_well_mf6(
                method,
                pinned_mf6,
                solver_device,
                tmp_path_factory.mktemp("model"),
            )
    for method in pumping.METHODS:
        with subtests.test("vertical_series_resistance", method=method):
            _check_vertical_series_resistance(
                method,
                pinned_mf6,
                tmp_path_factory.mktemp("model"),
                solver_device,
            )


def _check_layered_stream_well_mf6(method, pinned_mf6, solver_device, tmp_path):
    """Steady then two transient steps with changing pumping and channel storage."""
    import flopy

    well = (62.1, 41.5)
    stream = [(22.0, 28.0), (51.0, 54.0), (99.0, 68.0)]
    builder = GridBuilder(extent=(0.0, 0.0, 120.0, 100.0), base_size=10.0)
    builder.refine_points([well], radius=6.0, cell_size=2.5)
    builder.refine_lines([stream], buffer=3.0, cell_size=5.0)
    structured = method == "rectilinear"
    grid = builder.build() if structured else builder.build_local(method=method, block_size=2)
    x, y = np.moveaxis(pumping.centres(grid), -1, 0)
    shape = (2, *x.shape)
    z = np.stack([x * 0 + 12.0, x * 0 + 5.0, x * 0])
    fixed = np.broadcast_to((x < 10.0) | (x > 110.0), shape)
    start = np.full(shape, 9.0)
    types = np.zeros(shape, dtype=int)
    types[0] = 1
    kx = np.stack([4.0 + 0.02 * x, 6.0 + 0.03 * y])
    ky = 0.7 * kx
    kz = 0.12 * kx
    recharge = np.where(fixed[0], 0.0, 0.001 + 1.0e-6 * x)
    steps = [1.0, 0.4, 0.8]
    wells = [grid.well_entries([(*well, 1, rate), (*well, 1, 1.0)]) for rate in (-35.0, -95.0, -10.0)]
    rivers = grid.line_entries(
        [(24.0, 78.0), (75.0, 78.0)],
        layer=0,
        conductance_per_length=0.2,
        levels=lambda s: (9.4, 8.0 if s < 25.0 else 9.2),
    )
    drains = grid.line_entries(
        [(42.0, 20.0), (89.0, 20.0)],
        layer=0,
        conductance_per_length=0.3,
        levels=lambda s: (8.7 if s < 25.0 else 9.5,),
    )
    network = grid.stream_network(
        stream,
        layer=0,
        upstream_bed=9.25,
        slope=0.001,
        width=2.0,
        bed_k=0.06,
        bed_thickness=0.5,
        manning_n=0.035,
    )
    count = len(network.reaches)
    package = SFRPackage(
        network=network,
        inflow=np.r_[250.0, np.zeros(count - 1)],
        lateral=np.zeros(count),
        unit_conversion=86400.0,
        depth_tolerance=1.0e-10,
        max_iterations=200,
        storage_weight=1.0,
        initial_stage=network.geometry[:, 2] + 0.02,
    )
    sim, model = _model(
        grid,
        tmp_path,
        pinned_mf6,
        top=z[0],
        bottom=z[1:],
        start=start,
        k=kx,
        ky=ky,
        kz=kz,
        cell_type=types,
        fixed=fixed,
        prescribed=start,
        periods=[(dt, 1, 1.0) for dt in steps],
    )
    m = flopy.mf6
    m.ModflowGwfsto(
        model, iconvert=types, ss=0.0001, sy=0.15, steady_state={0: True}, transient={1: True}
    )
    m.ModflowGwfwel(model, stress_period_data=dict(enumerate(wells)))
    m.ModflowGwfriv(model, stress_period_data=[(p, s, c, b) for p, c, s, b in rivers])
    m.ModflowGwfdrn(model, stress_period_data=[(p, e, c) for p, c, e in drains])
    m.ModflowGwfrch(
        model, stress_period_data=[((0, *p), recharge[p]) for p in zip(*np.nonzero(recharge))]
    )
    _channel(model, package)
    _run(sim)
    stresses = {"drn_entries": drains, "riv_entries": rivers, "sfr_packages": (package,)}
    heads, routed, local = [], [], []
    previous = start
    if structured:
        with WarpDarcySolver3D(
            **grid.solver_kwargs,
            nz=2,
            device=solver_device,
            implementation="fast",
            formulation="mf6_6_6_2_npf",
        ) as solver:
            solver.build_from_layers(
                z_interfaces=z,
                kx_field=kx,
                ky_field=ky,
                kz_field=kz,
                active=np.ones(shape),
                bc_mask=fixed,
                bc_values=start,
                initial_head=start,
                R_field=recharge,
                **stresses,
            )
            for i, dt in enumerate(steps):
                solver.update_wel(wells[i])
                options = (
                    {"transient": True, "head_prev": previous, "dt": dt, "ss": 0.0001, "sy": 0.15}
                    if i
                    else {}
                )
                previous, info = solver.solve(
                    unconfined=True, npf_cell_type=types, acceptance_mode="independent", **options
                )
                assert info["converged"], info["stop_reason"]
                heads.append(previous)
                routed.append(info["sfr_results"][0])
                solver.update_initial_head(initial_head=previous)
    else:
        solver = LocalFlowSolver(
            grid, z_interfaces=z, kx=kx, ky=ky, kz=kz, cell_type=types, fixed=fixed, device=solver_device
        )
        states = None
        for i, dt in enumerate(steps):
            options = {"head_prev": previous, "dt": dt, "ss": 0.0001, "sy": 0.15} if i else {}
            result = solver.solve(
                initial_head=previous,
                prescribed=start,
                recharge=recharge,
                wel_entries=wells[i],
                sfr_states=states,
                **stresses,
                **options,
            )
            previous, states = result.head, result.sfr_states
            heads.append(previous)
            routed.append(result.sfr_results[0])
            local.append(result)
            assert abs(sum(v.sum() for v in result.budget.values())) < 1.0e-8
            assert np.max(abs(result.residual)) < 1.0e-9
    with model.output.head() as h:
        native = h.get_alldata().reshape(len(steps), *shape)
    with flopy.utils.HeadFile(tmp_path / "channel.stg", text="STAGE", precision="double") as reader:
        stages = reader.get_alldata().reshape(len(steps), count)
    with flopy.utils.CellBudgetFile(tmp_path / "channel.cbc", precision="double") as reader:
        exchange = np.stack([a["q"] for a in reader.get_data(text="GWF")])
        outlet = [-a["q"].sum() for a in reader.get_data(text="EXT-OUTFLOW")]
    print(
        "layered head, stage, exchange",
        np.max(abs(heads - native)),
        np.max(abs([r.stage for r in routed] - stages)),
        np.max(abs([r.exchange for r in routed] - exchange)),
    )
    np.testing.assert_allclose(heads, native, rtol=0.0, atol=1.0e-7)
    np.testing.assert_allclose([r.stage for r in routed], stages, rtol=0.0, atol=1.0e-7)
    np.testing.assert_allclose([r.exchange for r in routed], exchange, rtol=0.0, atol=1.0e-7)
    np.testing.assert_allclose([r.outlet.sum() for r in routed], outlet, rtol=0.0, atol=1.0e-6)
    if local:
        with model.output.budget() as budget:
            flow = _face_rates(grid, tmp_path, budget, solver.faces.left, solver.faces.right)
            print("layered face", np.max(abs([r.face_flow for r in local] - flow)))
            np.testing.assert_allclose([r.face_flow for r in local], flow, rtol=0.0, atol=1.0e-7)
            for name in ("CHD", "RCH", "WEL", "DRN", "RIV", "SFR", "STO-SS", "STO-SY"):
                expected = _cell_rates(budget, name, shape)
                np.testing.assert_allclose(
                    [r.budget[name] for r in local], expected, atol=1.0e-7, rtol=0.0, err_msg=name
                )


def _check_vertical_series_resistance(method, pinned_mf6, tmp_path, solver_device):
    """A finite-thickness pass-through and two unequal resistance paths in series."""
    builder = GridBuilder(extent=(0.0, 0.0, 8.0, 6.0), base_size=1.0)
    builder.refine_points([(2.7, 1.7)], radius=0.5, cell_size=0.5)
    structured = method == "rectilinear"
    grid = builder.build() if structured else builder.build_local(method=method, block_size=2)
    ones = np.ones(pumping.centres(grid).shape[:-1])
    z = np.stack([a * ones for a in (10.0, 8.0, 7.0, 5.0, 0.0)])
    k = np.stack([a * ones for a in (1.0, 1.0, 2.0, 3.0)])
    start = np.full(k.shape, 10.0)
    start[-1] = 6.0
    domain = np.ones(k.shape, dtype=np.int32)
    domain[1] = -1
    fixed = np.zeros(k.shape, dtype=bool)
    fixed[[0, -1]] = True
    sim, model = _model(
        grid,
        tmp_path,
        pinned_mf6,
        top=z[0],
        bottom=z[1:],
        start=start,
        k=k,
        fixed=fixed,
        prescribed=start,
        periods=[(1.0, 1, 1.0)],
        idomain=domain,
    )
    _run(sim)
    # DIS uses owning half thicknesses. XT3D scales both by the ratio
    # of centre separation (3 m) to the sum of half thicknesses (2 m).
    upper = (0.5 * 2 / 1 + 0.5 * 2 / 2) * (1.0 if structured else 3.0 / 2.0)
    lower = 0.5 * 2 / 2 + 0.5 * 5 / 3
    specific_flow = (10.0 - 6.0) / (upper + lower)
    expected = 6.0 + lower * specific_flow
    if structured:
        with WarpDarcySolver3D(
            **grid.solver_kwargs,
            nz=4,
            device=solver_device,
            implementation="fast",
            formulation="mf6_6_6_2_npf",
        ) as solver:
            solver.build_from_layers(
                z_interfaces=z,
                kx_field=k,
                ky_field=k,
                kz_field=k,
                active=domain > 0,
                pass_through=domain < 0,
                bc_mask=fixed,
                bc_values=start,
                initial_head=start,
            )
            head, info = solver.solve(acceptance_mode="independent")
            assert info["converged"], info["stop_reason"]
    else:
        solver = LocalFlowSolver(
            grid, z_interfaces=z, kx=k, fixed=fixed, idomain=domain, device=solver_device
        )
        result = solver.solve(prescribed=start)
        head = result.head
        vertical = solver.faces.axis == 2
        area = grid.areas[solver.faces.left[vertical] % grid.n]
        np.testing.assert_allclose(
            result.face_flow[vertical] / area, specific_flow, atol=1.0e-9, rtol=0.0
        )
        np.testing.assert_allclose(result.face_flow[~vertical], 0.0, atol=1.0e-9)
    with model.output.head() as reader:
        native = reader.get_data().reshape(k.shape)
    np.testing.assert_allclose(head[2], expected, atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(head[domain > 0], native[domain > 0], atol=1.0e-8, rtol=0.0)
