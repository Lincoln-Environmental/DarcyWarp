"""Independent GWF/GWE and analytical heat comparisons on Warp CPU.

All external simulations run in disposable directories. Unit system m, kg, s, K
(temperature differences). Use compare(executable) to select a pinned mf6 binary.
"""

import json
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from DARCY_WARP_PACKAGE.heat import HeatProperties, HeatSolver
from DARCY_WARP_PACKAGE.transport import StructuredGrid3D

CW = 4.18e6
CS = 2.2e6
K = 2.2
N = 0.3
DAY = 86400.0
HYDRAULIC_K = 1.0e-4


def metrics(value, reference):
    a, b = np.asarray(value), np.asarray(reference)
    if a.shape != b.shape or not np.isfinite(a - b).all():
        raise ValueError("Unmatched or nonfinite temperature fields")
    diff = a - b
    loc = np.unravel_index(np.argmax(abs(diff)), diff.shape)
    return {
        "rms_K": float(np.mean(diff**2) ** 0.5),
        "max_K": float(np.max(abs(diff))),
        "worst_index": [int(i) for i in loc],
        "samples": int(a.size),
    }


def native(a):
    """Change ascending z,y thermal order to MF6 top-first, north-first."""
    return np.ascontiguousarray(a[::-1, ::-1, :])


def mf6_run(
    executable,
    shape,
    dx,
    dy,
    dz,
    periods,
    initial,
    phi,
    solid,
    ks,
    kw,
    heads,
    boundaries,
    *,
    storage=None,
    dispersivity=None,
    scheme="UPSTREAM",
):
    import flopy.mf6 as mf

    nz, ny, nx = shape
    with TemporaryDirectory() as work:
        sim = mf.MFSimulation(sim_ws=work, exe_name=executable, verbosity_level=0)
        sim.simulation_data.float_precision = 15
        sim.simulation_data.float_characters = 24
        mf.ModflowTdis(
            sim,
            time_units="SECONDS",
            nper=len(periods),
            perioddata=[(dt * nt, nt, 1.0) for dt, nt in periods],
        )
        flow = mf.ModflowGwf(
            sim,
            modelname="flow",
            save_flows=True,
            newtonoptions="NEWTON" if storage else None,
        )
        heat = mf.ModflowGwe(sim, modelname="heat", save_flows=True)
        for model, dis in [(flow, mf.ModflowGwfdis), (heat, mf.ModflowGwedis)]:
            ims = mf.ModflowIms(
                sim,
                filename=model.name + ".ims",
                linear_acceleration="CG"
                if model is flow and not storage
                else "BICGSTAB",
                outer_maximum=200,
                inner_maximum=400,
                outer_dvclose=1.0e-11,
                inner_dvclose=1.0e-12,
                rcloserecord=[(1.0e-13, "STRICT")] if model is flow else 1.0e-8,
            )
            sim.register_ims_package(ims, [model.name])
            dis(
                model,
                nlay=nz,
                nrow=ny,
                ncol=nx,
                delr=dx,
                delc=dy,
                top=nz * dz,
                botm=np.arange(nz - 1, -1, -1) * dz,
                length_units="METERS",
            )
        mf.ModflowGwfic(flow, strt=heads)
        convertible = int(storage is not None and storage[0] > 0.0)
        mf.ModflowGwfnpf(
            flow,
            k=HYDRAULIC_K,
            icelltype=convertible,
            save_specific_discharge=True,
            save_saturation=bool(storage),
        )
        package = "WEL" if storage else "CHD"
        constructor = mf.ModflowGwfwel if storage else mf.ModflowGwfchd
        constructor(
            flow,
            pname=package,
            auxiliary=["TEMPERATURE"],
            stress_period_data=boundaries,
        )
        if storage:
            sy, ss = storage
            mf.ModflowGwfsto(
                flow, iconvert=convertible, ss=ss, sy=sy, transient={0: True}
            )
        mf.ModflowGwfoc(
            flow,
            head_filerecord="water.hds",
            budget_filerecord="water.cbc",
            saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
        )
        mf.ModflowGweic(heat, strt=initial)
        mf.ModflowGweadv(heat, scheme=scheme)
        mf.ModflowGweest(
            heat,
            porosity=phi,
            density_water=1000.0,
            heat_capacity_water=CW / 1000.0,
            density_solid=2500.0,
            heat_capacity_solid=solid / 2500.0,
        )
        dispersive = {}
        if dispersivity is not None:
            dispersive = {
                "alh": dispersivity,
                "ath1": dispersivity,
                "alv": dispersivity,
                "ath2": dispersivity,
                "atv": dispersivity,
            }
        mf.ModflowGwecnd(heat, ktw=kw, kts=ks, xt3d_off=True, **dispersive)
        mf.ModflowGwessm(heat, sources=[(package, "AUX", "TEMPERATURE")])
        mf.ModflowGweoc(
            heat,
            temperature_filerecord="heat.ucn",
            budget_filerecord="heat.cbc",
            saverecord=[("TEMPERATURE", "ALL"), ("BUDGET", "ALL")],
        )
        mf.ModflowGwfgwe(sim, exgmnamea="flow", exgmnameb="heat")
        sim.write_simulation()
        ok, output = sim.run_simulation(silent=True, report=True)
        if not ok:
            raise RuntimeError("\n".join(output[-30:]))
        temps = heat.output.temperature()
        times = np.cumsum([dt for dt, nt in periods for _ in range(nt)])
        np.testing.assert_allclose(temps.get_times(), times, rtol=1.0e-11, atol=1.0e-9)
        result = temps.get_alldata()
        if (
            result.shape != (len(times), *shape)
            or not np.isfinite(result).all()
            or np.max(abs(result)) > 1.0e10
        ):
            raise ArithmeticError("Invalid GWE temperature history")
        saturation = None
        if storage:
            saturation = np.array(
                [
                    row["sat"].item()
                    for row in flow.output.budget().get_data(text="DATA-SAT")
                ]
            )
        water = flow.output.head().get_alldata()
        if water.shape != result.shape or not np.isfinite(water).all():
            raise ArithmeticError("Invalid GWF head history")
        return result, water, saturation


def profile_case(case):
    if case == "gaussian":
        shape = (1, 1, 80)
        spacing = (0.5, 1.0, 1.0)
        episodes = [(10000.0, 40, (1.0e-5, 0.0, 0.0), 10.0)]
    elif case == "dispersion":
        shape = (1, 1, 40)
        spacing = (0.5, 1.0, 1.0)
        episodes = [(14400.0, 32, (2.0e-6, 0.0, 0.0), 24.0)]
    elif case == "vertical":
        shape = (24, 1, 1)
        spacing = (1.0, 1.0, 0.5)
        episodes = [
            (21600.0, 18, (0.0, 0.0, -3.0e-6), 26.0),
            (10800.0, 23, (0.0, 0.0, 2.0e-6), 6.0),
        ]
    elif case == "oblique":
        shape = (5, 7, 9)
        spacing = (1.25, 0.75, 0.5)
        episodes = [
            (7200.0, 12, (1.3e-6, -0.8e-6, 1.1e-6), 25.0),
            (9000.0, 14, (-0.9e-6, 1.4e-6, -0.7e-6), 5.0),
        ]
    else:
        raise ValueError(case)
    dx = spacing[0]
    z, y, x = np.indices(shape, dtype=float)
    contrast = (x + 2 * y + z) % 3
    phi = np.full(shape, N)
    cs = np.full(shape, CS)
    ks = np.full(shape, K)
    kw = np.full(shape, K)
    initial = np.full(shape, 10.0)
    if case in ("vertical", "oblique"):
        phi = 0.2 + 0.08 * contrast
        cs = 1.65e6 + 3.4e5 * contrast
        ks = 1.1 + 1.2 * contrast
        kw = np.full(shape, 0.6)
        initial = 8.0 + 0.12 * x + 0.23 * y + 0.15 * z
    if case == "gaussian":
        initial += 10.0 * np.exp(-0.5 * ((x + 0.5) * dx - 16.0) ** 2)
    return shape, spacing, episodes, phi, cs, ks, kw, initial


def field(shape, spacing, velocity, tin):
    """Exact linear pressure gradient. All boundary cells carry a CHD."""
    nz, ny, nx = shape
    dx, dy, dz = spacing
    vx, vy, vz = velocity
    z, y, x = np.indices(shape)
    fixed = np.zeros(shape, dtype=bool)
    for coord, dim in [(x, nx), (y, ny), (z, nz)]:
        if dim > 1:
            fixed |= (coord == 0) | (coord == dim - 1)
    h = 20.0 - (x * dx * vx + y * dy * vy + z * dz * vz) / HYDRAULIC_K
    qx = np.zeros((nz, ny, nx + 1))
    qy = np.zeros((nz, ny + 1, nx))
    qz = np.zeros((nz + 1, ny, nx))
    qx[:, :, 1:-1] = vx * dy * dz
    qy[:, 1:-1, :] = vy * dx * dz
    qz[1:-1, :, :] = vz * dx * dy
    source = np.diff(qx, axis=2) + np.diff(qy, axis=1) + np.diff(qz, axis=0)
    entries = [
        ((nz - 1 - k, ny - 1 - j, i), h[k, j, i], tin)
        for k, j, i in zip(*np.where(fixed))
    ]
    return h, fixed, entries, (qx, qy, qz), source


def front(executable, case, advection="upwind"):
    shape, spacing, episodes, phi, cs, ks, kw, initial = profile_case(case)
    nz, ny, nx = shape
    dx, dy, dz = spacing
    faces = [np.arange(n + 1) * d for n, d in zip((nx, ny, nz), spacing)]
    grid = StructuredGrid3D(
        nx, ny, nz, x_faces=faces[0], y_faces=faces[1], z_faces=faces[2]
    )
    fields = [field(shape, spacing, v, tin) for dt, nt, v, tin in episodes]
    alpha = 0.375 if case == "dispersion" else None
    case_args = (
        executable,
        shape,
        dx,
        dy,
        dz,
        [(dt, nt) for dt, nt, v, tin in episodes],
        native(initial),
        native(phi),
        native(cs),
        native(ks),
        native(kw),
        native(fields[0][0]),
        {i: f[2] for i, f in enumerate(fields)},
    )
    schemes = {"upwind": "UPSTREAM", "tvd": "TVD", "mf6_tvd": "TVD"}
    reference, water, _ = mf6_run(
        *case_args, dispersivity=alpha, scheme=schemes[advection]
    )
    reference = reference[:, ::-1, ::-1]
    d = 0.0 if alpha is None else alpha * abs(episodes[0][2][0]) / phi
    props = HeatProperties(
        phi,
        solid_capacity=cs,
        dry_conductivity=(1.0 - phi) * ks,
        saturated_conductivity=(1.0 - phi) * ks + phi * kw,
        dispersion_m2_s=d,
    )
    solver = HeatSolver(grid, props, initial, advection=advection)
    capacity = (phi * CW + (1.0 - phi) * cs) * dx * dy * dz
    temperatures = []
    budgets = []
    heat_in = 0.0
    native_in = 0.0
    native_error = []
    gross_input = 0.0
    energy_error = []
    mf_error = []
    mf_in = 0.0
    head_errors = []
    native_temperatures = []
    coupled = None
    for episode, f in zip(episodes, fields):
        dt, nt, _, tin = episode
        h, fixed, _, q, source = f
        pos, neg = np.maximum(source, 0.0), np.maximum(-source, 0.0)
        coupled = prepare_native(
            coupled, h, fixed, spacing, props, initial, episode, case, advection
        )
        for _ in range(nt):
            index = len(temperatures)
            head_errors.append(np.max(abs(water[index] - native(h))))
            report = solver.advance(
                dt,
                qx=q[0],
                qy=q[1],
                qz=q[2],
                injection=pos,
                extraction=neg,
                injection_temperature=tin,
            )
            value = solver.temperature
            temperatures.append(value)
            budgets.append(abs(report.error_w))
            heat_in += np.sum(CW * (tin * pos - value * neg)) * dt
            mf_in += np.sum(CW * (tin * pos - reference[index] * neg)) * dt
            energy_error.append(abs(np.sum(capacity * (value - initial)) - heat_in))
            mf_error.append(
                abs(np.sum(capacity * (reference[index] - initial)) - mf_in)
            )
            current = native_step(coupled, dt, tin)
            native_temperatures.append(current)
            native_in += np.sum(CW * (tin * pos - current * neg)) * dt
            native_error.append(abs(np.sum(capacity * (current - initial)) - native_in))
            gross_input += CW * tin * np.sum(pos) * dt
    output = {
        # Only the directional stencil in multidimensional flow differs from
        # the selected GWE stencil. Still report the full difference there.
        "matched_stencil": advection != "tvd" or case != "oblique",
        "direct": metrics(temperatures, reference),
        "head_max_m": float(max(head_errors)),
        "max_error_W": max(budgets),
        "independent_energy_J": float(max(energy_error)),
        "mf6_independent_energy_J": float(max(mf_error)),
    }
    output["coupled"] = metrics(native_temperatures, reference)
    output["coupled_vs_direct"] = metrics(native_temperatures, temperatures)
    output["gross_injected_J"] = float(gross_input)
    output["coupled_independent_energy_J"] = float(max(native_error))
    if case == "gaussian":
        t = 4.0e5
        c = (1 - N) * CS + N * CW
        var = 1.0 + 2 * K * t / c
        exact = 10.0 + 10.0 / np.sqrt(var) * np.exp(
            -0.5 * (grid.x_centres - 16.0 - CW * 1.0e-5 * t / c) ** 2 / var
        )
        output["mf6_vs_exact"] = metrics(reference[-1].ravel(), exact)
        output["mf6_peak_rise_K"] = float(reference[-1].max() - 10.0)
        output["coupled_peak_rise_K"] = float(current.max() - 10.0)
        output["coupled_vs_exact"] = metrics(current.ravel(), exact)
        if advection != "upwind":
            tvd = reference
        else:
            tvd, _, _ = mf6_run(*case_args, scheme="TVD")
        output["mf6_tvd_peak_rise_K"] = float(tvd[-1].max() - 10.0)
        output["mf6_tvd_vs_exact"] = metrics(tvd[-1].ravel(), exact)
    return output


def hydro_model(shape, spacing, fixed, head, rate=0.0):
    from DARCY_WARP_PACKAGE import WarpDarcySolver3D

    nz, ny, nx = shape
    dx, dy, dz = spacing
    model = WarpDarcySolver3D(
        nx=nx,
        ny=ny,
        nz=nz,
        dx=dx,
        dy=dy,
        dz=dz,
        device="cpu",
        implementation="fast",
        formulation="mf6_6_6_2_npf",
    )
    kh = np.full(shape, HYDRAULIC_K * DAY)
    model.build_from_K_fields(
        kx_field=kh,
        ky_field=kh,
        kz_field=kh,
        active=np.ones(shape, dtype=np.int32),
        bc_mask=native(fixed.astype(np.int32)),
        bc_values=native(head),
        initial_head=native(head),
        rhs=np.full(shape, rate * DAY),
    )
    model.enable_water_receipts()
    return model


def prepare_native(
    coupled, h, fixed, spacing, props, initial, episode, case, advection
):
    from DARCY_WARP_PACKAGE.heat import DarcyHeat

    with hydro_model(h.shape, spacing, fixed, h) as model:
        head, info = model.solve()
        np.testing.assert_allclose(head, native(h), rtol=0, atol=1.0e-9)
        receipt = model.accepted_water_receipt(head=head, info=info)
    if coupled is None:
        bridge = DarcyHeat(
            receipt,
            props,
            initial,
            time_unit_seconds=DAY,
            row_order="decreasing_y",
            advection=advection,
        )
    else:
        bridge = coupled[0]
    return bridge, receipt


def native_step(coupled, dt, tin):
    bridge, water = coupled
    bridge.advance(water, duration_s=dt, injection_temperature=tin)
    return bridge.heat.temperature


def native_storage(dt, steps, sy, ss, h0, q, target_heads, exact, reference, advection):
    from DARCY_WARP_PACKAGE.heat import DarcyHeat

    shape = (1, 1, 1)
    start = np.full(shape, h0)
    temperatures = []
    with hydro_model(
        shape, (1.0, 1.0, 10.0), np.zeros(shape, bool), start, rate=q
    ) as model:
        heads, history = model.solve_transient_npf(
            head_prev=start,
            dt=[dt / DAY] * steps,
            ss=ss,
            sy=sy,
            unconfined=sy > 0.0,
            top_elevation=10.0,
        )
        if history["accepted_steps"] != steps:
            raise RuntimeError("Incomplete transient NPF history")
        for i in range(steps):
            receipt = model.accepted_water_receipt(
                head=heads[i], info=history["periods"][i]
            )
            if i == 0:
                bridge = DarcyHeat(
                    receipt,
                    HeatProperties(N),
                    10.0,
                    advection=advection,
                    time_unit_seconds=DAY,
                )
            bridge.advance(receipt, injection_temperature=30.0)
            temperatures.append(bridge.heat.temperature.item())
    checks = {"npf_head_max_m": float(np.max(abs(heads.ravel() - target_heads)))}
    if checks["npf_head_max_m"] > 1.0e-5:
        raise AssertionError(checks)
    if sy:
        field_2d = storage_2d(dt, steps, sy, q, advection)
        checks["unconfined_2d_vs_exact"] = metrics(
            field_2d, np.broadcast_to(exact[:, None, None, None], field_2d.shape)
        )
        checks["unconfined_2d_vs_mf6"] = metrics(
            field_2d, np.broadcast_to(reference[:, None, None, None], field_2d.shape)
        )
        if checks["unconfined_2d_vs_exact"]["max_K"] > 1.0e-7:
            raise AssertionError(checks)
    return np.array(temperatures), checks


def storage_2d(dt, steps, sy, q, advection):
    """A 4x5 unconfined aquifer with uniform areal recharge and no drains."""
    from DARCY_WARP_PACKAGE import WarpDarcySolver
    from DARCY_WARP_PACKAGE.heat import DarcyHeat

    shape = (4, 5)
    head = np.full(shape, 2.0)
    temperatures = []
    with WarpDarcySolver(
        nx=5, ny=4, dx=2.0, device="cpu", solver_type="kcycle"
    ) as model:
        model.build_from_fields(
            T_field=head.copy(),
            R_field=q * DAY,
            active=np.ones(shape, dtype=np.int32),
            bc_mask=np.zeros(shape, dtype=np.int32),
            bc_values=head.copy(),
        )
        model.enable_water_receipts()
        for i in range(steps):
            head, info = model.solve(
                formulation="unconfined",
                solver="unconfined_semismooth_newton_kcycle",
                initial_head=head,
                K_field=np.ones(shape),
                zbot_field=np.zeros(shape),
                ztop_field=np.full(shape, 10.0),
                transient=True,
                dt=dt / DAY,
                head_prev=head,
                sy=sy,
                ss=0.0,
            )
            receipt = model.accepted_water_receipt(head=head, info=info)
            if i == 0:
                bridge = DarcyHeat(
                    receipt,
                    HeatProperties(N),
                    10.0,
                    time_unit_seconds=DAY,
                    thickness_m=10.0,
                    advection=advection,
                )
            bridge.advance(receipt, injection_temperature=30.0)
            temperatures.append(bridge.heat.temperature)
    return np.stack(temperatures)


def storage_case(executable, sy, steps, advection="upwind"):
    """Warm injection, no extraction or conductive exchange. sy=0 selects confined."""
    duration = 20.0 * DAY
    dt = duration / steps
    if sy:
        ss, h0, rise = 0.0, 2.0, 6.0
    else:
        ss, h0, rise = 0.01, 12.0, 4.0
    rate = (sy + 10.0 * ss) * rise / duration
    times = dt * np.arange(1, steps + 1)
    heads = h0 + rise * times / duration
    w0 = N * min(h0, 10.0)
    added = rate * times
    inventory = w0 + added
    matrix_capacity = (1.0 - N) * CS * 10.0
    energy = (matrix_capacity + CW * w0) * 10.0 + CW * added * 30.0
    exact = energy / (matrix_capacity + CW * inventory)
    reference, water, saturation = mf6_run(
        executable,
        (1, 1, 1),
        1.0,
        1.0,
        10.0,
        [(dt, steps)],
        10.0,
        N,
        CS,
        K,
        K,
        h0,
        {0: [((0, 0, 0), rate, 30.0)]},
        storage=(sy, ss),
        scheme="UPSTREAM" if advection == "upwind" else "TVD",
    )
    reference = reference.ravel()
    # GWE EST takes final water from saturation; start water from final minus storage.
    # Test the resulting recurrence separately from the cumulative inventory law.
    predicted = []
    t = 10.0
    for sat in saturation:
        t += (30.0 - t) * CW * rate * dt / (matrix_capacity + CW * N * sat * 10.0)
        predicted.append(t)
    result, checks = native_storage(
        dt, steps, sy, ss, h0, rate, heads, exact, reference, advection
    )
    # Continuous-time EST limit for the ideal (unsmoothed) head trajectory.
    ratio = CW * added[-1] / (matrix_capacity + CW * w0)
    if sy:
        growth = N / sy
        limit = 30.0 - 20.0 * (1.0 + growth * ratio) ** (-1.0 / growth)
    else:
        limit = 30.0 - 20.0 * np.exp(-ratio)
    return {
        "sy": sy,
        "ideal_est_limit_C": float(limit),
        "ss_per_m": ss,
        "steps": steps,
        "mf6_head_max_m": float(np.max(abs(water.ravel() - heads))),
        **checks,
        "coupled_vs_exact": metrics(result, exact),
        "mf6_vs_est": metrics(reference, predicted),
        "coupled_vs_mf6": metrics(result, reference),
        "mf6_vs_exact": metrics(reference, exact),
        "independent_energy_J": float(
            np.max(abs(result * (matrix_capacity + CW * inventory) - energy))
        ),
        "exact_final_C": float(exact[-1]),
        "coupled_final_C": float(result[-1]),
        "mf6_final_C": float(reference[-1]),
    }


def check_front(case):
    if (
        case["head_max_m"] > 1.0e-8
        or (
            case["matched_stencil"]
            and max(case["direct"]["max_K"], case["coupled"]["max_K"]) > 1.0e-6
        )
        or case["coupled_vs_direct"]["max_K"] > 1.0e-8
        or case["max_error_W"] > 1.0e-7
    ):
        raise AssertionError(case)
    for key in ("independent_energy_J", "coupled_independent_energy_J"):
        if case[key] > case["gross_injected_J"] * 1.0e-9:
            raise AssertionError(case)
    if case["mf6_independent_energy_J"] > case["gross_injected_J"] * 1.0e-7:
        raise AssertionError(case)


def check_storage(case):
    if (
        case["mf6_head_max_m"] > 1.0e-5
        or case["coupled_vs_exact"]["max_K"] > 1.0e-7
        or case["mf6_vs_est"]["max_K"] > 1.0e-7
        or case["independent_energy_J"] > 0.1
    ):
        raise AssertionError(case)
    if case["sy"] == N and case["coupled_vs_mf6"]["max_K"] > 2.0e-6:
        raise AssertionError(case)


def compare(executable="mf6", advection="upwind"):
    version = subprocess.check_output([executable, "-v"], text=True).strip()
    fronts = {}
    for case in ("oblique", "gaussian", "vertical", "dispersion"):
        fronts[case] = front(executable, case, advection)
        check_front(fronts[case])
    storage = []
    for sy in (N, 0.15, 0.0):
        for count in (20, 80):
            row = storage_case(executable, sy, count, advection)
            check_storage(row)
            storage.append(row)
    return {
        "version": version,
        "advection": advection,
        "fronts": fronts,
        "storage": storage,
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
