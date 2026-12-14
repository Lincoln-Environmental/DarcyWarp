"""Compare an advecting warm front with independent MODFLOW 6 GWF/GWE.

Run as a module with FloPy installed and mf6 on PATH. The comparison uses SI
seconds, fully saturated 1 m cubes and prescribed CHD inflow temperatures.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from DARCY_WARP_PACKAGE.heat import DarcyHeat, HeatProperties


def reference(directory, executable, cells, steps, dt, q):
    import flopy.mf6 as mf

    sim = mf.MFSimulation(
        sim_name="thermal", sim_ws=directory, exe_name=executable, verbosity_level=0
    )
    mf.ModflowTdis(sim, time_units="SECONDS", perioddata=[(steps * dt, steps, 1.0)])
    flow = mf.ModflowGwf(sim, modelname="water", save_flows=True)
    heat = mf.ModflowGwe(sim, modelname="heat")
    for model, constructor in ((flow, mf.ModflowGwfdis), (heat, mf.ModflowGwedis)):
        ims = mf.ModflowIms(
            sim,
            filename=model.name + ".ims",
            linear_acceleration="BICGSTAB",
            outer_dvclose=1.0e-11,
            inner_dvclose=1.0e-12,
            rcloserecord=1.0e-12,
            inner_maximum=300,
        )
        sim.register_ims_package(ims, [model.name])
        constructor(
            model,
            nlay=1,
            nrow=1,
            ncol=cells,
            delr=1.0,
            delc=1.0,
            top=1.0,
            botm=0.0,
            length_units="METERS",
        )
    k = 1.0e-4
    h = 2.0 + (cells - 1) * q / k
    mf.ModflowGwfic(flow, strt=np.linspace(h, 2.0, cells).reshape(1, 1, cells))
    mf.ModflowGwfnpf(flow, k=k, icelltype=0, save_specific_discharge=True)
    mf.ModflowGwfchd(
        flow,
        pname="CHD",
        auxiliary=["TEMPERATURE"],
        stress_period_data=[((0, 0, 0), h, 24.0), ((0, 0, cells - 1), 2.0, 10.0)],
    )
    mf.ModflowGweic(heat, strt=10.0)
    mf.ModflowGweadv(heat, scheme="UPSTREAM")
    mf.ModflowGweest(
        heat,
        porosity=0.3,
        density_water=1000.0,
        heat_capacity_water=4180.0,
        density_solid=2500.0,
        heat_capacity_solid=880.0,
    )
    mf.ModflowGwecnd(heat, kts=2.2, ktw=2.2, xt3d_off=True)
    mf.ModflowGwessm(heat, sources=[("CHD", "AUX", "TEMPERATURE")])
    mf.ModflowGweoc(
        heat, temperature_filerecord="heat.ucn", saverecord=[("TEMPERATURE", "ALL")]
    )
    mf.ModflowGwfgwe(sim, exgmnamea="water", exgmnameb="heat")
    sim.write_simulation()
    success, lines = sim.run_simulation(silent=True, report=True)
    if not success:
        raise RuntimeError("\n".join(lines[-30:]))
    return heat.output.temperature().get_alldata()


def compare(executable="mf6", device="cpu"):
    cells, steps, dt, q = 30, 80, 21600.0, 2.0e-6
    with TemporaryDirectory() as directory:
        expected = reference(Path(directory), executable, cells, steps, dt, q)
    from examples.native_heat import steady_water

    water = steady_water(cells, q, device)
    bridge = DarcyHeat(
        water, HeatProperties(0.3), 10.0, time_unit_seconds=86400.0, device=device
    )
    temperatures = []
    errors = []
    for _ in range(steps):
        report = bridge.advance(
            water, duration_s=dt, package_temperatures={"chd": 24.0}
        )
        temperatures.append(bridge.heat.temperature)
        errors.append(report.error_w)
    difference = np.stack(temperatures) - expected
    if difference.shape != (steps, 1, 1, cells) or not np.all(np.isfinite(difference)):
        raise RuntimeError("Invalid temperature history")
    result = {
        "max_abs_K": float(np.max(np.abs(difference))),
        "rms_K": float(np.sqrt(np.mean(difference**2))),
        "max_budget_error_W": float(np.max(np.abs(errors))),
    }
    if result["max_abs_K"] > 1.0e-6:
        raise AssertionError(result)
    return result


if __name__ == "__main__":
    print(compare())
