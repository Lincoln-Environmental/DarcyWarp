# SPDX-License-Identifier: AGPL-3.0-or-later
"""Legacy and MF6 output checks, independent analytical limits and water/heat/solute closure."""

from pathlib import Path

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import (
    DarcyTransport,
    LakeBudget,
    RefinedHeat,
    StreamTransport,
    UZFBudget,
    run_sfr2,
)
from DARCY_WARP_PACKAGE.heat import HeatProperties
from examples.uzf_lak_cases import (
    CASES,
    grid_options,
    implicit_stage,
    soil_case,
    wetting_time,
)
from examples.validate_uzf_lak import simulation, tolerance


@pytest.fixture(scope="module")
def references():
    with np.load(Path(__file__).parents[1] / "benchmark_results/uzf_lak/traces.npz") as data:
        yield data


def test_legacy_records(subtests, references, tmp_path, solver_device):
    """Read independently saved binary heads, package flows and lake-gage records."""
    for engine in ("mf2005", "mfnwt"):
        nwt = engine == "mfnwt"
        for case, make in CASES.items():
            with subtests.test(engine=engine, case=case):
                tag = f"{engine}_{case}"
                current = simulation(make(tmp_path / tag, nwt), case, nwt, device=solver_device)
                for key, actual in current.items():
                    np.testing.assert_allclose(
                        actual, references[f"{tag}_{key}_ref"], atol=tolerance(tag, key), rtol=0, err_msg=key
                    )


def test_wetting_front_and_mf6(tmp_path, references, solver_device):
    history = list(run_sfr2(CASES["front"](tmp_path, True), device=solver_device, atol=1.0e-12))
    recharge = np.array([s.uzf.recharge.sum() for s in history])
    assert isinstance(history[0].uzf, UZFBudget)
    assert history[0].lake is None and not history[0].segment.size
    assert np.flatnonzero(recharge > 1.0e-14)[0] + 1 == np.ceil(wetting_time())
    np.testing.assert_allclose(recharge, references["mf6_front_recharge_ref"], atol=2.0e-12)
    np.testing.assert_allclose(
        [s.head[0, 0] for s in history], references["mf6_front_head_ref"], atol=2.0e-7, rtol=0
    )
    for s in history:
        np.testing.assert_allclose(s.uzf.residual, 0.0, atol=1.0e-12)
        np.testing.assert_allclose(s.uzf.applied, s.uzf.infiltration + s.uzf.rejected)
    np.testing.assert_allclose(
        [s.uzf.storage.sum() for s in history[:-1]], np.arange(1, 8) * 86400.0 * 500.0 * 1.5e-6
    )


def test_lake_recession_and_mf6(tmp_path, references, solver_device):
    history = list(run_sfr2(CASES["vertical"](tmp_path, True), device=solver_device, atol=1.0e-12))
    stages = np.array([s.lake.stage.item() for s in history])
    assert isinstance(history[0].lake, LakeBudget)
    assert history[0].uzf is None
    for ref in (implicit_stage(np.arange(1, 7)), references["mf6_vertical_stage_ref"]):
        np.testing.assert_allclose(stages, ref, atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(
        [s.head[1, 0] for s in history], references["mf6_vertical_head_ref"], atol=2.0e-7, rtol=0
    )
    for s in history:
        np.testing.assert_allclose(s.lake.volume, (s.lake.stage - 15.0) * 1000.0)
        np.testing.assert_allclose(s.budget["loss"], s.lake.leakage.sum())
        np.testing.assert_allclose(s.stream_residual, 0.0, atol=1.0e-13)


def test_soil_intake_and_runoff(subtests, tmp_path, solver_device):
    for mode in (-2, -1, 0, 1, 2):
        for rule in ("continuous", "mf2005"):
            with subtests.test(mode=mode, precipitation=rule):
                name = soil_case(tmp_path / f"{mode}_{rule}", True, mode=mode, runoff=True)
                steps = list(run_sfr2(name, device=solver_device, uzf_runoff=rule))
                for i, s in enumerate(steps):
                    assert s.uzf.rejected.sum() == pytest.approx(
                        0.005 if (not i or rule == "continuous") else 0.0
                    )
                    assert s.uzf.runoff.sum() == pytest.approx(s.budget["runoff"].sum())
                    if mode <= 0:
                        np.testing.assert_array_equal(s.uzf.infiltration, s.uzf.recharge)
                        assert not s.uzf.storage.any()


def test_supply_and_reversed_contacts(subtests, tmp_path, solver_device):
    for case in ("gain", "drain", "percolation", "rain", "stream"):
        with subtests.test(case=case):
            name = CASES[case](tmp_path / case, True)
            series = list(run_sfr2(name, device=solver_device, atol=1.0e-12))
            for i, s in enumerate(series):
                np.testing.assert_allclose(s.stream_residual, 0.0, atol=1.0e-12)
                assert (s.lake.volume >= 0.0).all()
                if case == "gain":
                    assert (s.lake.leakage < 0.0).all()
                elif case == "drain":
                    assert (s.lake.withdrawal < 0.03).all()
                    assert s.lake.stage[0] == 15.0
                elif case == "percolation":
                    np.testing.assert_allclose(s.lake.leakage, s.uzf.infiltration)
                    np.testing.assert_allclose(s.lake.to_soil, s.lake.leakage)
                    assert bool(s.uzf.recharge.sum() > 1.0e-12) == (i >= 3)
                elif case == "rain":
                    assert s.budget["mean_inflow"].item() == pytest.approx(0.001 + s.uzf.runoff.sum())
                elif case == "stream":
                    np.testing.assert_array_equal(s.segment, [1, -1, 2])
                    assert s.budget["mean_inflow"][1] == pytest.approx(0.004)
                    assert s.budget["mean_inflow"][2] == pytest.approx(0.002)


def test_refined_scalar_replay(subtests, tmp_path, solver_device):
    for case in ("front", "runoff", "vertical", "table", "percolation", "stream", "rain"):
        for grid in ("legacy", "rectilinear", "blocks", "quadtree"):
            with subtests.test(case=case, grid=grid):
                name = CASES[case](tmp_path / f"{case}_{grid}", True)
                series = run_sfr2(
                    name, device=solver_device, atol=3.0e-13, record_water=True, **grid_options(case, grid)
                )
                _check_delivery(series, solver_device, case)


def _check_delivery(series, device, case):
    loads = []
    for i, s in enumerate(series):
        w = s.water_receipt
        if not i:
            options = {"device": device, "time_unit_seconds": 1.0, "storage": "equilibrated"}
            c = DarcyTransport(w, 0.3, 0.0, **options)
            t = RefinedHeat(w, HeatProperties(0.3, saturated_conductivity=2.0), 10.0, **options)
            solute = StreamTransport(w, c, 0.0)
            energy = StreamTransport(w, t, 10.0)
        mass = solute.advance(w, inflow=1.0, packages={"ghb": 0.0})
        heat = energy.advance(w, inflow=20.0, packages={"ghb": 10.0})
        assert np.linalg.norm(w.cell_residual_rate) < 1.0e-12
        assert abs(mass.error) < 1.0e-10
        assert abs(heat.error) / energy.factor < 1.0e-9
        loads.append([mass.to_aquifer, heat.to_aquifer / energy.factor])
        if case == "vertical":
            # Independent implicit mixing in the lake. Evaporation retains solute.
            rain = s.budget["precipitation"].item()
            out = s.lake.withdrawal.item() + s.lake.leakage.sum()
            if i == 0:
                inventory = 0.0
                energy_inventory = 2000.0 * 10.0
            c_lake = (inventory + s.dt * (rain + 0.001)) / (s.lake.volume.item() + s.dt * out)
            assert solute.state[0] == pytest.approx(c_lake, abs=2.0e-9)
            inventory = c_lake * s.lake.volume.item()
            # Evaporation exports sensible heat at the new lake temperature.
            losses = out + s.budget["evaporation"].item()
            temperature = (energy_inventory + 20.0 * s.dt * (rain + 0.001)) / (
                s.lake.volume.item() + s.dt * losses
            )
            assert energy.state[0] == pytest.approx(temperature, abs=2.0e-8)
            energy_inventory = temperature * s.lake.volume.item()
    loads = np.array(loads)
    assert (loads[-1] > 0).all()
    if case in ("front", "percolation"):
        delay = 7 if case == "front" else 3
        np.testing.assert_allclose(loads[:delay], 0.0, atol=1.0e-12)
        assert (loads[delay] > 0).all()


def test_invalid_surface_input(tmp_path, solver_device):
    name = CASES["table"](tmp_path / "invalid table")
    table = name.parent / "lake.tab"
    array = np.loadtxt(table)
    array[1, 0] = array[0, 0]
    np.savetxt(table, array)
    with pytest.raises(ValueError, match="151 ordered"):
        next(run_sfr2(name, device=solver_device))
    name = CASES["runoff"](tmp_path / "bad_segment")
    uzf = name.with_suffix(".uzf")
    uzf.write_text(uzf.read_text().replace("CONSTANT 1\n", "CONSTANT 73\n"))
    with pytest.raises(ValueError, match="IRUNBND"):
        next(run_sfr2(name, device=solver_device))
    with pytest.raises(ValueError, match="uzf_runoff"):
        next(run_sfr2(name, device=solver_device, uzf_runoff="invalid"))


def test_mf6_scalar_pulse_and_lake_temperature(subtests, references, tmp_path, solver_device):
    from examples.validate_uzf_lak import scalar_series

    for case in ("front", "vertical"):
        with subtests.test(case=case):
            lake = case == "vertical"
            name = CASES[case](tmp_path / case, True)
            values, exact = scalar_series(name, lake, solver_device)
            np.testing.assert_allclose(
                values["solute"], references[f"mf6_{case}_solute_ref"], atol=1.0e-9, rtol=0.0
            )
            np.testing.assert_allclose(values["heat"], exact, atol=1.0e-9, rtol=0.0)
            if lake:
                np.testing.assert_allclose(
                    values["heat"], references["mf6_vertical_heat_ref"], atol=1.0e-8, rtol=0.0
                )
