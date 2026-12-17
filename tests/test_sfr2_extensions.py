# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline replay of paired USGS comparisons and independent conservation checks."""

from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

from DARCY_WARP_PACKAGE import (
    DarcyTransport,
    RefinedHeat,
    SFR2Lake,
    StreamTransport,
    run_sfr2,
)
from DARCY_WARP_PACKAGE.heat import HeatProperties
from examples import sfr2_cases as cases
from examples.validate_sfr2_extensions import coupled, lake_check, scalar_check


@pytest.fixture(scope="module")
def traces():
    with np.load(Path(__file__).parents[1] / "benchmark_results/sfr2/extensions.npz") as data:
        yield data


def test_layered_flow_and_stresses(subtests, tmp_path_factory, solver_device, traces):
    for confined, bed in [(False, False), (False, True), (True, False), (True, True)]:
        for nwt in [False, True]:
            with subtests.test("layered", confined=confined, bed=bed, nwt=nwt):
                _check_layered(
                    tmp_path_factory.mktemp("model"),
                    solver_device,
                    traces,
                    nwt,
                    confined,
                    bed,
                )
    with subtests.test("rewet_and_steady_start"):
        _check_rewet_and_steady_start(
            tmp_path_factory.mktemp("model"), solver_device, traces
        )
    for nwt in [False, True]:
        with subtests.test("additional_boundaries", nwt=nwt):
            _check_additional_boundaries(
                tmp_path_factory.mktemp("model"),
                solver_device,
                traces,
                nwt,
            )


def _check_layered(tmp_path, solver_device, traces, nwt, confined, bed):
    name = cases.layered_case(tmp_path, nwt=nwt, confined=confined, bed=bed)
    label = "nwt" if nwt else "mf2005"
    ref = f"{label}_layers_{int(confined)}_{int(bed)}"
    series = list(run_sfr2(name, device=solver_device, atol=1.0e-11, record_water=True))
    np.testing.assert_allclose([s.head for s in series], traces[ref + "_head"][1], rtol=0, atol=3.0e-6)
    np.testing.assert_allclose(
        [s.budget["recharge"][0] for s in series], traces[ref + "_recharge"][1], atol=1.0e-9
    )
    for s in series:
        w = s.water_receipt
        assert np.linalg.norm(w.cell_residual_rate) < 2.0e-11
        assert np.any(w.face_rate[w.mesh.axis == 2])
        assert w.package_entries["wel"].cells[0] == 5
        assert not w.head_end.flags.writeable


def test_refined_mapping_and_mf6_exchange(
    subtests, tmp_path_factory, solver_device, traces
):
    for method in ["rectilinear", "blocks", "quadtree"]:
        with subtests.test("conservative_mapping", method=method):
            _check_conservative_mapping(
                tmp_path_factory.mktemp("model"),
                solver_device,
                traces,
                method,
            )
    for method in ["rectilinear", "blocks", "quadtree"]:
        with subtests.test("mf6_gwf_gwt_gwe_offline", method=method):
            _check_mf6_gwf_gwt_gwe_offline(
                tmp_path_factory.mktemp("model"),
                method,
                solver_device,
                traces,
            )


def _check_conservative_mapping(tmp_path, solver_device, traces, method):
    name, opts = cases.refined_case(tmp_path, method)
    s = next(run_sfr2(name, device=solver_device, atol=1.0e-10, **opts))
    assert s.length.sum() == pytest.approx(25.0)
    assert np.all(s.reach == 1)
    assert len(np.unique(s.cell)) >= 3
    assert s.budget["conductance"].sum() == pytest.approx(6.0)
    np.testing.assert_allclose(s.head.ravel(), traces["mf6_" + method + "_head"][1, 0], atol=1.0e-7, rtol=0)
    w = s.water_receipt
    assert np.linalg.norm(w.cell_residual_rate) < 1.0e-10
    np.testing.assert_allclose(w.package_entries["wel"].rates, [-5.0])
    assert np.sum(w.package_entries["ghb"].rates) + np.sum(s.budget["recharge"]) == pytest.approx(5.0)
    with pytest.raises(ValueError, match="reach_lines"):
        next(run_sfr2(name, device=solver_device, grid=opts["grid"]))
    opts["reach_lines"] = {(1, 1): [(0, 9), (40, 9)]}
    with pytest.raises(ValueError, match="crosses"):
        next(run_sfr2(name, device=solver_device, **opts))


def test_routing_storage_and_subcycling(
    subtests, tmp_path_factory, solver_device, traces
):
    for method in range(1, 5):
        with subtests.test("kinematic_hydrographs", method=method):
            _check_kinematic_hydrographs(
                tmp_path_factory.mktemp("model"),
                solver_device,
                method,
                traces,
            )
    with subtests.test("weighted_substeps"):
        _check_weighted_substeps(tmp_path_factory.mktemp("model"), solver_device)
    with subtests.test("partial_fill"):
        _check_partial_fill(tmp_path_factory.mktemp("model"), solver_device)
    for count in [2, 4]:
        with subtests.test("usgs_start", count=count):
            _check_usgs_start(
                tmp_path_factory.mktemp("model"), solver_device, traces, count
            )


def _check_kinematic_hydrographs(tmp_path, solver_device, method, traces):
    name = cases.channel_case(tmp_path, method=method)
    series = list(run_sfr2(name, device=solver_device))
    out = [s.budget["outflow"][0] for s in series]
    for model in ("mf2005", "nwt"):
        np.testing.assert_allclose(out, traces[f"{model}_channel_{method}"][1], atol=5.1e-5, rtol=0)
    storage = 0.0
    for s in series:
        assert np.max(abs(s.stream_residual)) < 1.0e-11
        b = s.budget
        storage += s.dt * (b["inflow"] - b["outflow"])
        np.testing.assert_allclose(storage, b["channel_storage"], atol=1.0e-9)


def _check_weighted_substeps(tmp_path, solver_device):
    name = cases.channel_case(tmp_path, weight=0.75, numtim=2, bed_k=1.0e-6)
    qa = qb = 0.0
    for s in run_sfr2(name, device=solver_device, atol=1.0e-11):
        assert abs(s.stream_residual[0]) < 1.0e-10
        b = s.budget

        def volume(q):
            return 50.0 * cases.analytical_depth(1, q)

        for _ in range(2):
            w = 0.75 if qa + qb else 1.0

            def balance(q, qa=qa, qb=qb, w=w, b=b):
                return (
                    w * (q - 1.25)
                    + (1.0 - w) * (qb - qa)
                    + b["loss"][0]
                    + (volume(q) + volume(1.25) - volume(qa) - volume(qb)) / 45.0
                )

            qa, qb = 1.25, brentq(balance, 0, 2)
        assert b["outflow"][0] == pytest.approx(qb, abs=3.0e-8)


def _check_rewet_and_steady_start(tmp_path, solver_device, traces):
    for label, make in (("rewet", cases.rewet_case), ("steady_start", cases.steady_start)):
        name = make(tmp_path)
        series = list(run_sfr2(name, device=solver_device, atol=1.0e-11))
        np.testing.assert_allclose(
            [s.head for s in series], traces[f"mf2005_{label}_head"][1], rtol=0, atol=2.0e-6
        )
        if label == "rewet":
            assert series[0].budget["loss"][0] == 0.0 < series[1].budget["loss"][0]
        else:
            assert series[0].budget["storage"][0] > 0
            np.testing.assert_allclose(series[1].budget["storage_rate"], 0.0, atol=1.0e-10)


def test_unsaturated_pulse_and_heat(subtests, tmp_path_factory, solver_device):
    for heat in [False, True]:
        with subtests.test("unsaturated_scalar_delivery", heat=heat):
            _check_unsaturated_scalar_delivery(
                tmp_path_factory.mktemp("model"), solver_device, heat
            )
    for rating in [1, 2]:
        for method in ["rectilinear", "blocks", "quadtree"]:
            with subtests.test(
                "refined_pulse_from_dry_channel", rating=rating, method=method
            ):
                _check_refined_pulse_from_dry_channel(
                    tmp_path_factory.mktemp("model"),
                    solver_device,
                    method,
                    rating,
                )


def _check_unsaturated_scalar_delivery(tmp_path, solver_device, heat):
    state, expected, flux, reference = scalar_check(tmp_path, solver_device, heat)
    np.testing.assert_allclose(state, expected, atol=5.0e-8)
    np.testing.assert_allclose(flux, reference, atol=1.0e-11)
    assert flux[0] == flux[1] == 0.0 < flux[2]
    assert flux[-1] < flux[3]


def _check_refined_pulse_from_dry_channel(tmp_path, solver_device, method, rating):
    name, mapping = cases.refined_pulse_case(tmp_path, method, rating)
    series = run_sfr2(name, device=solver_device, atol=1.0e-13, **mapping)
    delivered = []
    for i, s in enumerate(series):
        w = s.water_receipt
        if i == 0:
            opts = {"device": solver_device, "time_unit_seconds": 1.0, "storage": "equilibrated"}
            c = DarcyTransport(w, 0.3, 0.0, **opts)
            t = RefinedHeat(w, HeatProperties(0.3, saturated_conductivity=2.0), 10.0, **opts)
            solute = StreamTransport(w, c, 0.0)
            energy = StreamTransport(w, t, 10.0)
        pulse = float(i < 3)
        mass = solute.advance(w, inflow=pulse, packages={"ghb": 0.0})
        heat = energy.advance(w, inflow=10.0 + 10.0 * pulse, packages={"ghb": 10.0})
        recharge = s.budget["recharge"].sum()
        # Both tracers travel with the same water above the disconnected bed.
        thermal_pulse = heat.to_aquifer / (10.0 * energy.factor) - recharge
        assert thermal_pulse == pytest.approx(mass.to_aquifer, abs=1.0e-12)
        assert np.max(abs(s.stream_residual)) * s.dt < 1.0e-10
        assert np.linalg.norm(w.cell_residual_rate) < 1.0e-12
        assert abs(mass.error) < 1.0e-10
        assert abs(heat.error) / energy.factor < 1.0e-9
        delivered.append([recharge, mass.to_aquifer, heat.to_aquifer])
    values = np.asarray(delivered)
    np.testing.assert_array_equal(values[:2], 0.0)
    assert (values[2:] > 0.0).all()
    assert values[-1, 1] < values[3, 1]


def test_diversion_and_lake_exchange(subtests, tmp_path_factory, solver_device):
    for priority, request_rate, available in [
        (0, 2.0, 1.0),
        (-1, 2.0, 0.0),
        (-2, 0.2, 0.2),
        (-3, 0.2, 0.8),
    ]:
        with subtests.test(
            "diversion",
            priority=priority,
            request_rate=request_rate,
            available=available,
        ):
            _check_diversion(
                tmp_path_factory.mktemp("model"),
                solver_device,
                priority,
                request_rate,
                available,
            )
    with subtests.test("lake_storage_and_scalar"):
        _check_lake_storage_and_scalar(tmp_path_factory.mktemp("model"), solver_device)


def _check_diversion(tmp_path, solver_device, priority, request_rate, available):
    name = cases.diversion_case(tmp_path, priority=priority, request=request_rate)
    s = next(run_sfr2(name, device=solver_device, record_water=True))
    np.testing.assert_allclose(s.budget["inflow"], [1.0, available, 1.0 - available])
    assert abs(s.stream_residual).max() < 1.0e-12
    assert sum(s.water_receipt.package_entries["sfr"].metadata[0]["connection_rates"]) == pytest.approx(1.0)


def _check_lake_storage_and_scalar(tmp_path, solver_device):
    simulated, analytical = lake_check(tmp_path, solver_device)
    np.testing.assert_allclose(simulated, analytical, rtol=1.0e-7)
    name = cases.lake_case(tmp_path, method=1)
    with pytest.raises(ValueError, match="lakes"):
        next(run_sfr2(name, device=solver_device))
    spec = SFR2Lake((0, 0, 0), 13.0, 14.0, 1000.0, 0.0001)
    for i, s in enumerate(
        run_sfr2(name, device=solver_device, groundwater="local", lakes={1: spec}, atol=1.0e-11)
    ):
        assert s.stage[1] == pytest.approx(s.stage[2])
        assert np.max(abs(s.stream_residual)) < 1.0e-11
        w = s.water_receipt
        if i == 0:
            a = DarcyTransport(
                w, 0.3, 0.0, time_unit_seconds=1.0, storage="equilibrated", device=solver_device
            )
            scalar = StreamTransport(w, a, 0.0)
        b = scalar.advance(w, inflow=1.0, packages={"ghb": 0.0})
        assert scalar.state[1] > 0.0
        assert abs(b.error) < 1.0e-10


def _check_additional_boundaries(tmp_path, solver_device, traces, nwt):
    name = cases.boundary_case(tmp_path, nwt=nwt)
    for mode in ("legacy", "local"):
        steps = list(run_sfr2(name, groundwater=mode, device=solver_device, record_water=True, atol=1.0e-11))
        label = "nwt" if nwt or mode == "local" else "mf2005"
        h = traces[f"{label}_boundaries_head"][1]
        np.testing.assert_allclose([s.head.ravel() for s in steps], h.reshape(4, -1), atol=2.0e-6, rtol=0)
        entries = steps[-1].water_receipt.package_entries
        for key, sign in (("drn", -1), ("riv", 1), ("recharge", 1), ("evt", -1)):
            assert entries[key].rates.sum() * sign > 0.0


def _check_mf6_gwf_gwt_gwe_offline(tmp_path, method, solver_device, traces):
    actual = coupled(method, tmp_path, None, solver_device)
    for values, key, tolerance in zip(
        actual,
        ("head", "solute", "temperature", "sft", "sfe"),
        (1.0e-7, 1.0e-9, 1.0e-8, 2.0e-7, 2.0e-6),
        strict=True,
    ):
        np.testing.assert_allclose(values, traces[f"mf6_{method}_{key}"][1], rtol=0.0, atol=tolerance)


def _check_partial_fill(tmp_path, solver_device):
    name = cases.channel_case(tmp_path, numtim=12)
    step = next(run_sfr2(name, device=solver_device))
    assert abs(step.stream_residual[0]) < 1.0e-10
    b = step.budget
    assert b["channel_storage"][0] == pytest.approx(step.dt * (b["mean_inflow"][0] - b["mean_outflow"][0]))


def _check_usgs_start(tmp_path, solver_device, traces, count):
    name = cases.channel_case(tmp_path, weight=0.75, numtim=count, bed_k=1.0e-6)
    normal = next(run_sfr2(name, device=solver_device))
    series = list(run_sfr2(name, device=solver_device, routing_start="usgs", record_water=True))
    for model in ("mf2005", "nwt"):
        ref = traces[f"{model}_substeps_{count}_outlet"][1]
        np.testing.assert_allclose([s.budget["outflow"][0] for s in series], ref, atol=5.1e-5, rtol=0)
    initial = series[0]
    assert initial.budget["outflow"][0] < normal.budget["outflow"][0]
    assert normal.budget["startup_reset_rate"][0] == 0.0
    assert initial.budget["startup_reset_rate"][0] > 0.0
    assert initial.budget["channel_storage_rate"][0] * initial.dt == pytest.approx(
        initial.budget["channel_storage"][0]
    )
    for s in series:
        assert abs(s.stream_residual[0]) < 1.0e-10
        if s.step > 1:
            assert s.budget["startup_reset_rate"][0] == 0.0
