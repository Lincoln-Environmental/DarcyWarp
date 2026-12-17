# SPDX-License-Identifier: AGPL-3.0-or-later
"""Coupled SFR2 regressions that need no MODFLOW executable."""

import json
from pathlib import Path

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import run_sfr2
from DARCY_WARP_PACKAGE.sfr2_input import table_rate
from examples.sfr2_cases import analytical_depth, front_flux, make_case


def test_rating_and_wetting_front(subtests, tmp_path_factory, solver_device):
    for method in range(5):
        with subtests.test("rating_equations", method=method):
            _check_rating_equations(
                tmp_path_factory.mktemp("model"), solver_device, method
            )
    with subtests.test("rectangular_wetting_front"):
        _check_rectangular_wetting_front(
            tmp_path_factory.mktemp("model"), solver_device
        )


def _check_rating_equations(tmp_path, solver_device, method):
    for q in (0.4, 1.25, 6.0):
        name = make_case(tmp_path, method=method, inflow=q, bed_k=0.0, kstp=1, option=1)
        s = next(run_sfr2(name, device=solver_device))
        np.testing.assert_allclose(s.budget["depth"], analytical_depth(method, q), atol=2.0e-7)
        np.testing.assert_allclose(s.budget["outflow"], q)
        np.testing.assert_allclose(s.stream_residual, 0.0, atol=1.0e-14)


def test_coupled_records(subtests, tmp_path_factory, solver_device):
    for method, option in [
        (m, o) for m in range(5) for o in range(6 if m in (1, 2) else 2)
    ]:
        for nwt in [False, True]:
            with subtests.test(method=method, option=option, nwt=nwt):
                _check_coupled_records(
                    tmp_path_factory.mktemp("model"),
                    solver_device,
                    method,
                    option,
                    nwt,
                )


def _check_coupled_records(tmp_path, solver_device, method, option, nwt):
    """Replay the original binary HEAD and STREAM LEAKAGE traces, all 8 steps."""
    directory = Path(__file__).resolve().parents[1] / "benchmark_results/sfr2"
    reference = directory / ("small_nwt.json" if nwt else "small_cases.json")
    case = json.loads(reference.read_text())[f"{method}-{option}"]
    pump = nwt and (method, option) == (1, 5)
    name = make_case(
        tmp_path, method=method, option=option, nwt=nwt, pumping=pump, head=1.0 if pump else 10.0
    )
    result = list(run_sfr2(name, device=solver_device))
    np.testing.assert_allclose(
        [s.head.ravel() for s in result], case["head"], rtol=0.0, atol=6.0e-6 if pump else 3.0e-6
    )
    np.testing.assert_allclose(
        [s.budget["recharge"][0] for s in result], case["recharge"], rtol=0.0, atol=5.0e-8
    )
    assert max(s.groundwater_residual for s in result) <= 1.0e-8
    assert max(abs(s.stream_residual[0]) for s in result) <= 1.0e-14


def _check_rectangular_wetting_front(tmp_path, solver_device):
    name = make_case(tmp_path, option=3)
    result = list(run_sfr2(name, device=solver_device))
    flux = front_flux()
    theta = 0.2 * (flux / 2.0e-5) ** (1.0 / 3.5)
    arrival = 3 * theta / flux
    # Until the front reaches groundwater, the stream loss is stored and
    # heads stay stationary. Once the water table rises, the wetted volume
    # equals the new column height times its water content above residual.
    for s in result:
        water = 100.0 * min(flux * s.time, (13.0 - s.head[0, 0, 0]) * theta)
        np.testing.assert_allclose(s.budget["storage"], water, rtol=2.0e-7)
        assert abs(s.unsaturated_residual[0]) < 1.0e-12
        assert (s.budget["recharge"][0] > 0.0) == (s.time > arrival)
    assert result[-1].head[0, 0, 0] > result[0].head[0, 0, 0]


def test_confluence_and_limits(subtests, tmp_path_factory, solver_device):
    with subtests.test("confluence_and_reused_period"):
        _check_confluence_and_reused_period(
            tmp_path_factory.mktemp("model"), solver_device
        )
    with subtests.test("gaining_and_flow_limited_reaches"):
        _check_gaining_and_flow_limited_reaches(
            tmp_path_factory.mktemp("model"), solver_device
        )
    with subtests.test("trial_step_limit_and_invalid_links"):
        _check_trial_step_limit_and_invalid_links(
            tmp_path_factory.mktemp("model"), solver_device
        )


def _check_confluence_and_reused_period(tmp_path, solver_device):
    name = make_case(
        tmp_path,
        downstream=(3, 3, 0),
        inflow=(1.0, 0.25, 0.125),
        periods=2,
        kstp=2,
        lateral=(0.1, 2.0e-6, 1.0e-6),
    )
    result = list(run_sfr2(name, device=solver_device))
    assert [s.period for s in result] == [1, 1, 2, 2]
    for s in result:
        b = s.budget
        np.testing.assert_allclose(b["inflow"][2], 0.125 + b["outflow"][:2].sum(), atol=1.0e-14)
        np.testing.assert_allclose(b["runoff"], 0.1)
        np.testing.assert_allclose(b["precipitation"], 1.0e-4)
        np.testing.assert_allclose(b["evaporation"], 2.0e-4)
        np.testing.assert_allclose(s.stream_residual, 0.0, atol=1.0e-14)


def _check_gaining_and_flow_limited_reaches(tmp_path, solver_device):
    high = make_case(tmp_path, head=15.0, inflow=0.0, kstp=1)
    s = next(run_sfr2(high, device=solver_device))
    b = s.budget
    assert b["outflow"][0] > 0.0
    np.testing.assert_allclose(b["loss"], b["conductance"] * (s.stage - s.head[0, 0, 0]), atol=1.0e-14)
    low = make_case(tmp_path, head=10.0, inflow=2.0e-5, kstp=1)
    b = next(run_sfr2(low, device=solver_device)).budget
    assert b["outflow"][0] == 0.0
    np.testing.assert_allclose(b["recharge"], 2.0e-5)


def _check_trial_step_limit_and_invalid_links(tmp_path, solver_device):
    with pytest.raises(RuntimeError, match="did not converge"):
        next(run_sfr2(make_case(tmp_path), device=solver_device, maxiter=1))
    with pytest.raises(ValueError, match="Cycle"):
        next(run_sfr2(make_case(tmp_path, downstream=(2, 1)), device=solver_device))
    name = make_case(tmp_path)
    with name.open("a") as unit:
        unit.write("UZF 30 unsaturated.uzf\n")
    with pytest.raises(NotImplementedError, match="UZF"):
        next(run_sfr2(name, device=solver_device))


def test_tables_and_legacy_input(subtests, tmp_path_factory, solver_device):
    with subtests.test("tabfiles_interval_and_endpoints"):
        _check_tabfiles_interval_and_endpoints()
    with subtests.test("nwt_well_table_with_specified_reduction"):
        _check_nwt_well_table_with_specified_reduction(
            tmp_path_factory.mktemp("model"), solver_device
        )
    with subtests.test("old_style_sfr_and_steady_balance"):
        _check_old_style_sfr_and_steady_balance(
            tmp_path_factory.mktemp("model"), solver_device
        )


def _check_tabfiles_interval_and_endpoints():
    data = np.array([[0.0, -1.0], [5.0, -3.0], [10.0, -4.0]])
    assert table_rate(data, 7.0, 4.0) == -2.0
    assert table_rate(data, 11.0, 2.0) == -1.5
    assert table_rate(data, 14.0, 2.0) == -4.0
    assert table_rate(data, 11.0, 1.0, stream=True) == 0.0
    assert table_rate(data, 11.0, 1.0) == -4.0


def _check_nwt_well_table_with_specified_reduction(tmp_path, solver_device):
    name = make_case(tmp_path / "input files", nwt=True, pumping=True, head=1.0, bed_k=0.0)
    base = next(run_sfr2(name, device=solver_device))
    wel = name.with_suffix(".wel")
    wel.write_text(wel.read_text().replace("OPTIONS", "OPTIONS\nPHIRAMP .2 0"))
    wide = next(run_sfr2(name, device=solver_device))
    # The wider reduction interval attenuates extraction at the same head.
    assert 0.0 < base.head[0, 0, 0] < wide.head[0, 0, 0] < 1.0


def _check_old_style_sfr_and_steady_balance(tmp_path, solver_device):
    name = make_case(tmp_path, kstp=1)
    dis, sfr = name.with_suffix(".dis"), name.with_suffix(".sfr")
    dis.write_text(dis.read_text().replace(" TR", " SS"))
    sfr.write_text(sfr.read_text().replace("-1 1 0 0 1. 1e-6 97 96 0 0", "1 1 0 0 1. 1e-6 97 96"))
    s = next(run_sfr2(name, device=solver_device))
    np.testing.assert_allclose(s.budget["recharge"], 0.01 * (s.head[0, 0, 0] - 10.0), atol=1.0e-8)
    assert abs(np.diff(s.head.ravel())[0]) < 1.0e-6
