# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regression tests that probe split faces, coupled inventory and adjoints."""

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import DarcyTransport, LocalFlowSolver
from DARCY_WARP_PACKAGE.heat import RefinedHeat
from DARCY_WARP_PACKAGE.transport import hydrodynamic_dispersion
from DARCY_WARP_PACKAGE.validation.refined_cases import (
    DAY,
    METHODS,
    THERMAL,
    corridor,
    plume,
    pulse_case,
    recharge_case,
)

pytest.importorskip("shapely")


def test_recharge_regridding_and_wetting(subtests, solver_device):
    for size in [1.0, 10.0]:
        for method in METHODS:
            with subtests.test("recharge", size=size, method=method):
                _check_recharge(method, size, solver_device)
    for method in ["blocks", "quadtree"]:
        with subtests.test("dry_rewet", method=method):
            _check_dry_rewet(method, solver_device)
    for source, target in [
        ("rectilinear", "blocks"),
        ("blocks", "quadtree"),
        ("quadtree", "rectilinear"),
    ]:
        with subtests.test("regrid", source=source, target=target):
            _check_regrid(source, target, solver_device)


def _check_recharge(method, size, solver_device):
    for expected, actual, mass, energy in recharge_case(method, size, solver_device):
        assert np.max(abs(actual[0] - expected[0])) < 1.0e-7
        assert np.max(abs(actual[1:] - expected[1:, None])) < 1.0e-8
        assert abs(mass) < 1.0e-8 and abs(energy) < 1.0e-7
    with pytest.raises(ValueError, match="mobile pore-volume"):
        recharge_case(method, size, solver_device, steps=1, porosity=0.2)


def test_advection_boundedness(subtests, solver_device):
    for method in METHODS:
        with subtests.test("bounded_pulse", method=method):
            _check_bounded_pulse(method, solver_device)
    for method in METHODS:
        with subtests.test("muscl", method=method):
            _check_muscl(method, solver_device)


def _check_bounded_pulse(method, solver_device):
    _case, _init, (raw, limited) = pulse_case(method, solver_device)
    if method != "rectilinear":
        assert raw[0].min() < -1.0e-4
    c, t, m, e = limited
    assert -1.0e-13 <= c.min() < c.max() <= 1.0
    assert 10.0 - 1.0e-12 <= t.min() < t.max() <= 20.0
    assert abs(m) < 1.0e-10 and abs(e) < 1.0e-7


def _check_muscl(method, solver_device):
    _x, _y, _exact, states, errors = plume(method, solver_device)
    print(method, errors)
    assert states[1].min() >= -1.0e-12
    assert errors[1] < 0.65 * errors[0]


def test_adjoint(subtests, solver_device):
    for method in ["blocks", "quadtree"]:
        with subtests.test(method=method):
            _check_adjoint(method, solver_device)


def _check_adjoint(method, solver_device):
    g, _x, _y, w = corridor(method, solver_device, 1.0)
    rng = np.random.default_rng(44)
    seed = rng.normal(size=w.shape)
    direction = rng.normal(size=w.shape)
    direction[w.prescribed] = 0.0
    options = {"device": solver_device, "time_unit_seconds": DAY}
    eps = 1.0e-5
    for thermal in [False, True]:

        def step(j, thermal=thermal):
            start = 1.0 + eps * j * direction
            if thermal:
                a = RefinedHeat(w, THERMAL, start, **options)
                a.advance(w, duration_s=3000.0, injection_temperature=0.2)
                return a, (seed * a.temperature).sum()
            a = DarcyTransport(w, 0.3, start, dispersion_m2_s=1.0e-6, **options)
            a.advance(w, duration_s=3000.0, injection_concentration=0.2)
            return a, (seed * a.concentration).sum()

        adj = step(0)[0].adjoint(seed)
        assert np.sum(direction * adj.previous) == pytest.approx(
            (step(1)[1] - step(-1)[1]) / (2 * eps), rel=1.0e-7
        )

    h = w.head_start

    def solve(j):
        m = LocalFlowSolver(
            g,
            z_interfaces=[1.0, 0.0],
            kx=np.exp(j * eps * direction),
            ky=1.0,
            kz=1.0,
            fixed=w.prescribed,
            device=solver_device,
        )
        result = m.solve(
            initial_head=h,
            prescribed=h,
            source=j * eps * direction,
            head_prev=h,
            dt=0.5,
            ss=0.1,
            atol=1.0e-12,
        )
        return m, result, (seed * result.head).sum()

    m, result, _ = solve(0)
    adj = m.adjoint(result, seed)
    assert np.sum(direction * (adj.source + adj.log_conductivity[0])) == pytest.approx(
        (solve(1)[2] - solve(-1)[2]) / (2 * eps), rel=2.0e-6, abs=2.0e-7
    )


def test_tensor_diffusion_and_dispersion(subtests, solver_device):
    for method in METHODS:
        with subtests.test("tensor", method=method):
            _check_tensor(method, solver_device)
    for method in METHODS:
        with subtests.test("rotated_diffusion_and_series", method=method):
            _check_rotated_diffusion_and_series(method, solver_device)
    for method in METHODS:
        with subtests.test("seepage_dispersion", method=method):
            _check_seepage_dispersion(method, solver_device)


def _check_tensor(method, solver_device):
    case, init, _ = pulse_case(method, solver_device)
    w = case.water(solver_device)
    options = {"device": solver_device, "time_unit_seconds": DAY}
    D = hydrodynamic_dispersion([1.0e-6, 1.0e-6, 0.0], 1.0, 0.25)
    assert D[1, 0] > 0.0 and D[2, 2] > 0.0
    with pytest.raises(ValueError, match="semidefinite"):
        DarcyTransport(w, 0.3, init, dispersion_tensor_m2_s=-D, **options)
    a = DarcyTransport(w, 0.3, init, dispersion_tensor_m2_s=D, **options)
    b = a.advance(w, duration_s=3600.0)
    assert abs(b.mass_error) < 1.0e-10
    c = RefinedHeat(w, THERMAL, 10.0, conductivity_tensor_w_m_k=D * 1.0e6, **options)
    c.advance(w, duration_s=100.0)
    np.testing.assert_allclose(c.temperature, 10.0, atol=1.0e-11)


def _check_dry_rewet(method, solver_device):
    grid, _, _, _ = corridor(method, solver_device, 1.0)
    model = LocalFlowSolver(
        grid, z_interfaces=[1.0, 0.0], kx=1.0, cell_type=1, device=solver_device
    )
    model.enable_water_receipts()

    def water(prev, stage, initial):
        return model.solve(
            head_prev=prev,
            dt=1.0,
            sy=0.3,
            initial_head=initial,
            ghb_entries=[((0, i), a, stage) for i, a in enumerate(grid.areas)],
        ).water_receipt

    drying = water(0.5, -0.15, 0.0)
    dry = water(0.0, 0.0, 0.0)
    rewet = water(0.0, 0.65, 0.5)
    sol = DarcyTransport(drying, 0.3, 1.0, time_unit_seconds=DAY, device=solver_device)
    b = sol.advance(drying)
    assert b.final_mass == pytest.approx(0.0, abs=1.0e-12)
    assert b.extraction == pytest.approx(b.initial_mass)
    dry_load = 0.12 * grid.areas
    sol.advance(dry, mass_loading=dry_load)
    before = sol.checkpoint()
    np.testing.assert_allclose(sol.retained_mass[0], dry_load)
    for _ in range(2):
        sol.restore(before)
        b = sol.advance(rewet, injection_concentration=0.2)
        assert not sol.retained_mass.any()
        assert abs(b.mass_error) < 1.0e-10
        np.testing.assert_allclose(sol.concentration, 1.0, atol=1.0e-10, rtol=0.0)


def _check_regrid(source, target, solver_device):
    from DARCY_WARP_PACKAGE.refined_transfer import adapt_grid, transfer_state

    g, x, _y, w = corridor(source, solver_device, 1.0)
    opts = {"time_unit_seconds": DAY, "device": solver_device}
    sol = DarcyTransport(w, 0.3, 1.0 + 0.01 * x, **opts)
    heat = RefinedHeat(w, THERMAL, 10.0 + x, **opts)
    budget = sol.advance(w, duration_s=120.0, injection_concentration=1.0)
    heat.advance(w, duration_s=120.0, injection_temperature=10.0)
    g2 = adapt_grid(
        g, abs(x - 6.0) < 1.0, threshold=0.5, base_size=1.0, cell_size=0.25, method=target
    )
    if target == "rectilinear":
        # The target can also have an independently specified refinement footprint.
        g2, _, _, w2 = corridor(target, solver_device, 1.0)
    else:
        model = LocalFlowSolver(
            g2, z_interfaces=[1.0, 0.0], kx=1.0, fixed=g2.centres[:, 0] < 1.0, device=solver_device
        )
        model.enable_water_receipts()
        w2 = model.solve(prescribed=5.0, initial_head=5.0).water_receipt

    def transfer(old, new):
        return transfer_state(old, new, old_grid=g, new_grid=g2, receipt=w2)

    c = transfer(sol, DarcyTransport(w2, 0.3, 0.0, **opts))
    t = transfer(heat, RefinedHeat(w2, THERMAL, 0.0, **opts))
    assert t.time_s == c.time_s == 120.0
    assert (t.temperature * g2.cell_areas).sum() == pytest.approx(
        (heat.temperature * g.cell_areas).sum()
    )
    assert c.advance(
        w2, duration_s=120.0, injection_concentration=1.0
    ).initial_mass == pytest.approx(budget.final_mass)
    t.advance(w2, duration_s=120.0, injection_temperature=10.0)


def test_stream_and_particle_exchange(subtests, solver_device):
    for method in ["blocks", "quadtree"]:
        with subtests.test("stream", method=method):
            _check_stream(method, solver_device)
    for method in ["blocks", "quadtree"]:
        with subtests.test("particle_tracking", method=method):
            _check_particle_tracking(method, solver_device)


def _check_stream(method, solver_device):
    from DARCY_WARP_PACKAGE.physics.sfr import SFRPackage
    from DARCY_WARP_PACKAGE.refined_stream import StreamTransport

    grid, x, _y, w = corridor(method, solver_device, 1.0)
    model = LocalFlowSolver(
        grid, z_interfaces=[3.0, 0.0], kx=3.0, fixed=x < 1.0, device=solver_device
    )
    model.enable_water_receipts()
    net = grid.stream_network(
        [(2.12, 1.4), (10.7, 1.4)],
        layer=0,
        upstream_bed=4.2,
        slope=0.001,
        width=0.5,
        bed_k=0.06,
        bed_thickness=0.5,
        manning_n=0.035,
    )
    n = len(net.reaches)
    sfr = SFRPackage(
        network=net,
        inflow=np.r_[50.0, np.zeros(n - 1)],
        lateral=np.zeros(n),
        unit_conversion=DAY,
        depth_tolerance=1.0e-10,
    )
    step = model.solve(prescribed=4.0, initial_head=4.0, sfr_packages=(sfr,))
    w = step.water_receipt
    seed = np.zeros_like(step.head)
    seed[0, grid.world_to_cell(8.3, 1.5)] = 1.0
    derivative = model.adjoint(step, seed)

    def perturbation(d):
        result = model.solve(
            prescribed=4.0, initial_head=4.0, sfr_packages=(sfr,), source=seed * d, atol=1.0e-11
        )
        return (seed * result.head).sum()

    numerical = (perturbation(1.0e-4) - perturbation(-1.0e-4)) / 2.0e-4
    assert np.sum(seed * derivative.source) == pytest.approx(numerical, rel=2.0e-5)
    dt = 0.001
    for kind in ("solute", "heat"):
        thermal = kind == "heat"
        a = (
            RefinedHeat(w, THERMAL, 0.0, time_unit_seconds=DAY, device=solver_device)
            if thermal
            else DarcyTransport(w, 0.3, 0.0, time_unit_seconds=DAY, device=solver_device)
        )
        stream = StreamTransport(w, a, 0.0)
        v = step.sfr_results[0].storage_volume
        q = step.sfr_results[0].upstream
        assert n > 3 and np.min(q) > 0.0
        for i in range(4):
            b = stream.advance(w, duration_s=dt * DAY, inflow=1.0, packages={"chd": 0.0})
            # Exact implicit recurrence for the first perfectly mixed reservoir.
            exact = 1.0 - (v[0] / (v[0] + dt * q[0])) ** (i + 1)
            assert stream.state[0] == pytest.approx(exact, abs=1.0e-10)
            assert stream.state[-1] < stream.state[0]
            assert b.to_aquifer > 0.0
            assert abs(b.error) < 1.0e-9 * abs(b.external)
        with pytest.raises(RuntimeError):
            stream.advance(
                w, duration_s=dt * DAY, inflow=0.8, packages={"chd": 0.0}, max_iterations=0
            )
        assert stream.time_s == a.time_s == 4 * dt * DAY


def _check_particle_tracking(method, solver_device):
    from DARCY_WARP_PACKAGE.refined_particles import LocalParticleTracker

    grid, _x, _y, w = corridor(method, solver_device, 1.0)
    track = LocalParticleTracker(grid, w, 0.3, device=solver_device)
    p = np.array([[2.4, 1.9, 0.21], [3.7, 2.36, 0.85], [1.3, 0.29, 0.45]])
    end = track.track(p, 10.0)
    assert np.all(end.status == "active")
    np.testing.assert_allclose(end.position, p + [10.0, 0.0, 0.0], atol=1.0e-9, rtol=0.0)
    back = track.track(end.position, 10.0, backward=True)
    np.testing.assert_allclose(back.position, p, atol=1.0e-9, rtol=0.0)
    assert np.all(track.track(p, 30.0).status == "sink")


def test_native_transient_transport(
    subtests, pinned_mf6, solver_device, tmp_path_factory
):
    for method in METHODS:
        with subtests.test("changing_mf6", method=method):
            _check_changing_mf6(
                method,
                pinned_mf6,
                solver_device,
                tmp_path_factory.mktemp("model"),
            )
    for method in METHODS:
        with subtests.test("pulse_mf6", method=method):
            _check_pulse_mf6(
                method, pinned_mf6, solver_device, tmp_path_factory.mktemp("model")
            )


def _check_changing_mf6(method, pinned_mf6, solver_device, tmp_path):
    from examples import refined_mf6 as mf

    case = mf.ex.layout(method)
    dw = mf.changing(case, solver_device)
    ref = mf.reference(case, tmp_path, pinned_mf6, 6, schedule=mf.schedule(case), ss=0.0001)
    error = abs(dw - ref).reshape(3, -1).max(axis=1)
    print(method, "transient head, solute, energy", error)
    if method != "rectilinear":
        observed = list(np.ndindex(case.start.shape))
        result = mf.changing_resident(case, solver_device, observations=observed)
        fields = result.observations.transpose(2, 0, 1).reshape(dw.shape)
        np.testing.assert_allclose(dw, fields, atol=1.0e-8, rtol=0.0)
        np.testing.assert_allclose(ref, fields, atol=1.0e-8, rtol=0.0)
        assert abs(result.mass_error).max() < 1.0e-9
        assert abs(result.energy_error_w).max() < 1.0e-6
        np.testing.assert_allclose(result.head, fields[0, -1], atol=0.0, rtol=0.0)
    assert np.all(error < np.array([1.0e-8, 1.0e-8, 1.0e-7]))


def _check_pulse_mf6(method, pinned_mf6, solver_device, tmp_path):
    from examples import refined_mf6 as mf

    case, init, result = pulse_case(method, solver_device)
    _h, c, t = mf.reference(case, tmp_path, pinned_mf6, 1, pulse=init)
    np.testing.assert_allclose(c[0], result[0][0], atol=1.0e-9, rtol=0.0)
    np.testing.assert_allclose(t[0], result[0][1], atol=1.0e-9, rtol=0.0)


def test_resident(subtests, solver_device):
    for advection in ["upwind", "muscl"]:
        for layout in ["csr", "hybrid"]:
            for method in METHODS:
                with subtests.test(advection=advection, layout=layout, method=method):
                    _check_resident(method, layout, solver_device, advection)


def _check_resident(method, layout, solver_device, advection):
    from examples.refined_transport import CONCENTRATION, TEMPERATURE
    from examples.refined_transport import layout as build

    w = build(method).water(solver_device)
    opts = {
        "time_unit_seconds": DAY,
        "matrix_layout": layout,
        "device": solver_device,
        "advection": advection,
    }
    for thermal in (False, True):
        a = (
            RefinedHeat(w, THERMAL, 10.0, **opts)
            if thermal
            else DarcyTransport(w, 0.3, 0.1, dispersion_m2_s=2.0e-6, **opts)
        )
        initial = a.checkpoint()
        args = (
            {"package_temperatures": TEMPERATURE}
            if thermal
            else {"package_concentrations": CONCENTRATION}
        )
        expected = [a.advance(w, duration_s=8000.0, **args) for i in range(6)]
        saved = a.checkpoint()
        a.restore(initial)
        reports = a.advance_many(w, duration_s=8000.0, steps=6, **args)
        np.testing.assert_allclose(a._state, saved[2], rtol=0.0, atol=1.0e-10)
        np.testing.assert_allclose(a.face_flux, saved[7], rtol=1.0e-9, atol=1.0e-8)
        assert a.time_s == saved[1]
        for b, ref in zip(reports, expected, strict=True):
            if thermal:
                assert abs(b.error_w) < 1.0e-6
                assert b.storage_w == pytest.approx(ref.storage_w, rel=1.0e-9)
            else:
                assert abs(b.mass_error) < 1.0e-8
                assert b.final_mass == pytest.approx(ref.final_mass, rel=1.0e-9)


def _check_rotated_diffusion_and_series(method, solver_device):
    from DARCY_WARP_PACKAGE.validation.refined_cases import anisotropic

    _x, _y, _exact, fields, errors, series, steady = anisotropic(method, solver_device)
    assert max(errors) < 0.0015
    np.testing.assert_allclose(fields[0], fields[1], atol=1.0e-10, rtol=0.0)
    np.testing.assert_allclose(series, steady, atol=0.01, rtol=0.0)


def test_native_stream_and_well_exchange(
    subtests, pinned_mf6, solver_device, tmp_path_factory
):
    for method in METHODS:
        with subtests.test("reach_transport_mf6", method=method):
            _check_reach_transport_mf6(
                method,
                pinned_mf6,
                solver_device,
                tmp_path_factory.mktemp("model"),
            )
    for method in METHODS:
        with subtests.test("multiwell_mf6", method=method):
            _check_multiwell_mf6(
                method,
                pinned_mf6,
                solver_device,
                tmp_path_factory.mktemp("model"),
            )
    for method in METHODS:
        with subtests.test("mixed_reaches_mf6", method=method):
            _check_mixed_reaches_mf6(
                method,
                pinned_mf6,
                solver_device,
                tmp_path_factory.mktemp("model"),
            )


def _check_reach_transport_mf6(method, pinned_mf6, solver_device, tmp_path):
    from examples import refined_mf6 as mf

    case, package, values = mf.routed(method, solver_device)
    expected = mf.reference(case, tmp_path, pinned_mf6, 6, channel=package)
    for dw, ref in zip(values, expected, strict=True):
        np.testing.assert_allclose(dw, ref, atol=1.0e-8, rtol=0.0)


def _check_multiwell_mf6(method, pinned_mf6, solver_device, tmp_path):
    from functools import partial

    from DARCY_WARP_PACKAGE.validation.refined_cases import regional
    from examples.refined_mf6 import regional_reference

    result = regional(
        method,
        device=solver_device,
        reference=partial(regional_reference, path=tmp_path, binary=pinned_mf6),
    )
    assert result["mf6_head"] < 1.0e-7
    assert result["solute_error"] < 1.0e-10
    assert result["energy_error"] < 1.0e-6


def _check_seepage_dispersion(method, solver_device):
    _grid, _x, _y, w = corridor(method, solver_device, 1.0)
    options = {"device": solver_device, "time_unit_seconds": DAY, "advection": "muscl"}
    a = DarcyTransport(w, 0.3, 0.0, dispersivities_m=(1.0, 0.25), **options)
    velocity = a.pore_velocity(w)
    np.testing.assert_allclose(velocity[..., 0][~w.prescribed] * DAY, 1.0, atol=1.0e-9, rtol=0.0)
    np.testing.assert_allclose(velocity[..., 1:] * DAY, 0.0, atol=1.0e-9, rtol=0.0)
    d = hydrodynamic_dispersion(velocity, 1.0, 0.25)
    b = DarcyTransport(w, 0.3, 0.0, dispersion_tensor_m2_s=d, **options)
    a.advance_many(w, steps=4, duration_s=5000.0, injection_concentration=1.0)
    for _ in range(4):
        b.advance(w, duration_s=5000.0, injection_concentration=1.0)
    np.testing.assert_allclose(a.concentration, b.concentration, atol=1.0e-11, rtol=0.0)


def test_recharge_mf6(subtests, pinned_mf6, solver_device, tmp_path_factory):
    for method in METHODS:
        with subtests.test(method=method):
            _check_recharge_mf6(
                method,
                pinned_mf6,
                solver_device,
                tmp_path_factory.mktemp("model"),
            )


def _check_recharge_mf6(method, pinned_mf6, solver_device, tmp_path):
    from examples.refined_mf6 import recharge_reference

    reference = recharge_reference(method, 10.0, 8, tmp_path, pinned_mf6)
    values = np.stack([v for _, v, _, _ in recharge_case(method, 10.0, solver_device, steps=8)])
    np.testing.assert_allclose(values, reference, atol=1.0e-8, rtol=0.0)


def _check_mixed_reaches_mf6(method, pinned_mf6, solver_device, tmp_path):
    from examples import refined_mf6 as mf

    case, package, dw = mf.routed(method, solver_device, mixed=True)
    ref = mf.reference(case, tmp_path, pinned_mf6, 6, channel=package)
    for field, expected in zip(dw, ref, strict=True):
        np.testing.assert_allclose(field, expected, atol=1.0e-8, rtol=0.0)
