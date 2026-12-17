"""Perturb complete accepted native transport steps, including flux assembly."""
import numpy as np
import pytest

from DARCY_WARP_PACKAGE.transport import FlowInterval, StructuredGrid3D, TransientTransportSolver
from DARCY_WARP_PACKAGE.transport_adjoint import TransportStep


def tracer(advection, eps=0.0):
    method = "ssprk2"
    if advection == "implicit":
        method = "backward_euler"
        advection = "upwind"
    grid = StructuredGrid3D(7, 2, 3)
    duration = 0.04
    rng = np.random.default_rng(809)
    shape = grid.shape
    mass = rng.uniform(0.1, 0.8, shape)
    water = rng.uniform(0.7, 1.0, shape)
    dm = rng.normal(size=shape)
    dw = rng.normal(size=shape)
    water += eps * dw
    x = np.ones((3, 2, 8)) * (0.4 + 0.3 * eps)
    y = np.ones((3, 3, 7)) * (-0.2 - 0.4 * eps)
    z = np.zeros((4, 2, 7))
    extraction = 0.03 + 0.05 * eps
    injection = 0.1 + 0.02 * eps
    packet = FlowInterval(
        0.0, duration, water, water + duration * (injection - extraction),
        x * duration, y * duration, z, dispersion=0.01 + eps * 0.04,
        injection_volume=injection * duration, injection_concentration=0.2 + eps,
        extraction_volume=extraction * duration, mass_loading=duration * (0.02 - 0.03 * eps),
        inflow_concentrations={"xmin": 0.2 + 0.2 * eps, "ymax": 0.2 + 0.2 * eps},
    )
    solver = TransientTransportSolver(grid, backend="warp", method=method, advection=advection, linear_relative_tolerance=1e-13, linear_absolute_tolerance=1e-14)
    solver.reset((mass + eps * dm) / water, water_volume=water)
    if eps:
        solver.advance(packet)
        assert solver.accepted_steps == 1
        return solver.snapshot()
    op = TransportStep.from_interval(solver, packet)
    d = dict(water=dw, candidate_water=dw + duration * (0.02 - 0.05), mass=dm)
    for prefix, arrays in [("start_", solver.backend._start_arrays), ("end_", solver.backend._end_arrays)]:
        if prefix == "start_" and method == "backward_euler":
            continue
        d[prefix + "source"] = np.full(shape, 0.02 * 0.2 + 0.1 - 0.03)
        d[prefix + "extraction"] = np.full(shape, 0.05)
        d[prefix + "water_flow"] = np.r_[np.full(x.size, 0.3), np.full(y.size, -0.4), z.ravel()]
        # Uniform cells, isotropic dispersion. Each interior conductance
        # is D times the harmonic mean of left and right water volumes.
        vol, dvol = (water, dw) if prefix == "start_" else (
            water + duration * (injection - extraction), d["candidate_water"]
        )
        ids = np.repeat(np.arange(solver.backend.n_faces), np.diff(arrays["indptr"].numpy()))
        i = solver.backend.left.numpy()[ids]
        j = solver.backend.right.numpy()[ids]
        a, b = vol.ravel()[i], vol.ravel()[j]
        da, db = dvol.ravel()[i], dvol.ravel()[j]
        d[prefix + "coefficients"] = arrays["coefficients"].numpy() * (
            4.0 + da / a + db / b - (da + db) / (a + b)
        )
        d[prefix + "inflow"] = arrays["inflow"].numpy().copy()
    return op, d


def test_advection_and_limiter_gradients(subtests):
    for advection in ["upwind", "muscl", "implicit"]:
        with subtests.test("native_transport", advection=advection):
            _check_native_transport(advection)
    with subtests.test("muscl_donor_limiter"):
        _check_muscl_donor_limiter()


def _check_native_transport(advection):
    op, directions = tracer(advection)
    rng = np.random.default_rng(502)
    weights = {k: rng.normal(size=v.shape) for k, v in op.outputs.items()}
    gradient = op.vjp(weights)
    tangent = op.jvp(directions)
    np.testing.assert_allclose(
        sum(v.numpy() @ weights[k] for k, v in tangent.items()),
        sum(np.ravel(d) @ gradient[k].numpy() for k, d in directions.items()), atol=2e-13, rtol=2e-13,
    )
    for h in (1e-4, 1e-6):
        plus, minus = tracer(advection, h), tracer(advection, -h)
        for field, key in (("solute_mass", "mass"), ("concentration", "concentration")):
            value = (plus[field] - minus[field]).ravel() / (2 * h)
            np.testing.assert_allclose(tangent[key].numpy(), value, atol=2e-8, rtol=5e-7)
    with pytest.raises(KeyError):
        op.jvp({"unknown_parameter": 0.0})


def event(eps=0.0):
    grid = StructuredGrid3D(4, 1, 1)
    shape = grid.shape
    dw = np.array([0.0, 0.1, 0.0, -0.3])
    dw1 = np.array([0.25, 0.0, 0.0, 0.0])
    dm = np.array([0.7, 0.9, -0.4, -0.5])
    beginning = np.array([0.0, 0.9, 0.0, 0.7]) + eps * dw
    ending = np.array([0.6, 0.0, 0.0, 0.0]) + eps * dw1
    mass = np.array([0.1, 0.3, 0.2, 0.4]) + eps * dm
    concentration = np.divide(mass, beginning, out=np.zeros(4), where=beginning > 0)
    retained = np.where(beginning > 0, 0.0, mass)
    solver = TransientTransportSolver(grid, backend="warp")
    solver.reset(concentration.reshape(shape), water_volume=beginning.reshape(shape),
                 retained_mass=retained.reshape(shape))
    packet = FlowInterval(
        0.0, 1.0, beginning.reshape(shape), ending.reshape(shape),
        np.zeros((1, 1, 5)), np.zeros((1, 2, 4)), np.zeros((2, 1, 4)),
        injection_volume=ending.reshape(shape), injection_concentration=0.5,
        evaporation_volume=np.array([0.0, beginning[1], 0.0, 0.0]).reshape(shape),
        extraction_volume=np.array([0.0, 0.0, 0.0, beginning[3]]).reshape(shape),
    )
    if eps:
        solver.advance(packet)
        assert solver.dry_event_steps == 1
        return solver.snapshot()
    op = TransportStep.from_interval(solver, packet)
    return op, dict(water=dw, candidate_water=dw1, mass=dm, end_source=0.5 * dw1,
                    end_extraction=np.array([0.0, 0.0, 0.0, -0.3]))


def test_wet_and_dry_mass_branches():
    op, d = event()
    assert op.method == "backward_euler"
    # Rewet retained mass, evaporate to dryness, remain dry, then extract
    # to dryness. Extraction carries mass away. Evaporation retains it.
    np.testing.assert_allclose(op.values["mass"].numpy(), [0.4, 0.3, 0.2, 0.0])
    tangent = op.jvp(d)
    weights = {"concentration": np.arange(1.0, 5.0), "mass": np.arange(5.0, 9.0)}
    h = 1.e-5
    plus, minus = event(h), event(-h)
    for name, field in (("concentration", "concentration"), ("mass", "solute_mass")):
        fd = (plus[field] - minus[field]).ravel() / (2.0 * h)
        np.testing.assert_allclose(tangent[name].numpy(), fd, atol=1.e-10, rtol=1.e-8)
    grad = op.vjp(weights)
    np.testing.assert_allclose(sum(value.numpy() @ weights[k] for k, value in tangent.items()),
                               sum(v @ grad[k].numpy() for k, v in d.items()), atol=1.e-11, rtol=1.e-11)
    assert op.implicit.info["tangent"].converged and op.implicit.info["adjoint"].converged
    op.implicit.options["maximum_iterations"] = 0
    with pytest.raises(ArithmeticError, match="true residual"):
        op.vjp(weights)


def limited(eps=0.0):
    grid = StructuredGrid3D(3, 1, 1)
    w = np.ones(grid.shape)
    dm = np.array([-0.1, 0.3, 0.4])
    mass = np.array([0.02, 0.3, 1.5]) + eps * dm
    solver = TransientTransportSolver(grid, backend="warp")
    solver.reset(mass.reshape(grid.shape), water_volume=w)
    packet = FlowInterval(
        0.0, 1.0, w, w, np.full((1, 1, 4), 0.75 + eps * 0.1),
        np.zeros((1, 2, 3)), np.zeros((2, 1, 3)), inflow_concentrations={"xmin": 0.15},
    )
    if eps:
        solver.advance(packet)
        return solver.snapshot()["solute_mass"].ravel()
    op = TransportStep.from_interval(solver, packet)
    dq = np.r_[np.full(4, 0.1), np.zeros(12)]
    return op, dict(mass=dm, start_water_flow=dq, end_water_flow=dq)


def _check_muscl_donor_limiter():
    op, d = limited()
    assert op.metrics["limited_faces"] > 0
    tangent = op.jvp(d)["mass"].numpy()
    h = 1.e-5
    np.testing.assert_allclose(tangent, (limited(h) - limited(-h)) / (2.0 * h),
                               atol=1.e-10, rtol=1.e-8)
    weights = np.array([0.2, 0.5, -0.8])
    grad = op.vjp({"mass": weights})
    np.testing.assert_allclose(tangent @ weights, sum(v @ grad[k].numpy() for k, v in d.items()),
                               atol=1.e-12, rtol=1.e-12)
