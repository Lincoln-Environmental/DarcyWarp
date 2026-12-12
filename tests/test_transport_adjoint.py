"""Perturb complete accepted native transport steps, including flux assembly."""
import numpy as np
import pytest

from DARCY_WARP_PACKAGE.transport import FlowInterval, StructuredGrid3D, TransientTransportSolver
from DARCY_WARP_PACKAGE.transport_adjoint import TransportStep


def tracer(advection, eps=0.0):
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
    solver = TransientTransportSolver(grid, backend="warp", advection=advection)
    solver.reset((mass + eps * dm) / water, water_volume=water)
    if eps:
        solver.advance(packet)
        assert solver.accepted_steps == 1
        return solver.snapshot()
    op = TransportStep.from_interval(solver, packet)
    d = dict(water=dw, candidate_water=dw + duration * (0.02 - 0.05), mass=dm)
    for prefix, arrays in [("start_", solver.backend._start_arrays), ("end_", solver.backend._end_arrays)]:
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


@pytest.mark.parametrize("advection", ["upwind", "muscl"])
def test_native_transport(advection):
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
