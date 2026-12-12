"""K-cycle tangent and physical transpose on the production NPF solver."""
import numpy as np
import pytest
import warp as wp

from working_tests.npf_adjoint import run


@pytest.mark.parametrize("convertible,transient", [(True, False), (True, True), (False, True)])
def test_accepted_step(convertible, transient):
    opts = dict(convertible=convertible, transient=transient)
    base, v = run(gradients=True, restore=True, **opts)
    errors = []
    for size in (1.e-3, 1.e-4):
        plus = run(perturb=size, **opts)
        minus = run(perturb=-size, **opts)
        errors.append(np.linalg.norm(plus-base-size*v))
        relative = np.linalg.norm((plus-minus)/(2.*size)-v)/np.linalg.norm(v)
        print("Directional relative error", relative)
        assert relative < 1.e-5
    assert errors[1] < .03*errors[0]


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
def test_cuda():
    for cpu, cuda in zip(run(gradients=True), run(device="cuda", gradients=True), strict=True):
        np.testing.assert_allclose(cpu, cuda, atol=5.e-8, rtol=1.e-6)


def test_stress_observations_and_barriers():
    _, tangent = run(gradients=True, packages=True)
    eps = 1.e-4
    fd = (run(perturb=eps, packages=True)-run(perturb=-eps, packages=True))/(2.*eps)
    assert np.linalg.norm(tangent-fd) < 1.e-5*np.linalg.norm(fd)
    np.testing.assert_allclose(tangent[-70:], fd[-70:], rtol=2.e-5, atol=1.e-8)

@pytest.mark.parametrize("transient", [False, True])
def test_routed_sfr(transient):
    options = dict(transient=transient, streams=True)
    base, tangent = run(**options, gradients=True)
    errors = []
    for step in (1.e-3, 1.e-4):
        hi = run(**options, perturb=step)
        lo = run(**options, perturb=-step)
        fd = (hi-lo)/(2*step)
        assert np.linalg.norm(tangent-fd) < 1.e-5*np.linalg.norm(fd)
        # Six reaches, including a confluence and a repeated cell.
        assert np.linalg.norm((tangent-fd)[-18:]) < 1.e-5*np.linalg.norm(fd[-18:])
        errors.append(np.linalg.norm((hi-base-step*tangent)[-18:]))
    assert errors[1] < .03*errors[0]
