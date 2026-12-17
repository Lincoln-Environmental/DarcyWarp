"""K-cycle tangent and physical transpose on the production NPF solver."""
import numpy as np
import pytest
import warp as wp

from working_tests.npf_adjoint import run


def test_head_and_stress_gradients(subtests):
    for stretched in [False, True]:
        for convertible, transient in [(True, False), (True, True), (False, True)]:
            with subtests.test(
                "accepted_step",
                stretched=stretched,
                convertible=convertible,
                transient=transient,
            ):
                _check_accepted_step(convertible, transient, stretched)
    with subtests.test("stress_observations_and_barriers"):
        _check_stress_observations_and_barriers()


def _check_accepted_step(convertible, transient, stretched):
    opts = dict(convertible=convertible, transient=transient, stretched=stretched)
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


def _check_stress_observations_and_barriers():
    _, tangent = run(gradients=True, packages=True, restore=True)
    eps = 1.e-4
    fd = (run(perturb=eps, packages=True)-run(perturb=-eps, packages=True))/(2.*eps)
    assert np.linalg.norm(tangent-fd) < 1.e-5*np.linalg.norm(fd)
    np.testing.assert_allclose(tangent[-73:], fd[-73:], rtol=2.e-5, atol=1.e-8)


def test_channel_routing_gradients(subtests):
    for transient, storage, structures, dt in [
        (False, False, False, 0.25),
        (True, False, False, 0.25),
        (False, True, True, 0.25),
        (True, True, False, 0.25),
        (True, True, True, 4.0),
    ]:
        with subtests.test(
            "routed_sfr",
            transient=transient,
            storage=storage,
            structures=structures,
            dt=dt,
        ):
            _check_routed_sfr(transient, storage, structures, dt)
    for tabular in [False, True]:
        with subtests.test("stored_stream_transition", tabular=tabular):
            _check_stored_stream_transition(tabular)
    with subtests.test("shared_cells_multiple_stream_networks"):
        _check_shared_cells_multiple_stream_networks()


def _check_routed_sfr(transient, storage, structures, dt):
    options = dict(transient=transient, streams=True, storage=storage, structures=structures, dt=dt)
    count = 30 if storage else 18
    base, tangent = run(**options, gradients=True, restore=storage)
    errors = []
    for step in (1.e-3, 1.e-4):
        hi = run(**options, perturb=step)
        lo = run(**options, perturb=-step)
        fd = (hi-lo)/(2*step)
        assert np.linalg.norm(tangent-fd) < 1.e-5*np.linalg.norm(fd)
        print("SFR relative error", np.linalg.norm((tangent-fd)[-count:])/np.linalg.norm(fd[-count:]))
        # Six reaches, including a confluence and a repeated cell.
        assert np.linalg.norm((tangent-fd)[-count:]) < 1.e-5*np.linalg.norm(fd[-count:])
        errors.append(np.linalg.norm((hi-base-step*tangent)[-count:]))
    assert errors[1] < .03*errors[0]


def _check_stored_stream_transition(tabular):
    options = dict(transient=False, streams=True, storage=True, structures=True, packages=True, advance=True, dt=4.,
                   tabular=tabular)
    _, tangent = run(**options, gradients=True)
    step = 1.e-4
    fd = (run(**options, perturb=step)-run(**options, perturb=-step))/(2.*step)
    relative = np.linalg.norm(fd-tangent)/np.linalg.norm(fd)
    print("Steady to transient relative error", relative)
    assert relative < 1.e-5
    assert np.linalg.norm((fd-tangent)[-30:]) < 1.e-5*np.linalg.norm(fd[-30:])


def test_dry_history_and_depth_directions(subtests):
    with subtests.test("nonzero_dry_history_direction_rejected"):
        _check_nonzero_dry_history_direction_rejected()
    for storage in [False, True]:
        with subtests.test("dry_and_depleted_reaches", storage=storage):
            _check_dry_and_depleted_reaches(storage)
    for dt, depth_control in [(4.0, "dry_inlet"), (0.25, "wet_inlet")]:
        with subtests.test(
            "dry_storage_depth_direction", dt=dt, depth_control=depth_control
        ):
            _check_dry_storage_depth_direction(dt, depth_control)


def _check_nonzero_dry_history_direction_rejected():
    with pytest.raises(ValueError, match="Cannot perturb dry SFR history at reach 0"):
        run(streams=True, storage=True, dt=4., dry_start=True, gradients=True)


def _check_dry_and_depleted_reaches(storage):
    options = dict(streams=True, structures=True, storage=storage, dry_reaches=True, tabular=False, dt=4.)
    _, tangent = run(**options, gradients=True, restore=True)
    step = 1.e-4
    fd = (run(**options, perturb=step)-run(**options, perturb=-step))/(2.*step)
    n = 30 if storage else 18
    print("Dry reaches relative error", np.linalg.norm((fd-tangent)[-n:])/np.linalg.norm(fd[-n:]))
    assert np.linalg.norm((fd-tangent)[-n:]) < 1.e-5*np.linalg.norm(fd[-n:])
    assert np.linalg.norm(fd-tangent) < 1.e-5*np.linalg.norm(fd)


def _check_dry_storage_depth_direction(dt, depth_control):
    options = dict(streams=True, storage=True, dt=dt, depth_control=depth_control)
    base, tangent = run(**options, gradients=True, restore=True)
    # A dry endpoint can only become wetter. Use extrapolated one-sided
    # full forwards rather than a physically invalid negative depth.
    step = 1.e-4
    half = run(**options, perturb=step/2.)
    full = run(**options, perturb=step)
    fd = (4.*half-full-3.*base)/step
    assert np.linalg.norm(tangent[-30:]) > .01
    print("Dry storage depth relative error", np.linalg.norm((fd-tangent)[-30:])/np.linalg.norm(fd[-30:]))
    assert np.linalg.norm((fd-tangent)[-30:]) < 1.e-5*np.linalg.norm(fd[-30:])


def _check_shared_cells_multiple_stream_networks():
    options = dict(streams=True, structures=True, storage=True, multiple=True, dt=4.)
    _, tangent = run(**options, gradients=True, restore=True)
    step = 1.e-4
    fd = (run(**options, perturb=step)-run(**options, perturb=-step))/(2.*step)
    # Eleven reaches across three packages, nine with endpoint storage.
    count = 11*3+9*2
    error = np.linalg.norm((fd-tangent)[-count:])/np.linalg.norm(fd[-count:])
    print("Multiple network relative error", error)
    assert error < 1.e-5
    assert np.linalg.norm(fd-tangent) < 1.e-5*np.linalg.norm(fd)
