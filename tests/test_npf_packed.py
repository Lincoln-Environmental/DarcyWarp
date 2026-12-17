"""Algebra, physical acceptance and implicit derivatives on reduced NPF rows."""
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
from DARCY_WARP_PACKAGE.solvers.npf662_packed import PackedHierarchy


def _action(level, vector):
    neighbours = vector[level.adj.numpy()]
    return level.diag.numpy()*vector - np.sum(level.weights.numpy()*neighbours, axis=1)


def test_matrix_and_exact_actions(subtests):
    for nz, direction_major in [(1, False), (3, False), (3, True)]:
        with subtests.test(
            "galerkin_and_symmetric_inverse", nz=nz, direction_major=direction_major
        ):
            _check_galerkin_and_symmetric_inverse(nz, direction_major)
    for variant in ["x", "layered", "disconnected"]:
        with subtests.test("analytical", variant=variant):
            _check_analytical(variant)
    with subtests.test("pass_through_link_keeps_exact_action"):
        _check_pass_through_link_keeps_exact_action()


def _check_galerkin_and_symmetric_inverse(nz, direction_major):
    # Odd extents, holes, two separate components, anisotropy, CHD rows.
    shape = (nz, 19, 27)
    grid = np.arange(np.prod(shape)).reshape(shape)
    active = grid % 17 != 7
    active[:, :, 12] = False
    fixed = active & (grid % 19 == 0)
    rows = np.flatnonzero(active & ~fixed)
    rng = np.random.default_rng(548)
    c = rng.uniform(.1, 5., (grid.size, 3))
    anchor = rng.uniform(.1, 1., grid.size)
    left = np.full_like(c, -1, dtype=np.int32)
    right = left.copy()
    for axis in range(3):
        neighbours = np.moveaxis(grid, 2-axis, 0)
        a, b = neighbours[:-1], neighbours[1:]
        both = active.ravel()[a] & active.ravel()[b]
        right[a[both], axis] = b[both]
        left[b[both], axis] = a[both]
    w = SimpleNamespace(active_snapshot=active, fixed_snapshot=fixed, shape=shape, device="cpu",
                        c0=wp.array(c, device="cpu"), left=wp.array(left, device="cpu"),
                        right=wp.array(right, device="cpu"), previous_operator_tangent=wp.array(anchor, device="cpu"))
    mg = PackedHierarchy(w, NPF662KCycleControls(), direction_major=direction_major)
    assert mg.invalid_count == 0
    assert len(mg.levels) >= 3
    u = rng.normal(size=rows.size)
    v = rng.normal(size=rows.size)
    full = np.zeros(grid.size)
    full[rows] = u
    expected = anchor*full
    i, axis = np.nonzero(right >= 0)
    j = right[i, axis]
    flux = (full[i] - full[j])*c[i, axis]
    np.add.at(expected, i, flux)
    np.add.at(expected, j, -flux)
    fine = mg.levels[0]
    np.testing.assert_allclose(_action(fine, u), expected[rows], atol=1.e-13)
    for child, parent in zip(mg.levels[:-1], mg.levels[1:], strict=True):
        ids = child.parent.numpy()
        p = rng.normal(size=parent.n)
        restricted = np.bincount(ids, weights=_action(child, p[ids]))
        np.testing.assert_allclose(restricted, _action(parent, p), atol=1.e-13)
    fine.b.assign(u)
    mg._cycle(0)
    mu = fine.x.numpy().copy()
    fine.b.assign(v)
    mg._cycle(0)
    mv = fine.x.numpy().copy()
    assert u @ mu > 0. and v @ mv > 0.
    np.testing.assert_allclose(u @ mv, v @ mu, rtol=1.e-12, atol=1.e-13)
    mg.close()


def _case(variant, nz=3, ny=9, nx=17):
    from working_tests.validate_npf662_confined import make_case
    return make_case(shape=(nz, ny, nx), spacing=(2., 3., 1.), variant=variant,
                     end_heads=(12., 9.), contrast=(-1., 1.), source=-.2,
                     seed=561, layer_kz=(.1, .2, 3.))


def _solve(case, **kwargs):
    from working_tests.validate_npf662_confined import make_gpu_model
    with make_gpu_model(case=case, device="cpu") as model:
        return model.solve(acceptance_mode="independent", npf_preconditioner="kcycle",
                           npf_final_relative_tolerance=1.e-11, **kwargs)


def _check_analytical(variant):
    case = _case(variant)
    h, info = _solve(case, npf_layout="packed")
    assert info["converged"] and info["independent_acceptance"]["independent_accepted"]
    assert info["krylov_method"] == "PCG" and info["npf_layout"] == "packed"
    assert all(row["true_residual"] <= row["target"] for row in info["linear_history"])
    mask = case.active != 0
    np.testing.assert_allclose(h[mask], case.values[mask], atol=1.e-8, rtol=0.)


def test_native_flux_and_transient_history(subtests, pinned_mf6, tmp_path_factory):
    with subtests.test("mf6_conductivity_and_flux"):
        _check_mf6_conductivity_and_flux(pinned_mf6, tmp_path_factory.mktemp("model"))
    with subtests.test("transient_mf6_mixed"):
        _check_transient_mf6_mixed(pinned_mf6, tmp_path_factory.mktemp("model"))


def _check_mf6_conductivity_and_flux(pinned_mf6, tmp_path):
    from DARCY_WARP_PACKAGE.validation.npf662_mf6 import run_reference_mf6
    from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Reference
    case = _case("masked")
    native, result, fields = run_reference_mf6(case=case, directory=tmp_path/"mf6", executable=pinned_mf6)
    h, info = _solve(case, npf_layout="packed")
    reference = NPF662Reference(case=case)
    check, physical = reference.evaluate(head=h)
    assert result["independent_conservation"] and info["converged"] and check["independent_accepted"]
    error = np.max(np.abs(h[reference.free] - native[reference.free]))
    flux_error = np.max(np.abs(physical["flux"]-fields["flux_native"]))
    print("MF6 maximum errors", error, flux_error)
    assert error < 1.e-7 and flux_error < 1.e-7


def test_derivatives_and_history(subtests):
    for convertible, transient, route in [
        (False, True, False),
        (True, True, False),
        (True, False, True),
    ]:
        with subtests.test(
            "derivatives", convertible=convertible, transient=transient, route=route
        ):
            _check_derivatives(convertible, transient, route)
    with subtests.test("history_refresh_and_rebinding"):
        _check_history_refresh_and_rebinding()


def _check_derivatives(convertible, transient, route):
    from working_tests.npf_adjoint import run
    options = dict(convertible=convertible, transient=transient, packages=convertible,
                   streams=route, structures=route, storage=route, advance=route, dt=4. if route else .25)
    # run checks the full joint dot product including direct flux and CHD terms.
    reference, expected = run(gradients=True, **options)
    base, v = run(layout="packed", gradients=True, restore=not route, **options)
    np.testing.assert_allclose(base, reference, atol=1.e-8, rtol=1.e-8)
    np.testing.assert_allclose(v, expected, atol=1.e-8, rtol=1.e-8)
    step = 1.e-4
    fd = (run(layout="packed", perturb=step, **options)
          - run(layout="packed", perturb=-step, **options))/(2.*step)
    error = np.linalg.norm(v-fd)/np.linalg.norm(fd)
    print("Directional relative error", error)
    assert error < 1.e-5


def _check_history_refresh_and_rebinding():
    from working_tests.validate_npf662_confined import make_gpu_model
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
    case = _case("masked")
    with make_gpu_model(case=case, device="cpu") as model:
        opts = dict(npf_layout="packed", acceptance_mode="independent", npf_preconditioner="kcycle")
        steady, info = model.solve(**opts)
        assert info["converged"]
        op = NPFLinearization(model)
        previous = op.checkpoint()
        response = op.jvp(dict(source=case.source))
        h, history = model.solve_transient_npf(dt=[.2, 2., .5], head_prev=steady,
            ss=.001, sy=0., source_factors=[.5, 2., 1.], **opts)
        for step in history["periods"]:
            assert step["converged"] and step["npf_layout"] == "packed"
            assert step["multigrid"]["hierarchy_reused"]
        op.refresh(conductivity_changed=False)
        op.restore(previous)
        np.testing.assert_allclose(response, op.jvp(dict(source=case.source)), atol=1.e-9, rtol=1.e-9)
        op.close()
        model.update_K_fields(kx_field=case.kx*1.2, ky_field=case.ky, kz_field=case.kz*.9)
        new, info = model.solve(**opts)
        assert info["multigrid"]["hierarchy_reused"] and info["converged"]
        dense, check = model.solve(npf_preconditioner="kcycle", acceptance_mode="independent")
        assert check["converged"] and check["npf_layout"] == "dense"
        np.testing.assert_allclose(new, dense, atol=1.e-7, rtol=0.)
    with make_gpu_model(case=case, device="cpu") as model:
        baseline, history = model.solve_transient_npf(dt=[.2, 2., .5], head_prev=steady,
            ss=.001, sy=0., source_factors=[.5, 2., 1.], acceptance_mode="independent")
        assert history["converged"]
        np.testing.assert_allclose(h, baseline, atol=1.e-7, rtol=0.)


def _check_pass_through_link_keeps_exact_action():
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
    shape = (3, 1, 2)
    active = np.ones(shape, dtype=bool)
    active[1] = False
    fixed = np.zeros_like(active)
    fixed[:, :, 0] = active[:, :, 0]
    head = np.broadcast_to(np.array([4., 3., 2.])[:, None, None], shape).copy()
    initial = head.copy()
    initial[0, 0, 1] = 3.7
    k = np.ones(shape)
    z = np.broadcast_to(np.arange(3., -1., -1.)[:, None, None], (4, 1, 2)).copy()
    with WarpDarcySolver3D(nx=2, ny=1, nz=3, dx=1., dy=1., device="cpu",
                           formulation="mf6_6_6_2_npf", implementation="fast", solver="kcycle") as model:
        model.build_from_layers(z_interfaces=z, kx_field=k, ky_field=k, kz_field=k, active=active,
                                pass_through=~active, bc_mask=fixed, bc_values=head, initial_head=initial)
        h, info = model.solve(npf_layout="packed", acceptance_mode="independent")
        dense, baseline = model.solve(acceptance_mode="independent")
        assert info["converged"] and baseline["converged"]
        assert info["npf_layout"] == "packed" and info["krylov_method"] == "FGMRES"
        np.testing.assert_allclose(h, dense, atol=1.e-10)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("graphs", [True, False])
def test_packed_cuda(graphs):
    from working_tests.validate_npf662_confined import make_gpu_model
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
    case = _case("masked")
    results = []
    for device in ("cpu", "cuda:0"):
        with make_gpu_model(case=case, device=device) as model:
            h, info = model.solve(npf_layout="packed", npf_krylov_method="fgmres",
                npf_kcycle_controls=NPF662KCycleControls(use_cuda_graph=graphs),
                acceptance_mode="independent")
            assert info["npf_layout"] == "packed" and info["converged"]
            if device != "cpu" and wp.is_conditional_graph_supported():
                assert bool(info["fgmres_graph_solves"]) == graphs
            op = NPFLinearization(model)
            results.append((h, op.jvp(dict(source=case.source)), op.vjp(case.source, fields=["source"])["source"]))
            op.close()
    for cpu, gpu in zip(*results, strict=True):
        np.testing.assert_allclose(cpu, gpu, atol=5.e-8, rtol=1.e-6)


def test_dry_and_isolated_equations(subtests):
    for initial in [-0.2, 1e-08]:
        with subtests.test("dry_source_safeguards", initial=initial):
            _check_dry_source_safeguards(initial)
    with subtests.test("isolated_equation_and_layout_selection"):
        _check_isolated_equation_and_layout_selection()


def _check_dry_source_safeguards(initial):
    from DARCY_WARP_PACKAGE.validation.npf662_benchmark_cases import make_layered_dry_source
    case = make_layered_dry_source(initial=initial)
    for layout in ("dense", "packed"):
        head, info = _solve(case, unconfined=True, npf_layout=layout)
        assert info["converged"] and info["independent_acceptance"]["local_balance_valid"]
        # The linear branch of the smoothed upstream fraction is
        # (h-eps)/(2*(1-eps)). Solve (8/3)*fraction*h = 1 exactly.
        eps = 1.e-6
        expected = .5*(eps + np.sqrt(eps**2 + 3.*(1.-eps)))
        np.testing.assert_allclose(head[0, 0, 0], expected, atol=1.e-9, rtol=0.)
        if initial < 0.:
            attempts = info["outer_history"][0]["attempts"]
            assert any(item.get("zero_rows") for item in attempts)


def _check_isolated_equation_and_layout_selection():
    from working_tests.validate_npf662_confined import make_gpu_model
    case = _case("disconnected", nz=1, ny=65, nx=80)
    with make_gpu_model(case=case, device="cpu") as model:
        _, info = model.solve(npf_layout="auto", npf_preconditioner="kcycle")
        assert info["npf_layout"] == "packed" and info["converged"]
        _, info = model.solve(npf_layout="packed", npf_kcycle_controls=NPF662KCycleControls(
            cached_line_factors=True, preconditioner_precision="float32"))
        assert info["npf_layout"] == "dense" and "mixed precision" in info["layout_reason"]
        with pytest.raises(ValueError, match="npf_layout"):
            model.solve(npf_layout="invalid")
    case = _case("x", nz=1, ny=3, nx=5)
    case.active[:, :, [1, 3]] = 0
    case.source[0, 1, 2] = .1
    with pytest.raises(ValueError, match="Ungrounded"):
        _solve(case, npf_layout="packed")


def _check_transient_mf6_mixed(pinned_mf6, tmp_path):
    from dataclasses import replace
    from DARCY_WARP_PACKAGE.validation.npf662_transient_mf6 import run_transient_mf6
    from working_tests.validate_npf662_confined import make_gpu_model
    base = _case("masked")
    types = np.zeros_like(base.active)
    types[0] = 1
    case = replace(base, cell_type=types, top=9.6, initial=base.values.copy())
    schedule = [.8, 1.2, .6]
    arrays, result = run_transient_mf6(case=case, directory=tmp_path/"mf6", executable=pinned_mf6,
        source_factors=schedule, dt=.25, ss=.001, sy=.16, executable_sha256=None,
        head_tolerance=1.e-11, residual_tolerance=1.e-10)
    assert result["passed"]
    with make_gpu_model(case=case, device="cpu") as model:
        h, history = model.solve_transient_npf(dt=.25, head_prev=case.initial, ss=.001, sy=.16,
            source_factors=schedule, npf_layout="packed", top_elevation=case.top,
            npf_cell_type=types, unconfined=True, acceptance_mode="independent",
            npf_final_relative_tolerance=1.e-10)
        assert history["converged"] and len(history["periods"]) == len(schedule)
        assert all(step["npf_layout"] == "packed" for step in history["periods"])
        mask = case.active != 0
        error = np.max(np.abs(h[:, mask]-arrays["heads"][:, mask]))
        print("Transient MF6 maximum head error", error)
        assert error < 1.e-7
