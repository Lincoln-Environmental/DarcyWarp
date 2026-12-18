# SPDX-License-Identifier: AGPL-3.0-or-later
"""Physical checks on the public 2D Picard solver, independent of saved heads."""
import numpy as np
import pytest

from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE.physics.budgets_2d import evaluate_picard_transient_balance
from DARCY_WARP_PACKAGE.solvers.acceptance import GroundwaterConvergenceError


def strip(transpose=False, width=3, length=1001):
    shape = (length, width) if transpose else (width, length)
    active = np.ones(shape, dtype=np.int32)
    fixed = np.zeros_like(active)
    (fixed.T if transpose else fixed)[:, [0, -1]] = 1
    initial = np.full(shape, 100.)
    model = create_solver(dim=2, nx=shape[1], ny=shape[0], dx=10., device="cpu", solver="kcycle")
    model.build_from_fields(T_field=initial * 1e3, R_field=1e-5, active=active,
                            bc_mask=fixed, bc_values=initial)
    opts = dict(formulation="unconfined", K_field=initial * 10., initial_head=initial,
                zbot_field=initial * 0., ztop_field=initial + 20., hclose=1e-4)
    return model, opts


@pytest.mark.parametrize("transpose,width", [(False, 3), (True, 3), (False, 1)])
def test_strip_boundary_flux(transpose, width):
    with_model, opts = strip(transpose, width)
    with with_model as model:
        h, info = model.solve(**opts, unconfined_startup_mode="confined_pre_solve",
                              inner_implementation="fast")
    assert info["converged"] and info["band_solves"] >= 1
    assert info["physical_period_balance"]["accepted"]
    if transpose:
        h = h.T
    # Harmonic face law and the analytic cumulative source towards each end.
    edge = h[:, [1, -2]]
    q = 2.e3 * edge * 100. / (edge + 100.) * (edge - 100.)
    np.testing.assert_allclose(q, .4995, rtol=1.e-6)
    np.testing.assert_allclose(h[:, 500], 100.0012499922, atol=1.e-8, rtol=0.)


def test_single_cell_general_head():
    a = np.ones((1, 1))
    with create_solver(dim=2, nx=1, ny=1, dx=1., device="cpu", solver="kcycle",
                       use_ghb=True) as model:
        model.build_from_fields(T_field=5. * a, R_field=0., active=a, bc_mask=0. * a,
                                bc_values=a, gh_mask=a, gh_head=5. * a, gh_width=a,
                                aq_thickness=10. * a)
        head, info = model.solve(formulation="unconfined", K_field=a, initial_head=4. * a,
                                 zbot_field=0. * a, ztop_field=10. * a,
                                 hclose=1.e-10, max_outer_iterations=60)
    assert info["converged"] and info["physical_period_balance"]["accepted"]
    np.testing.assert_allclose(head, 5., atol=1.e-8, rtol=0.)


def test_head_change_cannot_bypass_budget():
    with_model, opts = strip(width=8, length=51)
    with with_model as model:
        opts.update(max_outer_iterations=1, max_head_change_per_outer_iteration=1.e-10,
                    accept_on_head_change_only=True)
        _, info = model.solve(**opts)
        assert info["final_max_abs_head_change"] < opts["hclose"]
        assert not info["converged"] and not info["physical_period_balance"]["accepted"]
        with pytest.raises(GroundwaterConvergenceError):
            model.solve(**opts, return_info=False)


def test_cancelling_errors_and_head_markers():
    active = np.ones((3, 7), dtype=np.int32)
    heads = active * 100.
    fixed = active.copy()
    fixed[1, 1:3] = fixed[1, 4:6] = 0
    with create_solver(dim=2, nx=7, ny=3, dx=1., device="cpu", solver="kcycle") as m:
        for pair, separated in [((1, 5), True), ((1, 2), False)]:
            q = np.zeros_like(heads)
            q[1, pair[0]], q[1, pair[1]] = .1, -.1
            m.build_from_fields(T_field=heads, R_field=q, active=active, bc_mask=fixed, bc_values=heads)
            b = evaluate_picard_transient_balance(model=m, head=heads, previous=None,
                conductivity=active, bottom=heads * 0., top=None, min_sat=.1, dt=None,
                sy=0., ss=0., storage_coeff=None, head_tolerance=1., local_head_tolerance=0.,
                relative_tolerance=1.e-6, absolute_tolerance=1.e-8, require_datum=True)
            assert b["in_minus_out"] == 0. and not b["accepted"]
            assert not b["local_balance_accepted"]
            assert b["component_balance_accepted"] is not separated
        heads[1, 1] = 1.e30
        with pytest.raises(ValueError, match="marker"):
            m.solve(formulation="unconfined", initial_head=heads, K_field=active, zbot_field=heads * 0.)


@pytest.mark.parametrize("fast,faces", [(False, False), (True, False), (True, True)])
def test_storage_contacts(fast, faces):
    a = np.ones((8, 8))
    controls = dict(use_device_transient_fast_path=fast, transient_face_operator_enabled=faces,
                    max_outer_iterations=20)
    with create_solver(dim=2, nx=8, ny=8, dx=1., device="cpu", solver="kcycle") as model:
        def advance(start, rate):
            return model.solve_transient_2d_unconfined(initial_head=a * start,
                recharge_rates=[rate], k_field=a, zbot_field=a * 0., ztop_field=a * 10.,
                sy=.2, ss=0., dt=1., solve_controls=controls)
        for start, rate in [(10., -.1), (0., .1)]:
            h, _ = advance(start, rate)
            np.testing.assert_allclose(h, start + rate / .2, atol=1.e-4)
        controls["max_outer_iterations"] = 2
        with pytest.raises(RuntimeError, match="period"):
            advance(0., 0.)


def test_storage_retains_small_head_change_near_top():
    from DARCY_WARP_PACKAGE.physics.storage_2d import exact_unconfined_storage_terms
    old = np.array([99999.9, 100001.])
    new = np.nextafter(old, np.inf)
    _, _, ss = exact_unconfined_storage_terms(head_new=new, head_old=old,
        bottom=old * 0., top=np.full(2, 100000.), specific_yield=.2, specific_storage=1.e-4, dt=2.)
    np.testing.assert_allclose(ss / (new - old), [4.999995, 5.], rtol=2.e-15)


def test_yield_retains_small_head_change_above_deep_bottom():
    from DARCY_WARP_PACKAGE.physics.storage_2d import (
        exact_unconfined_storage_terms, secant_specific_yield_coeff,
    )
    old = np.zeros(3)
    new = np.array([1.000003e-9, -1.002e-9, 2.e-9])
    top = np.array([1., 1., 1.e-9])
    fields = dict(bottom=old - 1.e5, top=top, specific_yield=.2)
    _, sy, _ = exact_unconfined_storage_terms(head_new=new, head_old=old, **fields,
                                               specific_storage=0., dt=2.)
    coefficient = secant_specific_yield_coeff(head_ref=new, head_old=old, **fields)
    np.testing.assert_allclose(sy, .1 * np.minimum(new, top), rtol=2.e-15, atol=0.)
    np.testing.assert_allclose(coefficient, [.2, .2, .1], rtol=2.e-15, atol=0.)


def test_nonlinear_storage_and_picard_secants_use_the_same_path():
    from DARCY_WARP_PACKAGE.nonlinear.context import from_arrays
    from DARCY_WARP_PACKAGE.nonlinear.operator import NonlinearOperator2D
    from DARCY_WARP_PACKAGE.nonlinear.reference import frozen_picard_operator_host

    one = np.ones((1, 1))
    # Each row gives the exact clipped head change and integral of thickness.
    for bottom, old, new, rate, step, integral in [
        (-1.e5, 0., 1.e-9, 0., 1.e-9, 1.e-9 * (1.e5 + .5e-9)),
        (0., -1., 5., 0., 5., 12.5),
        (0., 11., 5., 0., -5., -47.5),
        (0., 10., 10., -.1, 0., 0.),
        (0., 0., 0., .1, 0., 0.),
    ]:
        ctx = from_arrays(nx=1, ny=1, dx=2., K=one, zbot=bottom * one, ztop=10. * one,
                          active=one, dirichlet_mask=0. * one, dirichlet_values=0. * one,
                          R_field=rate * one, head_prev=old * one, dt=2., sy=.2,
                          ss=1.e-4, transient=True, device="cpu")
        h = new * one
        with NonlinearOperator2D(ctx) as op:
            flux = op.exact_storage_terms(h)
            np.testing.assert_allclose(flux.sy, .4 * step, rtol=2.e-15, atol=0.)
            np.testing.assert_allclose(flux.ss, 2.e-4 * integral, rtol=2.e-15, atol=0.)
            np.testing.assert_allclose(op.residual(h).numpy(), flux.total - rate * 4.,
                                       rtol=2.e-15, atol=0.)
            slope = (0.2 if bottom < new < 10. else 0.) + 1.e-4 * (min(max(new, bottom), 10.) - bottom)
            np.testing.assert_allclose(op.jacobian_vector(h, one).numpy(), 2. * slope,
                                       rtol=2.e-15, atol=0.)
            frozen = op.frozen_picard_operator(h)
            expected = frozen_picard_operator_host(h, ctx)
            for name in ("storage_diag", "sy_coeff", "ss_coeff"):
                np.testing.assert_allclose(getattr(frozen, name), expected[name],
                                           rtol=2.e-15, atol=0.)
            if old == new:
                np.testing.assert_allclose(frozen.sy_coeff, .2)
            else:
                np.testing.assert_allclose(frozen.storage_diag * (new - old), flux.total,
                                           rtol=2.e-15, atol=0.)


def test_device_diagonal_skips_host_build_and_can_switch_back(monkeypatch):
    from DARCY_WARP_PACKAGE import warped_darcy as wd
    original = wd.build_diag_preconditioner
    shape = (15, 17)
    active = np.ones(shape, dtype=np.int32)
    fixed = np.zeros_like(active)
    fixed[:, 0] = 1
    t = np.arange(active.size, dtype=float).reshape(shape) + 1.
    calls = []

    def count(**kwargs):
        calls.append(kwargs["T_field"].shape)
        return original(**kwargs)

    monkeypatch.setattr(wd, "build_diag_preconditioner", count)
    monkeypatch.setenv("DARCY_VALIDATE_DEVICE_M_INV", "0")
    with create_solver(dim=2, nx=17, ny=15, dx=2., device="cpu", solver="kcycle",
                       diag_preconditioner_backend="device") as model:
        model.build_from_fields(T_field=t, R_field=0., active=active, bc_mask=fixed, bc_values=t)
        assert shape not in calls
        np.testing.assert_allclose(model.M_inv_wp.numpy(),
                                   original(T_field=t, active=active, bc_mask=fixed))
        model.diag_preconditioner_backend = "host"
        model.update_T_in_place(2. * t)
        assert shape in calls
        np.testing.assert_allclose(model.M_inv_wp.numpy(),
                                   original(T_field=2. * t, active=active, bc_mask=fixed))
