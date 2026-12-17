# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lifecycle and numerical safeguards for the borrowed NPF step."""

from contextlib import contextmanager

import numpy as np
import pytest
import warp as wp

from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
from working_tests.validate_npf662_confined import make_case, make_gpu_model


@contextmanager
def _solved(layout):
    case = make_case(
        shape=(3, 9, 17),
        spacing=(2.0, 3.0, 1.0),
        variant="masked",
        end_heads=(12.0, 9.0),
        contrast=(-1.0, 1.0),
        source=-0.2,
        seed=561,
        layer_kz=(0.1, 0.2, 3.0),
    )
    with make_gpu_model(case=case, device="cpu") as model:
        opts = {
            "acceptance_mode": "independent",
            "npf_preconditioner": "kcycle",
            "npf_layout": layout,
        }
        _, info = model.solve(**opts)
        assert info["converged"]
        op = NPFLinearization(model)
        try:
            yield model, op, opts, case
        finally:
            op.close()


def test_checkpoint_validity(subtests):
    for layout in ("dense", "packed"):
        with (
            subtests.test("stale_after_same_iteration_count", layout=layout),
            _solved(layout) as solved,
        ):
            _check_stale_after_same_iteration_count(solved)
        with (
            subtests.test("conductivity_change", layout=layout),
            _solved(layout) as solved,
        ):
            _check_conductivity_change(solved)
        with subtests.test("source_revision", layout=layout), _solved(layout) as solved:
            _check_source_revision(solved)
        with (
            subtests.test("cell_type_change", layout=layout),
            _solved(layout) as solved,
        ):
            _check_cell_type_change(solved)


def _check_stale_after_same_iteration_count(solved):
    model, op, opts, case = solved
    state = op.checkpoint()
    old = op.vjp(case.source, fields=["source"])["source"]
    _, info = model.solve(**opts)
    assert info["converged"]
    with pytest.raises(RuntimeError):
        op.vjp(case.source)
    with pytest.raises(RuntimeError):
        op.restore(state)
    op.refresh(conductivity_changed=False)
    op.restore(state)
    np.testing.assert_allclose(op.vjp(case.source, fields=["source"])["source"], old)
    op.close()
    with pytest.raises(RuntimeError):
        op.jvp({"source": case.source})


def _check_conductivity_change(solved):
    model, op, opts, case = solved
    state = op.checkpoint()
    model.update_K_fields(kx_field=1.1 * case.kx, ky_field=case.ky, kz_field=case.kz)
    with pytest.raises(RuntimeError):
        op.jvp({"source": case.source})
    with pytest.raises(RuntimeError):
        op.refresh()
    _, info = model.solve(**opts)
    assert info["converged"]
    with pytest.raises(RuntimeError):
        op.refresh(conductivity_changed=False)
    op.refresh()
    with pytest.raises(RuntimeError):
        op.restore(state)
    assert np.isfinite(op.jvp({"source": case.source})).all()


def _check_source_revision(solved):
    model, op, opts, case = solved
    state = op.checkpoint()
    model.update_rhs(0.9 * case.source)
    with pytest.raises(RuntimeError):
        op.refresh()
    with pytest.raises(RuntimeError):
        op.objective_gradient(case.source, 1.0)
    _, info = model.solve(**opts)
    assert info["converged"]
    op.refresh(conductivity_changed=False)
    # A different source is a valid next period with the original faces.
    op.restore(state)
    assert np.isfinite(op.vjp(case.source, fields=["source"])["source"]).all()


def _check_cell_type_change(solved):
    model, op, opts, case = solved
    state = op.checkpoint()
    types = np.zeros_like(case.source, dtype=np.int32)
    types[0] = 1
    _, info = model.solve(
        **opts, unconfined=True, npf_cell_type=types, top_elevation=5.0
    )
    assert info["converged"]
    op.refresh()
    with pytest.raises(RuntimeError, match="Incompatible"):
        op.restore(state)
    assert np.isfinite(op.jvp({"source": case.source})).all()


def test_rejected_or_unrelated_solve(subtests):
    for layout in ("dense", "packed"):
        with subtests.test("rejected_step", layout=layout), _solved(layout) as solved:
            _check_rejected_step(solved)
        with (
            subtests.test("two_solves_with_equal_counters", layout=layout),
            _solved(layout) as solved,
        ):
            _check_two_solves_with_equal_counters(solved)


def _check_rejected_step(solved):
    model, op, opts, _case = solved
    _, info = model.solve(**opts, max_outer=0)
    assert not info["converged"]
    with pytest.raises(RuntimeError):
        op.refresh()
    with pytest.raises(RuntimeError):
        NPFLinearization(model)


def test_gradient_validation(subtests):
    for layout in ("dense", "packed"):
        with (
            subtests.test("zero_and_nonfinite", layout=layout),
            _solved(layout) as solved,
        ):
            _check_zero_and_nonfinite(solved)
        with (
            subtests.test("masked_device_nan", layout=layout),
            _solved(layout) as solved,
        ):
            _check_masked_device_nan(solved)
        for cutoff in [None, 2.0]:
            with (
                subtests.test("weighted_vjp", layout=layout, cutoff=cutoff),
                _solved(layout) as solved,
            ):
                _check_weighted_vjp(solved, cutoff)
        with (
            subtests.test("bad_derivative_controls", layout=layout),
            _solved(layout) as solved,
        ):
            _check_bad_derivative_controls(solved)


def _check_zero_and_nonfinite(solved):
    _model, op, _opts, case = solved
    r = case.source
    value, g = op.objective_gradient(r, 2.0, fields=["source"])
    assert value == pytest.approx(2 * np.sum(r * r))
    np.testing.assert_allclose(g["source"], op.vjp(4 * r, fields=["source"])["source"])
    value, g = op.objective_gradient(r, 0.0)
    assert value == 0 and all(not x.any() for x in g.values())
    assert not op.jvp({}).any()
    bad = r.copy()
    bad.flat[0] = np.nan
    with pytest.raises(ValueError):
        op.vjp(bad)
    with pytest.raises((ArithmeticError, ValueError)):
        op.vjp(wp.array(bad.ravel(), dtype=wp.float64, device="cpu"))
    with pytest.raises((ValueError, ArithmeticError)):
        op.objective_gradient(bad, 1.0)


def _check_two_solves_with_equal_counters(solved):
    model, op, opts, case = solved
    _, info = model.solve(**opts)
    assert info["converged"]
    second = NPFLinearization(model)
    try:
        assert op.revision == second.revision
        with pytest.raises(RuntimeError, match="Refresh"):
            op.vjp(case.source)
        assert np.isfinite(second.jvp({"source": case.source})).all()
    finally:
        second.close()


def _check_masked_device_nan(solved):
    _, op, _, case = solved
    bad = case.source.copy().ravel()
    bad[np.flatnonzero(~op.free.numpy().astype(bool))[0]] = np.nan
    with pytest.raises((ArithmeticError, ValueError)):
        op.jvp({"source": wp.array(bad, dtype=wp.float64, device="cpu")})
    assert np.isfinite(op.jvp({"source": case.source})).all()


def _check_weighted_vjp(solved, cutoff):
    _, op, _, case = solved
    rng = np.random.default_rng(643)
    r = rng.normal(size=case.source.shape)
    r[:, 0, 1] *= 50
    w = rng.uniform(0.1, 3.0, size=r.shape)
    w[:, -1, :] = 0.0
    for weight in [w, 2.0]:
        z = weight * r
        scale = np.ones_like(r) if cutoff is None else np.hypot(1.0, z / cutoff)
        expected_gradient = op.vjp(weight * z / scale, fields=["source"])["source"]
        expected_cost = np.sum(z * z / (scale + 1.0))
        for device in [False, True]:
            residual = (
                wp.array(r.ravel(), dtype=wp.float64, device="cpu") if device else r
            )
            weights = (
                wp.array(w.ravel(), dtype=wp.float64, device="cpu")
                if device and np.ndim(weight)
                else weight
            )
            loss, grad = op.objective_gradient(
                residual, weights, cutoff=cutoff, fields=["source"], device=device
            )
            g = grad["source"]
            if device:
                g = g.numpy().reshape(r.shape)
            np.testing.assert_allclose(g, expected_gradient, atol=1.0e-10, rtol=1.0e-9)
            assert loss == pytest.approx(expected_cost, rel=1.0e-12)
    for bad in [-1.0, 0.0, np.inf, np.nan]:
        with pytest.raises(ValueError):
            op.objective_gradient(r, w, cutoff=bad)


def _check_bad_derivative_controls(solved):
    model = solved[0]
    for controls in [
        {"max_iterations": 1.1},
        {"restart": False},
        {"rtol": np.inf},
        {"rtol": 0},
    ]:
        with pytest.raises(ValueError):
            NPFLinearization(model, **controls)


def test_robust_loss_numerical_limits():
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import observation_loss

    r = np.array([0.0, 1e-10, 2.0, -2.0, 1e150, -1e150])
    value, grad = observation_loss(r, cutoff=2.0)
    assert np.isfinite(value) and np.isfinite(grad).all()
    np.testing.assert_allclose(grad[-2:], [2.0, -2.0])
    value, _ = observation_loss(r[1:2], cutoff=2.0)
    assert value == pytest.approx(5e-21, abs=1e-30)
    with pytest.raises(ValueError):
        observation_loss([np.nan])
