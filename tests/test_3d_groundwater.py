"""Independent hydraulic checks through the public Cartesian and NPF solvers."""

from copy import copy
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import WarpDarcySolver3D
from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
from DARCY_WARP_PACKAGE.validation.npf662_reference import (
    NPF662Case, load_npf662_case, save_npf662_case,
)


NPF = "mf6_6_6_2_npf"
CELL = (0, 0, 0)


def groundwater_model(device, shape=(1, 1, 1), *, spacing=(1., 1., 1.),
                      formulation=NPF, interfaces=None, **fields):
    """Construct a public model; coordinates use (z, y, x), spacing (x, y, z)."""
    nz, ny, nx = shape
    dx, dy, dz = spacing
    model = WarpDarcySolver3D(nx=nx, ny=ny, nz=nz, dx=dx, dy=dy, dz=dz,
        device=device, implementation="fast", solver="kcycle", formulation=formulation)
    inputs = dict(kx_field=np.ones(shape), ky_field=np.ones(shape), kz_field=np.ones(shape),
        bc_mask=np.zeros(shape, dtype=np.int32), active=np.ones(shape, dtype=np.int32),
        bc_values=np.zeros(shape), initial_head=np.zeros(shape))
    inputs.update(fields)
    if interfaces is None:
        model.build_from_K_fields(**inputs)
    else:
        model.build_from_layers(z_interfaces=interfaces, **inputs)
    return model


def test_dbd_history_advances_only_on_accepted_corrections(solver_device):
    """Only a repeated sign reversal triggers recovery within a hydraulic branch."""
    import warp as wp

    from DARCY_WARP_PACKAGE.solvers.npf662_relaxation import DeltaBarDelta

    def floating(*, values):
        return wp.array(data=values, dtype=wp.float64, device=solver_device)

    workspace = SimpleNamespace(device=solver_device, n=4, has_head_dependent_boundary=True,
        free=wp.array(data=[1, 1, 1, 0], dtype=wp.int32, device=solver_device),
        types=wp.array(data=[0, 1, 0, 0], dtype=wp.int32, device=solver_device),
        bottom=floating(values=[0., 0., 0., 0.]), thickness=floating(values=[5., 5., 5., 5.]),
        head=floating(values=[2., 1., 2., 2.]), trial=floating(values=[3., 2., 3., 3.]),
        boundary_tangent=floating(values=[0., 0., 0., 0.]),
        trial_boundary_tangent=floating(values=[0., 0., 0., 0.]),
        delta=floating(values=[1., 1., 1., 1.]))
    dbd = DeltaBarDelta(workspace=workspace, threshold=1.e-7, decrease=.7, increase=.05, floor=.15)
    dbd.commit(workspace=workspace)
    wp.copy(dest=workspace.head, src=workspace.trial)
    workspace.trial.assign(np.array([2.5, 1., 2.5, 2.5]))
    dbd.commit(workspace=workspace)
    wp.copy(dest=workspace.head, src=workspace.trial)
    assert dbd.apply(workspace=workspace)
    np.testing.assert_allclose(workspace.delta.numpy(), [.7, .7, .7, 1.])
    np.testing.assert_allclose(dbd.factor.numpy(), np.ones(4))
    np.testing.assert_allclose(dbd.previous.numpy(), [-.5, -1., -.5, 0.])

    workspace.trial.assign(np.array([3., 0., 3., 3.]))
    workspace.trial_boundary_tangent.assign(np.array([0., 0., 2., 0.]))
    dbd.commit(workspace=workspace)
    np.testing.assert_allclose(dbd.factor.numpy(), [.7, 1., 1., 1.])
    np.testing.assert_allclose(dbd.previous.numpy(), [.5, 0., 0., 0.])
    np.testing.assert_array_equal(dbd.reversing.numpy(), [1, 0, 0, 0])
    for unused in range(8):
        wp.copy(dest=workspace.head, src=workspace.trial)
        more = workspace.head.numpy().copy()
        more[0] += .5
        workspace.trial.assign(more)
        dbd.commit(workspace=workspace)
    np.testing.assert_allclose(dbd.factor.numpy(), np.ones(4))
    dbd.reset()
    np.testing.assert_allclose(dbd.previous.numpy(), np.zeros(4))


@pytest.mark.parametrize('cuda_failure', [None, 'estimate', 'allocation', 'unavailable'])
def test_npf_sparse_recovery_uses_solve_device(*, solver_device, monkeypatch, cuda_failure):
    """Force checked recovery and verify its backend and physical endpoint.

    :param solver_device: Warp CPU or CUDA device.
    :param monkeypatch: Pytest fixture for failure injection.
    :param cuda_failure: Optional forced failure of the CUDA sparse factorization.
    :return: None.
    """
    import warp as wp

    from DARCY_WARP_PACKAGE.solvers import npf662_newton, npf662_sparse_cuda
    from DARCY_WARP_PACKAGE.validation import npf662_reference

    search = npf662_newton.search_direction

    def reject_krylov(*, workspace, current, **options):
        if workspace.sparse_recovery_solves == 0:
            return dict(accepted=False, alpha=0., raw_max=0., mode='rejected',
                        metrics=current, trials=[])
        return search(workspace=workspace, current=current, **options)

    def forbid_cpu_factor(*args, **kwargs):
        pytest.fail('CUDA sparse recovery invoked a CPU sparse solver')

    on_cuda = wp.get_device(ident=solver_device).is_cuda
    if cuda_failure is not None and not on_cuda:
        pytest.skip('CUDA sparse fallback requires a GPU')
    warning = nullcontext()
    if on_cuda:
        if cuda_failure != 'unavailable':
            sparse_api = pytest.importorskip('nvmath.sparse.advanced')
        if cuda_failure is None:
            monkeypatch.setattr(npf662_reference, 'splu', forbid_cpu_factor)
            monkeypatch.setattr(npf662_reference, 'spsolve', forbid_cpu_factor)
        else:
            warning = pytest.warns(RuntimeWarning, match='Retrying the sparse correction on the CPU')
            if cuda_failure == 'estimate':
                factorize = npf662_sparse_cuda.factor_cuda_correction

                def no_free_memory(*, device, matrix, rhs):
                    limited_device = SimpleNamespace(ordinal=device.ordinal, free_memory=0)
                    return factorize(device=limited_device, matrix=matrix, rhs=rhs)

                monkeypatch.setattr(npf662_sparse_cuda, 'factor_cuda_correction', no_free_memory)
            elif cuda_failure == 'allocation':
                from cuda.core import CUDAOutOfMemoryError

                def allocation_failed(*args, **kwargs):
                    raise CUDAOutOfMemoryError('simulated device allocation failure')

                monkeypatch.setattr(sparse_api.DirectSolver, 'factorize', allocation_failed)
            else:
                def missing_factorizer(*args, **kwargs):
                    raise npf662_sparse_cuda.CudaSparseUnavailableError('optional cuDSS dependency unavailable')

                monkeypatch.setattr(npf662_sparse_cuda, 'factor_cuda_correction', missing_factorizer)
    monkeypatch.setattr(npf662_newton, 'search_direction', reject_krylov)
    shape = (1, 1, 4)
    with groundwater_model(device=solver_device, shape=shape,
            interfaces=np.array([np.full((1, 4), 10.), np.zeros((1, 4))]),
            initial_head=np.full(shape, 11.5), bc_mask=np.array([[[1, 0, 0, 1]]]),
            bc_values=np.array([[[13., 0., 0., 10.]]])) as model:
        model._mf6_backtracking = (4, 1.05, 0.1, 1e-8)
        with warning:
            head, info = model.solve(unconfined=True, npf_krylov_method='fgmres', max_outer=4, max_cycles=16,
                npf_newton_controls=npf662_newton.NPF662NewtonControls(steady_initial_shift=0.1))
    attempts = [attempt for outer in info['outer_history'] for attempt in outer['attempts']
                if attempt['direction'] == 'checked_sparse_newton']
    assert info['converged'], (info['stop_reason'], attempts)
    np.testing.assert_allclose(head, [[[13., 12., 11., 10.]]], atol=1e-12, rtol=0.)
    assert len(attempts) == 1
    assert attempts[0]['linear_accepted']
    assert attempts[0]['linear_backend'] == ('cudss' if on_cuda and cuda_failure is None else 'scipy_superlu')
    assert info['sparse_recovery_backends'] == {attempts[0]['linear_backend']: 1}
    assert info['sparse_recovery_seconds'] > 0.
    if cuda_failure is not None:
        reason = {'estimate': '0 bytes free on the GPU', 'allocation': 'CUDA ran out of memory',
                  'unavailable': 'optional cuDSS dependency unavailable'}[cuda_failure]
        assert reason in attempts[0]['linear_fallback_reason']


def test_intercell_conductance(subtests, solver_device):
    for axis in [0, 1, 2]:
        with subtests.test("directional_series_faces_and_flux", axis=axis):
            _check_directional_series_faces_and_flux(solver_device, axis)
    with subtests.test("layered_vertical_resistance_uses_both_half_thicknesses"):
        _check_layered_vertical_resistance_uses_both_half_thicknesses(solver_device)
    with subtests.test("confined_faces_survive_formulation_changes"):
        _check_confined_faces_survive_formulation_changes(solver_device)


def _check_directional_series_faces_and_flux(solver_device, axis):
    shape = [1, 1, 1]
    shape[axis] = 3
    shape = tuple(shape)
    fixed = np.array([1, 0, 1]).reshape(shape)
    boundary_head = np.array([12., 0., 3.]).reshape(shape)
    fields = dict(kx_field=np.full(shape, 20.), ky_field=np.full(shape, 30.), kz_field=np.full(shape, 40.))
    field_name = ("kz_field", "ky_field", "kx_field")[axis]
    fields[field_name] = np.array([1., 4., 16.]).reshape(shape)
    spacing = (2., 3., 5.)
    distance = spacing[2-axis]
    area = np.prod(spacing)/distance
    r_left = 0.5*distance*(1./1. + 1./4.)/area
    r_right = 0.5*distance*(1./4. + 1./16.)/area
    flow = 9./(r_left + r_right)
    with groundwater_model(solver_device, shape, spacing=spacing, formulation="legacy",
            bc_mask=fixed, bc_values=boundary_head, **fields) as model:
        h, info = model.solve(linear_acceleration="fgmres")
        assert info["converged"]
        np.testing.assert_allclose(h.ravel(), [12., 12.-flow*r_left, 3.], rtol=0., atol=1e-8)
        assert info["budget"]["chd_inflow"] == pytest.approx(flow, rel=1e-8)
        assert info["budget"]["chd_outflow"] == pytest.approx(flow, rel=1e-8)


def _check_layered_vertical_resistance_uses_both_half_thicknesses(solver_device):
    shape = (3, 1, 1)
    interfaces = np.array([12., 10., 7., 1.]).reshape(4, 1, 1)
    kz = np.array([1., 3., 2.]).reshape(shape)
    with groundwater_model(solver_device, shape, spacing=(2., 4., 9.), interfaces=interfaces,
            kz_field=kz, bc_mask=np.array([1, 0, 1]).reshape(shape),
            bc_values=np.array([12., 0., 3.]).reshape(shape)) as model:
        head, info = model.solve()
        resistance_upper = (1./1. + 1.5/3.)/8.
        resistance_lower = (1.5/3. + 3./2.)/8.
        flow = 9./(resistance_upper + resistance_lower)
        assert info["converged"]
        assert head[1, 0, 0] == pytest.approx(12. - flow*resistance_upper, abs=1e-8)
        assert info["chd_budget"]["chd_outflow"] == pytest.approx(flow, rel=1e-8)


def test_well_and_recharge_rates(subtests, solver_device):
    with subtests.test("surface_recharge_uses_highest_eligible_column_and_area_once"):
        _check_surface_recharge_uses_highest_eligible_column_and_area_once(
            solver_device
        )
    with subtests.test("well_replacement_preserves_raw_rates_on_nonunit_cells"):
        _check_well_replacement_preserves_raw_rates_on_nonunit_cells(solver_device)
    with subtests.test(
        "opposing_wells_do_not_relax_head_acceptance_or_disappear_from_budgets"
    ):
        _check_opposing_wells_do_not_relax_head_acceptance_or_disappear_from_budgets(
            solver_device
        )


def _check_surface_recharge_uses_highest_eligible_column_and_area_once(solver_device):
    shape = (2, 1, 5)
    active = np.array([[[1, 0, 0, 0, 1]], [[0, 0, 1, 0, 1]]])
    fixed = np.zeros(shape, dtype=int)
    fixed[0, 0, 4] = 1
    ghb = np.zeros(shape)
    ghb[0, 0, 0] = ghb[1, 0, 2] = 1.
    recharge = np.array([[0.25, 100., -0.5, 100., 100.]])
    with groundwater_model(solver_device, shape, spacing=(2., 3., 4.), active=active,
            bc_mask=fixed, bc_values=7.*fixed, ghb_conductance=ghb, ghb_head=0.,
            R_field=recharge) as model:
        head, info = model.solve(npf_preconditioner="kcycle")
        assert info["converged"]
        np.testing.assert_allclose(head[active != 0], [1.5, 7., -3., 7.], rtol=0., atol=1e-8)
        assert info["source_budgets"]["recharge"] == {"inflow": 1.5, "outflow": 3., "net": -1.5}


def _check_well_replacement_preserves_raw_rates_on_nonunit_cells(solver_device):
    shape = (1, 1, 2)
    raw = np.array([[[0., 4.]]])
    # Cx = K*dy*dz/dx = 6. Pumping is volumetric and is never scaled by this face area.
    with groundwater_model(solver_device, shape, spacing=(2., 3., 4.),
            bc_mask=np.array([[[1, 0]]]), bc_values=np.full(shape, 10.), rhs=raw) as model:
        for rate in (-1., -7., 0.):
            entries = [((0, 0, 1), rate)] if rate else None
            model.update_wel(entries)
            head, info = model.solve(npf_preconditioner="kcycle")
            assert info["converged"]
            assert head[0, 0, 1] == pytest.approx(10.+(4.+rate)/6., abs=1e-8)
            assert info["source_budgets"]["volumetric"]["net"] == 4.
            assert info["source_budgets"]["wel"]["net"] == rate


def _check_opposing_wells_do_not_relax_head_acceptance_or_disappear_from_budgets(solver_device):
    # The well rates cancel in this cell's equation. Its only active boundary
    # is a weak GHB at 5 m, so an initial 6 m head must be corrected.
    rates = [-1.e9, 1.e9]
    with groundwater_model(solver_device, spacing=(3., 2., 4.), ghb_conductance=2.e-7,
            ghb_head=5., drn_entries=[(CELL, 1., 10.)], initial_head=np.full((1, 1, 1), 6.),
            wel_entries=[(CELL, rates[0]), (CELL, rates[1])]) as model:
        head, info = model.solve(npf_preconditioner="kcycle")
        assert info["converged"] and info["krylov_iterations"] > 0
        assert head.item() == pytest.approx(5., abs=1.e-7)
        assert info["source_budgets"]["wel"] == {"inflow": 1.e9, "outflow": 1.e9, "net": 0.}
        np.testing.assert_array_equal(model.accepted_wel_rates(head=head, info=info), rates)


def test_river_and_drain_fluxes(subtests, solver_device):
    for package, external_head, expected_head, expected_outflow in [
        ("drn", 0.0, 0.0, 0.0),
        ("drn", 7.0, 3.0, 4.0),
        ("riv", -4.0, 0.0, -4.0),
        ("riv", 6.0, 4.0, 2.0),
    ]:
        with subtests.test(
            "package_piecewise_roots",
            package=package,
            external_head=external_head,
            expected_head=expected_head,
            expected_outflow=expected_outflow,
        ):
            _check_package_piecewise_roots(
                solver_device, package, external_head, expected_head, expected_outflow
            )
    with subtests.test("opposing_river_reaches_retain_individual_exchange"):
        _check_opposing_river_reaches_retain_individual_exchange(solver_device)
    with subtests.test("dry_face_cannot_share_a_strong_boundary_restraint"):
        _check_dry_face_cannot_share_a_strong_boundary_restraint(solver_device)


def _check_package_piecewise_roots(solver_device, package, external_head, expected_head, expected_outflow):
    # GHB C=1, DRN C=2 and elevation=1, or RIV C=2, stage=3, bottom=1.
    fields = {"drn_entries": [(CELL, 2., 1.)]} if package == "drn" else {"riv_entries": [(CELL, 2., 3., 1.)]}
    with groundwater_model(solver_device, ghb_conductance=1., ghb_head=external_head, **fields) as model:
        head, info = model.solve()
        assert info["converged"]
        assert head.item() == pytest.approx(expected_head, abs=1e-8)
        rates = model.accepted_boundary_entry_rates(package=package, head=head, info=info)
        np.testing.assert_allclose(rates, [expected_outflow], rtol=0., atol=1e-8)
        assert info[f"{package}_budget"]["net"] == pytest.approx(-expected_outflow, abs=1e-8)


def _check_opposing_river_reaches_retain_individual_exchange(solver_device):
    with groundwater_model(solver_device, riv_entries=[(CELL, 2., 2., 0.), (CELL, 2., 4., 0.)]) as model:
        head, info = model.solve()
        assert info["converged"]
        assert head.item() == pytest.approx(3., abs=1e-8)
        rates = model.accepted_boundary_entry_rates(package="riv", head=head, info=info)
        np.testing.assert_allclose(rates, [2., -2.], rtol=0., atol=1e-8)
        assert info["riv_budget"] == pytest.approx(dict(inflow=2., outflow=2., net=0.), abs=1e-8)


def _check_dry_face_cannot_share_a_strong_boundary_restraint(solver_device):
    shape = (1, 1, 3)
    start = np.array([[[10., 9., 30.]]])
    k = np.full(shape, 100.)
    source = np.array([[[1000., -1000.+8e-6, -100.]]])
    boundary_c = np.array([[[8e-7, 0., 100.]]])
    boundary_h = np.array([[[10., 0., 31.]]])
    with groundwater_model(solver_device, shape, spacing=(10., 10., 10.), kx_field=k,
            ky_field=k, kz_field=k, rhs=source, initial_head=start, ghb_conductance=boundary_c,
            ghb_head=boundary_h) as model:
        head, info = model.solve(unconfined=True, npf_cell_type=np.array([[[0, 0, 1]]]),
            top_elevation=41., npf_preconditioner="kcycle")
        # Cell 2 is dry (30 < 31) and upstream of cell 1 at the initial and final
        # heads. Its connecting face is closed; only the weak GHB sets heads in cells 0/1.
        left = 10. + source[0, 0, :2].sum()/8e-7
        right = left + source[0, 0, 1]/1000.
        assert info["converged"]
        np.testing.assert_allclose(head.ravel(), [left, right, 30.], rtol=0., atol=1e-6)


def strip_problem(shape=(2, 12, 20)):
    fixed = np.zeros(shape, dtype=int)
    fixed[:, :, 0] = fixed[:, :, -1] = 1
    exact = np.broadcast_to(np.linspace(8., 3., shape[2]), shape)
    fields = dict(bc_mask=fixed, bc_values=exact, kz_field=np.full(shape, 17.),
        ky_field=np.full(shape, 0.3), initial_head=np.full(shape, 2.))
    return shape, fields, exact


def test_multilevel_convergence(subtests, solver_device, record_property):
    with subtests.test("saturated_fp64_fgmres_executes_multilevel_kcycle"):
        _check_saturated_fp64_fgmres_executes_multilevel_kcycle(solver_device)
    with subtests.test("mixed_kcycle_on_irregular_strips"):
        _check_mixed_kcycle_on_irregular_strips(solver_device)
    for graphs in (True, False):
        with subtests.test(
            "current_fp32_fgmres_executes_qualified_five_level_profile", graphs=graphs
        ):
            _check_current_fp32_fgmres_executes_qualified_five_level_profile(
                solver_device, record_property, graphs
            )
    with subtests.test("direct_cartesian_fgmres_reaches_the_linear_strip_solution"):
        _check_direct_cartesian_fgmres_reaches_the_linear_strip_solution(solver_device)


def _check_saturated_fp64_fgmres_executes_multilevel_kcycle(solver_device):
    shape, fields, exact = strip_problem()
    controls = NPF662KCycleControls(levels=3, cached_line_factors=True,
        coefficient_state="saturated", preconditioner_precision="float64", cycle_kind="k")
    # The middle free cell is exactly on a zero-rate drain branch above its solved head.
    fields["drn_entries"] = [((0, 4, 8), 2., 20.)]
    with groundwater_model(solver_device, shape, **fields) as model:
        head, info = model.solve(npf_kcycle_controls=controls)
        hierarchy = info["multigrid"]
        assert info["converged"] and info["krylov_method"] == "FGMRES"
        assert info["npf_preconditioner"] == "kcycle" and hierarchy["actual_levels"] >= 2
        assert hierarchy["precision"] == "float64" and hierarchy["coefficient_state"] == "saturated"
        assert hierarchy["applications"] > 0 and hierarchy["cycles"] > 0
        if solver_device.startswith("cuda"):
            assert hierarchy["graph_replays"] > 0
        np.testing.assert_allclose(head, exact, rtol=0., atol=1e-6)


def _check_confined_faces_survive_formulation_changes(solver_device):
    """A convertible trial must never overwrite the saturated face field."""
    shape, fields, exact = strip_problem(shape=(2, 3, 9))
    interfaces = np.broadcast_to(np.array([10., 2., 0.])[:, None, None], (3, 3, 9)).copy()
    fields['initial_head'] = np.full(shape, 6.)
    with groundwater_model(solver_device, shape, interfaces=interfaces, **fields) as model:
        for convertible in (False, True, False):
            head, info = model.solve(unconfined=convertible)
            assert info['converged']
            if convertible:
                assert np.max(np.abs(head - exact)) > .01
            else:
                np.testing.assert_allclose(head, exact, rtol=0., atol=1.e-6)


def _check_mixed_kcycle_on_irregular_strips(solver_device):
    """Insulating cuts parallel to flow retain the exact linear head on every active strip."""
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls

    shape, fields, exact = strip_problem(shape=(3, 11, 21))
    active = np.ones(shape, dtype=bool)
    active[0, 1::3, :] = False
    active[1, 4:7, :] = False
    active[2, ::4, :] = False
    fields["bc_mask"][~active] = 0
    controls = NPF662KCycleControls(levels=4, cached_line_factors=True, device_hierarchy_build=True,
        preconditioner_precision="float32", coarse_sweeps=2, coefficient_state="current")
    with groundwater_model(solver_device, shape, active=active, **fields) as model:
        head, info = model.solve(npf_kcycle_controls=controls,
            npf_newton_controls=NPF662NewtonControls(tiled_reductions=True))
        assert info["converged"] and info["multigrid"]["applications"] > 0
        np.testing.assert_allclose(head[active], exact[active], rtol=0., atol=1.e-6)


def _check_current_fp32_fgmres_executes_qualified_five_level_profile(solver_device, record_property, graphs):
    from working_tests.qualify_package_kcycle import options_for

    profile_path = Path(__file__).resolve().parents[1]/"working_tests"/"npf_ghb_five_level_controls.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    options = options_for(saved=profile, state="current", precision="float32", preconditioner="kcycle",
        graphs=graphs, optimized=True, line_smoother="jacobi", levels=5)
    shape, fields, exact = strip_problem(shape=(2, 16, 32))
    cell = (0, 6, 10)
    # At the strip solution, C=2 times a 0.5 m head difference drains 1 m³/day.
    # Co-located injection sustains the original linear gradient while the active
    # drain contributes to the Newton Jacobian and the current-coefficient hierarchy.
    fields["drn_entries"] = [(cell, 2., float(exact[cell])-0.5)]
    fields["wel_entries"] = [(cell, 1.)]
    with groundwater_model(solver_device, shape, **fields) as model:
        head, info = model.solve(**options)
        hierarchy = info["multigrid"]
        assert info["converged"] and info["krylov_method"] == "FGMRES"
        assert head.dtype == np.float64 and hierarchy["precision"] == "float32"
        assert info["npf_preconditioner"] == "kcycle" and hierarchy["controls"]["cycle_kind"] == "k"
        assert hierarchy["coefficient_state"] == "current" and hierarchy["controls"]["device_hierarchy_build"]
        assert hierarchy["actual_levels"] == 5
        assert hierarchy["dimensions"] == [[2, 16, 32], [2, 8, 16], [2, 4, 8], [2, 2, 4], [2, 2, 2]]
        for key, value in profile["newton"].items():
            assert info["controls"][key] == value
        for key, value in profile["multigrid"].items():
            assert hierarchy["controls"][key] == value
        assert info["krylov_restart"] == profile["solve"]["krylov_restart"]
        assert info["max_krylov_per_outer"] == profile["solve"]["max_cycles"]
        assert info["max_outer"] == profile["solve"]["max_outer"]
        assert info["final_acceptance_thresholds"]["relative_cell_imbalance"] == profile["solve"]["npf_final_relative_tolerance"]
        assert info["krylov_iterations"] > 0 and hierarchy["applications"] > 0 and hierarchy["cycles"] > 0
        # One refresh initializes device coefficients; another assembles the current operator.
        assert hierarchy["device_storage_refresh_count"] >= 2
        if solver_device.startswith("cuda"):
            assert info["tiled_reductions"]
            if graphs:
                assert info["fgmres_graph_solves"] > 0 or (
                    hierarchy["graph_captures"] > 0 and hierarchy["graph_replays"] > 0)
                assert hierarchy["refresh_graph_captures"] > 0 and hierarchy["refresh_graph_replays"] > 0
            else:
                assert info["fgmres_graph_solves"] == hierarchy["graph_replays"] == 0
        np.testing.assert_allclose(head, exact, rtol=0., atol=1e-6)
        rates = model.accepted_boundary_entry_rates(package="drn", head=head, info=info)
        np.testing.assert_allclose(rates, [1.], rtol=0., atol=2e-6)
        record_property("device", solver_device)
        record_property("krylov_iterations", info["krylov_iterations"])
        for key in ("actual_levels", "applications", "cycles", "device_storage_refresh_count", "graph_replays"):
            record_property(key, hierarchy[key])
        record_property("maximum_head_error_m", float(np.max(np.abs(head-exact))))


def _check_direct_cartesian_fgmres_reaches_the_linear_strip_solution(solver_device):
    shape, fields, exact = strip_problem()
    controls = NPF662KCycleControls(levels=3, cached_line_factors=True)
    with groundwater_model(solver_device, shape, formulation="legacy", **fields) as model:
        head, info = model.solve(linear_acceleration="fgmres", linear_kcycle_controls=controls)
        assert info["converged"] and info["final_budget_acceptance"]
        assert info["linear_acceleration"] == "fgmres" and info["n_levels"] >= 2
        assert info["preconditioner_applications"] > 0 and info["krylov_iterations"] > 0
        np.testing.assert_allclose(head, exact, rtol=0., atol=1e-7)


def test_scheduled_boundary_history(subtests, solver_device):
    with subtests.test(
        "resident_history_conserves_scheduled_wells_recharge_and_storage"
    ):
        _check_resident_history_conserves_scheduled_wells_recharge_and_storage(
            solver_device
        )
    with subtests.test("resident_drain_switches_on_and_off_after_the_well_changes"):
        _check_resident_drain_switches_on_and_off_after_the_well_changes(solver_device)
    for mode in ["device", "independent", "periodic"]:
        with subtests.test("resident_history_preserves_floating_datum", mode=mode):
            _check_resident_history_preserves_floating_datum(
                solver_device=solver_device, mode=mode
            )


def _check_resident_history_conserves_scheduled_wells_recharge_and_storage(solver_device):
    # Cell volume=24 and Ss=0.125, so three cubic metres change head by one metre.
    with groundwater_model(solver_device, spacing=(2., 3., 4.), rhs=np.ones((1, 1, 1)),
            R_field=0.5, wel_entries=[(CELL, -4.)]) as model:
        heads, info = model.solve_transient_npf(head_prev=np.zeros((1, 1, 1)), dt=[1., 2., 0.5],
            ss=0.125, sy=0., source_factors=[2., 0., -1.], recharge_rates=[0.5, -0.5, 1.],
            wel_rates=[[(CELL, -2.)], [(CELL, 6.)], None])
        # Raw/recharge/WEL give +3,+3,+5 m³/time in the three stress periods.
        assert info["converged"] and info["accepted_steps"] == 3
        np.testing.assert_allclose(heads.ravel(), [1., 3., 3.+2.5/3.], rtol=0., atol=1e-8)
        assert info["output_history_readbacks"] == 1
        totals = info["accepted_exchange_volume_totals"]["sources"]
        assert totals["wel"] == {"inflow": 12., "outflow": 2., "net": 10.}
        assert totals["recharge"] == {"inflow": 6., "outflow": 6., "net": 0.}
        assert totals["volumetric"]["net"] == 1.5
        assert model.wel_budget()["net"] == -4.


def _check_resident_drain_switches_on_and_off_after_the_well_changes(solver_device):
    with groundwater_model(solver_device, drn_entries=[(CELL, 2., 1.)]) as model:
        heads, info = model.solve_transient_npf(head_prev=np.zeros((1, 1, 1)), dt=[1., 1.],
            ss=1., sy=0., wel_rates=[[(CELL, 4.)], [(CELL, -2.)]])
        assert info["converged"]
        np.testing.assert_allclose(heads.ravel(), [2., 0.], atol=1e-8, rtol=0.)
        expected = [2., 0.]
        for index, period in enumerate(info["periods"]):
            rate = model.accepted_boundary_entry_rates(package="drn", head=heads[index], info=period)
            np.testing.assert_allclose(rate, [expected[index]], atol=1e-8, rtol=0.)
        assert info["accepted_exchange_volume_totals"]["drn"]["outflow"] == pytest.approx(2.)


def test_sparse_boundary_ownership(subtests, solver_device, tmp_path_factory):
    for bad_package in ["river", "well"]:
        with subtests.test(
            "invalid_update_leaves_the_original_equation_intact",
            bad_package=bad_package,
        ):
            _check_invalid_update_leaves_the_original_equation_intact(
                solver_device, bad_package
            )
    with subtests.test("build_consumes_sparse_boundary_records_exactly_once"):
        _check_build_consumes_sparse_boundary_records_exactly_once(solver_device)
    with subtests.test(
        "inspecting_a_copy_of_the_token_keeps_the_original_equation_alive"
    ):
        _check_inspecting_a_copy_of_the_token_keeps_the_original_equation_alive(
            solver_device
        )
    with subtests.test(
        "canonical_archive_restores_cell_and_threshold_of_each_sparse_reach"
    ):
        _check_canonical_archive_restores_cell_and_threshold_of_each_sparse_reach(
            tmp_path_factory.mktemp("model")
        )


def _check_invalid_update_leaves_the_original_equation_intact(solver_device, bad_package):
    with groundwater_model(solver_device, ghb_head=3., ghb_conductance=1.,
            wel_entries=[(CELL, -1.)], riv_entries=[(CELL, 1., 4., 0.)]) as model:
        if bad_package == "river":
            with pytest.raises(ValueError):
                model.update_riv_entries([(CELL, 1., 0., 4.)])
        else:
            with pytest.raises(ValueError):
                model.update_wel([((0, 0, 1), -99.)])
        head, info = model.solve()
        assert info["converged"] and head.item() == pytest.approx(3.)
        assert info["source_budgets"]["wel"]["net"] == -1.
        assert info["riv_budget"]["net"] == pytest.approx(1.)


def _check_build_consumes_sparse_boundary_records_exactly_once(solver_device):
    shape = (1, 1, 2)
    entries = iter([((0, 0, 1), 1., 0.)])
    with groundwater_model(solver_device, shape, bc_mask=np.array([[[1, 0]]]),
            bc_values=np.full(shape, 10.), drn_entries=entries) as model:
        head, info = model.solve()
        assert info["converged"]
        assert head[0, 0, 1] == pytest.approx(5., abs=1e-8)
        rates = model.accepted_boundary_entry_rates(package="drn", head=head, info=info)
        np.testing.assert_allclose(rates, [5.], rtol=0., atol=1e-8)


def _check_inspecting_a_copy_of_the_token_keeps_the_original_equation_alive(solver_device):
    with groundwater_model(solver_device, ghb_head=3., ghb_conductance=1.,
            drn_entries=[(CELL, 1., 1.)]) as model:
        head, info = model.solve()
        assert info["converged"] and head.item() == pytest.approx(2.)
        diagnostic = copy(info["accepted_state"])
        assert diagnostic["identifier"] == info["accepted_state"]["identifier"]
        del diagnostic
        rates = model.accepted_boundary_entry_rates(package="drn", head=head, info=info)
        np.testing.assert_allclose(rates, [1.], rtol=0., atol=1e-8)


def _check_canonical_archive_restores_cell_and_threshold_of_each_sparse_reach(tmp_path):
    shape = (1, 2, 2)
    ones = np.ones(shape)
    zeros = np.zeros(shape)
    entries = [((0, 1, 1), 3., 8., 2.), ((0, 0, 1), 1., 4., 1.), ((0, 1, 1), 2., 5., 3.)]
    case = NPF662Case(kx=ones, ky=ones, kz=ones, active=ones.astype(int), fixed=zeros.astype(int),
        values=zeros, source=zeros, initial=zeros, dx=2., dy=3., dz=4., riv_entries=entries)
    path = tmp_path/"reach-inputs.npz"
    save_npf662_case(case=case, path=path)
    recovered = load_npf662_case(path=path)
    assert recovered.digest() == case.digest()
    assert sorted(recovered.riv_entries) == sorted(entries)


def test_wetting_and_activation(subtests, solver_device):
    with subtests.test("trial_correction_accounts_for_newly_active_drain"):
        _check_trial_correction_accounts_for_newly_active_drain(solver_device)
    with subtests.test("wetting_trial_balances_both_cells_on_a_face"):
        _check_wetting_trial_balances_both_cells_on_a_face(solver_device)
    with subtests.test(
        "closed_component_with_inactive_drain_opens_only_at_its_threshold"
    ):
        _check_closed_component_with_inactive_drain_opens_only_at_its_threshold(
            solver_device
        )


def _check_trial_correction_accounts_for_newly_active_drain(solver_device):
    from DARCY_WARP_PACKAGE.solvers.npf662_3d import case_from_model, independent_reference
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662Workspace

    shape = (2, 1, 1)
    fixed = np.array([0, 1], dtype=np.int32).reshape(shape)
    head = np.array([1., 6.]).reshape(shape)
    with groundwater_model(device=solver_device, shape=shape, bc_mask=fixed,
                            bc_values=head, initial_head=head,
                            drn_entries=[(CELL, 9., 4.)], riv_entries=[(CELL, 2., 5., 3.)]) as model:
        case = case_from_model(model=model, top=1., cell_type=0)
        reference, _ = independent_reference(model=model, case=case)
        workspace = NPF662Workspace(model=model, case=case, restart=2, krylov_budget=0, reference=reference)
        try:
            current = workspace.evaluate(trial=False, linearize=True)
            workspace.trial.assign(np.array([10., 6.]))
            proposed = workspace.evaluate(trial=True)
            assert proposed['physical_rms'] > current['physical_rms']
            corrected, changed = workspace.rebalance_drain_trial(current=current, trial=proposed,
                physical_tolerance=1.e-12, relative_tolerance=1.e-8)
            assert changed
            # (6 - h) = 9 * (h - 4) + 2 * (h - 5) on the active branches.
            np.testing.assert_allclose(workspace.trial.numpy(), [52. / 12., 6.], rtol=0., atol=1.e-10)
            np.testing.assert_array_equal(workspace.head.numpy().reshape(shape), head)
            assert corrected['physical_rms'] < 1.e-9
        finally:
            workspace.close()


def _check_wetting_trial_balances_both_cells_on_a_face(solver_device):
    from DARCY_WARP_PACKAGE.solvers.npf662_3d import case_from_model, independent_reference
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662Workspace

    shape = (1, 1, 2)
    interfaces = np.broadcast_to(np.array([1., 0.])[:, None, None], (2, 1, 2)).copy()
    head = np.array([[[.11, .10]]])
    source = np.array([[[.05, 0.]]])
    neighbour_head = .20
    with groundwater_model(device=solver_device, shape=shape, interfaces=interfaces, initial_head=head,
                            rhs=source, ghb_conductance=np.array([[[0., .1]]]),
                            ghb_head=np.array([[[0., neighbour_head]]])) as model:
        case = case_from_model(model=model, top=1., cell_type=1)
        reference, _ = independent_reference(model=model, case=case)
        workspace = NPF662Workspace(model=model, case=case, restart=2, krylov_budget=0, reference=reference)
        try:
            current = workspace.evaluate(trial=False, linearize=True)
            workspace.trial.assign(np.array([.8, neighbour_head]))
            proposed = workspace.evaluate(trial=True)
            corrected, changed = workspace.rebalance_wetting_trial(current=current, trial=proposed,
                physical_tolerance=1.e-12, relative_tolerance=1.e-8)
            assert changed and corrected['physical_rms'] < proposed['physical_rms']
            candidate = workspace.trial.numpy().reshape(shape)
            assert head[0, 0, 0] < candidate[0, 0, 0] < .8
            assert candidate[0, 0, 1] == neighbour_head
            # For fixed trial neighbour heads the norm minimiser splits the
            # .05 source equally between the donor residual and the receiver.
            _, fields = reference.evaluate(head=candidate)
            np.testing.assert_allclose(fields['residual'], np.array([[[.025, .025]]]), atol=2.e-9)
        finally:
            workspace.close()


def _check_closed_component_with_inactive_drain_opens_only_at_its_threshold(solver_device):
    shape = (1, 1, 5)
    active = np.array([[[1, 0, 1, 0, 1]]], dtype=np.int32)
    wells = [((0, 0, 0), 5.), ((0, 0, 2), 5.), ((0, 0, 4), 5.)]
    drains = [((0, 0, 0), 2., 4.), ((0, 0, 0), 3., 10.),
              ((0, 0, 2), 2., 4.), ((0, 0, 2), 3., 10.),
              ((0, 0, 4), 2., 4.), ((0, 0, 4), 3., 10.)]
    with groundwater_model(solver_device, shape=shape, active=active,
            initial_head=np.full(shape, -3.), wel_entries=wells,
            drn_entries=drains) as model:
        head, info = model.solve()
        assert info["converged"] and len(info["active_set_seeds"]) == 3
        np.testing.assert_allclose(head[active != 0], 6.5, rtol=0., atol=1e-8)
        rates = model.accepted_boundary_entry_rates(package="drn", head=head, info=info)
        np.testing.assert_allclose(rates, [5., 0., 5., 0., 5., 0.], atol=1e-8, rtol=0.)



@pytest.mark.parametrize('previous_head', [-.5, .25])
def test_cuda_transient_activation_seeds_only_when_needed(*, solver_device, monkeypatch, previous_head):
    """Check recovery for dry iterates and skip eager activation otherwise.

    :param solver_device: Warp test device.
    :param monkeypatch: Pytest fixture for counting CPU activation calls.
    :param previous_head: Dry or wet accepted head at the start of the step.
    :return: None.
    """
    import warp as wp

    from DARCY_WARP_PACKAGE.solvers.npf662_state import NPF662TransientState

    if not wp.get_device(ident=solver_device).is_cuda:
        pytest.skip('Native transient activation deferral requires CUDA')
    original = NPF662TransientState.seed_unanchored_boundary_components
    calls = []

    def track(self, *, head):
        seed, records = original(self, head=head)
        calls.append(records)
        return seed, records

    monkeypatch.setattr(NPF662TransientState, 'seed_unanchored_boundary_components', track)
    initial = np.full((1, 1, 1), previous_head)
    interfaces = np.array([[[1.]], [[0.]]])
    with groundwater_model(device=solver_device, interfaces=interfaces, initial_head=initial,
                           rhs=np.full(initial.shape, .05)) as model:
        head, info = model.solve(transient=True, unconfined=True, npf_device_native=True,
                                 head_prev=initial, dt=1., ss=0., sy=.2, return_info=True)
    assert info['converged'], info['stop_reason']
    np.testing.assert_allclose(head, max(previous_head, 0.) + .25, rtol=0., atol=1.e-6)
    if previous_head < 0.:
        assert calls and info['active_set_seeds'][0]['package'] == 'STO'
    else:
        assert calls == [] and info['active_set_seeds'] == []


def test_npf_physical_rows_and_connectivity(subtests, solver_device):
    for precision in ["float64", "float32"]:
        with subtests.test(
            "npf_line_preconditioner_solves_pass_through_column", precision=precision
        ):
            _check_npf_line_preconditioner_solves_pass_through_column(
                solver_device=solver_device, precision=precision
            )
    with subtests.test("sparse_npf_physical_rows_include_fixed_and_boundary_flows"):
        _check_sparse_npf_physical_rows_include_fixed_and_boundary_flows(
            solver_device=solver_device
        )
    with subtests.test("device_hydraulic_components_follow_wet_graph"):
        _check_device_hydraulic_components_follow_wet_graph(solver_device=solver_device)


def _check_npf_line_preconditioner_solves_pass_through_column(*, solver_device, precision):
    """Match the two free equations in a column with two skipped layers.

    :param solver_device: Warp test device.
    :param precision: Internal preconditioner precision.
    :return: None.
    """
    import warp as wp

    from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleWorkspace

    shape = (5, 1, 1)
    active = np.array([1, 0, 1, 0, 1], dtype=np.int32).reshape(shape)
    fixed = np.array([0, 0, 0, 0, 1], dtype=np.int32).reshape(shape)
    storage = np.array([4., 0., 8., 0., 5.]).reshape(shape)
    upper, lower = np.array([0, 2]), np.array([2, 4])
    links = (upper, lower, np.array([3., 5.]))
    faces = tuple(np.zeros(shape) for unused in range(6))
    controls = NPF662KCycleControls(levels=1, pre_sweeps=0, coarse_sweeps=1, omega=1.,
        cached_line_factors=True, device_hierarchy_build=True, preconditioner_precision=precision,
        pass_through_line_factors=True)
    workspace = NPF662KCycleWorkspace(faces=faces, active=active, fixed=fixed, device=solver_device,
        controls=controls, storage_diag=storage, vertical_links=links)
    try:
        rhs = wp.array(data=[2., 0., 4., 0., 0.], dtype=wp.float64, device=solver_device)
        diagonal = wp.ones(shape=5, dtype=wp.float64, device=solver_device)
        free = wp.array(data=(active & ~fixed).ravel(), dtype=wp.int32, device=solver_device)
        output = wp.zeros_like(rhs)
        workspace.apply(vector=rhs, out=output, diagonal=diagonal, free=free)
        expected = np.linalg.solve(np.array([[4., -3.], [-3., 8.]]), np.array([2., 4.]))
        np.testing.assert_allclose(output.numpy(), [expected[0], 0., expected[1], 0., 0.],
                                   rtol=0., atol=2.e-7)
        fine = workspace.work_levels[0]
        workspace._residual(level=fine)
        np.testing.assert_allclose(fine['residual'].numpy(), 0., rtol=0., atol=1.e-6)
    finally:
        workspace.close()


def _check_sparse_npf_physical_rows_include_fixed_and_boundary_flows(*, solver_device):
    """Match the analytic budget when most grid locations are inactive.

    :param solver_device: Warp test device.
    :return: None.
    """
    import warp as wp

    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls

    shape = (1, 3, 5)
    free_cell, fixed_cell = (0, 1, 2), (0, 1, 3)
    active = np.zeros(shape, dtype=np.int32)
    active[free_cell] = active[fixed_cell] = 1
    fixed = np.zeros(shape, dtype=np.int32)
    fixed[fixed_cell] = 1
    source = np.zeros(shape)
    source[free_cell] = .3
    interfaces = np.stack((np.ones(shape[1:]), np.zeros(shape[1:])))
    with groundwater_model(device=solver_device, shape=shape, interfaces=interfaces,
            active=active, bc_mask=fixed, bc_values=np.ones(shape), initial_head=np.full(shape, .4),
            rhs=source, drn_entries=[(free_cell, 2., .2)]) as model:
        head, info = model.solve(npf_newton_controls=NPF662NewtonControls(tiled_reductions=True))
        workspace = model._session._npf662_workspace_holder['workspace']
        if wp.get_device(ident=solver_device).is_cuda:
            assert workspace.active_rows.size == 2
    expected_head = (1. + 2. * .2 + .3) / 3.
    assert info['converged']
    assert head[free_cell] == pytest.approx(expected_head, abs=1.e-10)
    assert info['device_final_metrics']['drn_outflow'] == pytest.approx(2. * (expected_head - .2), abs=1.e-10)
    assert info['device_final_metrics']['chd_inflow'] == pytest.approx(1. - expected_head, abs=1.e-10)


def _check_device_hydraulic_components_follow_wet_graph(*, solver_device):
    """Match the CPU partition and its CHD weights after a wet face closes."""
    import warp as wp

    from DARCY_WARP_PACKAGE.physics.ghb_3d import npf_ghb_component_anchor
    from DARCY_WARP_PACKAGE.solvers.npf662_connectivity import DeviceHydraulicComponents

    active = np.array([1, 1, 0, 1, 1, 1, 1], dtype=np.int32)
    fixed = np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.int32)
    right = np.full((active.size, 3), -1, dtype=np.int32)
    right[0, 0], right[1, 2], right[4, 0], right[5, 0] = 1, 3, 5, 6
    faces = (right >= 0).astype(np.float64)
    left = np.broadcast_to(np.arange(active.size)[:, None], right.shape).ravel()
    device = DeviceHydraulicComponents(count=active.size, device=solver_device)
    conductance = wp.array(faces, dtype=wp.float64, device=solver_device)
    neighbors = wp.array(right, dtype=wp.int32, device=solver_device)
    free = wp.array(active & ~fixed, dtype=wp.int32, device=solver_device)
    prescribed = wp.array(fixed, dtype=wp.int32, device=solver_device)
    mask = wp.full(shape=right.shape, value=-1, dtype=wp.int32, device=solver_device)
    labels = wp.empty(shape=active.size, dtype=wp.int32, device=solver_device)
    weights = wp.empty(shape=active.size, dtype=wp.float64, device=solver_device)

    def refresh():
        return device.refresh(conductance=conductance, right=neighbors, mask=mask, free=free,
                              fixed=prescribed, labels=labels, weights=weights)

    def verify():
        _, expected_labels, expected_weights = npf_ghb_component_anchor(
            conductance=None, active=active, fixed=fixed, left=left, right=right.ravel(),
            face_conductance=faces.ravel(), return_layout=True)
        roots = labels.numpy()
        np.testing.assert_array_equal(roots[:, None] == roots, expected_labels[:, None] == expected_labels)
        np.testing.assert_array_equal(weights.numpy(), expected_weights)

    assert refresh()
    verify()
    assert not refresh()
    faces[1, 2] = 0.
    conductance.assign(faces)
    assert refresh()
    verify()
    faces[1, 2] = np.nan
    conductance.assign(faces)
    with pytest.raises(ValueError, match='finite and nonnegative'):
        refresh()


def test_krylov_retries(subtests, solver_device, monkeypatch):
    with subtests.test("fgmres_true_residual_stagnation_stops_before_budget"):
        _check_fgmres_true_residual_stagnation_stops_before_budget()
    with (
        subtests.test("stalled_current_preconditioner_retries_same_jacobian"),
        monkeypatch.context() as patch,
    ):
        _check_stalled_current_preconditioner_retries_same_jacobian(
            solver_device, patch
        )
    with (
        subtests.test("continuation_retry_preserves_physical_endpoint"),
        monkeypatch.context() as patch,
    ):
        _check_continuation_retry_preserves_physical_endpoint(solver_device, patch)


def _check_fgmres_true_residual_stagnation_stops_before_budget():
    """Restart-2 GMRES on a cyclic permutation has no decreasing residual."""
    import warp as wp
    from DARCY_WARP_PACKAGE.solvers.npf662_fgmres import RestartedFGMRES3D

    class CyclicOperator:
        device = "cpu"
        shape = (1, 1, 3)
        n = 3

        def __init__(self):
            self.rhs = wp.array([1., 0., 0.], dtype=wp.float64, device=self.device)
            self.delta = wp.zeros(3, dtype=wp.float64, device=self.device)
            self.free = wp.ones(3, dtype=wp.int32, device=self.device)

        def matvec(self, x, y, z, alpha, beta):
            z.assign(alpha * np.roll(x.numpy(), 1) + beta * y.numpy())

    class IdentityPreconditioner:
        device_seconds = 0.

        def apply(self, *, vector, out, diagonal, free):
            wp.copy(dest=out, src=vector)

        def collect_timing(self):
            pass

    operator = CyclicOperator()
    operator.scale = wp.ones(3, dtype=wp.float64, device="cpu")
    solver = RestartedFGMRES3D(workspace=operator, restart=2)
    try:
        used, residual, target = solver.solve(
            preconditioner=IdentityPreconditioner(), max_iterations=3000,
            absolute_tolerance=1e-8, stagnation_restarts=4)
        assert solver.last_info["stopping"] == "stagnation"
        assert used == 8
        assert residual == pytest.approx(1.)
        assert solver.last_info["relative_reduction"] == pytest.approx(0.)
    finally:
        solver.close()


def _check_stalled_current_preconditioner_retries_same_jacobian(solver_device, monkeypatch):
    """The nonlinear driver must reject a stalled direction and recover."""
    from DARCY_WARP_PACKAGE.solvers.npf662_fgmres import RestartedFGMRES3D
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls

    original_solve = RestartedFGMRES3D.solve
    calls = []

    def stalled_once(self, **kwargs):
        calls.append(int(self.owner.mode.numpy()[0]))
        if len(calls) == 1:
            initial = self._norm(x=self.owner.rhs)
            self.owner.delta.zero_()
            self.last_info = dict(stopping="stagnation", initial_residual=initial,
                relative_reduction=0., restarts=3, blocks=4,
                scalar_readbacks=0, synchronization_seconds=0.,
                multigrid_device_seconds=0., preconditioner_enqueue_seconds=0.)
            return 4, initial, kwargs["absolute_tolerance"]
        return original_solve(self, **kwargs)

    monkeypatch.setattr(RestartedFGMRES3D, "solve", stalled_once)
    shape, fields, exact = strip_problem(shape=(1, 8, 16))
    controls = NPF662KCycleControls(levels=4, cached_line_factors=True,
        coefficient_state="current", preconditioner_precision="float32")
    with groundwater_model(solver_device, shape, **fields) as model:
        head, info = model.solve(npf_kcycle_controls=controls,
            npf_newton_controls=NPF662NewtonControls(), krylov_restart=8)
        assert info["converged"]
        assert info["stalled_linear_solves"] >= 1
        assert info["saturated_preconditioner_retries"] >= 1
        assert calls[:2] == [1, 1]
        first = info["outer_history"][0]["attempts"][0]
        assert first["rejected"] == "inadequate_linear_progress"
        assert first["relative_reduction"] == 0.
        np.testing.assert_allclose(head, exact, rtol=0., atol=1e-6)


def _check_continuation_retry_preserves_physical_endpoint(solver_device, monkeypatch):
    """A numerical shift helps a forced stall and is absent from final balance."""
    from DARCY_WARP_PACKAGE.solvers.npf662_fgmres import RestartedFGMRES3D
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls

    original_solve = RestartedFGMRES3D.solve
    calls = 0

    def stall_second_solve(self, **options):
        nonlocal calls
        calls += 1
        if calls != 2:
            return original_solve(self, **options)
        initial = self._norm(x=self.owner.rhs)
        self.owner.delta.zero_()
        self.last_info = dict(stopping="stagnation", initial_residual=initial,
            relative_reduction=0., restarts=0, blocks=1, scalar_readbacks=0,
            synchronization_seconds=0., multigrid_device_seconds=0., preconditioner_enqueue_seconds=0.)
        return 4, initial, options["absolute_tolerance"]

    monkeypatch.setattr(RestartedFGMRES3D, "solve", stall_second_solve)
    shape, fields, exact = strip_problem(shape=(1, 4, 8))
    nonlinear = NPF662NewtonControls(steady_initial_shift=.5, ptc_recovery_fraction=1.)
    hierarchy = NPF662KCycleControls(levels=3, coefficient_state="current", cached_line_factors=True)
    with groundwater_model(solver_device, shape, **fields) as model:
        model._mf6_backtracking = (2, 1.05, .1, .1)
        head, info = model.solve(unconfined=True, npf_cell_type=1, top_elevation=2.,
            npf_kcycle_controls=hierarchy, npf_newton_controls=nonlinear, krylov_restart=8, max_outer=100)
        assert info["converged"] and info["physical_acceptance"]["production_accepted"]
        assert info["ptc_recovery_attempts"] == info["ptc_recovery_updates"] == 1
        retry = next(attempt for row in info["outer_history"] for attempt in row["attempts"]
                     if attempt.get("preconditioner") == "ptc_retry")
        assert retry["trigger"] == "inadequate_linear_progress"
        assert retry["correction_shift"] == pytest.approx(.5)
        np.testing.assert_allclose(head, exact, rtol=0., atol=1e-6)
def _check_resident_history_preserves_floating_datum(*, solver_device, mode):
    """Preserve the previous physical mean in a sourced closed aquifer.

    :param solver_device: Warp execution backend.
    :param mode: Public endpoint verification mode.
    :return: None.
    """
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    initial = np.full((1, 1, 3), 10.)
    conductivity = np.array([[[.01, 1., 10.]]])
    rates = np.array([[[.2, -.2, 0.]]])
    base = dict(ss=0., sy=0., acceptance_mode=mode,
                acceptance_interval=2 if mode == 'periodic' else None)

    def build(*, head, source):
        """Construct the same confined three-cell system for each replay."""
        model = WarpDarcySolver3D(nx=3, ny=1, nz=1, dx=10., dy=10., device=solver_device,
                                   formulation='mf6_6_6_2_npf', implementation='fast', solver='kcycle')
        model.build_from_layers(z_interfaces=np.concatenate((np.full_like(initial, 15.), np.zeros_like(initial))),
            kx_field=conductivity, ky_field=conductivity, kz_field=conductivity, rhs=source,
            active=np.ones_like(initial, dtype=bool), bc_mask=np.zeros_like(initial, dtype=bool),
            bc_values=initial, initial_head=head)
        return model

    with build(head=initial, source=rates) as model:
        continuous, info = model.solve_transient_npf(head_prev=initial, dt=[1., 2.],
            source_factors=[0., 1.], **base)
        assert info['converged']
    with build(head=initial, source=rates) as model:
        initial_step, first = model.solve_transient_npf(head_prev=initial, dt=1., source_factors=[0.], **base)
        split, second = model.solve_transient_npf(head_prev=first['accepted_head'], dt=2.,
            acceptance_step=2, **base)
        assert first['converged'] and second['converged']
    with build(head=initial_step[-1], source=rates) as model:
        resumed, restart = model.solve_transient_npf(head_prev=initial_step[-1], dt=2.,
            acceptance_step=2, **base)
        assert restart['converged']
    with build(head=initial, source=np.zeros_like(rates)) as model:
        previous, first = model.solve(head_prev=initial, dt=1., transient=True, **base)
        assert first['converged']
    with build(head=previous, source=rates) as model:
        individual, second = model.solve(head_prev=previous, dt=2., transient=True, acceptance_step=2, **base)
        assert second['converged']
    assert continuous[-1].mean() == pytest.approx(10., abs=1.e-10)
    for result in (split[-1], resumed[-1], individual):
        np.testing.assert_allclose(continuous[-1], result, atol=1.e-8, rtol=0.)
