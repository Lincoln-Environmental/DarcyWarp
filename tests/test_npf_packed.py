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


@pytest.mark.parametrize("nz", [1, 3])
def test_galerkin_and_symmetric_inverse(nz):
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
    mg = PackedHierarchy(w, NPF662KCycleControls())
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
