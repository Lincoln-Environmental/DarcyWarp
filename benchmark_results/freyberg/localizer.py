"""Horizontal Gaspari-Cohn localization for the Freyberg IES comparison."""

import numpy as np
import pyemu
from scipy.spatial.distance import cdist

from freyberg.design import MONTHS


def taper(distance):
    """Gaspari-Cohn fifth-order taper with compact support at ten cells."""
    r = np.asarray(distance, dtype=float) / 5
    w = np.zeros_like(r)
    inner = r <= 1
    x = r[inner]
    w[inner] = 1 - 5 * x**2 / 3 + 5 * x**3 / 8 + x**4 / 2 - x**5 / 4
    outer = (r > 1) & (r < 2)
    x = r[outer]
    w[outer] = (
        4 - 5 * x + 5 * x**2 / 3 + 5 * x**3 / 8 - x**4 / 2 + x**5 / 12 - 2 / (3 * x)
    )
    return w


def geometry(active, ix, *, regional=False):
    xy = np.argwhere(active)[:, 1:]
    tiles, group = np.unique(xy // 5, axis=0, return_inverse=True)
    weights = taper(cdist(xy[ix], 5 * tiles + 2))
    if not (weights.max(axis=0) > 0).all() or not (weights.max(axis=1) > 0).all():
        raise ValueError("Unconnected observations or parameter blocks")
    group = np.tile(group.reshape(-1), 3)
    if regional:
        group = np.r_[group, np.full(4, weights.shape[1])]
        weights = np.column_stack((weights, np.ones(len(ix))))
    return group, np.tile(weights, (len(MONTHS), 1))


def configure(pst, root, d, ix, pars, obs):
    group, w = geometry(d.active, ix, regional=len(pars) == 3 * d.n + 4)
    names = [f"tile{i}" for i in range(w.shape[1])]
    pst.parameter_data.loc[pars, "pargp"] = np.array(names)[group]
    pyemu.Matrix(x=w, row_names=obs, col_names=names).to_binary(str(root / "local.jcb"))
    pst.pestpp_options.update(
        ies_localizer="local.jcb",
        ies_localization_type="local_analysis",
        ies_localize_how="parameters",
    )


if __name__ == "__main__":
    import sys

    from freyberg.budget import run

    run(int(sys.argv[1]), localized=True)
