# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conservative DISV face operators on extruded, axis-aligned leaf grids.

The horizontal reconstruction specialises the MODFLOW 6.6.2 XT3D method
(USGS TM 6-A56, Xt3dAlgorithm.f90, abwts/abhats/qconds) to diagonal K.
With no tensor rotation the vertical gradient decouples. Only connections
with a tangential offset need the neighbouring horizontal gradients.
"""

import numpy as np
from scipy import sparse


def _incidence(left, right, size):
    n = left.size
    return sparse.csr_matrix(
        (np.tile([1.0, -1.0], n), np.column_stack((left, right)).ravel(), np.arange(0, 2 * n + 1, 2)),
        shape=(n, size),
    )


def _half_faces(cells, primary, incidence, directions, length, normal, distance, area_k, sign):
    """One-sided normal flux per unit primary drop and secondary drops."""
    c = sign * directions[primary]
    t = np.column_stack((-c[:, 1], c[:, 0]))
    neighbours = incidence[:, cells].T.tocsr()
    owner = np.repeat(np.arange(len(cells)), np.diff(neighbours.indptr))
    keep = neighbours.indices != primary[owner]
    owner, edge, orientation = owner[keep], neighbours.indices[keep], neighbours.data[keep]
    v = directions[edge] * orientation[:, None]
    along = np.einsum("ij,ij->i", v, c[owner])
    across = np.einsum("ij,ij->i", v, t[owner])
    # Infer the tangential component from other centre-to-centre drops.
    # Weight each sample by distance from the primary face intersection.
    delta = 0.5 * length[edge, None] * v - distance[owner, None] * c[owner]
    omega = np.abs(across) * np.linalg.norm(delta, axis=1)

    def total(values):
        return np.bincount(owner, weights=values, minlength=len(primary))

    beta = ((1 + 1e-10) * total(omega)[owner] - omega) * across
    denom = total(beta * across)[owner]
    beta = np.divide(beta, denom, out=np.zeros_like(beta), where=denom > 0)
    max_component = np.zeros(len(primary))
    np.maximum.at(max_component, owner, np.abs(across))
    beta *= np.minimum(1.0, max_component[owner] / 1.0e-10)
    rows = np.arange(len(primary))
    sigma_c = sign * area_k * c[rows, normal]
    sigma_t = sign * area_k * t[rows, normal]
    a = (sigma_c - sigma_t * total(beta * along)) / distance
    b = sigma_t[owner] * beta * orientation / length[edge]
    return a, (owner, edge, b)


def _horizontal(grid, idomain, thickness, kx, ky, unit_stencil):
    active = idomain > 0
    layer, face = np.nonzero(active[:, grid.left] & active[:, grid.right])
    west_or_south, east_or_north, axis = grid.left[face], grid.right[face], grid.axis[face]
    left, right = grid.n * layer + west_or_south, grid.n * layer + east_or_north
    conn = _incidence(left, right, active.size)
    kl = np.where(axis == 0, kx[layer, west_or_south], ky[layer, west_or_south])
    kr = np.where(axis == 0, kx[layer, east_or_north], ky[layer, east_or_north])
    dl, dr = grid.widths[west_or_south, axis] / 2, grid.widths[east_or_north, axis] / 2
    # GWF NEWTON uses a shared full thickness for the two half faces.
    area = 0.5 * grid.span[face] * (thickness[layer, west_or_south] + thickness[layer, east_or_north])
    diagonal = area / (dl / kl + dr / kr)
    fraction = dl / (dl + dr) if unit_stencil else None
    split = np.flatnonzero(grid.level[west_or_south] != grid.level[east_or_north])
    if not split.size:
        return (
            left,
            right,
            axis,
            fraction,
            sparse.diags(diagonal, shape=(left.size, left.size), format="csr"),
        )

    vectors = grid.centres[east_or_north] - grid.centres[west_or_south]
    length = np.linalg.norm(vectors, axis=1)
    direction = vectors / length[:, None]
    scale = length[split] / (dl + dr)[split]
    args = (split, conn, direction, length, axis[split])
    a, (i, j, b) = _half_faces(left[split], *args, scale * dl[split], (area * kl)[split], 1)
    c, (m, n, d) = _half_faces(right[split], *args, scale * dr[split], (area * kr)[split], -1)
    # Eliminate the common face head, enforcing continuity of the flux.
    diagonal[split] = a * c / (a + c)
    if unit_stencil:
        # With scalar coefficients each entire XT3D row scales by the
        # weighted harmonic mean. Both half-stencils scale with their own K.
        fraction[split] = c / (a + c)
    other = sparse.csr_matrix(
        (np.r_[b * (c / (a + c))[i], -d * (a / (a + c))[m]], (np.r_[split[i], split[m]], np.r_[j, n])),
        shape=(len(left), len(left)),
    )
    return left, right, axis, fraction, (sparse.diags(diagonal) + other).tocsr()


def _vertical(grid, idomain, thickness, kz):
    """IDOMAIN < 0 passes through. Zero breaks a column."""
    last = np.full(grid.n, -1, dtype=int)
    upper, lower = [], []
    for k, row in enumerate(idomain):
        valid = row > 0
        connected = valid & (last >= 0)
        upper.append(last[connected])
        lower.append(k * grid.n + np.flatnonzero(connected))
        last[row == 0] = -1
        last[valid] = k * grid.n + np.flatnonzero(valid)
    left, right = np.concatenate(upper), np.concatenate(lower)
    dz, kv = thickness.ravel(), kz.ravel()
    c = 2 * grid.areas[left % grid.n] / (dz[left] / kv[left] + dz[right] / kv[right])
    # DISV XT3D partitions the full centre distance in proportion to the
    # owning half thicknesses (Disv.connection_vector, xt3d_load). A skipped
    # interval with nonzero thickness therefore lengthens both half paths.
    skip = right - left > grid.n
    if skip.any():
        z = np.cumsum(thickness, axis=0).ravel() - 0.5 * dz
        u, v = left[skip], right[skip]
        c[skip] *= 0.5 * (dz[u] + dz[v]) / (z[v] - z[u])
    return left, right, c


class LeafFaces:
    """One record per active connection, oriented east, north or down."""

    def __init__(self, grid, idomain, thickness, kx, ky, kz, *, unit_stencil=False):
        left, right, axis, fraction, weights = _horizontal(
            grid, idomain, thickness, kx, ky, unit_stencil
        )
        u, v, c = _vertical(grid, idomain, thickness, kz)
        if unit_stencil:
            dz = thickness.ravel()
            self.fraction = np.r_[fraction, dz[u] / (dz[u] + dz[v])]
        self.left = np.r_[left, u]
        self.right = np.r_[right, v]
        self.axis = np.r_[axis, np.full(len(u), 2, dtype=int)]
        self.incidence = _incidence(self.left, self.right, idomain.size)
        self.weights = sparse.block_diag(
            (weights, sparse.diags(c, shape=(len(c), len(c)))), format="csr"
        )
        self.weights.eliminate_zeros()

    def evaluate(self, head, saturation):
        """Compute head differences first to retain precision at high datums."""
        full = self.weights @ (self.incidence @ head)
        donor = np.where(head[self.left] > head[self.right], self.left, self.right)
        scale = np.where(self.axis < 2, saturation[donor], 1.0)
        return full * scale, scale
