# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent MF6 6.6.2 groundwater EVT flux and tangent for structured grids."""

from dataclasses import dataclass

import numpy as np

from DARCY_WARP_PACKAGE.physics.drn_riv_3d import BoundaryTerms3D, _entry_cell_index


@dataclass(frozen=True)
class EvtEntries:
    """Owned kernels inputs for individual EVT boundaries in cell order.

    :param shape: Structured grid shape.
    :param cells: Flat owning cell index per entry.
    :param offsets: CSR entry offsets per groundwater cell.
    :param parameters: Maximum volumetric rate, surface, extinction depth and
        at-surface rate fraction, one row per entry.
    :param knot_offsets: CSR internal knot offsets per entry.
    :param knots: Depth and rate fractions at each internal knot.
    """

    shape: tuple[int, int, int]
    cells: np.ndarray
    offsets: np.ndarray
    parameters: np.ndarray
    knot_offsets: np.ndarray
    knots: np.ndarray

    def __len__(self):
        return int(self.cells.size)


def validate_evt_entries(*, entries, shape, active, fixed):
    """Validate and own conventional groundwater EVT entries.

    :param entries: Records ``(cell, max_volume_rate, surface, depth, pxdp,
        petm, surface_fraction)``. Empty knot sequences select linear EVT.
    :param shape: Structured grid shape.
    :param active: Active cell indicator.
    :param fixed: Prescribed-head cell indicator.
    :return: Packed entries, or None for absent EVT.
    """
    if entries is None:
        return None
    shape = tuple(shape)
    if isinstance(entries, EvtEntries):
        if entries.shape != shape:
            raise ValueError('EVT entries must use the owning grid shape')
        packed = entries
    else:
        if not len(entries):
            return None
        cells = np.array([_entry_cell_index(record[0], shape) for record in entries], dtype=np.int64)
        flat = np.ravel_multi_index(tuple(cells.T), shape)
        order = np.argsort(flat, kind='stable')
        flat = flat[order]
        packed_parameters = []
        packed_knots = []
        knot_counts = []
        for index in order:
            unused_cell, rate, surface, depth, pxdp, petm, surface_fraction = entries[index]
            parameters = np.array([rate, surface, depth, surface_fraction], dtype=np.float64)
            if not np.isfinite(parameters).all() or rate < 0. or depth < 0.:
                raise ValueError('EVT requires finite values and nonnegative rate and extinction depth')
            depth_fractions = np.asarray(pxdp, dtype=np.float64)
            rate_fractions = np.asarray(petm, dtype=np.float64)
            if depth_fractions.ndim != 1 or depth_fractions.shape != rate_fractions.shape:
                raise ValueError('EVT depth and rate fractions must have the same one-dimensional shape')
            if (not np.isfinite(depth_fractions).all() or not np.isfinite(rate_fractions).all()
                    or np.any(depth_fractions <= 0.) or np.any(depth_fractions >= 1.)
                    or np.any(np.diff(depth_fractions) <= 0.)):
                raise ValueError('EVT internal depth fractions must increase strictly between zero and one')
            packed_parameters.append(parameters)
            knot_counts.append(depth_fractions.size)
            packed_knots.extend(zip(depth_fractions, rate_fractions, strict=True))
        offsets = np.zeros(int(np.prod(shape)) + 1, dtype=np.int32)
        np.cumsum(np.bincount(flat, minlength=offsets.size - 1), out=offsets[1:])
        knot_offsets = np.zeros(len(flat) + 1, dtype=np.int32)
        np.cumsum(knot_counts, out=knot_offsets[1:])
        parameters = np.asarray(packed_parameters, dtype=np.float64)
        knots = np.asarray(packed_knots, dtype=np.float64).reshape(-1, 2)
        for array in (flat, offsets, parameters, knot_offsets, knots):
            array.setflags(write=False)
        packed = EvtEntries(shape=shape, cells=flat, offsets=offsets, parameters=parameters,
                            knot_offsets=knot_offsets, knots=knots)
    if np.any(~np.asarray(active, dtype=bool).ravel()[packed.cells]) or np.any(
            np.asarray(fixed, dtype=bool).ravel()[packed.cells]):
        raise ValueError('EVT entries must occupy active, free cells')
    return packed


def evt_entry_terms(*, head, entries):
    """Evaluate each MF6 EVT curve independently at the given heads.

    :param head: Structured groundwater head field.
    :param entries: Validated :class:`EvtEntries`.
    :return: Signed per-entry outflows, derivatives and summed cell terms.
    """
    heads = np.asarray(head).ravel()[entries.cells]
    maxima, surface, extinction, surface_fraction = entries.parameters.T
    depth = surface - heads
    rate = np.where(heads >= surface, maxima * surface_fraction, 0.)
    tangent = np.zeros_like(rate)
    knot_count = np.diff(entries.knot_offsets)
    interval = (heads < surface) & (depth < extinction)
    linear = interval & (knot_count == 0)
    tangent[linear] = maxima[linear] / extinction[linear]
    rate[linear] = maxima[linear] - tangent[linear] * depth[linear]

    selected = np.flatnonzero(interval & (knot_count > 0))
    if selected.size:
        above_depth = np.zeros(selected.size)
        above_rate = surface_fraction[selected].copy()
        for segment in range(int(knot_count[selected].max()) + 1):
            if not selected.size:
                break
            below_depth = np.ones(selected.size)
            below_rate = np.zeros(selected.size)
            interior = segment < knot_count[selected]
            indices = entries.knot_offsets[selected[interior]] + segment
            below_depth[interior], below_rate[interior] = entries.knots[indices].T
            finish = depth[selected] <= below_depth * extinction[selected]
            rows = selected[finish]
            tangent[rows] = maxima[rows] * (above_rate[finish] - below_rate[finish]) / (
                (below_depth[finish] - above_depth[finish]) * extinction[rows])
            rate[rows] = (maxima[rows] * above_rate[finish] - tangent[rows] *
                          (depth[rows] - above_depth[finish] * extinction[rows]))
            selected = selected[~finish]
            above_depth = below_depth[~finish]
            above_rate = below_rate[~finish]

    size = int(np.prod(entries.shape))
    discharge = np.bincount(entries.cells, weights=rate, minlength=size).reshape(entries.shape)
    diagonal = np.bincount(entries.cells, weights=tangent, minlength=size).reshape(entries.shape)
    rhs = np.bincount(entries.cells, weights=tangent * heads - rate,
                     minlength=size).reshape(entries.shape)
    return rate, tangent, BoundaryTerms3D(discharge=discharge, diagonal=diagonal, rhs=rhs)


def evt_roundoff_scale(*, head, entries):
    """Return the cellwise arithmetic scale of EVT flux evaluation.

    :param head: Groundwater heads in structured grid order.
    :param entries: Validated EVT curves.
    """
    rate, tangent, unused_terms = evt_entry_terms(head=head, entries=entries)
    heads = np.asarray(head).ravel()[entries.cells]
    coordinates = np.abs(heads) + np.abs(entries.parameters[:, 1]) + entries.parameters[:, 2]
    scale = np.abs(rate) + np.abs(tangent) * coordinates
    return np.bincount(entries.cells, weights=scale, minlength=np.size(head)).reshape(entries.shape)
