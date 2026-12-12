# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parallel inlet corrections for rectangular SFR networks."""
from weakref import proxy

import numpy as np
import warp as wp

from .sfr_kernels import (ChannelData, PackedSections, ReachConnections, ReachModes, SurfaceWater,
                          _rectangular_surface_solution, _route_reach)


@wp.kernel(enable_backward=False)
def local_solutions(guess: wp.array(dtype=wp.float64), geometry: wp.array2d(dtype=wp.float64),
                    independent: ReachConnections, heads: wp.array(dtype=wp.float64),
                    cells: wp.array(dtype=wp.int32), surface: SurfaceWater, units: wp.float64,
                    tolerance: wp.float64, limit: int, channel: ChannelData, sections: PackedSections,
                    modes: ReachModes, depth: wp.array(dtype=wp.float64), inlet: wp.array(dtype=wp.float64),
                    outlet: wp.array(dtype=wp.float64), exchange: wp.array(dtype=wp.float64),
                    errors: wp.array(dtype=wp.int32), diagnostics: wp.array(dtype=wp.vec3d),
                    remainder_slope: wp.array(dtype=wp.float64), diversion_slope: wp.array(dtype=wp.float64)):
    """Solve each reach at its estimated inlet and differentiate the outlet allocation.

    :param guess: Estimated total inlet supply.
    :param geometry: Physical reach parameters.
    :param independent: Original diversions and empty incoming adjacency.
    :param heads: Mapped aquifer heads.
    :param cells: Mapping into heads.
    :param surface: Surface forcing and realized budgets.
    :param units: Manning unit conversion.
    :param tolerance: Native depth tolerance.
    :param limit: Native reach iteration limit.
    :param channel: Channel state for the existing reach solver.
    :param sections: Packed rectangular sections.
    :param modes: Reach status and prescribed stages.
    :param depth: Computed reach depths.
    :param inlet: Realized inlet discharge.
    :param outlet: Computed outlet discharge.
    :param exchange: Aquifer-to-stream flux.
    :param errors: Reach convergence flags.
    :param diagnostics: Physical routing diagnostics.
    :param remainder_slope: Estimated ordinary outlet derivative.
    :param diversion_slope: Estimated diversion derivatives.
    :return: None.
    """
    i = wp.tid()
    _route_reach(i, geometry, independent, heads, cells, guess, surface, units, tolerance, limit,
                 channel, sections, modes, depth, inlet, outlet, exchange, errors, diagnostics, True, False)
    qu = inlet[i]
    remaining = outlet[i]
    slope = wp.float64(0.)
    if modes.status[i] != 0:
        perturb = wp.float64(1.e-6) * wp.max(wp.float64(1.), qu)
        cell = cells[i]
        h = geometry[i, 2]
        if cell >= 0:
            h = heads[cell]
        shifted = _rectangular_surface_solution(i, h, geometry, cell >= 0, qu + perturb, surface.forcing[i],
                                               units, tolerance, limit, channel, sections, modes).hydraulic
        if shifted[5] == wp.float64(0.):
            slope = wp.clamp((shifted[1] - remaining) / perturb, wp.float64(-1.), wp.float64(1.))
    for j in range(independent.diversion_offsets[i], independent.diversion_offsets[i + 1]):
        d = wp.float64(0.)
        if modes.status[independent.diversion_targets[j]] != 0:
            target = independent.diversion_values[j]
            priority = independent.diversion_priorities[j]
            if priority == 2:
                d = slope * target
            elif (priority == 1 and remaining > target) or (priority == 4 and remaining < target):
                d = slope
        diversion_slope[j] = d
        slope -= d
        remaining -= independent.diversion_rates[j]
    remainder_slope[i] = slope


@wp.kernel(enable_backward=False)
def balance_inlets(links: ReachConnections, modes: ReachModes, inflow: wp.array(dtype=wp.float64),
                   inlet: wp.array(dtype=wp.float64), remainder_slope: wp.array(dtype=wp.float64),
                   diversion_slope: wp.array(dtype=wp.float64), weights: wp.array(dtype=wp.float64),
                   defect: wp.array(dtype=wp.float64), pending: wp.array(dtype=wp.int32)):
    """Assemble the nonlinear flow defect and its local edge sensitivities.

    :param links: Physical edges and provisional outlet allocations.
    :param modes: Reach status.
    :param inflow: External inlet supply per reach.
    :param inlet: Supply used in the provisional reach solution.
    :param remainder_slope: Ordinary outlet sensitivity to inlet supply.
    :param diversion_slope: Per-diversion sensitivity.
    :param weights: Edge entries of the linearized inlet map.
    :param defect: Physical inflow less provisional inflow.
    :param pending: Flag requesting another correction or an ordered sweep.
    :return: None.
    """
    i = wp.tid()
    q = inflow[i]
    for j in range(links.offsets[i], links.offsets[i + 1]):
        rate = wp.float64(0.)
        slope = wp.float64(0.)
        if modes.status[i] != 0:
            d = links.diversion_indices[j]
            parent = links.parents[j]
            if d >= 0:
                rate = links.diversion_rates[d]
                slope = diversion_slope[d]
            else:
                rate = links.remaining[parent] * links.fractions[j]
                slope = remainder_slope[parent] * links.fractions[j]
        links.edge_rates[j] = rate
        weights[j] = slope
        q += rate
    if modes.status[i] == 0:
        q = wp.float64(0.)
    defect[i] = q - inlet[i]
    # In a DAG, exact inlet equality at every reach proves the ordered
    # solution by induction. Otherwise repair in topological order.
    if not wp.isfinite(q) or q != inlet[i]:
        wp.atomic_max(pending, 0, 1)


@wp.kernel(enable_backward=False)
def compose_weights(pair: wp.array(dtype=wp.vec2i), old: wp.array(dtype=wp.float64),
                    updated: wp.array(dtype=wp.float64)):
    """Compose two path sensitivities for the doubled upstream distance.

    :param pair: Indices of adjacent half-paths.
    :param old: Half-path sensitivities.
    :param updated: Full-path sensitivities.
    :return: None.
    """
    i = wp.tid()
    updated[i] = old[pair[i][0]] * old[pair[i][1]]


@wp.kernel(enable_backward=False)
def upstream_sum(offsets: wp.array(dtype=wp.int32), sources: wp.array(dtype=wp.int32),
                 weight: wp.array(dtype=wp.float64), old: wp.array(dtype=wp.float64),
                 updated: wp.array(dtype=wp.float64)):
    """Apply one sparse factor of the triangular inlet correction.

    :param offsets: Start of each receiving reach's path list.
    :param sources: Upstream endpoints of the paths.
    :param weight: Sensitivity along each path.
    :param old: Inlet corrections spanning shorter paths.
    :param updated: Accumulated correction after doubling the span.
    :return: None.
    """
    i = wp.tid()
    value = old[i]
    for j in range(offsets[i], offsets[i + 1]):
        value += weight[j] * old[sources[j]]
    updated[i] = value


@wp.kernel(enable_backward=False)
def count_fallback(count: wp.array(dtype=wp.int32)):
    """Count an ordered repair inside the conditional CUDA graph.

    :param count: Per-timestep repair count.
    :return: None.
    """
    count[0] += 1


@wp.kernel(enable_backward=False)
def correct_inlets(inlet: wp.array(dtype=wp.float64), correction: wp.array(dtype=wp.float64),
                   guess: wp.array(dtype=wp.float64)):
    """Update the provisional nonnegative reach supply.

    :param inlet: Current inlet discharge.
    :param correction: Propagated change in inlet discharge.
    :param guess: New provisional inlet.
    :return: None.
    """
    i = wp.tid()
    guess[i] = wp.max(wp.float64(0.), inlet[i] + correction[i])


def doubled_paths(*, predecessors, path_limit):
    """Build powers of a DAG adjacency up to its depth or the scratch bound.

    :param predecessors: Ordered incoming edges for every reach.
    :param path_limit: Maximum total number of stored path entries.
    :return: CSR path factors, or None for excessive fill.
    """
    rows = [[edge[0] for edge in row] for row in predecessors]
    factors = []
    pair = []
    while any(rows):
        offsets = np.zeros(len(rows) + 1, dtype=np.int32)
        np.cumsum([len(row) for row in rows], out=offsets[1:])
        sources = [source for row in rows for source in row]
        path_limit -= len(sources)
        if path_limit < 0:
            return None
        factors.append((offsets, sources, pair))
        following = []
        pair = []
        for i, row in enumerate(rows):
            new = []
            for a, mid in enumerate(row, start=int(offsets[i])):
                if len(pair) + len(rows[mid]) > path_limit:
                    return None
                for b, source in enumerate(rows[mid], start=int(offsets[mid])):
                    pair.append((a, b))
                    new.append(source)
            following.append(new)
        rows = following
    return factors


class ParallelInlets:
    """Solve the local reach problems concurrently, with bounded propagation scratch."""

    def __init__(self, *, router, factors):
        """Allocate fixed-size routing scratch.

        :param router: Owning physical router.
        :param factors: Bounded DAG path factors in order of doubling distance.
        :return: None.
        """
        self.router = proxy(router)
        device = router.device
        self.guess = wp.zeros_like(router.upstream)
        self.slope = wp.empty_like(self.guess)
        self.diversion = wp.empty_like(router.connections.diversion_rates)
        self.defect = wp.empty_like(self.guess)
        self.work = wp.empty_like(self.guess)
        self.fallbacks = wp.zeros(1, dtype=wp.int32, device=device)
        self.pending = wp.zeros(1, dtype=wp.int32, device=device)
        self.independent = ReachConnections()
        for name in ReachConnections.vars:
            setattr(self.independent, name, getattr(router.connections, name))
        self.independent.offsets = wp.zeros(router.count + 1, dtype=wp.int32, device=device)
        self.factors = []
        for offsets, sources, pairs in factors:
            self.factors.append((wp.array(data=offsets, dtype=wp.int32, device=device),
                wp.array(data=sources, dtype=wp.int32, device=device),
                wp.array(data=np.asarray(pairs, dtype=np.int32).reshape(-1, 2), dtype=wp.vec2i, device=device),
                wp.empty(len(sources), dtype=wp.float64, device=device)))
        self.graph = None

    def _evaluate(self):
        """Enqueue the independent hydraulic solves and measure inlet defects.

        :return: None.
        """
        r = self.router
        wp.launch(kernel=local_solutions, dim=r.count, device=r.device,
            inputs=[self.guess, r.inputs[0], self.independent, r.head, r.inputs[3], r.surface, *r.inputs[6:],
                    r.depth, r.upstream, r.outflow, r.exchange, r.errors, r.diagnostics, self.slope, self.diversion])
        self.pending.zero_()
        wp.launch(kernel=balance_inlets, dim=r.count, device=r.device,
                  inputs=[r.connections, r.modes, r.inflow, r.upstream, self.slope, self.diversion,
                          self.factors[0][3], self.defect, self.pending])

    def _correct(self):
        """Propagate the defect through the linearized DAG and re-evaluate.

        For a strictly triangular inlet Jacobian A, the finite product of
        (I + A), (I + A²), ... applies the inverse of (I - A).

        :return: None.
        """
        r = self.router
        old, new = self.defect, self.work
        previous = self.factors[0][3]
        for offsets, sources, pairs, weights in self.factors:
            if pairs.size:
                wp.launch(kernel=compose_weights, dim=pairs.size, device=r.device, inputs=[pairs, previous, weights])
            wp.launch(kernel=upstream_sum, dim=r.count, device=r.device, inputs=[offsets, sources, weights, old, new])
            previous = weights
            old, new = new, old
        wp.launch(kernel=correct_inlets, dim=r.count, device=r.device, inputs=[r.upstream, old, self.guess])
        self._evaluate()

    def _ordered_fallback(self):
        """Recheck all inlets in order, recomputing any affected downstream solutions.

        :return: None.
        """
        wp.launch(kernel=count_fallback, dim=1, device=self.router.device, inputs=[self.fallbacks])
        self.router._launch(reuse_inlet=True)

    def route(self):
        """Launch bounded inlet corrections and perform an ordered sweep on failure.

        :return: None.
        """
        r = self.router
        if self.graph is None:
            with wp.ScopedCapture(device=r.device) as capture:
                wp.copy(dest=self.guess, src=r.upstream)
                self._evaluate()
                for unused in range(5):
                    wp.capture_if(condition=self.pending, on_true=self._correct)
                wp.capture_if(condition=self.pending, on_true=self._ordered_fallback)
            self.graph = capture.graph
        wp.capture_launch(graph=self.graph)
