# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conservative remeshing at accepted hydraulic time boundaries."""

import numpy as np

from ._refined_transport import DarcyTransport, LeafHeat, _stored_volume
from .refinement import GridBuilder


def adapt_grid(
    grid,
    indicator,
    *,
    threshold,
    base_size,
    cell_size,
    buffer=0.0,
    method="quadtree",
    block_size=2,
    **options,
):
    """Rebuild the horizontal grid over the footprint of marked cells.

    Cells with indicator >= threshold in any layer are marked. Unmarked
    regions may coarsen back to base_size. Use the next period's stresses
    in the new flow model and remap the previous head with grid.remap.
    """
    from shapely import box

    a = np.asarray(indicator, float)
    shape = grid.cell_areas.shape
    if a.shape[-len(shape) :] != shape or not np.isfinite(a).all() or not np.isfinite(threshold):
        raise ValueError("Expected finite indicators on the current grid")
    mark = np.any(a.reshape(-1, *shape) >= threshold, axis=0).ravel()
    builder = GridBuilder(extent=grid.extent, base_size=base_size)
    if mark.any():
        if len(shape) == 1:
            centres = grid.centres
            widths = grid.widths
        else:
            centres = np.stack(np.meshgrid(grid.x_centres, grid.y_centres), axis=-1).reshape(-1, 2)
            widths = np.stack(np.meshgrid(grid.delr, grid.delc), axis=-1).reshape(-1, 2)
        lo = centres[mark] - widths[mark] / 2
        hi = centres[mark] + widths[mark] / 2
        if not np.isfinite(buffer) or buffer < 0.0:
            raise ValueError("Expected a nonnegative buffer")
        builder.refine_polygons(box(*(lo - buffer).T, *(hi + buffer).T), cell_size=cell_size)
    return builder.build(method=method, block_size=block_size, **options)


def transfer_state(source, target, *, old_grid, new_grid, receipt):
    """Transfer a committed solute or heat state into a fresh compatible solver.

    Remap water and total mass or energy as extensive quantities. A change
    in solid heat capacity therefore changes temperature, not energy. The
    first new water interval must start at the remeshing time.
    """
    if type(source) is not type(target) or not isinstance(source, (DarcyTransport, LeafHeat)):
        raise TypeError("Supply matching DarcyTransport or RefinedHeat instances")
    if source._inventory is None or target._inventory is not None or target is source:
        raise ValueError("Require a committed source and a fresh target")
    if source.storage != target.storage or source.unit != target.unit:
        raise ValueError("Keep storage conventions and hydraulic units fixed")
    target.domain.rates(receipt)
    for grid, solver in ((old_grid, source), (new_grid, target)):
        if grid.cell_areas.shape != solver.shape[1:] or not np.allclose(
            grid.cell_areas, solver.domain.area
        ):
            raise ValueError("Remap geometry differs from solver")
        plan = solver.domain.plan
        if solver.domain.mesh is not None and (
            not np.array_equal(plan.centres, grid.centres)
            or not np.array_equal(plan.widths, grid.widths)
        ):
            raise ValueError("Remap cells differ from hydraulic plan")
    if source.shape[0] != target.shape[0]:
        raise ValueError("Regridding preserves vertical layer count")

    def move(x):
        return new_grid.remap(x, source=old_grid, extensive=True)

    inventory = move(source._inventory)
    if target.storage == "mobile":
        expected = _stored_volume(receipt, target.porosity * target.domain.area, "start")
        if not np.allclose(inventory, expected, rtol=1.0e-10, atol=1.0e-12):
            raise ValueError("New hydraulic state has a different mobile water inventory")
    content = (source._inventory + source.solid) * source._state * getattr(
        source, "cw", 1.0
    ) + source._retained
    total = move(content)
    if (inventory[~target.active] != 0.0).any() or (total[~target.active] != 0.0).any():
        raise ValueError("Regridding would discard water, mass or heat in inactive cells")
    capacity = (inventory + target.solid) * getattr(target, "cw", 1.0)
    field = np.divide(total, capacity, out=np.zeros_like(total), where=capacity > 0.0)
    retained = np.where(capacity > 0.0, 0.0, total)
    for a, b in ((source._inventory, inventory), (content, field * capacity + retained)):
        if abs(a.sum() - b.sum()) > 1.0e-11 * max(1.0, abs(a).sum()):
            raise ValueError("Remap failed its conservation check")
    target._state = field
    target._inventory = inventory
    target._retained = retained
    target._last_head = receipt.head_start
    target.time_s = source.time_s
    return target
