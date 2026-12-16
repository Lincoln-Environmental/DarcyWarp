# Refining a grid around wells and streams

For a layered groundwater model, start with **rectilinear DIS**. A well can
sit in a small cell while the rest of the domain uses progressively larger
cells. Every narrow row and column crosses the whole domain. A long diagonal
stream can therefore make most of a DIS grid fine. Check the cell count
before constructing layer arrays.

![A fine uniform mesh, a stretched rectangular mesh, blocks and a quadtree around the same well and stream](grid_refinement.png)

## Build and solve

Install `python -m pip install -e ".[grid,mf6]"` from a checkout. Shapely 2 is
needed for the feature builder, local geometry and polygon overlays. Importing
a DIS workspace or passing widths directly to the solver needs no GIS library.

The following example uses metres, days and one 10 m confined layer.
The pumping rate is a signed volume per day. The bed conductance per metre is
bed conductivity times channel width divided by bed thickness.

```python
import numpy as np
from DARCY_WARP_PACKAGE import GridBuilder, Model3DInputs

well = (835., 525.)
stream = [(150., 420.), (750., 580.), (1450., 650.)]
builder = GridBuilder(extent=(0., 0., 1600., 1200.), base_size=50.)
builder.refine_points([well], cell_size=10., radius=75.)
builder.refine_lines([stream], cell_size=20., buffer=25.)
grid = builder.build(max_growth_ratio=1.5, max_cells=100_000)
print(grid.summary(layers=1))

shape = (1, grid.ny, grid.nx)
k = np.full(shape, 20.)
fixed = np.zeros(shape, dtype=bool)
fixed[:, :, [0, -1]] = True
z = np.broadcast_to(np.array([10., 0.])[:, None, None], (2, *shape[1:]))
wells = grid.well_entries([(*well, 0, -500.)])
model = Model3DInputs(dx=grid.delr, dy=grid.delc, z_interfaces=z,
    active=np.ones(shape), bc_mask=fixed, bc_values=np.full(shape, 12.),
    initial_head=np.full(shape, 12.), kx=k, ky=k, kz=k, wel_entries=wells)
rivers = grid.line_entries(stream, layer=0, conductance_per_length=0.4,
                           levels=lambda s: (12. - 0.0001*s, 8.))
with model.build_solver(device="cpu") as solver:
    solver.update_riv_entries(rivers)
    head, info = solver.solve(acceptance_mode="independent")
    if not info["converged"]:
        raise RuntimeError(info["stop_reason"])
    print(head[wells[0][0]])
```

Use `device="cuda:0"` on a CUDA machine. For existing array-based code,
pass `**grid.solver_kwargs` to `WarpDarcySolver3D` along with `nz`,
`formulation="mf6_6_6_2_npf"` and `implementation="fast"`. Call
`build_from_layers` with explicit interfaces. Scalar widths and old
uniform `.dw` setups still work. The legacy Cartesian builder and the
standalone 2D solver keep their original uniform-grid requirements.

## Spatial conventions and transfer

- Use projected coordinates in one length unit. The extent is
  `(xmin, ymin, xmax, ymax)`. The origin is at the lower left, column zero
  is west and row zero is north, as in MF6 DIS. `delr` has one width per
  column and `delc` one height per row. `world_to_cell(x, y)` returns
  zero-based row and column. Points exactly on an interior edge go east
  or south. Use `row_order="decreasing_y"` for transport or heat receipts
  in this orientation. Native imports preserve row order and the DIS
  origin and angle. The spatial helper `imported_model.grid` requires
  unrotated coordinates.
- `refine_points`, `refine_lines` and `refine_polygons` accept iterables of
  coordinate pairs, polylines and polygon rings respectively, or corresponding
  Shapely objects. Requests are clipped, projected onto both axes and combined
  by minimum size. The builder pads each projection by one target width and
  limits adjacent growth by integrating a piecewise linear spacing function.
  It attempts to centre one finest well, breaking ties by x then y. Domain
  edges and the growth limit take precedence. With a growth limit of one,
  the finest requested spacing applies across the domain.
- `summary(layers=..., bytes_per_cell=...)` reports total cells, maximum
  plan aspect ratio and an optional byte estimate. Use bytes per cell measured
  on your own solver, precision, history length and device. `max_cells` caps
  cells per layer. The builder warns above four times the base grid count.
- Use `grid.remap(field, source=old_grid)` for a conservative area mean
  such as recharge depth, or `extensive=True` to partition a distributed
  total by area. Both grids must cover the same extent. Supply finite
  fields in (..., row, column) order. Reconstruct geology, IDOMAIN, CHD,
  screen assignments and barriers from their physical definitions. An area
  mean of K need not preserve effective transmissivity.
- Relocate wells from coordinates and preserve each screened volumetric
  rate. For DRN and RIV use `line_entries` with a function of distance from
  the original upstream end returning `(elevation,)` or `(stage, bottom)`.
  For GHB sum conductances and conductance-weighted external heads per cell.
  Imported list conductances are already integrated and stay unchanged.
  `intersect_polygon` gives row, column and overlap area arrays.
- For a single directed channel use `grid.stream_network(stream, layer=0,
  upstream_bed=10., slope=.001, width=3., bed_k=.1, bed_thickness=.5,
  manning_n=.035)` to create a chain of native SFR reaches. Recompute
  downstream routing and forcing from the original network for confluences,
  diversions or gaps. A clipped line retains upstream chainage. Multiple
  visits to a cell remain separate reaches. No feature positions can be
  recovered automatically from coarse MF6 cell IDs alone.

## Numerical implementation

Across an x face of span W the full-thickness conductance is
`W / (dx_left/(2 Kx_left b_left) + dx_right/(2 Kx_right b_right))`.
The y direction uses both row heights and the column width. Vertical faces
and pass-through links use the shared plan area. The two cells see equal
and opposite fluxes. Existing NPF saturation, HFB, STO and active-cell
rules still apply.

Assembly computes the reciprocal face arrays once per geometry or K update.
The seven-point operator and K-cycle keep their structured indices. Stretched
storage coefficients absorb area on upload, allowing the existing Warp kernel
to use the scalar time multiplier. Scheduled recharge uses one persistent area
per receiving column. The adjoint uses one-dimensional widths for conductivity
and physical storage derivatives. The packed and dense solvers share the
same physical faces. Very high aspect ratios can increase Krylov iterations.
Compare accepted budgets and iteration counts before committing to a large run.

## Local refinement prototypes

`builder.build_local(method="quadtree")` splits intersected cells into four.
`method="blocks", block_size=2` refines complete tiles of 2 by 2 base cells.
Both enforce at most one level of difference across a face. These two layouts
share a **single-layer, steady confined** solver in
`DARCY_WARP_PACKAGE.local_refinement.LocalConfinedSolver`. Inputs are
transmissivity, a prescribed-head mask, volumetric sources and optionally
linear boundary conductance and stage. Keep stresses off prescribed cells.
The host builds the exchange graph. Warp retains the sparse matrix, Jacobi
preconditioner and vectors across right-hand sides and runs conjugate gradients
with CUDA graph support. The returned face flux is positive east or north.
Residuals at prescribed cells are balancing reactions with the opposite
sign to required external injection.

At a split face the two fine heads form one conductance-weighted mean.
Using the mean normal drop cancels the tangential component of a linear
field in homogeneous material. Each exchange enters the two owner equations
with opposite signs. This approximation can smooth flux variations across a
coarse face. Test convergence near sharp contrasts or a well close to a
transition. The prototypes share a sparse solve and do not implement
nested GWF models, general XT3D physics, nonlinear packages or SFR routing.
Use `**local_grid.disv()` for a FloPy DISV comparison. The production
importer continues to accept DIS only.

## Reproduce the checks

Run `python -m examples.grid_refinement` from a checkout. Recreate the plot
with `from examples.grid_refinement import plot_layouts` followed by
`plot_layouts("docs/grid_refinement.png")`.

The example pumps 500 m³/day beside a constant-stage, fully connected
stream. It uses 200 m²/day transmissivity and the same physical side
boundaries on all grids. Every layout resolves 1,533.89 m of channel.
Warp CPU results for this synthetic case follow.

| Layout | Cells | Well cell drawdown (m) | Stream loss (m³/day) | Iterations |
|---|---:|---:|---:|---:|
| Uniform fine | 12,288 | 2.256 | 207.60 | 19 |
| Rectilinear | 9,204 | 2.254 | 207.60 | 30 |
| Blocks | 3,000 | 2.257 | 207.69 | 310 |
| Quadtree | 1,875 | 2.261 | 207.67 | 250 |

Iteration costs differ between the structured K-cycle and sparse Jacobi
solvers. These counts do not predict CUDA runtime. The fine grid is a
discretisation comparison. Well cell head also depends on cell dimensions.

Run `python -m pytest -q tests/test_grid_refinement.py tests/test_local_refinement.py
tests/test_native_parity.py tests/test_mf6_import.py tests/test_sfr_port.py`
with MODFLOW 6.6.2 on PATH. Set `DARCYWARP_TEST_CPU_ONLY=1` for Warp CPU.
The Theis test uses 20 backward Euler steps over 0.5 days, comparing
drawdown at the cell centre nearest 50 m to the analytical value at that
centre. Reducing the target from 50 to 10 m decreased relative error
from 2.63% to 0.57%. The local tests compare a linear field with native
DISV/XT3D and check all exchange fluxes and free-cell residuals.

See the MF6 [DIS](https://modflow6.readthedocs.io/en/latest/_mf6io/gwf-dis.html)
and [DISV](https://modflow6.readthedocs.io/en/latest/_mf6io/gwf-disv.html)
input guides, [XT3D comparison](https://modflow6-examples.readthedocs.io/en/latest/_examples/ex-gwf-u1disv.html)
and [nested stream example](https://modflow6-examples.readthedocs.io/en/latest/_examples/ex-gwf-lgr.html).
