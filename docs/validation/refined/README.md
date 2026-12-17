# Data behind the grid refinement report

[Open the PDF](../../refined_validation.pdf) or follow the
[reproduction instructions](../../refined_workflows.md#reproduce-the-validation).
Each NumPy archive contains the same quantities for one grid design.
The comparison driver reads all cells and all output times before storing
the selected profiles and time series used in the figures.

```python
import numpy as np

with np.load("quadtree.npz", allow_pickle=False) as data:
    print(data.files)
    # Pumped-cell temperature differences over the six stress periods.
    print(data["transient"][2] - data["native"][2])
```

| Array | Axes and values |
|---|---|
| `pumping` | 80 times by 10 columns. Four computed drawdowns in metres (east, west, north, south), four corresponding analytical values, then computed and exact depletion in m³/day. Times are multiples of 0.15 h. |
| `transient`, `native` | DarcyWarp and MF6 at the pumped cell. Rows are head (m), concentration (mass/m³), temperature (°C). Columns are six 3 h intervals. |
| `hydraulic_forcing` | One row per stress period. Columns are stream stage (m), gross withdrawal (m³/day), stream concentration and stream temperature. |
| `channel`, `channel_native` | DarcyWarp and MF6. Axes are scalar (concentration, temperature), time (86.4 s increments) and reach. |
| `mixed_reaches`, `mixed_reaches_native` | The same channel experiment with gaining and losing reaches. |
| `distance` | Distance in metres to the centre of each reach. |
| `recharge` | Eight times by two solutions (analytical, numerical mean) by three fields (head, concentration, temperature) on the 10 m base mesh. |
| `recharge_native` | MF6 means for the same eight daily outputs and three fields. |
| `plume` | One column per cell. Rows are east and north coordinates (m), analytical concentration, upwind concentration and limited MUSCL concentration. |
| `tensor` | One column per cell. Rows are east and north coordinates (m), exact normalised pulse, computed solute, normalised heat, exact slab temperature and computed slab temperature. |

## Diagnostics

`metrics.json` records the verified MF6 SHA-256 digest and package versions.
The three-component error vectors for transient and recharge tests are
maximum absolute head, concentration and temperature errors. The channel
vectors append the reach concentration and temperature errors. Resident
balance entries are maximum water residual norm in m³/day, integrated
mass error and power error in W. `recharge` contains errors against the
analytical solution with the 1 m and 10 m base sizes respectively.
`pumping` gives final relative drawdown and depletion errors as fractions.
`plume` gives area-weighted RMS errors for upwind then MUSCL. `tensor`
contains the two normalised RMS errors and the largest slab temperature
difference. Pulse minima are in the order XT3D then bounded, with
concentration followed by temperature. The regional head comparison
uses a separate, matched MF6 mesh per layout.

`timing.json` records the measured CPU benchmark. `cuda.json` lists the
assembled binary sizes by Warp module. Binary size is independent of the
device memory required to run a model.
