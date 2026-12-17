# Unsaturated flow and lakes on refined groundwater grids

The Warp CPU runs reproduced the first arrival of recharge on **day 8**
for a dry soil column and **day 4** for leakage through the soil beneath a
lake. In the USGS UZFtest2 example, head RMSE was **0.00326 ft** across
19,256 cell and time pairs. Total recharge was **0.259% higher** than in
MODFLOW-2005.

[Maximum errors and totals](../benchmark_results/uzf_lak/results.json) ·
[Paired arrays](../benchmark_results/uzf_lak/traces.npz) ·
[Input generators](../examples/uzf_lak_cases.py) ·
[Regression tests](../tests/test_uzf_lak.py)

## Run a model

Use the [legacy driver](SFR2.md) with a MODFLOW-2005 LPF or MODFLOW-NWT
UPW name file. It accepts UZF, LAK and SFR together or separately. There
is no need to add a dummy stream to a land or lake model.

```python
from tempfile import TemporaryDirectory

from DARCY_WARP_PACKAGE import run_sfr2
from examples.uzf_lak_cases import grid_options, percolate

with TemporaryDirectory() as folder:
    name = percolate(folder, nwt=True)
    grid = grid_options("percolation", "quadtree")
    for step in run_sfr2(name, device="cpu", atol=3e-13, **grid):
        print(step.time / 86400, step.lake.stage[0],
              step.lake.to_soil.sum(), step.uzf.recharge.sum())
```

The small examples use metres and seconds. For your model, pass the
original name file and omit the example generator. Use the native DIS
cells by omitting `grid`, or supply a rectilinear, block or quadtree
grid as in [the mapping guide](SFR2.md#layered-and-refined-groundwater).
On refined grids, provide reach polylines for streams and coordinates for
point wells. UZF applies depth rates to the actual leaf areas. Lake
contacts use the area of each bottom face or the length of each bank face.

| Field | How to use it |
| --- | --- |
| `step.uzf` | Read an array per soil column. `applied`, `infiltration`, `rejected`, `soil_et`, `groundwater_et`, `seepage` and `recharge` are volume rates in DIS units. |
| `step.uzf.storage` | Water volume above residual moisture. `storage_rate` is positive for accumulation. `residual` subtracts recharge, soil ET and storage rate from infiltration. |
| `step.uzf.destination` | Positive IDs route runoff to a segment, negative IDs to a lake. Zero exports it. Runoff combines rejected infiltration and groundwater seepage. |
| `step.lake` | `stage`, `volume`, `area` and `withdrawal` are ordered by lake number. Lake number 1 occupies index 0. |
| `step.lake.leakage` | One signed rate per contact. Positive leaves the lake. The direct groundwater rate is `leakage - to_soil`. Add UZF recharge only when it reaches groundwater. |
| `step.lake.cell`, `step.uzf.cell` | Zero-based flattened groundwater indices. `step.lake.lake` gives the one-based lake number for each contact. |
| `step.segment` | A lake has a negative segment number and reach zero. The lake row reports gross exchange in `budget["loss"]`. Use the contact arrays for the groundwater partition. |
| `step.water_receipt` | Retained automatically on refined grids. Request `record_water=True` on native grids. Replay the accepted rates with `StreamTransport` and either `DarcyTransport` or `RefinedHeat`. |

## Infiltration and delayed recharge

The UZF1 driver handles direct infiltration and Brooks–Corey kinematic
waves, rising and falling fluxes, linear groundwater ET, extraction from
the root zone and runoff. Positive IUZFOPT 1 reads VKS and 2 uses aquifer
vertical K. The corresponding negative options deliver water directly.
For the zero option the two reference executables read different records.
The LPF test reads a VKS array. The UPW test uses the host conductivity.
NUZTOP 1, 2 and 3 select the first, specified and highest active layers.
A constant head intercepts the search for a deeper cell.

For a dry column of depth $D$, input flux $q$, saturated conductivity $K$
and exponent $\epsilon$, the moisture jump is
$\Delta\theta=(\theta_s-\theta_r)(q/K)^{1/\epsilon}$. The front reaches
the water table at $t_f=D\Delta\theta/q$. Here $D=9.9$ m,
$q=1.5\times10^{-6}$ m/s, $K=2\times10^{-5}$ m/s, $\theta_s-\theta_r=0.2$ and
$\epsilon=3.5$. The predicted **7.289 days** lies within the first
interval with nonzero numerical recharge.

![First arrival, recharge pulse, head and recharge against USGS reference runs](../benchmark_results/uzf_lak/recharge.png)

The lower panels use the original 12 stress periods and 166 time steps
of [USGS UZFtest2](https://github.com/MODFLOW-ORG/mf2005/tree/72ea18a0b5bca0a08409a307be64e5e50676bd37/test-run).
The reference run only changes output controls. The plots show every
fourth USGS value for legibility. Error statistics use all 116 active
cells at every step. The maximum absolute head difference was 0.0323 ft.
Multiplying each recharge rate by its time step gives 387.765 million ft³
in DarcyWarp and 386.765 million ft³ in MODFLOW-2005.

The first dry days after switching off infiltration are particularly
sensitive to the trailing-wave approximation. In the pulse case both
solvers report about 3.00 × 10⁻⁶ m³/s of storage gain on days 6 and 7
with zero applied water. This is a **local water balance discrepancy**.
Inspect `step.uzf.residual` before using abrupt pulses for mass accounting.
The scalar solver keeps a separate conservative inventory based on
transferred water.

## Stage, storage and stream exchange

LAK3 uses a fixed footprint with a 151-point stage, volume and area
relation from the cell geometry or TABLEINPUT. Independent lakes have
separate balances. Each lake combines precipitation, evaporation, runoff,
withdrawal, stream inflow, outlet releases and contact exchange. Vertical
leakage includes bed resistance and the aquifer half-cell. Bank exchange
depends on wetted thickness. Where UZF covers a disconnected lake bottom,
the water enters the soil once and recharges the aquifer after the wave
arrives. The contact ledger keeps gaining and losing faces separate.

For the constant-area test let $y$ denote stage above the bed, $A$ the
lake area and $Q$ the net external supply. Total vertical resistance is
$R=1/\lambda+(b/2)/K_z$, using leakance $\lambda$ and aquifer thickness
$b$. The implicit discrete solution after $n$ daily steps is

$$
y_n=y_\infty+(y_0-y_\infty)(1+\Delta t/R)^{-n},
\qquad y_\infty=RQ/A.
$$

The test starts at 17 m over a 15 m bed. Here $A=1000$ m², $R=1375000$ s
and $Q=0.0015$ m³/s. The largest difference from the closed-form discrete
solution is **5.38 × 10⁻⁹ m**. The table case uses the separate relation
$V=500y+25y^2$ and $A=500+50y$ at the 151 elevations.

![Lake rise, changing area, controlled release and recharge beneath a lake](../benchmark_results/uzf_lak/lakes.png)

The two executables use different ramps for a prescribed stream release.
For the tested inputs, MODFLOW-2005 uses two elevation units and NWT
uses one. DarcyWarp measures the depth above the upstream end of the
first reach before splitting it across the grid. For above-capacity
infiltration, the 2005 executable sends the excess only at the first
step of the tested stress period. Select `uzf_runoff="mf2005"` for that
replay. The default `"continuous"` preserves the applied rate on each
step, as in the NWT run.

## Solute and sensible heat

The replay uses a well-mixed volume for each soil column and lake, a
separate runoff path, and the individual contact rates. Evaporation
leaves solute in storage and carries sensible heat at the mixed water
temperature. The independent mixing check updates a water temperature
$T$ from stored volume $V$, incoming flow $Q_i$ at temperature $T_i$,
and outgoing water $Q_o$ including evaporation.

$$
T_{n+1}=\frac{V_nT_n+\Delta t\sum_i Q_iT_i}
                   {V_{n+1}+\Delta t Q_o}.
$$

The pulse supplies unit concentration and 20 °C water for four days,
then zero concentration and 10 °C water. For the lake, the matched MF6
LKT and LKE test uses continuous inputs, zero bed conduction and zero
evaporation. The separate grid tests include evaporation. MF6 UZE
equilibrates temperature with the host groundwater cell. The soil heat
panel tests the equation above for mobile water only.

![Soil and lake tracer and temperature histories against MF6 or the mixing balance](../benchmark_results/uzf_lak/scalars.png)

The regression suite replays seven cases on four grid layouts, including
the stream–lake connection and lake leakage through dry soil. It checks
cell water residuals and the solute and heat budgets at every step.
The small models test groundwater and surface exchange under controlled
conditions. They do not establish field-scale transport accuracy.

## Numerical checks and scope

The 21 input decks were each run with MODFLOW-2005 1.12.00 and
MODFLOW-NWT 1.3.0. Four separate MODFLOW 6.6.2 runs cover the common
hydraulic and scalar cases. Maximum absolute differences use all recorded
steps. The legacy head arrays include the stage in lake cells.

| Quantity | MODFLOW-2005 | MODFLOW-NWT | MODFLOW 6 |
| --- | ---: | ---: | ---: |
| Head, m | 1.34 × 10⁻³ | 1.71 × 10⁻⁶ | 1.10 × 10⁻⁷ |
| Lake stage, m | 2.46 × 10⁻⁵ | 1.02 × 10⁻⁶ | 5.38 × 10⁻⁹ |
| Soil recharge, m³/s | 2.63 × 10⁻⁸ | 2.62 × 10⁻⁸ | 6.21 × 10⁻¹⁵ |
| Direct lake seepage, m³/s | 3.49 × 10⁻⁸ | 8.64 × 10⁻¹⁰ | — |
| Soil concentration, relative | — | — | 4.44 × 10⁻¹⁶ |
| Lake concentration, relative | — | — | 3.36 × 10⁻¹⁰ |
| Lake water temperature, °C | — | — | 3.36 × 10⁻⁹ |

The largest LPF head difference occurs at a bank with almost zero
saturated thickness. Tightening the reference PCG head tolerance from
10⁻⁵ to 10⁻⁷ m reduced that difference from 6.53 to 1.34 mm. The maximum
for the other 20 LPF cases is 0.0307 mm.

- Use fixed lake IDs and bed leakance, contiguous columns of inactive
  BAS6 cells, and an acyclic stream network. Moving lake footprints,
  sill-driven merging, and activation of new inundated cells are outside
  this implementation. Steady solutions should lie inside the specified
  stage range. Arbitrary steady stage constraints have not been validated.
- Use positive UZF masks and the linear ET law. Capillary and square ET,
  negative masks and relocation of a contact after its groundwater cell
  dries are unsupported. Explicit `SFR2Lake` reservoirs remain available
  separately from LAK files.
- CUDA 12.9 compiled 42 forward kernels across 10 modules on
  [SM80](../benchmark_results/sfr2/cuda_sm80.json),
  [SM89](../benchmark_results/sfr2/cuda_sm89.json) and
  [SM90](../benchmark_results/sfr2/cuda_sm90.json) without register spills.
  One thread advances each soil column. Independent lakes in a routing
  level run together, with contacts summed in each lake's stage solve.
  The largest lake can limit parallelism. Only Warp CPU was available for
  numerical runs. GPU accuracy and throughput remain unmeasured.

## Reproduce the report

Install the test and validation extras. Supply the
[USGS executables](https://github.com/MODFLOW-ORG/executables/releases/tag/30.0)
and the original MODFLOW-2005 test-run directory. The tests and plotting
command can also use the committed traces without those executables.
The JSON file records dependency versions and executable SHA-256 checksums.
In the NumPy archive, `_dw` and `_ref` identify the numerical and reference
arrays. The `usgs_all_heads` pair has 166 rows and 116 active-cell columns.
Use `usgs_dt` in seconds to integrate the corresponding recharge series.

```bash
python -m pip install -e '.[validation,test]'
python -m examples.validate_uzf_lak --mf2005 /path/to/mf2005 --mfnwt /path/to/mfnwt \
  --mf6 /path/to/mf6 --test-run /path/to/mf2005/test-run
python -m examples.plot_uzf_lak
DARCYWARP_TEST_CPU_ONLY=1 python -m pytest -q tests/test_uzf_lak.py
```

The input definitions follow the USGS guides for
[UZF1 in MODFLOW-2005](https://water.usgs.gov/ogw/modflow/MODFLOW-2005-Guide/uzf_unsaturated_zone_flow_pack.htm),
[LAK3 in MODFLOW-2005](https://water.usgs.gov/ogw/modflow/MODFLOW-2005-Guide/lak.htm),
[UZF1 in NWT](https://water.usgs.gov/ogw/modflow-nwt/MODFLOW-NWT-Guide/uzf_unsaturated_zone_flow_pack.htm)
and [LAK3 in NWT](https://water.usgs.gov/ogw/modflow-nwt/MODFLOW-NWT-Guide/lak.htm).
The discharge ramps are in
[LAK7](https://github.com/MODFLOW-ORG/mf2005/blob/72ea18a0b5bca0a08409a307be64e5e50676bd37/src/gwf2lak7.f#L3673-L3692)
and [LAK7 NWT](https://github.com/MODFLOW-ORG/mfnwt/blob/d21872ae899b2401680a7213211f774443521853/src/gwf2lak7_NWT.f#L3827).
The MF6 [UZE implementation](https://github.com/MODFLOW-ORG/modflow6/blob/6.6.2/src/Model/GroundWaterEnergy/gwe-uze.f90#L275)
describes the host-cell thermal equilibrium condition.
