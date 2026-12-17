# Legacy SFR2 routing and groundwater exchange

[Five-page validation report](sfr2_validation.pdf) · [Recorded comparisons](../benchmark_results/sfr2/results.json) · [MF6 SFR documentation](SFR_PORT.md)

The `run_sfr2` driver reads a MODFLOW-2005 or MODFLOW-NWT name file and
advances streams, unsaturated storage and groundwater together on Warp.
It runs the published NWT **Sfr2weltab** example and three MODFLOW-2005
variants through all 50 stress periods. The four comparisons used the
Warp CPU backend. The largest absolute head difference across 4.2 million
cell values was **0.854 mm**. The [extended comparisons](#extended-validation-and-device-coverage)
cover multilayer models, three refinement layouts, transient routing,
drying, rewetting, stream transport, heat and controlled exchanges.
The [UZF1 and LAK3 report](UZF_LAK.md) covers land infiltration and lakes
with or without a stream network.

## Use the driver

Install the `validation` extra to include FloPy and the plotting tools.
FloPy reads package inputs. Executing a model with DarcyWarp requires no
USGS binary. Use consistent length and time units throughout the name file.

```python
from DARCY_WARP_PACKAGE import run_sfr2

for s in run_sfr2("Sfr2weltab.nam", device="cpu"):
    b = s.budget
    at_gage = (s.segment == 1) & (s.reach == 60)
    print(s.period, s.step, s.stage[at_gage], b["loss"].sum(),
          b["recharge"].sum(), b["storage"].sum())
```

Each yielded `SFR2Step` holds an independent copy of the accepted heads in
layer, row, column order for the legacy solver, or layer and leaf order
for local flow. Reach arrays use upstream-to-downstream segment
order. Use the one-based `segment` and `reach` arrays to locate a gage.
Time, step duration and head use the original model units.

| Reach output | Meaning |
| --- | --- |
| `inflow`, `outflow`, `runoff`, `precipitation`, `evaporation` | End inlet and outlet rates, runoff and mean precipitation and evaporation |
| `mean_inflow`, `mean_outflow` | Time-weighted channel rates over a groundwater step |
| `channel_storage`, `channel_storage_rate` | End volume and accumulation rate. Instantaneous routing reports a geometric volume with zero storage rate |
| `diversion`, `downstream` | Mean controlled inflow on the receiving first reach and end flow left at the supplying segment outlet |
| `depth`, `width`, `perimeter`, `conductance` | Depth, water-surface width, wetted perimeter and bed conductance |
| `loss` | Rate deducted from the channel. A negative value represents stream gain |
| `infiltration` | Actual allocated bed flux as a volume rate, including direct connected exchange |
| `recharge` | Signed rate entering groundwater, including delayed drainage |
| `storage`, `storage_rate` | Water above residual content beneath the reach and its rate of change |

`stream_residual` checks incoming and lateral water against evaporation, loss
and outflow, including channel storage change. `routing_difference` reports loss minus infiltration.
`unsaturated_residual` checks infiltration minus recharge and storage rate.
The default groundwater acceptance criterion is an absolute L2 norm of
`1e-8` in flow units over free cells. A failed step raises an exception.

## Documentation review and implementation

The [MODFLOW-2005 SFR guide](https://water.usgs.gov/ogw/modflow/MODFLOW-2005-Guide/sfr.htm),
[MODFLOW-NWT SFR guide](https://water.usgs.gov/ogw/modflow-nwt/MODFLOW-NWT-Guide/sfr.htm)
and `doc/Updated_SFR2_input_instructions_NWT.pdf` in the
[NWT 1.3.0 distribution](https://water.usgs.gov/water-resources/software/MODFLOW-NWT/MODFLOW-NWT_1.3.0.zip)
describe two independent choices. The PDF identifies its last update as
August 2017. The implementation also checks the released Fortran for
version-specific behaviour.

| ICALC | Channel relation | Supported ISFROPT |
| --- | --- | --- |
| 0 | Prescribed width and depth | 0, 1 |
| 1 | Wide rectangular Manning | 0–5 |
| 2 | Eight stations with independent left bank, channel and right bank conveyance | 0–5 |
| 3 | Width and depth as powers of discharge | 0, 1 |
| 4 | Flow, depth and width table with log interpolation and linear scaling below the first point | 0, 1 |

- A negative `NSTRM` or the `REACHINPUT` option enables the extended input.
  Items 6b and 6c define segment ends for options 0, 4 and 5. The driver
  interpolates to each reach centre by accumulated length. Options 1, 2 and
  3 read bed properties from reach records. Negative `ITMP` reuses the
  previous segment data.
- Options 0 and 1 exchange water directly. Options 2 and 4 take vertical
  conductivity from the host aquifer. Options 3 and 5 use explicit `UHC`.
  Residual moisture is saturated moisture minus specific yield.
- With `IRTFLG=0` each segment receives its tributary outflows and external
  inflow in the same step. For a hydraulic rating, the driver brackets
  the depth where rated flow equals the mean of inlet and outlet flow.
  Darcy exchange uses wetted perimeter, bed length, thickness and the
  stage difference to the higher of aquifer head and bed bottom.
  Supply limits stream loss. The implementation uses bisection with a
  depth tolerance no larger than `min(DLEAK, 1e-10)`.
- Below a disconnected bed, the driver applies the SFR2 capacity limit
  and allocates infiltration to the rectangular or eight-point compartments.
  Each groundwater iteration advances leading and trailing waves from
  the same accepted state. A rising water table releases stored water.
  The linear system receives the resulting recharge, so a stream can lose
  water for several steps before groundwater receives it.
- LPF uses harmonic saturated transmissivity. UPW uses harmonic hydraulic
  conductivity multiplied by the upstream saturated thickness, with
  `THICKFACT` smoothing and derivatives. The groundwater correction uses
  Warp BiCGSTAB with a fixed sparse matrix structure. The driver uses
  its own convergence controls.
- `TABFILES` uses interval averages of stepwise rates and the BAS7
  single-precision time clock. A step crossing the final table record
  integrates only to that record. FLOWTERP and RATETERP handle an exact
  start at the last timestamp differently. The [NWT WEL guide](https://water.usgs.gov/ogw/modflow-nwt/MODFLOW-NWT-Guide/wel.htm)
  gives a default `PHIRAMP` of 0.05. The [1.3.0 WEL source](https://github.com/MODFLOW-ORG/mfnwt/blob/d21872ae899b2401680a7213211f774443521853/src/gwf2wel7_NWT.f#L58)
  sets 0.1 as the default and minimum. The driver follows that release.
  For extraction, the multiplier is `x²(3 − 2x)`, where `x` is saturated
  depth divided by the ramp thickness and clipped to the unit interval.
  The original Sfr2weltab listing first reduces pumping in period 8, step 29.

The primary source routines are GWF2SFR7FM, GWF2SFR7BD, GWF2SFR7FLW,
CALCUNSATFLOBOT, CALC_UNSAT_INFIL, UZMASSBAL and UZFLOW in
[MODFLOW-2005](https://github.com/MODFLOW-ORG/mf2005/blob/72ea18a0b5bca0a08409a307be64e5e50676bd37/src/gwf2sfr7.f)
and [MODFLOW-NWT](https://github.com/MODFLOW-ORG/mfnwt/blob/d21872ae899b2401680a7213211f774443521853/src/gwf2sfr7_NWT.f).
See also [UPW](https://github.com/MODFLOW-ORG/mfnwt/blob/d21872ae899b2401680a7213211f774443521853/src/gwf2upw1.f)
and the [NWT solver](https://github.com/MODFLOW-ORG/mfnwt/blob/d21872ae899b2401680a7213211f774443521853/src/NWT1_solver.f).

## Native comparisons

Each long run uses a 7 × 100 cell aquifer, unequal row widths, 100 reaches,
50 periods and 1,500 steps. The runner copies the USGS inputs into scratch
directories, normalises paths and enables binary head and stream budgets at
every step. Both engines use the same stresses. The two tabulated cases use
the alternative ICALC files provided with `testsfr2_tab`. The NWT case
includes two tabulated pumping wells. All four long runs use ISFROPT 5.

| Reference | Maximum head error (mm) | Head RMSE (mm) | Recharge RMSE per reach (m³/s) | Absolute error in cumulative recharge (%) |
| --- | ---: | ---: | ---: | ---: |
| NWT Sfr2weltab | 0.581 | 0.0315 | 1.260e-6 | 0.000069 |
| 2005 testsfr2 | 0.842 | 0.1902 | 2.153e-6 | 0.000330 |
| 2005 tabulated rectangular | 0.310 | 0.1024 | 5.241e-8 | 0.000146 |
| 2005 tabulated eight-point | 0.854 | 0.1904 | 2.087e-6 | 0.000303 |

![USGS and Warp head, recharge, storage and full-grid head errors](../benchmark_results/sfr2/coupled.png)

The long-run checks require maximum head error below 2 mm, recharge RMSE
below 3e-6 m³/s, relative cumulative recharge error below 1e-5 and gage
depth error below 1e-5 m. These are regression limits for these models.
The largest instantaneous recharge difference at any reach was 1.302e-4 m³/s.
The largest gage depth difference was 4.04e-6 m.

Three details matter when interpreting the water budget.

1. In the rectangular case, **29 of 6,000 gage records** have zero
   recharge, storage and storage change while the binary `STREAM LEAKAGE`
   record is positive. The [one-wave shortcut in UZMASSBAL](https://github.com/MODFLOW-ORG/mf2005/blob/72ea18a0b5bca0a08409a307be64e5e50676bd37/src/gwf2sfr7.f#L6439-L6466)
   updates recharge and compartment state without updating the gage
   subtotals. All 600,000 binary reach rates enter the comparison. The
   JSON reports raw gage storage errors and errors excluding those empty
   subtotals. Maximum rectangular storage error is 3,143 m³ raw and
   0.0262 m³ on populated gage records.
2. Native rectangular routing can retain the preceding channel loss
   within the flux threshold, then recompute seepage for soil routing.
   Peak absolute `routing_difference` was 3.693e-5 m³/s in that case.
3. Wave creation thresholds leave a measurable local unsaturated residual.
   Peak absolute `unsaturated_residual` was 1.412e-5 m³/s across the four
   runs. Storage and recharge are measured independently. A small
   cumulative recharge error does not guarantee exact local closure.

## Independent checks

Each executable ran 18 additional eight-step checks covering the combinations
above. They include a tabulated well operating inside the NWT pumping ramp.
The largest head difference was 4.05e-6 m. The largest reach recharge
difference was 2.0e-8 m³/s. The test suite can replay the native
[2005 records](../benchmark_results/sfr2/small_cases.json) and
[NWT records](../benchmark_results/sfr2/small_nwt.json) offline.

![Depth ratings and analytical wetting front](../benchmark_results/sfr2/analytical.png)

The [80 depth checks](../benchmark_results/sfr2/ratings.csv) use nonleaking
reaches. The reference curves come from fixed depth, wide-channel Manning,
the separate trapezoid and bank areas of the test section, a power law
and a tabulated square-root rating. The largest absolute difference was
7.89e-8 m.

For the [wetting-front check](../benchmark_results/sfr2/front.csv), solve
Manning discharge and Darcy leakage together for the initial surface flux
`f`. The water-content increase is `Δθ = Sy (f / UHC)^(1 / EPS)`. A front
travelling through an initially dry 3 m column reaches groundwater at
`3 Δθ / f`, or 2.228 days. DarcyWarp first produces recharge in the third
daily step. Before arrival, the volume above residual equals the product of
flux, area and time. After arrival the check uses the simulated water-table
height to determine the remaining wetted volume.

## Layered and refined groundwater

Use the default `groundwater="legacy"` for direct LPF or UPW comparisons.
The three-dimensional DIS stencil uses layer-specific confined or
convertible storage, horizontal anisotropy, VKA or HK/VKA, vertical
half-cell resistances and optional confining beds. LPF adjusts vertical
conductance and the gradient at a partially saturated lower cell. UPW
uses full vertical conductance. The driver reads WEL, GHB, CHD, RCH, DRN,
RIV and EVT. It interpolates CHD heads at step ends. CHD cells must be
present from the first period. Only harmonic horizontal averaging and
specific storage are supported. Parameterised SFR is unsupported.
For the UZF and LAK input options, see [surface packages](UZF_LAK.md#run-a-model).

Pass `groundwater="local"` for the shared 3D Newton solver on the original
DIS geometry. Supplying `grid=` selects this solver automatically. It
uses the existing coarse/fine face corrections, continuous saturation,
vertical K and prescribed well rates. It does not emulate the NWT pumping
ramp, discrete LPF wetting or quasi-3D confining beds. Represent a confining
unit with an explicit layer for this path. These choices can change the
answer relative to a legacy run even on the same cell layout.

The following example uses the included 50 m by 20 m stream and well model.
Run it from the repository root.

```python
from tempfile import TemporaryDirectory
from DARCY_WARP_PACKAGE import run_sfr2
from examples.sfr2_cases import refined_case

with TemporaryDirectory() as folder:
    name, options = refined_case(folder, "quadtree")
    step = next(run_sfr2(name, device="cpu", atol=1e-10, **options))
    print(step.cell, step.length, step.budget["recharge"])
    assert abs(step.length.sum() - 25.0) < 1e-10
```

- Use a nested `RectilinearGrid` or a `GridBuilder` block or quadtree grid.
  The target extent must cover the original DIS dimensions. Its lower-left
  origin locates the DIS model. Every leaf must fit a single DIS parent.
  Geometry checks reject cells crossing a parent boundary.
- Supply downstream polylines such as
  `reach_lines={(1, 1): [(0, 9), (25, 9)]}` for split hosts. Keys are the
  one-based segment and reach. Each piece inherits the parent's bed and
  cross-section properties. Its share of declared length and lateral inputs
  follows chainage. This preserves total length and nominal bed area even
  if surveyed length differs from map distance. The solver recomputes
  stages and exchange in order, so refinement may change total leakage.
- Supply `well_points={(0, 0, 1): (42, 12)}` using **zero-based** DIS
  layer, row and column. The default is the source cell centre. Each well
  has a single owner. Distributed conductances and volumetric area stresses
  use child area fractions. A per-cell key locates coincident wells together.
- The local head and water arrays have shape `(layers, leaves)`. Rectilinear
  leaves follow row-major order. `step.cell` is the flat owning cell per
  piece and `step.length` is its model length. A parent reach can appear
  several times. Sum its exchange rates and take its last outlet flow.

## Channel storage, wetting and allocation

`TRANSROUTE` with positive `IRTFLG` activates the four-point kinematic wave
for ICALC 1 through 4. ICALC 0 prescribes depth and has no discharge rating.
Use positive `NUMTIM`, `FLWTOL` and a `WEIGHT` in [0.5, 1]. With old
inlet and outlet a and b, new inlet and outlet c and d, substep length Δt
and net lateral rate R, the SFR7 continuity equation is

```text
w (Qd - Qc) + (1 - w) (Qb - Qa) + L (Ad + Ac - Ab - Aa) / (2 Δt) = R
```

The area convention in ROUTE_CHAN is depth times surface width. A dry
start uses unit weighting. A front with insufficient water to fill a
reach stores the available water with zero outflow. Groundwater iterations
reuse the last accepted inlet, outlet and compartment states. The channel
subcycles within a groundwater step and the wave columns advance using
the step exchange. The implementation uses a bracketed depth solve.
Time weighting affects the interval budget. Compare gauges with
`outflow` and use `mean_outflow` for volumes.

### First-step subcycling

The released SFR7 routines set both prior flows to zero whenever TOTIM
equals DELT. For a first transient step with multiple substeps that resets
a partially filled reach repeatedly. The default `routing_start="conservative"`
carries its water into the next substep. Choose `routing_start="usgs"` to
reproduce the historical outlet discharge. In this mode
`startup_reset_rate` measures the discarded volume per unit time. Both
the stream budget and scalar ledger treat it as an explicit export.
With four substeps in the 90 s comparison the first outlet rates are
1.22423 and 0.040844 m³/s respectively.

The two USGS programs also write different records for those cases.
MODFLOW-2005 writes a reach listing row per substep and its cell record
contains the sum of substep rates. NWT writes an end outlet and a mean
cell rate. The validation compares the last listing row and checks the
respective sum and mean against each binary. The DarcyWarp aquifer
receives the mean rate. These tests use a single reach, WEIGHT 0.75 and
two or four substeps. They do not establish general substep parity.

### Wetting and diversions

LPF cells that dry stop exchanging water. SFR2 searches downwards for an
active host, otherwise the bed exchange is switched off. WETDRY, IWETIT,
WETFCT and IHDWET govern reactivation from neighbours. Negative WETDRY
restricts donors to the cell below. Inactive and dry output heads use
HNOFLO and HDRY. An initial steady period sets equilibrium moisture above
residual to `Sy (flux / UHC)^(1 / EPS)` in each wetted compartment. A
transient start uses THTI. Wave column geometry must stay fixed.

Diversions take water in ascending receiving segment order. IPRIOR 0 caps
the request at available flow, −1 requires the full request, −2 takes a
fraction and −3 preserves a minimum flow. The downstream link receives
the remainder. Networks must be acyclic and topology must stay fixed.

OUTSEG or IUPSEG equal to −1 refers to lake 1. Use a LAK package in
the name file for multiple contacts, tabulated stage and storage,
and [leakage through UZF](UZF_LAK.md#stage-storage-and-stream-exchange).
For a single-contact reservoir without a LAK file, pass
`lakes={1: SFR2Lake(cell=(0, 0, 0), bottom=13, stage=14, area=1000, conductance=1e-4)}`.
Import `SFR2Lake` from `DARCY_WARP_PACKAGE`. Its zero-based DIS cell
specifies one groundwater connection. The implicit storage balance uses
constant plan area, bed leakage, precipitation, evaporation and inflow.
ICALC 0 requests a prescribed release. Other outlets use the receiving
reach rating above its bed. The output row has negative segment ID and
reach zero. Its storage is in `channel_storage`. A steady lake needs a
balancing outlet or bed exchange. Choose one lake input method per run.

## Transport and heat

The local solver always retains an immutable water receipt. On native
LPF or UPW pass `record_water=True` to record signed face and package
transfers, pumping reduction, storage and prescribed head exchanges.
The receipt uses `(layer, flat horizontal cell)` even for legacy DIS.
A reach and its unsaturated inventory are separate well-mixed volumes.
The first N scalar states follow the N hydraulic rows. An unsaturated
model has another N states for the columns. The mobile volume excludes
residual soil moisture. The soil waves set the water fluxes. The scalar
model mixes that water within each reach's column and transports sensible
heat with the flow. It omits separate thermal conduction through the
streambed, latent heat and independent solute fronts in the soil.

For example, the following three-day pulse enters a dry channel with an
eight-point cross-section. Two channel substeps share each daily aquifer
step. A pumping well draws water beneath a refined grid.

```python
from tempfile import TemporaryDirectory
from DARCY_WARP_PACKAGE import DarcyTransport, RefinedHeat, StreamTransport, run_sfr2
from DARCY_WARP_PACKAGE.heat import HeatProperties
from examples.sfr2_cases import refined_pulse_case

with TemporaryDirectory() as folder:
    name, mapping = refined_pulse_case(folder, "quadtree", rating=2)
    for i, s in enumerate(run_sfr2(name, device="cpu", atol=1e-13, **mapping)):
        water = s.water_receipt
        if i == 0:
            opts = dict(time_unit_seconds=1.0, device="cpu", storage="equilibrated")
            c = DarcyTransport(water, 0.3, 0.0, **opts)
            t = RefinedHeat(water, HeatProperties(0.3, saturated_conductivity=2.0), 10.0, **opts)
            solute = StreamTransport(water, c, 0.0)
            energy = StreamTransport(water, t, 10.0)
        mass = solute.advance(water, inflow=float(i < 3), packages={"ghb": 0.0})
        heat = energy.advance(water, inflow=20.0 if i < 3 else 10.0, packages={"ghb": 10.0})
        print(s.time, mass.to_aquifer, heat.to_aquifer)
```

Use the DIS time unit in seconds and supply values for other injecting
packages. For a steady water receipt specify `duration_s` when advancing
a scalar. Transport checks the water balance in each cell after converting
flow rates to volume per second. Choose a groundwater `atol` small enough
to meet that check. This example uses seconds and a flow tolerance of
1e-13 m³/s, below the default transport `water_atol` of 1e-12 m³/s.
The transport inventory follows actual water transfers. Check both the
scalar budget and the hydraulic residuals, especially when native SFR2
wave thresholds retain a previous loss.

In [six combined tests](../tests/test_sfr2_extensions.py), the rectangular
and eight-point channels on rectilinear, block and quadtree grids all
delivered the first recharge, solute and heat to groundwater on day three.
The tests also compare the delivered heat above the 10 °C background
with the solute pulse, since both travel with the same water in this case.

## Extended validation and device coverage

The [74 checks](../benchmark_results/sfr2/extensions.json) compare 1,704
values. [Paired arrays](../benchmark_results/sfr2/extensions.npz) store
DarcyWarp first and the reference second. The archive records the executable
hashes and absolute tolerance of each comparison.

| Check | Reference | Largest absolute difference |
| --- | --- | --- |
| Three-layer head with and without a confining bed | MODFLOW-2005 and NWT, eight runs | 1.50e-6 m |
| Transient outlet discharge at ICALC 1–4 | Both USGS reach listings, printed precision | 4.94e-5 m³/s |
| Four diversion priorities | Both USGS reach listings | 2.99e-9 m³/s |
| Combined CHD, GHB, RCH, DRN, RIV and EVT head | Both USGS binaries | 5.61e-7 m |
| Lake volume | Linear reservoir, backward Euler | 1.61e-5 m³ |
| Normalised solute and heat in unsaturated storage | Implicit mixing recurrence using accepted fluxes | 2.01e-11 |
| Head on three refined meshes | MF6 GWF with SFR | 3.31e-9 m |
| Stream concentration and temperature | MF6 SFT and SFE | 8.53e-8 and 9.47e-7 °C |
| Aquifer concentration and temperature | MF6 GWT and GWE | 1.98e-12 and 9.85e-12 °C |

![Layered flow, transient outlet, lake and delayed scalar comparisons](../benchmark_results/sfr2/layered.png)

![Common SFR2 and MF6 limiting case on three refined grids](../benchmark_results/sfr2/refined.png)

MF6 checks use a wide rectangular stream, steady groundwater and eight
transport steps with a pumped well. The MF6 comparison does not cover SFR2
unsaturated waves. The legacy tests separately check wetting, steady
initialisation, mixed layers and routing. The explicit reservoir comparison
is analytical. [LAK3 validation](UZF_LAK.md#numerical-checks-and-scope)
includes live MODFLOW-2005, MODFLOW-NWT and MODFLOW 6 runs.

Independent segments within a routing level run together. The solvers
gather co-located exchanges into one row and reuse accepted device state.
Splitting the lake solve and specialising the steady and transient routers
removed the compiler-reported register spills. CUDA 12.9 assembled all
42 forward kernels in ten modules on each target, including the UZF1
and LAK3 kernels.

| Compiler record | Maximum registers per thread | Spill loads and stores |
| --- | ---: | ---: |
| [SM80](../benchmark_results/sfr2/cuda_sm80.json) | 252 | 0 |
| [SM89](../benchmark_results/sfr2/cuda_sm89.json) | 252 | 0 |
| [SM90](../benchmark_results/sfr2/cuda_sm90.json) | 254 | 0 |

The transient router still uses enough registers to limit the number
of threads that can run concurrently on a multiprocessor. The
[CPU benchmark](../benchmark_results/sfr2/cpu_timing.json) measures
512 independent reaches over 24 steps after warm-up, including groundwater
solution and output copies. Serial reaches within a segment are a different
workload. No CUDA driver or GPU was present. GPU runtime, speedup and
numerical agreement remain unverified.


## Reproduce the runs

From the repository root, install the validation extra and use the
[USGS executable release](https://github.com/MODFLOW-ORG/executables/releases/tag/30.0),
the [MODFLOW-2005 test-run directory](https://github.com/MODFLOW-ORG/mf2005/tree/72ea18a0b5bca0a08409a307be64e5e50676bd37/test-run)
and the NWT distribution linked above. The JSON includes executable hashes.
Set the command arguments to local paths. MF6 comparisons use release 6.6.2.
The CUDA timing command requires a visible GPU and checks its results against
a CPU replay. The separate compilation command needs ptxas on PATH.

```sh
python -m pip install -e '.[validation,test]'
python -m examples.validate_sfr2 --mf2005 /path/to/mf2005 --mfnwt /path/to/mfnwt \
  --test-run /path/to/mf2005/test-run \
  --sfr2weltab /path/to/MODFLOW-NWT/data/Sfr2weltab
python -m examples.validate_sfr2_extensions --mf2005 /path/to/mf2005 --mfnwt /path/to/mfnwt --mf6 /path/to/mf6
python -m examples.plot_sfr2_validation
DARCYWARP_TEST_CPU_ONLY=1 python -m pytest -q tests/test_sfr2*.py
python -m examples.benchmark_sfr2 --device cpu --output benchmark_results/sfr2/cpu_timing.json
python -m examples.benchmark_sfr2 --device cuda:0 --output benchmark_results/sfr2/cuda_timing.json
for arch in 80 89 90
do
  python -m examples.compile_refined_cuda --sfr2-only --arch "$arch" \
    --output "benchmark_results/sfr2/cuda_sm${arch}.json"
done
```

Replotting only requires the stored data. In [traces.npz](../benchmark_results/sfr2/traces.npz)
each case stores elapsed seconds followed by paired native and Warp head at
reach 60, paired total groundwater recharge, Warp total infiltration, paired
storage and midpoint flow at reach 60, maximum absolute head error and
maximum absolute reach recharge error. The figures sample markers for
legibility. The error calculations use all timesteps.
