# Legacy SFR2 routing and groundwater exchange

[Three-page validation report](sfr2_validation.pdf) · [Recorded comparisons](../benchmark_results/sfr2/results.json) · [MF6 SFR documentation](SFR_PORT.md)

The `run_sfr2` driver reads a MODFLOW-2005 or MODFLOW-NWT name file and
advances streams, unsaturated storage and groundwater together on Warp.
It runs the published NWT **Sfr2weltab** example and three MODFLOW-2005
variants through all 50 stress periods. The four comparisons used the
Warp CPU backend. The largest absolute head difference across 4.2 million
cell values was **0.854 mm**.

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
layer, row, column order. Reach arrays use upstream-to-downstream segment
order. Use the one-based `segment` and `reach` arrays to locate a gage.
Time, step duration and head use the original model units.

| Reach output | Meaning |
| --- | --- |
| `inflow`, `outflow`, `runoff`, `precipitation`, `evaporation` | Volumetric rates in the channel balance |
| `depth`, `width`, `perimeter`, `conductance` | Depth, water-surface width, wetted perimeter and bed conductance |
| `loss` | Rate deducted from the channel. A negative value represents stream gain |
| `infiltration` | Actual allocated bed flux as a volume rate, including direct connected exchange |
| `recharge` | Signed rate entering groundwater, including delayed drainage |
| `storage`, `storage_rate` | Water above residual content beneath the reach and its rate of change |

`stream_residual` checks incoming and lateral water against evaporation, loss
and outflow. `routing_difference` reports loss minus infiltration.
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

## Limits and execution

This driver covers one convertible structured DIS layer, LPF or UPW,
harmonic averaging, positive layer anisotropy, active stream cells, BAS6,
GHB, WEL and SFR. It supports fixed acyclic segment connections, confluences,
nonnegative forcing, and instantaneous channel routing. Unsaturated runs
require transient periods and fixed column geometry. The driver does not
implement transient channel storage, lake links, diversions, parameterised
streams, LPF drying and rewetting, full UZF, or legacy heat or solute
coupling. The MF6 importer and refined-grid workflows retain their own
scope. Do not use this result to qualify multilayer models or MF6 exchanges.

Independent segments within a routing level run together. Reaches within
a segment run in flow order. Trial and accepted wave states remain on the
device, with only occupied wave slots copied for a new trial. Disconnected
streams reuse the hydraulic solution during groundwater iterations. A
CUDA build for SM80 compiled and assembled the
[five kernel modules](../benchmark_results/sfr2/cuda_sm80.json).
The machine had no CUDA driver. Runtime accuracy and speed on GPU remain
unmeasured.

## Reproduce the runs

From the repository root, install the validation extra and use the
[USGS executable release](https://github.com/MODFLOW-ORG/executables/releases/tag/30.0),
the [MODFLOW-2005 test-run directory](https://github.com/MODFLOW-ORG/mf2005/tree/72ea18a0b5bca0a08409a307be64e5e50676bd37/test-run)
and the NWT distribution linked above. The JSON includes executable hashes.
Set the four command arguments to local paths.

```sh
python -m pip install -e '.[validation,test]'
python -m examples.validate_sfr2 --mf2005 /path/to/mf2005 --mfnwt /path/to/mfnwt \
  --test-run /path/to/mf2005/test-run \
  --sfr2weltab /path/to/MODFLOW-NWT/data/Sfr2weltab
python -m examples.plot_sfr2_validation
DARCYWARP_TEST_CPU_ONLY=1 python -m pytest -q tests/test_sfr2_coupled.py tests/test_sfr2_wave_routing.py
python -m examples.compile_refined_cuda --sfr2-only --arch 80 --output benchmark_results/sfr2/cuda_sm80.json
```

Replotting only requires the stored data. In [traces.npz](../benchmark_results/sfr2/traces.npz)
each case stores elapsed seconds followed by paired native and Warp head at
reach 60, paired total groundwater recharge, Warp total infiltration, paired
storage and midpoint flow at reach 60, maximum absolute head error and
maximum absolute reach recharge error. The figures sample markers for
legibility. The error calculations use all timesteps.
