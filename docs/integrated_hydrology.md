# Integrated hydrology

The experimental CPU driver generates irrigation withdrawals and aquifer
recharge together. Runoff that reaches a drier or more permeable area can
infiltrate there. The resulting soil moisture changes future irrigation decisions.
Water that leaves the vadose store enters DarcyWarp's layered groundwater
model. A receiving stream exchanges water with the aquifer and can gain or lose
flow. The example uses synthetic data throughout.

**Use this branch for numerical experiments.** Grid spacing materially affects
the demonstration. There is no field calibration or evidence yet of a forecasting
advantage over a prescribed recharge series. See [numerical checks](#numerical-checks)
and [uncertainty](#uncertainty).

## Run a catchment

From the repository root, use the normal DarcyWarp dependencies. The
[component sources and licences](../THIRD_PARTY_NOTICES.md#integrated-hydrology-components)
are included in the distribution. No additional source repository, service,
MODFLOW executable or input dataset is needed to simulate.

```bash
python -m pip install .
export DARCY_FLOAT=float64
python -m examples.integrated_hydrology
python -m examples.integrated_refinement
python -m examples.integrated_uncertainty
```

The [catchment example](../examples/integrated_hydrology.py) constructs a
`Session` from `Land`, `Aquifer`, `Irrigation`, `Weather` and `Controls`. Use a
fresh session for each trajectory. For example, interrupt the storm at midnight
and resume with the same inputs and seed.

```python
from examples.integrated_hydrology import experiment

model = experiment(storage=1.0, seed=504)
while model.elapsed < 86400:
    interval = model.advance()
model.save("midnight.bin")

resumed = experiment(storage=1.0, seed=504)
resumed.load("midnight.bin")
for interval in resumed.run():
    print(interval.start, interval.recharge.sum(), interval.groundwater.head)
print(resumed.budget, resumed.budget.residual, resumed.absolute_error)
```

`advance()` publishes one accepted interval. `run()` yields all remaining
intervals. The checkpoint contains surface, soil, ET, aquifer and channel state,
the pending application, decision counters, clock and cumulative budget. The
driver writes a checksum and replaces the destination atomically. It checks the
grid, forcing, controls, initial conditions, management, seed and network
fingerprint before restoring. Keep the inputs and software revision with the
checkpoint. The kinematic fluxes follow from storage and terrain at each step.

## Build a model

| Input | Units and conventions |
| --- | --- |
| `Grid(x, y)` | Increasing rectilinear edge coordinates in metres. Use one projected coordinate system and vertical datum. Columns increase eastward. Row 0 is the northern edge and y increases down the array. Transform northings consistently before loading. |
| `Land` | Square native terrain pixels, elevation and spacing in m, Manning n in SI, plant available water (PAW), readily available water (RAW) and initial soil moisture deficit (SMD) in mm. One soil column per pixel. Hydraulic cells aggregate `factor × factor` complete active or inactive pixels. Roughness is scalar or on the hydraulic grid. |
| `Outlet(side, index, reach)` | One-way outer hydraulic face. Use zero-based row on east/west and column on north/south. Omit `reach` for external export. Other boundaries are closed. Distinct faces may feed the same reach. |
| `RegionalSoilConfig` | Moisture-dependent infiltration, mobile and vadose storage capacities in mm, percolation and drainage limits in mm/day, reservoir time constant in days. Keep `pet_factor=1`. |
| `Weather` | Contiguous, timezone-naive fixed 24-hour model days starting at midnight. Each row gives a start, positive whole seconds, integrated rain in mm, and reference ET in mm/day. Rain is uniform over that interval. Use separate rows for changes of intensity. Daily ET must be consistent. |
| `Irrigation` | One crop profile and application system, fixed root-zone capacities, one management unit per active soil pixel. The crop can have constant, monthly, growth-stage or daily coefficients and trigger fractions. `duration_s` starts at midnight. Lower nonnegative integer `priority` values receive supply first. |
| `Well` | A zero-based (layer, row, column), native-pixel supply shares, gross pump capacity in m³/day, daily volume quota in m³ and optional low and high operating heads in m. Shares sum to one on irrigated pixels and zero elsewhere. Each well keeps its own entry and quota. |
| `Aquifer` | Top-down interfaces and initial heads in m, horizontal K and optional vertical K in m/day, specific storage in 1/m, specific yield as a fraction. Input masks distinguish active, fixed, convertible and vertical pass-through cells. Fixed heads use their initial values. |
| `SFRPackage` | One optional active network, with fixed external inflows in m³/day, SI Manning n and `unit_conversion=86400`. Land owns lateral forcing. Supply zero initial lateral, channel precipitation and evaporation. Optional channel storage follows the DarcyWarp SFR scheme. |

### One accepted interval

1. Split the weather record at midnight, the end of application and each
   groundwater boundary. Nest soil steps within that interval. At midnight
   before new rain and mobile refill, compare yesterday's SMD with the strict
   trigger `SMD > trigger × PAW`. Respect the crop and system seasons, return
   interval and application limit. Divide the net request by efficiency to obtain
   gross demand. Split each well's remaining supply pro rata within a priority.
2. Apply gross withdrawal times efficiency over the scheduled window. The
   remaining fraction is an explicit off-domain loss. There is no conveyance
   storage. Only effective irrigation and precipitation enter the surface.
   For optional head feedback, scale the original planned delivery linearly from
   zero to full across the operating range at the end-of-step head. Recompute
   land and groundwater from the same snapshot with damping until deliveries,
   heads and reach exchange agree. Unused supply is not reassigned. Only actual
   delivery resets a pixel's return counter.
3. Use the inclined subgrid reconstruction and terrain-directed Manning flux.
   On a uniform plane the unit discharge is `h^(5/3) sqrt(S) / n`. Limit the
   time step using outgoing discharge derivatives and a CFL bound of at most
   0.4. Recheck after sources and apply one common donor limiter to all
   outgoing faces. A shared signed face volume moves water once. A receiving
   pixel can accept only available water within its remaining rate and storage
   limits. Excess stays ponded or moves downslope.
4. Use reference ET times crop coefficient once. Debit direct ET first and
   stressed root ET against remaining demand at day end. Refill the deficit,
   then the mobile store. Percolation moves water into available vadose storage.
   For storage V, interval D days and delay T days, release
   `min(V × (1 − exp(−D/T)), drainage_limit × D)`. Only this release becomes
   recharge. The driver does not add UZF, curve-number runoff, another soil
   balance or overlapping groundwater ET.
5. Sum recharge volumes by horizontal overlap. Divide by the full receiving
   column area and D to get m/day. Reject holes and nonzero transfers to
   inactive or prescribed-head receivers. Apply recharge at the uppermost
   active cell, withdrawals as `−gross / D` and integrated outlet inflow as
   `lateral / D` in m³/day. Use accepted NPF/STO, WEL and SFR water receipts.
   Positive `stream_gain` means that the aquifer supplied the stream.
6. Verify local, paired and catchment balances before advancing the clock.
   A failed numerical trial restores all stores and controller state and can
   retry with a shorter interval. Exhaustion raises `RejectedStep`. A breached
   physical limit raises `DomainError` and leaves the last accepted state intact.

### Reading the water balance

Transfer arrays contain **m³ over the accepted interval**. Heads, stages and
surface depths are in m. Each interval carries its seed and timestamps. Use
`precipitation`, `requested_net`, `planned_by_well`, `by_well`, `delivered_net`
and `unmet_net` to distinguish pre-feedback gross allocation, accepted gross
withdrawals by well and pixel, and net deliveries. `land.face_x` and
`land.face_y` are signed volumes in increasing column and row directions.
`land.recharge` is on the native grid, `recharge` on the groundwater grid and
`lateral` in network order. `land.worst` and `groundwater.worst` identify the
largest local residual, its sign and cell or reach index.

```text
residual = precipitation + upstream + boundary_in
         − direct_et − root_et − application_loss − export − boundary_out
         − Δsurface − Δsoil − Δaquifer − Δchannel
```

Soil storage is PAW minus SMD plus mobile and vadose water. Pumping, delivery,
infiltration, run-on, percolation, recharge and bed exchange are internal
transfers. Use `Budget.total(s.budget for s in steps)` for selected periods.
`session.absolute_error` adds absolute interval closure errors to expose
cancellation. A paired transfer must agree within `1e−10 + 1e−12 B` m³.
The local and catchment limits are `1e−8 + 1e−8 B` m³. B is the sum of the
absolute balance terms, including changes in storage. The NPF final relative
tolerance is `1e−11` to keep iterative error small on finer grids.

## Numerical checks

The [tests](../tests/integrated) include independent calculations, wet restart,
injected failures, matched package schedules, allocation, threshold and
conservation checks. Run them from a checkout with the test dependencies.
For live replay put MODFLOW **6.6.2** on `PATH`. Without that binary the
native comparison skips and cannot qualify the groundwater interface.

```bash
python -m pip install '.[test]'
export DARCY_FLOAT=float64
python -m pytest -q -s -ra tests/integrated
PYTHONPATH=.:working_tests python -m pytest -q -ra -m 'not regional_parity'
```

Reference results below use Linux CPU FP64, Python 3.12.14, Warp 1.17.0,
NumPy 2.3.5, SciPy 1.17.0 and FloPy 3.12.0. The native executable had SHA-256
`9acdb07cae589555355b5d25b5ec1a7af7a0127ff95339ee14971ec7df6641ab`.

The CPU run reported 179 passes and 743 passing subtests. Thirty CUDA cases
skipped and five high-memory regional tests were deselected. The focused
integration run passed all nine tests and 29 subtests, including both live
MODFLOW replays. All three examples also ran against a wheel installed outside
the checkout without the source packages on the import path.

* **Six-hour control.** A confined 100 m × 100 m × 10 m cell with specific
  storage 0.001/m receives 10 m³ and loses 40 m³ to a well. Head falls from
  12.00 to 11.70 m. A separate nonleaking reach routes 8 m³. The suite also
  checks a two-cell backward Euler system, fixed-head compensation, variable
  receiving layers and a vertical pass-through link.
* **Land control.** The plane test checks Manning discharge and balances
  transfer across the donor boundary against downstream infiltration, storage
  and export. Flattening the plane eliminates run-on. The test also checks a
  partially ponded subgrid cell, ET exhaustion and a prescribed vadose
  half-life. During development, seven 1,800 s pulses with and without ET and
  aggregation factors 1 and 2 were compared with the original component
  sessions. The largest absolute differences were below 4 × 10⁻¹³ m³ for
  outlet volume and 2 × 10⁻¹³ m³ for cell infiltration. The public tests use
  independent equations and fixed control values.
* **Catchment.** Four 1 ha donor pixels irrigate for six hours. Another four
  pixels receive run-on. A 40 mm donor storm crosses midnight on 28–29 February
  2024. Over three days, 800 m³ pumped supplies 640 m³ to the land and
  160 m³ of application losses. The example receives 1,600 m³ of rain and
  300 m³ of upstream inflow. It transfers 777.8511 m³ to groundwater and
  exports 832.1266 m³ through SFR. Over 14 accepted exchanges the signed
  catchment residual was −1.07 × 10⁻⁹ m³ and the largest local error was
  7.10 × 10⁻¹⁰ m³ or less. Restart at wet midnight reproduced the state
  exactly with channel storage enabled.
* **Matched MODFLOW replay.** The test replays every interval's areal
  recharge, WEL and SFR runoff with matched NPF/STO and channel geometry.
  For initial confined heads of 12.0 and 10.5 m, the largest differences were
  7.19 × 10⁻¹² m in head, 3.56 × 10⁻¹⁵ m in stage and 2.99 × 10⁻¹¹ m³ in
  reach exchange and outlet volume. This checks how the groundwater model
  uses the accepted stresses. It cannot establish the physical validity of
  the input land processes.

### Refinement

The [refinement study](../examples/integrated_refinement.py) varies CFL, soil
duration and groundwater duration separately and together. The joint three-day
runs gave the following results. Baseflow sums positive stream gains.

| CFL | Soil step (s) | Groundwater step (s) | Recharge (m³) | Receiving infiltration (m³) | Baseflow (m³) | Final well head (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4 | 1,800 | 21,600 | 773.13 | 1,245.39 | 29.54 | 11.67380 |
| 0.2 | 900 | 10,800 | 776.26 | 1,256.17 | 29.31 | 11.67223 |
| 0.1 | 450 | 5,400 | 776.99 | 1,259.26 | 29.21 | 11.67143 |

Pumping stayed at 800 m³. A separate confined cosine recharge test compares
cell-mean heads to the continuous-space solution of one implicit day. At
8, 16, 32 and 64 columns the maximum errors were 2.95 × 10⁻⁴, 7.53 × 10⁻⁵,
1.89 × 10⁻⁵ and 4.74 × 10⁻⁶ m. This is consistent with second-order spatial
convergence for this smooth case.

A separate six-hour storm and recession test holds the 400 m × 200 m plane
and 6.25 m soil grid fixed while varying hydraulic spacing. There is no ET or
irrigation. Discharge is averaged over common 900 s intervals.

| Hydraulic width (m) | Receiving infiltration (m³) | Recharge (m³) | Outlet (m³) | Peak (m³/s) | Peak bin end (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 845.71 | 17.406 | 720.55 | 0.14372 | 8,100 |
| 50 | 783.97 | 16.581 | 790.47 | 0.15123 | 7,200 |
| 25 | 745.87 | 16.290 | 832.74 | 0.15189 | 7,200 |
| 12.5 | 721.48 | 15.998 | 859.39 | 0.15198 | 7,200 |
| 6.25 | 706.76 | 15.808 | 875.37 | 0.15198 | 7,200 |

**The coarse grid misses the event criterion.** Using the finer value as
denominator, the 50 m to 25 m change in receiving infiltration is 5.11%,
above the 5% target. The next two changes are 3.38% and 2.08%. The last two
changes in event recharge are 1.82% and 1.20%. The example's 100 m hydraulic
grid is useful for integration tests only. Refining soil pixels alone at
fixed 100 m hydraulic spacing changes receiving infiltration by less than
0.04 m³ on this plane. Repeat the tests using local terrain, wetting fronts,
storm timing, observation support and management rules before selecting a mesh.

## Uncertainty

[The paired example](../examples/integrated_uncertainty.py) uses seed 504
and 12 reproducible draws. Each draw links rainfall and initial deficit and
varies conductivity, delay, efficiency, aquifer K and specific storage.
It compares four treatments on the same observation times. The first two
replay prescribed pumping and runoff. The local treatment routes excess
directly to one destination. The coupled treatment lets runoff pond, move
and infiltrate. The two dynamic treatments calculate irrigation afresh.

The synthetic observation generator uses a separate parameter set and a
smaller hydraulic step. Only first-day pumped volume and head enter the
Gaussian likelihood. The final head in the receiving column and minimum
post-calibration daily discharge are held out. CRPS is the continuous ranked
probability score, with lower values preferred. ESS is effective sample size.

| Treatment | ESS | Head CRPS (m) | Flow CRPS (m³/day) | Mean recharge (m³) |
| --- | ---: | ---: | ---: | ---: |
| Prescribed | 7.19 | 0.00512 | 0.133 | 777.85 |
| Recharge multiplier | 7.18 | 0.01759 | 0.265 | 775.80 |
| Local runoff | 4.04 | 0.31658 | 4.381 | 0.00 |
| Coupled | 4.05 | 0.02274 | 0.337 | 770.43 |

The prescribed case scored best in this small synthetic comparison. The
coupled sample retains recharge–pumping covariance, but its small ESS makes
the probability estimates unstable. The example also reports drawdown and
stream depletion relative to a zero-pumping replay holding land fluxes fixed.
That estimates the direct hydraulic effect of abstraction. A no-irrigation
policy needs a separate land simulation with delivery disabled.

Use `run_ensemble` with a joint parameter draw and a fresh model per seed.
Retain failed members for diagnosis. Accessing the prediction matrix fails
until all trajectories succeed. `condition` accepts a full positive-definite
error covariance, including shared or correlated observations. `score` returns
per-target CRPS, interval widths, 80% and 95% coverage indicators and optional
threshold probabilities. Score like units together.

## Limits for application

* The land link is one-way drainage plus optional head-dependent pumping.
  The driver stops if the upper active convertible head approaches the
  maximum of the specified clearance and rooting depths below terrain, or
  a receiving stage reaches the lowest native outlet sill. Screen the rest
  of the channel for overbank and backwater risk. Kinematic routing does
  not resolve backwater, channel returns, surface seepage or capillary rise.
* This path uses structured layered groundwater and one prescribed SFR
  network. There is no simultaneous UZF delay, second channel network,
  returnable application loss, changing PAW or independently scheduled
  external stresses. Each trial rebuilds the solver to isolate rejected
  states. The integrated path has only been exercised on CPU.
* Before a site forecast, spin up stores, test whether efficiencies really
  represent off-domain loss and use independent drainage, pumping, head and
  streamflow observations over withheld sites or seasons. Check the last
  two refinements against 2% seasonal recharge, pumping and baseflow, 5%
  event infiltration and peak flow, one observation interval in peak timing
  and 0.01 m head changes, using site-specific absolute floors near zero.
  Use tighter limits where a decision is sensitive. Repeat seeds and double
  the ensemble until changes in decision probabilities are below a declared
  tolerance, initially 0.02. Compare with simpler baselines under the same
  holdouts and account for seasonal and sampling variation before claiming
  improved predictive skill.
