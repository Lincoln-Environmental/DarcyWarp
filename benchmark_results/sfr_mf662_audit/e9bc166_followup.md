# SFR production acceptance audit after `e9bc166`

DarcyWarp kept device-native physical acceptance as the default throughout
this audit. Measurements used an RTX 4070 Ti SUPER with Warp 1.17.0 and
native MF6 6.6.2. Head and flow differences use the original model units.

## Acceptance regressions

| Case | Audited behavior | Corrected behavior |
| --- | --- | --- |
| TAB6, inflow 2.5, 2 depth iterations | Device mode accepted depth 1.25, at which Manning discharge is 1.83796 | Device and independent modes reject. With 100 iterations both accept depth 1.45667331622 and discharge 2.5. |
| Balanced floating transient component | The continuous resident solve changed the previous mean head | Continuous, split and restarted histories and individual steps retain the mean of 10 in device, independent and periodic modes. |
| SFR-only outlet below the bed | A start at head 8 was rejected as ungrounded | The numerical active-set seed converges to about 10.3375217 from the original head. The head also agrees with a start on the active exchange branch. |
| Two reaches recycle water through one groundwater cell | Local derivatives certified physical restraint and accepted different datums | The net routed response identifies a floating datum. Initial numerical guesses of 8.01, 8.03 and 8.05 all retain the previous physical head of 8.03. |
| Failed head-only solve | The API returned its rejected trial heads | The public API raises `GroundwaterConvergenceError`. Diagnostics flag the trial and accepted groundwater and channel states remain available for retry. |
| Zero flow and zero absolute tolerance | `0/0` produced a rejected NaN despite zero residual | The scaled residual is exactly zero. A nonzero residual with zero allowance fails. |
| Binary head gates | Per-record offsets hid drift. A calculated NaN could pass the maximum-error gate. | A verified floating component uses one initial offset, drift is reported separately, and missing or invalid calculated heads fail qualification. |
| Segmented EVT | FloPy 3.12 exposed `pxdp1` where the importer read `pxdp_0` | The importer validates both actual field layouts and their paired fractions. The original native EVT/EVTA regression passes under FloPy 3.12. |
| Array `AUXMULTNAME` | A new RCHA or EVTA period block inherited its omitted auxiliary multiplier | MF6 6.6.2 resets that multiplier to zero. Periods without a block keep the previous setting. Native head and package-budget tests confirm both transitions. |
| Confined initial guesses | A normal Warp CPU transient could run the independent physical evaluator during setup | An anchor eligibility check bypasses that evaluation where storage or supported boundary restraint already grounds the system. |

## Native comparisons

The full groundwater suite on the acceptance-correction snapshot passed
232 tests on CUDA with 3 skips. After the topology and downstream recovery
changes, the SFR, history, importer and equation-reference suite passed
138 tests on CUDA and 134 on CPU, with 4 CUDA-only skips in the CPU run.
The CPU run used FloPy 3.12.0. The history suite exercised graph-enabled
and graph-disabled routing, all three acceptance modes and split/restarted
histories.

A later full CUDA run covering HFB, pass-through and downstream probes
passed 235 tests with 3 skips. The subsequent late recovery and cuDSS
fallback tests passed in a focused CUDA run of 176 tests. Its CPU counterpart
passed 135 tests with 4 CUDA-only skips. The additional safeguard checks
passed a 23-test focused run and the unchanged 101-step `p01` comparison on
both backends.
An immutable snapshot containing the final safeguard change passed 223
tests in CPU mode, with 9 skips and 10 legacy-grid comparisons deselected.
The matching frozen CUDA run passed 232 tests with 10 deselections.
The full CPU suite on the earlier `f72b64c` snapshot finished with 233
passed and 9 skipped. That snapshot precedes the array auxiliary reset fix.
After the auxiliary reset change, the affected suites passed 140 on CUDA
and 136 on CPU with four CUDA-only skips in CPU mode. The final immutable
selection passed 233 on CUDA and 224 on CPU. The CPU run had 9 skips and
both runs deselected the same 10 long legacy-grid comparisons.

| Model | Accepted steps CPU and CUDA | CUDA max / RMS head difference | Result |
| --- | ---: | ---: | --- |
| `ex-gwf-sfr-p01` | 101 | `9.11e-8 / 3.85e-8 ft` | Original input passes. Max reach continuity `1.15e-14 ft³/s`, network imbalance `2.61e-14 ft³/s`. |
| `test028_sfr_rewet_nr` | 200 | `5.53e-7 / 5.49e-8` | Original input passes. |
| `test029_lgrsfr_parent` | 1 | `1.93e-5 / 5.83e-7` | Original input converges in 115 nonlinear iterations. Stock head gate remains outside target. |
| `test029_lgrsfr_parent`, tighter native IMS | 1 | `1.84e-8 / 3.63e-10` | Same physical model. DarcyWarp groundwater RMS flow residual `2.35e-9`, max reach continuity `3.33e-16`. |
| `sfr-wetperim` | 2 | `2.27e-7 / 1.08e-7 m` after datum alignment | Raw maximum `0.01751 m`; initial floating datum offset `0.01751 m`; maximum drift `7.91e-16 m`. |
| `test_gwf_rch02`, DIS pass-through | 1 | `5.66e-7 / 3.61e-7` | CPU max / RMS `6.98e-9 / 3.97e-9` in model length units. |
| `test036_twrihfb_nr`, HFB | 1 | `9.19e-6 / 5.04e-6 m` | Original input converges. A tighter native IMS run gives `1.74e-7 / 1.04e-7 m` on both backends. |

The complete SFR-oriented official inventory recorded 69 native completed
cases with CPU and CUDA DarcyWarp attempts. All 25 cases that completed on
both devices passed their available stream gates. The wet-perimeter case
also supplied the head outputs required by the coupled gate. Of the other
44 attempts, 25 used multiple simulation models, 13 required unsupported
GWF packages and 6 required convertible NPF without NEWTON. Four negative
inputs failed in native MF6. Six additional discovery entries could not
be constructed by the harness.

## Solve-only and end-to-end timing

| Model / backend | Numerical solve | Production acceptance | End to end |
| --- | ---: | ---: | ---: |
| Million-cell serial, native MF6 | 96.23 s | Included in solver | 88.01 s |
| Million-cell serial, Warp CPU | 24.23 s | 0.108 s | 30.19 s |
| Million-cell serial, Warp CUDA | 1.561 s | 0.0079 s | 3.951 s |
| Million-cell serial, CUDA with sparse CPU routing | 0.242 s | 0.0084 s | 3.114 s |
| Wide 3,070 reaches, Warp CPU | 0.378 s | 0.0049 s | 1.413 s |
| Wide 3,070 reaches, Warp CUDA | 0.0728 s | 0.0036 s | 0.809 s |
| Wide 3,070 reaches, CUDA with sparse CPU routing | 0.0743 s | 0.0041 s | 1.329 s |

Native serial solve-only time comes from the instrumented 6.6.2 build.
End-to-end time comes from the stock 6.6.2 executable. Stock MF6 took
0.309 s end to end on the wide model. On the million-cell model the
all-CUDA maximum / RMS head differences were `3.29e-7 / 2.08e-7 m`.
The corresponding maximum reach continuity residual was `6.00e-11`
and maximum network residual was `8.06e-8` in model flow units. The
wide model gave `8.34e-9 / 1.40e-9 m`, maximum reach continuity
`3.46e-11` and network residual `5.49e-9`.
Peak reported Warp pool use was 1,624 MiB on both million-cell CUDA
routes. The sparse CPU backend performed 15 reach-head downloads and
65 sparse uploads over four steps. Both CUDA runs recorded zero
independent endpoint evaluations.

On CPU, downstream-only sparse recovery reproduced every derivative
from full routing on two synthetic 3,000-reach graphs. On 300 independent
10-reach chains it reduced reach solves from 9,003,000 to 19,500 and
construction time from 20.33 s to 0.418 s. On one 3,000-reach chain it
used 4,504,500 reach solves and 2.07 s against 20.87 s for full routing.
The long-chain worst case remains quadratic. The standard Newton
approximation continues to use the local MF6-style derivative.

## Qualification boundaries

The original Middle Humboldt model imports with HFB and vertical
pass-through cells. MF6 6.6.2 rejects the archival starting-head binary
because it contains six layer headers. The archive's MF6 6.1.0 reads it
and reached normal termination after all 661 steps. The original default DarcyWarp CUDA run stopped
at period 1, step 1 with a groundwater RMS residual of `1.298 ft³/day`
and relative imbalance of `2.39e-4`. Evaluating the first 6.1.0 endpoint
in DarcyWarp independently gave RMS `1.13e-3 ft³/day` and relative
imbalance `3.31e-7`. With routed sparse recovery after stalled saturated
directions, the original first timestep passed physical acceptance in 30
iterations with relative cell imbalance `6.05e-11` and head-equivalent RMS
residual `7.40e-12 ft`. An independent evaluation at the saved endpoint
gave RMS groundwater residual `1.69e-7 ft³/day` and signed imbalance
`8.28e-8 ft³/day`. The first-step head maximum/RMS differences were
`1.24e-3`/`5.59e-5 ft` against archived MF6 6.1.0 and
`1.90e-3`/`7.14e-5 ft` against MF6 6.6.2. The second reference used a
separate scratch copy with losslessly converted binary record headers and
unchanged numerical inputs. That native run also completed all 661 steps.
The next step exposed RCHA and EVTA auxiliary
multiplier inheritance. In the version with incorrect forcing, the
period-2 head maximum/RMS differences against MF6 6.6.2 were `606.35`/
`6.23 ft`. `bndgrid_reset` confirms that MF6 6.6.2 resets AUXVAR before
reading each new block, so these two array packages apply zero flux in
that period. With the corrected importer, the independent DarcyWarp
groundwater RMS residual at the same native endpoint dropped from
`841.83` to `1.35e-3 ft³/day`. The corrected CUDA rerun accepted 11 of
661 steps. Across 2,749,956 valid cell-head comparisons over those saved
steps, the maximum and RMS differences against MF6 6.6.2 were
`0.0615405 ft` and `8.752e-5 ft`. The highest relative cell imbalance among
the accepted steps was `1.12351e-10`. The process ended during period 12
with no solver failure recorded. The full regional comparison and the
preferred head tolerance remain open.

The original `Sfr2weltab` ran to normal termination under MODFLOW-NWT
1.3.0. DarcyWarp covers legacy infiltration, moisture-dependent
conductivity and trailing-wave initialization. Legacy propagation,
delayed recharge, coupled state and CPU/CUDA parity remain open, as
does native SFR coupling to the 2D thickness-integrated formulation.

Routine production acceptance runs on the selected device. Optional
independent or periodic modes still evaluate complete CPU equations.
Balanced floating-datum handling and rare active-set or sparse recovery
paths may use host physical equations. The selectable sparse CPU stream
backend is also used deliberately for some CUDA benchmarks.
