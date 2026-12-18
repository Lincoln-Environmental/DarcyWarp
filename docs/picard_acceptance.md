# Physical acceptance for unconfined 2D flow

Use `solve(formulation="unconfined", return_info=True)` to inspect a Picard
solution. Only use the heads when `info["converged"]` is true. A head-only
call raises `GroundwaterConvergenceError` on rejection. The iteration option
`accept_on_head_change_only` still requires the physical checks.

The steady check rebuilds transmissivity from the returned heads, accounts
for sources and prescribed-head exchange, and checks every free cell, every
connected set of free cells and the whole grid. A positive face conductance
connects two free cells. Prescribed cells separate components. The steady
limit is 1e-8 in model volume per time plus 1e-6 times the mean of incoming
and outgoing rates, with a floating-point roundoff allowance. The head
residual must also satisfy the inner head tolerance. Transient steps include
storage, use their existing relative budget tolerance and require a head
datum or active storage in each component. At the two storage contacts,
inward forcing can mobilise specific yield.

Inspect `info["physical_period_balance"]` for the return-head residuals,
inflow and outflow, signed percent discrepancy relative to their mean,
component checks and local acceptance. On strips at most six cells wide,
the host solves the frozen equations as a symmetric banded correction in
double precision. The nonlinear and physical acceptance tests still apply.
The number of direct solves is recorded in `info["band_solves"]`.

The regression in `tests/test_picard_physical.py` uses 3 × 1,001 cells
of 10 m side, K of 1,000 m/day, heads of 100 m at both ends and recharge
of 1e-5 m/day. Each of the six end faces must discharge 0.4995 m³/day.
A head change alone can miss most of the 2.997 m³/day supplied.
