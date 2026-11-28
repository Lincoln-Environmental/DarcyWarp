# Targeted DEM-start recovery evidence

All three holdouts passed independent physical balance and tight MF6 head parity in targeted DEM-start runs. Each used the existing 240-update limit, five K-cycle levels, mixed-fast precision and CUDA graphs. The 10 µm anchored-cell allowance, 1 µm acceptance RMS and 5 mm maximum head-difference gate were retained. Tight comparisons reused completed native solutions.

| Case | Previous DEM outcome | Newton updates | FGMRES iterations | Relative imbalance | Maximum tight head difference | Iteration seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1301 | Physical closure failed at update 240 | 209 | 52,737 | 5.63e-10 | 0.038 mm | 580.84 |
| 1503 | Physical closure failed at update 240 | 116 | 27,171 | 7.55e-10 | 0.037 mm | 1,043.18 |
| 1809 | Head maximum failed at 7.92 mm | 63 | 9,134 | 1.43e-11 | 0.021 mm | 128.47 |

The 1301 and 1503 targeted runs used the initial checked sparse factor ordering. A separate 1503 saved-state test confirmed that minimum-degree ordering retained the linear error checks and reduced the cost of that checked correction to about 10 s. The 1809 iteration time includes periodic diagnostic checkpoint writes. These runs establish targeted convergence. The full-suite pass measures the common implementation and timing configuration.

## Fallback acceptance and consistency

In the baseline, IMS-style DVCLOSE acted as permission to accept an unbalanced trial when another backtracking reduction would make the head displacement small. The last such steps in 1301 and 1503 increased flow RMS by 814 and 8.6 times. Trials use separate head, face and residual buffers. The focused CPU and CUDA test verifies that a rejected short trial leaves the committed fields unchanged.

DVCLOSE now stops backtracking after the flow test fails. The solver defers bounded uphill candidates while checking the remaining directions. On stagnation it reuses the independent sparse Jacobian and existing checked linear solve. Each sparse correction still goes through the device nonlinear line search. If a checked correction makes little progress, a rejected candidate can serve as a temporary guess. The original workspace is reconstructed before the composite change is considered for acceptance, and the composite must improve physical flow RMS.

At 1301's original rejected endpoint, a checked correction reduced the independently computed flow error by 93% in a single full step. Capping growth without improving the direction stalled near 0.031 m³/day. The checked recovery reached acceptance from DEM with eleven sparse Newton updates among 209 outer updates.

At 1503's rejected endpoint, a nearly exact Newton solve proposed up to 145 m. At a step fraction of 1/16, the physical flow error grew 152-fold with no drain activation. A full proposal also activated a drain. Forecasting that branch alone left a large error from horizontal face transitions. The recovery uses the measured nonlinear prediction defect divided by local head change as a temporary diagonal restraint. On the saved state this reduced flow RMS by 42% and absolute cell imbalance by 89% at a full step.

## Weakly restrained head refinement

At the tight MF6 heads for 1809, the discrete residual over the 13 discrepant cells and their neighbours was at most 5.55e-9 m³/day. Across 32 incident faces, the reconstructed flows agreed within 1.99e-8 m³/day, and the saturated thickness agreed within 7.71e-9 m in the 25-cell neighbourhood. Native drain and general-head exchanges agreed in the patch, with no drain activation change between endpoints. These single-layer cells have no vertical faces.

Six extra Newton updates from the baseline DarcyWarp endpoint reduced the maximum head difference from 7.92 to 0.23 mm on the unchanged equations. The production path attempts further descending Newton steps after physical acceptance if the most recent correction exceeds half the regional head-comparison scale. Each refinement must continue to pass the physical gates. A fresh DEM run used the corrected trial recovery to get past the shared fallback stall and passed with one final refinement.
