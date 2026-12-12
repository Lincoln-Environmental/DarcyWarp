# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproduce the tabular inversion and kinematic-wave check on Warp CPU."""

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.physics.sfr_kernels import _depth, _discharge, _wave_courant
from DARCY_WARP_PACKAGE.physics.sfr_xsections import ReachHydraulics


@wp.kernel(enable_backward=False)
def _sample(flow: wp.array(dtype=wp.float64), values: wp.array2d(dtype=wp.float64), reach: ReachHydraulics):
    i = wp.tid()
    tolerance = wp.float64(1.e-12)
    q = flow[i]
    d = _depth(q, reach, tolerance, 100)
    values[i, 0] = d
    values[i, 1] = _discharge(d, reach)-q
    values[i, 2] = _wave_courant(q, reach, wp.float64(2.), wp.float64(4.), tolerance, 100)


def _triangle(slope):
    """Manning conveyance coefficient of one submerged bank below its crest."""
    return .5*slope*(.5*slope/np.hypot(1., slope))**(2./3.)


def check_rating():
    wp.init()
    table = ((0., 3., 1.), (.5, 0., 1.), (1.1, 0., 1.2), (1.7, 3., 1.))
    reach = ReachHydraulics()
    reach.width = 1.7
    reach.manning = float(np.sqrt(.002)/.03)
    reach.first, reach.last = 0, len(table)
    reach.points = wp.array(table, dtype=wp.vec3d, device="cpu")
    q = np.linspace(1., 2.8, 1001)
    values = wp.empty((q.size, 3), dtype=wp.float64, device="cpu")
    wp.launch(_sample, dim=q.size, device="cpu",
              inputs=[wp.array(q, dtype=wp.float64, device="cpu"), values, reach])
    depth, residual, courant = values.numpy().T

    # Independently invert the analytical rectangular bottom and two triangular
    # banks. The right bank uses the tabulated 1.2 roughness multiplier.
    bank = _triangle(.5/3.)+_triangle(.6/3.)/1.2
    k = np.sqrt(.002)/.03
    low, high = np.zeros_like(q), np.full_like(q, 3.)
    for _ in range(60):
        d = .5*(low+high)
        under = k*(.6+bank*d)*d**(5./3.) < q
        low = np.where(under, d, low)
        high = np.where(under, high, d)
    rating_slope = k*d**(2./3.)*(1.+(8./3.)*bank*d)
    width = .6+1.1*d/3.
    expected = (4./2.)*rating_slope/width
    metrics = dict(samples=q.size, zero_wave_count=int(np.count_nonzero(courant == 0.)),
                   max_flow_residual=float(np.abs(residual).max()),
                   max_depth_error=float(np.abs(depth-d).max()),
                   max_relative_wave_error=float(np.abs(courant/expected-1.).max()))
    print(metrics)
    # The production wave quotient subtracts two areas at a 9.99e-13
    # flow interval. Compare within the cancellation error of that quotient.
    np.testing.assert_allclose(courant, expected, rtol=.005, atol=0.)
    np.testing.assert_allclose(depth, d, atol=1.e-13, rtol=0.)
    return metrics


if __name__ == "__main__":
    check_rating()
