"""Reproduce the Hāwea full-record calibration and its verification on CPU."""

from check_direction import check
from check_history import compare
from figures import water_levels
from full_figures import contributions, maps, site_modes
from full_fit import Fit
from full_report import report
from full_run import perturb
from history import baseline, pullback, pushforward
from relinearize import jacobian
from validate_fit import verify


def calibrate():
    fit = Fit()
    start = fit.initial()
    ref = fit.loss(*start[:2])
    proposals = {}
    for name, alpha in [("first", 1.0), ("half", 0.5)]:
        u, pred = fit.trial(*start, name, alpha=alpha, store=True)
        proposals[name] = fit.loss(u, pred)
    best = min(proposals, key=proposals.get)
    if proposals[best] >= ref:
        raise ArithmeticError(
            "Neither full nor half step decreased the regularized loss"
        )
    jacobian(best)
    z, pred, J = fit.resume(best)
    delta = fit.step(z, pred, J)
    gain = 1.0 - fit.loss(z + delta, pred + J @ delta) / proposals[best]
    print("Estimated fractional improvement from a second step", gain, flush=True)
    if gain > 0.01:
        z2, y2 = fit.trial(z, pred, J, "second", store=True)
        proposals["second"] = fit.loss(z2, y2)
        if proposals["second"] < proposals[best]:
            best = "second"
            jacobian(best)
    verify(best)
    report(best, [name for name in proposals if name != best])
    contributions()
    maps()
    site_modes()
    water_levels(continuous=True)


if __name__ == "__main__":
    baseline()
    compare()
    pushforward(*pullback())
    perturb(-1)
    perturb(1)
    check()
    calibrate()
