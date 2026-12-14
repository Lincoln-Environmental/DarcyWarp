"""Forward stress tests, including a continuous hindcast from the joint end state."""

import sys
import time
from types import SimpleNamespace

import numpy as np

from assess_tangent import TAG, WORK, masks, season
from full_operator import Domain
from joint_adjoint import CACHE
from joint_fit import Fit
from joint_forecast import weekly
from joint_run import Stepper, budget, indices

YEARS = [51, 103, 155, 207]


def later(m):
    b = Domain.period(m, 1)
    with np.load("later_forcing.npz") as data:
        frames = []
        for i in range(86):
            f = SimpleNamespace(**vars(b))
            well = data["well"][i]
            f.recharge = np.zeros(m.n)
            f.recharge[: m.unconf] = data["recharge"][i]
            f.injection = np.maximum(well, 0.0)
            f.abstraction = np.maximum(-well, 0.0)
            ids = np.where((f.abstraction > 0) & (m.cells != 0))[0]
            f.wells = np.column_stack(
                [ids, f.abstraction[ids], m.bot[ids] + 0.05 * m.dz[ids], m.bot[ids]]
            )
            f.ids = ids
            f.abstraction[ids] = 0.0
            f.stage = data["stage"][i]
            f.lake = np.where(f.ghb > 0, data["lake"][i], 0.0)
            f.inflow = np.zeros(419)
            f.inflow[[0, 154, 373, 404]] = data["inflow"][i]
            frames.append(f)
    return frames


def history(m, kind):
    m.stresses = {}
    m.now = {}
    if kind == "later":
        frames = later(m)
    else:
        p = int(kind.removesuffix("_fixed"))
        frames = [Domain.period(m, p + i % 52) for i in range(86)]
        if kind.endswith("_fixed"):
            # Keep the later withdrawal schedule, changing only the other stresses.
            result = []
            for ref, pump in zip(frames, later(m), strict=True):
                f = SimpleNamespace(**vars(ref))
                f.abstraction, f.wells, f.ids = pump.abstraction, pump.wells, pump.ids
                f.rhs = f.injection - f.abstraction + f.recharge
                result.append(f)
            frames = result
    m.stresses.update({i + 1: f for i, f in enumerate(frames)})
    m.now = {}


def stress(
    m,
    p,
    factor,
    irrigated=0.0,
    mask=None,
    rain=1.0,
    lake=0.0,
    river=0.0,
    hill=1.0,
    demand=1.0,
):
    m.pumping = factor * demand
    f = m.period(p)
    if rain != 1 or irrigated:
        f.recharge *= rain
        if irrigated:
            f.recharge[: m.unconf] *= np.exp(0.25 * irrigated * mask)
    if hill != 1:
        f.injection *= hill
    f.rhs = f.injection - f.abstraction + f.recharge
    if lake:
        f.lake = f.lake + lake
    if river:
        f.stage = f.stage.copy()
        f.stage[:373] += river
    return f


def run(
    a,
    z,
    start,
    kind="later",
    factor=1.0,
    fine=False,
    tail=0.0,
    differentiator=None,
    stop=False,
    tol=1e-8,
    **stress_options,
):
    m = a.dom
    m.set_field(*a.field(z[:41], tail))
    history(m, kind)
    if not fine:
        weekly(m)
    stepper = Stepper(m)
    cells = indices(a.t)
    irrig = masks(m)
    old = start.copy()
    levels = []
    ends = []
    flux = []
    begin = time.perf_counter()
    for i in range(86):
        p = i + 1
        ix = season(
            259 + i if kind == "later" else int(kind.removesuffix("_fixed")) + i % 52
        )
        rate = factor if i < 52 else (0.0 if stop else 1.0)
        stress(m, p, rate, z[41] if len(z) > 41 else 0, irrig[ix], **stress_options)
        rates = []
        avg = []
        weights = []
        for step in range(1 + i * 7, 1 + p * 7) if fine else [p]:
            h, d = stepper.advance(old, step, tol=tol)
            rates.append(budget(m, h, d, p))
            weights.append(1.0 / m.seq[step][2])
            avg.append(0.5 * (old[cells] + h[cells]))
            if differentiator:
                differentiator.advance(m, h, old, step, d, irrig[ix], cells)
            old = h
        levels.append(np.average(avg, axis=0, weights=weights))
        ends.append(h[cells])
        flux.append(np.average(rates, axis=0, weights=weights))
        if i % 20 == 0:
            print(kind, factor, i, round(time.perf_counter() - begin, 2), flush=True)
    r = {
        "means": np.asarray(levels),
        "ends": np.asarray(ends),
        "flux": np.asarray(flux),
        "trace": np.asarray(stepper.stats),
        "seconds": time.perf_counter() - begin,
    }
    if differentiator:
        r.update(differentiator.export())
    return r


def centre(kind, factor, fine, stop=False):
    a = Fit()
    z, _, _ = a.start(TAG)
    start = np.load(CACHE / f"{TAG}.npz")["end"]
    result = run(a, z, start, kind, factor, fine, stop=stop)
    suffix = "stop" if stop else str(round(100 * factor))
    path = WORK / f"{kind}_{suffix}_{'fine' if fine else 'weekly'}.npz"
    np.savez(path, **result)
    print("done", path, result["seconds"], abs(result["flux"][:, -1]).max(), flush=True)


if __name__ == "__main__":
    centre(sys.argv[1], float(sys.argv[2]), sys.argv[3] == "fine", "stop" in sys.argv)
