"""Local Gaussian benchmark for the spread of selected predictions, at fixed inputs."""

import sys

import numpy as np

from assess_audit import observed
from assess_run import history
from blank_fit import Design
from blank_run import Stepper, domain, indices
from history import Solves
from joint_run import SITES
from twin_collect import array, offset, save
from twin_rml import bounded
from twin_sensitivity import LABELS, OUT, TOL, WEEKS, advance, calibration, predict


def forecast(d, z, end, x0, mult):
    """Tangent of weekly heads and net flow summed over all stream groups."""
    d.apply(z)
    m = d.m
    history(m, "later")
    m.pumping = mult
    solver, linear = Stepper(m), Solves(m)
    obs = indices(d.t)
    old, x = end, x0
    heads = []
    flows = []
    for p in range(1, WEEKS + 1):
        h, state = solver.advance(old, p, tol=TOL)
        dx, dr = advance(d, linear, x, h, old, p, state)
        heads.append(0.5 * (x[obs] + dx[obs]))
        nodes = m.period(p).nodes
        a = state.dq[:, None] * dx[nodes]
        a[:, d.c : d.c + 7] += dr
        for j, k, v in state.cross:
            a[j] += v * dx[nodes[k]]
        flows.append(a.sum(0) / 86.4)
        old, x = h, dx
    return np.asarray(heads), np.asarray(flows)


def numerical(d, z):
    sim = calibration(d, z)
    h, q, _, _ = predict(d, z, sim["end"], 1.0)
    b, r, _, _ = predict(d, z, sim["end"], 1.2)
    return {
        "heads": h,
        "drop": 1000 * (h - b),
        "net": (r[:, 5:11] - q[:, 5:11]).sum(1) / 86.4,
    }


def calculate(draw):
    d = Design(domain(False))
    z = array(f"jac_{draw}")["z"]
    a = calibration(d, z)
    x = np.zeros((d.m.n, d.n))
    linear = Solves(d.m)
    for j, h in enumerate(a["states"]):
        old = a["states"][max(0, j - 1)]
        state = d.m.evaluate(h, old, j)
        x, _ = advance(d, linear, x, h, old, j, state)
    print("tangent at end of fit", draw, linear.error, flush=True)
    u, v = forecast(d, z, a["end"], x, 1.0)
    b, r = forecast(d, z, a["end"], x, 1.2)
    values = {"heads": u, "drop": 1000 * (u - b), "net": r - v}
    direction = array(f"test_{draw}")
    eps = direction["step"]
    vector = direction["v"]
    # Separate models prevent a later history from entering another calibration.
    plus = numerical(Design(domain(False)), z + eps * vector)
    minus = numerical(Design(domain(False)), z - eps * vector)
    for k in ("heads", "drop", "net"):
        raw = (plus[k] - minus[k]) / (2 * eps)
        rel = np.linalg.norm(raw - values[k] @ vector) / np.linalg.norm(raw)
        values[k + "_fd"] = raw
        values[k + "_relative"] = rel
        print("directional check", draw, k, rel, flush=True)
    np.savez_compressed(OUT / f"linear_{draw}.npz", **values)


def linear_steps(d, j, data, use):
    """Same perturbations, with and without box bounds, no trust radius."""
    z = j["z"]
    R = d.L / d.unit
    w = d.t.w / d.unit
    G = w[:, None] * j["J"]
    r = w * (j["fine"] - d.t.y) - data["noise"][use]
    p = R @ z - data["prior"][use]
    unconstrained = np.linalg.lstsq(
        np.vstack((G, R)), -np.hstack((r, p)).T, rcond=None
    )[0].T
    boxed = np.stack(
        [bounded(d, G, a, R, b, z, np.inf) for a, b in zip(r, p, strict=True)]
    )
    return z + unconstrained, z + boxed


def centred(x):
    return (x - x.mean(0)).T / np.sqrt(len(x) - 1)


def compare(data):
    """Compare undamped local SDs, projected sample SDs and simulated SDs."""
    d = Design(domain(False))
    inv = np.linalg.inv(d.L / d.unit)
    measured = np.isfinite(observed().iloc[:WEEKS].to_numpy())
    rows = []
    projected = []
    for draw in LABELS:
        j = array(f"jac_{draw}")
        a = array(f"linear_{draw}")
        base = array(f"base_{draw}")["levels"] + offset(draw)[0][:2]
        peak_week = (base[0] - base[1]).argmax(0)
        use = data["draw"] == draw
        z = data["z"][use]
        heads = data["levels"][use, 0]
        q = data["flux"][use, :2, :, 5:11]
        net = (q[:, 1] - q[:, 0]).sum(2).mean(1) / 86.4
        drop = 1000 * (heads - data["levels"][use, 1])
        scale = (d.t.w / d.unit)[:, None] * j["J"] @ inv
        _, s, v = np.linalg.svd(scale, full_matrices=False)
        factor = (inv @ v.T) / np.sqrt(1 + s**2)
        free, box = linear_steps(d, j, data, use)
        projected.append((free, box))
        empirical = centred(z)
        bounded_sample = centred(box)
        free_sample = centred(free)

        def add(
            metric,
            J,
            y,
            kind,
            week=None,
            draw=draw,
            a=a,
            factor=factor,
            empirical=empirical,
            bounded_sample=bounded_sample,
            free_sample=free_sample,
        ):
            def rms(x):
                return np.sqrt(np.sum(x**2, axis=-1).mean())

            rows.append(
                {
                    "draw": draw,
                    "metric": metric,
                    "centre_peak_week": week,
                    "prior_sd": rms(J @ inv),
                    "linear_unbounded_sd": rms(J @ factor),
                    "linear_same_seeds_sd": rms(J @ free_sample),
                    "linear_bounded_sd": rms(J @ bounded_sample),
                    "projected_sample_sd": rms(J @ empirical),
                    "nonlinear_sample_sd": np.sqrt(y.var(axis=0, ddof=1).mean()),
                    "fd_relative": float(a[kind + "_relative"]),
                }
            )

        add("observed_heads_m", a["heads"][measured], heads[:, measured], "heads")
        add("mean_depletion_lps", a["net"].mean(0), net, "net")
        for i, site in enumerate(SITES):
            add(
                "peak_" + site + "_mm",
                a["drop"][peak_week[i], i],
                drop[:, :, i].max(1),
                "drop",
                peak_week[i] + 1,
            )
    save(rows, "linear_spread")
    free, box = map(np.vstack, zip(*projected, strict=True))
    np.savez_compressed(
        OUT / "linear_steps.npz",
        unbounded=free,
        bounded=box,
        draw=data["draw"],
        member=data["member"],
    )


if __name__ == "__main__":
    calculate(int(sys.argv[1]))
