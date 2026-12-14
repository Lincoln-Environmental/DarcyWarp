"""Fit only the original 258 weeks. Retain all accepted and rejected cold-start trials."""

import time

import numpy as np
import pandas as pd

from blank_adjoint import reverse
from blank_fit import Design
from blank_run import OUT, WORK, domain, trajectory


def selected(label):
    """Choose a starting vector without reading any earlier fit or later-year result."""
    table = pd.read_csv(OUT / "screen.csv")
    slot = int(label.removeprefix("rank"))
    winner = table[table.selected_rank == slot].iloc[0]
    assert (
        winner.weeks == 258
        and winner.loss <= table.minimum_loss.nsmallest(3).max() + 1e-6
    )
    with np.load(OUT / "screen.npz") as archive:
        return archive["z"][int(winner.draw)], winner.loss


def optimize(label="standard", steps=9):
    if label not in ("standard", "relaxed", "rank1", "rank2", "rank3") or steps < 1:
        raise ValueError((label, steps))
    path = WORK / label
    path.mkdir(exist_ok=True, parents=True)
    t0 = time.perf_counter()
    d = Design(domain(False))
    if label == "relaxed":
        d.lower[d.c + 6] = np.log(0.25)
    damp, radius = 3.0, 1.0
    uniform = label in ("standard", "relaxed")
    if uniform:
        z = np.zeros(d.n)
        if not (WORK / "start_coarse.npz").is_file():
            np.savez(WORK / "start_coarse.npz", **trajectory(d.m, d.t))
        with np.load(WORK / "start_coarse.npz") as file:
            sim = dict(file)
    else:
        # Re-solve from a flat head guess at the tighter calibration tolerance.
        # The prior and all bounds stay centred on the same physical reference.
        z, screened = selected(label)
        sim = d.solve(z)
        np.testing.assert_allclose(d.score(z, sim["pred"])["loss"], screened, rtol=1e-3)
    prev = d.score(z, sim["pred"])
    rows = []

    def record(i, z, sim, accept, damp, radius, **items):
        n = len(rows)
        data = dict(
            trial=n,
            step=i,
            accepted=accept,
            damping=damp,
            radius=radius,
            **d.score(z, sim["pred"]),
            max_closure=float(np.max(abs(sim["flux"][:, -1]))),
            max_error=float(sim["trace"][:, 3].max()),
            retries=len(sim["retries"]),
            seconds=time.perf_counter() - t0,
            **items,
        )
        print(label, "decision", data, flush=True)
        rows.append(data)
        np.savez(path / f"trial{n:02d}.npz", z=z)
        pd.DataFrame(rows).to_csv(path / "progress.csv", index=False)

    record(0, z, sim, True, 0.0, 0.0)
    for i in range(1, steps + 1):
        d.apply(z)
        if uniform and i == 1 and (WORK / "zoned_derivatives.npz").exists():
            with np.load(WORK / "zoned_derivatives.npz") as ff:
                g = dict(ff)
        else:
            g = reverse(d.m, d.t, sim["states"], sim["pred"])
        q = g["q"]
        J = d.project(g)
        if label == "standard" and i in (1, 5):
            np.savez(path / f"jac{i:02d}.npz", q=q, J=J, z=z, pred=sim["pred"])
        for j in range(5):
            dz = d.propose(z, sim["pred"], q, J, damp, radius)
            proj = d.t.w * (sim["pred"] - d.t.y) + q @ (J @ dz)
            expect = prev["loss"] - proj @ proj - np.linalg.norm(d.L @ (z + dz)) ** 2
            if expect < 1.0e-5 * prev["loss"]:
                print("stopped", expect, flush=True)
                return
            try:
                trial = d.solve(z + dz)
            except ArithmeticError as e:
                print("solver rejected trial", str(e), flush=True)
                damp *= 2.0
                radius *= 0.5
                continue
            score = d.score(z + dz, trial["pred"])
            change = prev["loss"] - score["loss"]
            rho = change / expect
            accept = change > 0.0
            record(
                i,
                z + dz,
                trial,
                accept,
                damp,
                radius,
                projected_decrease=expect,
                ratio=rho,
                replay=g["replay"],
                linear=g["linear"],
            )
            if accept:
                z = z + dz
                sim = trial
                prev = score
                if rho > 0.55:
                    damp = max(0.15, damp * 0.5)
                    radius = min(1.35, radius * 1.3)
                elif rho < 0.18:
                    damp = min(8.0, damp * 1.7)
                    radius = max(0.08, radius * 0.72)
                break
            damp = max(1.0, damp * 2.5)
            radius *= 0.45
        else:
            print("no further accepted step", flush=True)
            return


if __name__ == "__main__":
    import sys

    optimize(sys.argv[1], int(sys.argv[2]))
