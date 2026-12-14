"""Compare the packed actions against independent native DW step adjoints."""

import numpy as np
import pandas as pd
from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization

from history import OUT, WORK, Domain, Solves
from run_dw import simulation, steady_seed


def compare():
    states = np.load(WORK / "states.npy", mmap_mode="r")
    domain = Domain()
    linear = Solves(domain)
    model = domain.model
    a = model.active
    rng = np.random.default_rng(1009)
    rows = []
    for p in (0, 1, 115, 128, 134, 211, 258):
        step = 7 * p - 2 if p else 0
        old = states[max(step - 1, 0)]
        initial = model.initial.copy()
        initial[a] = old
        if not p:
            initial = steady_seed()
        with simulation(domain.prepared, initial, model.kx) as (solver, advance):
            h, _ = advance(p, 4 if p else 0)
            err_head = np.max(abs(h[a] - states[step]))
            op = NPFLinearization(solver)
            try:
                seed = np.zeros_like(h)
                seed[a] = rng.normal(size=domain.n)
                river = np.zeros((419, 3))
                d = domain.evaluate(h[a], old, step)
                forcing = seed[a].copy()
                if p in [115, 134]:
                    # Native SFR column 2 is gain by the reach, opposite ORC.
                    for start, stop in [(0, 44), (44, 75), (75, 137)]:
                        c = rng.normal() * 0.001
                        river[start:stop, 2] = -c
                        np.add.at(forcing, d.nodes[start:stop], c * d.dq[start:stop])
                g = op.vjp(
                    seed,
                    boundary_forcing={"sfr": river},
                    fields=("conductivity", "previous"),
                )
                lam = linear.solve(d, forcing, True)
                dx = domain.k_matrix(d).T @ lam
                carry = domain.storage_old(old, step) * lam
                truth = model.kx[a] * g["conductivity"][a].sum(axis=1)
                relative = np.linalg.norm(dx - truth) / np.linalg.norm(truth)
                prior = g["previous"][a]
                change = np.linalg.norm(carry - prior) / max(
                    np.linalg.norm(prior), 1e-10
                )
                rows.append(
                    {
                        "period": p,
                        "max_head_delta_m": err_head,
                        "relative_k_error": relative,
                        "relative_carry_error": change,
                    }
                )
                print(rows[-1], flush=True)
            finally:
                op.close()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        OUT / "native_gradient.csv", index=False, float_format="%.11g"
    )
    if not all(
        max(r["relative_k_error"], r["relative_carry_error"], r["max_head_delta_m"])
        < 1.0e-6
        for r in rows
    ):
        raise ArithmeticError("Packed action does not reproduce DW")


if __name__ == "__main__":
    compare()
