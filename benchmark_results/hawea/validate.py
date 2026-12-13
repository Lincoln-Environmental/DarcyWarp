"""Whole-run checks against ORC's archived 1.2.0 outputs and PEST values."""

from pathlib import Path

import flopy
import numpy as np
import pandas as pd


def rmse(x):
    return np.sqrt(np.mean(np.asarray(x) ** 2))


def save(table, stem, folder=Path("results")):
    pd.DataFrame(table).to_csv(
        folder / (stem + ".csv"), index=False, float_format="%.10g"
    )


def head_scores(t):
    clean = t[t.common_wet]
    rows = []
    for key, s in (
        [
            ("all", clean),
            ("positive", clean[clean.weight > 0]),
            ("regular", clean[clean.group.str.contains("hf")]),
        ]
        + list(clean.groupby("group"))
        + list(clean[clean.group.str.contains("hf")].groupby("site"))
        + list(clean.groupby("zone"))
    ):
        rows.append(
            {
                "subset": key,
                "n": len(s),
                "nwt_obs_rmse": rmse(s.nwt - s.measured),
                "mf6_obs_rmse": rmse(s.mf6 - s.measured),
                "dw_obs_rmse": rmse(s.dw - s.measured),
                "mf6_nwt_bias": (s.mf6 - s.nwt).mean(),
                "mf6_nwt_rmse": rmse(s.mf6 - s.nwt),
                "dw_mf6_rmse": rmse(s.dw - s.mf6),
                "dw_mf6_max": abs(s.dw - s.mf6).max(),
            }
        )
    return pd.DataFrame(rows)


def heads(data):
    f = flopy.utils.HeadFile("model/hawea.hds", precision="double")
    assert f.get_kstpkper() == [(0, 0)] + [(4, p) for p in range(1, 259)]
    np.testing.assert_allclose(f.get_times(), data["time"], rtol=0.0, atol=0.005)
    a = data["ib"] > 0
    bot = data["bot"]
    original = data["head"]
    weekly = []
    out = []
    obs = pd.read_csv("heads.csv")
    sumsq = np.zeros(a.shape)
    count = np.zeros_like(sumsq)
    differences = []
    large = []
    top = data["top"]
    hk = data["hk"]
    for p in range(259):
        n = original[p].astype(float)
        m = f.get_data(idx=p * 3)
        w = np.full(n.shape, np.nan)
        w[a] = np.load(f"dw_output/p{p:03}.npy")
        assert (abs(m[a]) < 1e5).all() and (abs(w[a]) < 1e5).all()
        nwet = (n > 0) & (n < 1.0e5) & a
        mwet = a.copy()
        mwet[0] &= m[0] > bot[0]
        wwet = a.copy()
        wwet[0] &= w[0] > bot[0]
        both = nwet & mwet
        square = (m[both] - n[both]) ** 2
        differences.append(np.sqrt(square))
        for k, i, j in np.argwhere(both & (abs(n - m) > 20.0)):
            large.append(
                {
                    "period": p,
                    "k": k,
                    "i": i,
                    "j": j,
                    "top_m": top[i, j],
                    "bottom_m": bot[k, i, j],
                    "k_m_day": hk[k, i, j],
                    "nwt_m": n[k, i, j],
                    "mf6_m": m[k, i, j],
                    "dw_m": w[k, i, j],
                    "abs_diff_m": abs(m[k, i, j] - n[k, i, j]),
                }
            )
        count[both] += 1
        sumsq[both] += square
        err = w[a] - m[a]
        weekly.append(
            {
                "period": p,
                "nwt_day": data["time"][p],
                "mf6_day": f.get_times()[p],
                "nwt_dry": (a & ~nwet).sum(),
                "mf6_dry": (a & ~mwet).sum(),
                "dw_dry": (a & ~wwet).sum(),
                "wet_mismatch": (nwet != mwet).sum(),
                "dw_mf6_wet_mismatch": (wwet != mwet).sum(),
                "common_wet": both.sum(),
                "mf6_nwt_rmse": np.sqrt(square.mean()),
                "mf6_nwt_max": np.sqrt(square.max()),
                "dw_mf6_rmse": rmse(err),
                "dw_mf6_max": abs(err).max(),
            }
        )
        if not p:
            continue
        t = obs[obs.nper == p].copy()
        idx = tuple(t[["k", "i", "j"]].to_numpy(int).T)
        assert a[idx].all()
        t["nwt"] = np.where(nwet[idx], n[idx], np.nan)
        t["mf6"] = np.where(mwet[idx], m[idx], np.nan)
        t["dw"] = np.where(wwet[idx], w[idx], np.nan)
        t["common_wet"] = (both & wwet)[idx]
        out.append(t)
    f.close()
    table = pd.concat(out, ignore_index=True)
    assert len(table) == 1603 and abs(table.pest_sim - table.nwt).max() < 0.0001
    if large:
        save(
            pd.DataFrame(large).sort_values("abs_diff_m", ascending=False),
            "large_differences",
        )
    delta = np.concatenate(differences)
    q = np.array([0.5, 0.9, 0.95, 0.99, 0.999, 1.0])
    save(
        {"quantile": q, "abs_head_difference_m": np.quantile(delta, q)},
        "transfer_quantiles",
    )
    save(weekly, "weekly")
    save(table, "head_targets")
    s = head_scores(table)
    save(s, "head_scores")
    print(s.head(3).to_string(index=False))
    print("total RMSE", np.sqrt(sumsq.sum() / count.sum()))
    print("dry exclusions", (~table.common_wet).sum())
    np.savez_compressed(
        "results/transfer.npz",
        rmse=np.sqrt(
            np.divide(sumsq, count, out=np.full_like(sumsq, np.nan), where=count > 0)
        ),
        count=count.astype(np.int16),
        active=a,
    )
    # Zero-weight climatologies. Site/week keys reproduce ORC's grouping.
    h = table[table.group.isin(["h_hf", "h_hf_riv"])].copy()
    h["name"] = (
        h.site
        + "_rw"
        + pd.to_datetime(h.model_date).dt.isocalendar().week.astype(str).str.zfill(2)
    )
    u = h.groupby("name")[["nwt", "mf6", "dw"]].mean()
    r = pd.read_csv("other_targets.csv").merge(u, on="name", validate="1:1")
    assert (
        len(r) == 263
        and (r.weight == 0).all()
        and abs(r.pest_sim - r.nwt).max() < 0.0001
    )
    save(r, "seasonal_targets")


def budgets(data):
    weekly = []
    obs = pd.read_csv("other_targets.csv")
    locations = np.loadtxt(
        "source/targets_and_sensitive_sites/processed_data/river_target_locs.txt"
    )
    streams = data["streams"]
    rows = []
    nwt = flopy.utils.CellBudgetFile("nwt/final_opt_model.cbc")
    mf = flopy.utils.CellBudgetFile("model/hawea.cbc", precision="double")
    for p in range(259):
        ix = (4 if p else 0, p)
        row = {"period": p}
        gains = []
        for tag, f, keys in [
            ("nwt", nwt, ("WELLS", "HEAD DEP BOUNDS", "RECHARGE", "STREAM LEAKAGE")),
            ("mf6", mf, ("WEL", "GHB", "RCHA", "SFR")),
        ]:
            for label, k in zip(("wells", "lake", "recharge", "stream"), keys):
                a = f.get_data(text=k, kstpkper=ix)[0]
                q = (a[1] if isinstance(a, list) else a.q).astype(float)
                row[tag + "_" + label] = q.sum()
            assert np.array_equal(
                a.node - 1,
                np.ravel_multi_index(
                    streams[p, :, :3].astype(int).T - 1, (3, 235, 170)
                ),
            )
            if p in (115, 134):
                gains.append(
                    [q[locations.ravel()[a.node - 1] == k].sum() for k in (1, 2, 3)]
                )
        if gains:
            rows.extend(
                {"name": f"riv_h{k + 1}_{p}", "nwt": gains[0][k], "mf6": gains[1][k]}
                for k in range(3)
            )
        weekly.append(row)
    nwt.close()
    mf.close()
    riv = obs.merge(pd.DataFrame(rows), on="name", validate="1:1")
    assert len(riv) == 6 and abs(riv.nwt - riv.pest_sim).max() < 0.02
    save(riv, "river_targets")
    save(weekly, "weekly_flux")
    bd = pd.read_csv("model/hawea.bud.csv")
    dw = pd.read_csv("dw_output/steps.csv")
    assert len(dw) == len(bd) == 1807
    np.testing.assert_array_equal(dw.period, np.repeat(np.arange(259), [1] + [7] * 258))
    np.testing.assert_array_equal(dw.step, np.r_[0, np.tile(np.arange(7), 258)])
    assert dw.relative_imbalance.max() <= 2.0e-6 and dw.head_residual.max() <= 1e-6
    assert np.isfinite(bd.to_numpy()).all() and np.isfinite(dw.to_numpy()).all()
    dw["mf6_day"] = bd.time
    dw["mf6_budget_error_pct"] = bd.PERCENT_DIFFERENCE
    save(dw, "balance")
    print(
        "Max budget measures",
        dw.relative_imbalance.max(),
        abs(bd.PERCENT_DIFFERENCE).max(),
    )


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    data = np.load("data/nwt.npz")
    heads(data)
    budgets(data)
