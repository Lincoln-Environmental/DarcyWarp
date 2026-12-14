"""ORC 3d_v1d observation operator, including the dry prediction rule."""

import numpy as np
import pandas as pd


class Targets:
    def __init__(self, domain):
        h = pd.read_csv("heads.csv")
        o = pd.read_csv("other_targets.csv")
        r = o[o.group == "riv"].copy()
        # River group limits are the contiguous masks from ORC's
        # river_target_locs.txt on the first SFR chain, in reach order.
        self.ranges = [(0, 44), (44, 75), (75, 137)]
        r["nper"] = r.name.str.split("_").str[-1].astype(int)
        r["reach"] = r.name.str.split("_").str[1].str[1:].astype(int) - 1
        r["saved_step"] = 4
        self.h = h
        self.r = r
        self.t = pd.concat([h, r], ignore_index=True)
        self.w = self.t.weight.to_numpy()
        self.y = self.t.measured.to_numpy()
        self.seasonal = o[o.group != "riv"].copy()
        assert len(h) == 1603 and len(r) == 6 and (self.w > 0).sum() == 1574
        assert len(self.seasonal) == 263 and (self.seasonal.weight == 0).all()
        self.cell = domain.ids[tuple(h[["k", "i", "j"]].to_numpy().T)]
        assert (self.cell >= 0).all()
        self.bot = domain.bot[self.cell]
        self.convertible = domain.cells[self.cell] != 0
        self.dry = domain.model.interfaces[-1, h.i, h.j] - 5.0
        self.byperiod = {p: g.index.to_numpy() for p, g in h.groupby("nper")}
        self.river = {
            p: g.index.to_numpy()
            for p, g in self.t[self.t.group == "riv"].groupby("nper")
        }
        self.routes = domain.period(0).nodes
        self.number = len(self.t)
        self.summary_key = (
            h.site
            + "_rw"
            + pd.to_datetime(h.model_date)
            .dt.isocalendar()
            .week.astype(str)
            .str.zfill(2)
        )

    def operator(self, p, h, leak):
        # Target projection D with one entry per wet head and one per reach
        # in the six nominated reach-group budgets. Dry replacements are fixed.
        ix = self.byperiod[p]
        c = self.cell[ix]
        dry = self.convertible[ix] & (h[c] <= self.bot[ix])
        prediction = np.where(dry, self.dry[ix], h[c])
        i = ix[~dry]
        j = c[~dry]
        v = np.ones(len(i))
        if p in self.river:
            q, dq, _cross = leak
            for r in self.river[p]:
                a, b = self.ranges[int(self.t.reach.iloc[r])]
                ix = np.append(ix, r)
                prediction = np.append(prediction, q[a:b].sum())
                i = np.r_[i, np.full(b - a, r, dtype=int)]
                j = np.r_[j, self.routes[a:b]]
                v = np.r_[v, dq[a:b]]
        return ix, prediction, i, j, v

    def predict(self, domain, get):
        out = np.full(self.number, np.nan)
        terms = {}
        for p in range(1, 259):
            h = get(p)
            leak = domain.leakage(domain.period(p), h) if p in self.river else None
            ix, y, i, j, v = self.operator(p, h, leak)
            out[ix] = y
            terms[p] = i, j, v
        assert np.isfinite(out).all()
        return out, terms

    def complete(self, pred):
        weekly = pd.Series(pred[: len(self.h)]).groupby(self.summary_key).mean()
        out = np.r_[pred, weekly.loc[self.seasonal.name]]
        assert len(out) == 1872 and np.isfinite(out).all()
        return out

    def projection(self, pred):
        # The first column includes every nonzero residual in the gradient.
        # Additional directions represent individual gauges, site groups,
        # and each of the river observations in the same weighted space.
        residual = self.w * (pred - self.y)
        cols = [residual]
        regular = self.t.group.isin(["h_hf", "h_hf_riv"])
        for name in sorted(self.t.loc[regular, "site"].unique()):
            mask = (self.t.site == name).to_numpy()
            cols.extend([mask, mask * residual])
        for group in ["h_piezo", "h_single_1", "h_single_3"]:
            mask = (self.t.group == group).to_numpy()
            cols.append(mask * residual)
        for i in self.t.index[self.t.group == "riv"]:
            cols.append(np.arange(len(self.t)) == i)
        # Drop any linear dependence, including the sum of group errors.
        u, s, _ = np.linalg.svd(np.stack(cols, axis=1), full_matrices=False)
        q = u[:, s > 1e-10 * s[0]]
        np.testing.assert_allclose(q @ (q.T @ residual), residual, atol=1e-10)
        return q
