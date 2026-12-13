"""Compare annual forecasts with exactly matched readings and the NWT archive."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results")
DATA = ROOT / "temporal"
FIELDS = ("nwt", "prior", "fitted", "half")


def forecasts(year):
    if year not in (1, 2):
        raise ValueError("Expected year 1 or 2")
    tag = "_year2" if year == 2 else ""
    full = pd.read_csv(DATA / f"rollout{tag}.csv", index_col="name")
    half = pd.read_csv(DATA / f"rollout_half{tag}.csv", index_col="name")
    pd.testing.assert_frame_equal(
        full.drop(columns="fitted"), half.drop(columns="half")
    )
    baseline = pd.read_csv(ROOT / "head_targets.csv", index_col="name").loc[full.index]
    if not baseline.common_wet.all() or not full.index.is_unique:
        raise ValueError("Invalid annual target")
    start = 131 + (year - 1) * 52
    if len(full) != 260 or not full.groupby("site").size().eq(52).all():
        raise ValueError("Incomplete annual observations")
    for _, g in full.groupby("site"):
        np.testing.assert_array_equal(g.nper, np.arange(start, start + 52))
    np.testing.assert_allclose(full.prior, baseline.dw, rtol=0, atol=1e-6)
    np.testing.assert_allclose(full.measured, baseline.measured, rtol=0, atol=1e-6)
    t = full.assign(half=half.half, nwt=baseline.nwt, year=year)
    if not np.isfinite(t[list(FIELDS)].values).all():
        raise ValueError("Invalid modelled head")
    return t


def scores():
    a, b = forecasts(1), forecasts(2)
    combined = pd.concat([a, b], verify_integrity=True)
    rows = []
    for period, t in [("year1", a), ("year2", b), ("both", combined)]:
        groups = [("all", t), *t.groupby("subset"), *t.groupby("site")]
        # Leave each site out of the score in turn. The fitted field stays fixed.
        groups.extend(("except_" + site, t[t.site != site]) for site in t.site.unique())
        for key, g in groups:
            row = {
                "period": period,
                "subset": key,
                "start": g.model_date.min(),
                "end": g.model_date.max(),
                "n": len(g),
            }
            for field in FIELDS:
                r = g[field] - g.measured
                row[field + "_rmse_m"] = np.sqrt(np.mean(r * r))
                row[field + "_bias_m"] = r.mean()
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    table = scores()
    table.to_csv(DATA / "annual_scores.csv", index=False, float_format="%.10g")
    print(
        table.query(
            "subset in ['all','seen_wells','new_wells','except_h_g40_0366']"
        ).to_string(index=False)
    )
