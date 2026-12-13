"""Sensitivity to measurement error assumptions on later monitoring dates."""

from pathlib import Path

import numpy as np
import pandas as pd
from model_optimizer import ConformalBands
from scipy.special import ndtri


def assess():
    root = Path("results/temporal")
    obs = (
        pd.read_csv(root / "predictions.csv")
        .query("split=='later'")
        .sort_values(["nper", "site"])
    )
    assert len(obs) == 50 and obs.nper.nunique() == 10 and obs.site.nunique() == 5

    def field(label):
        return obs.pivot(index="nper", columns="site", values=label).values

    sites = sorted(obs.site.unique())
    y = field("measured")
    mu = field("fitted")
    model = field("fitted_head_sd")
    noise = field("sigma")
    total = np.hypot(noise, model)
    fraction = (noise / total) ** 2
    spread = pd.DataFrame(
        {
            "site": sites,
            "mean_noise_variance_share": fraction.mean(axis=0),
            "mean_head_sd_m": model.mean(axis=0),
            "mean_assumed_error_sd_m": noise.mean(axis=0),
            "mean_predictive_sd_m": total.mean(axis=0),
        }
    )
    spread.to_csv(root / "variance_sources.csv", index=False, float_format="%.9g")
    # The error scores used to estimate each multiplier are from the first
    # half of the later dates. Never use the evaluation dates for scaling.
    bands = ConformalBands.fit(y[:5], mu[:5], total[:5], probability=0.8)
    low, high = bands.intervals(mu[5:], total[5:])
    nominal = ndtri(0.9) * total[5:]
    rows = []
    for label, lo, hi in [
        ("nominal", mu[5:] - nominal, mu[5:] + nominal),
        ("rescaled", low, high),
    ]:
        coverage = (lo <= y[5:]) & (y[5:] <= hi)
        width = hi - lo
        score = width + 10 * (np.maximum(0, lo - y[5:]) + np.maximum(0, y[5:] - hi))
        for i, site in enumerate(sites + ["all"]):
            j = i if i < len(sites) else slice(None)
            rows.append(
                {
                    "band": label,
                    "site": site,
                    "n": coverage[:, j].size,
                    "mean_width_m": width[:, j].mean(),
                    "coverage": coverage[:, j].mean(),
                    "interval_score_m": score[:, j].mean(),
                }
            )
    pd.DataFrame(rows).to_csv(root / "rescaling.csv", index=False, float_format="%.9g")
    print("Mean assumed measurement variance share", fraction.mean())
    print(pd.DataFrame(rows).query("site=='all'").to_string(index=False))


if __name__ == "__main__":
    assess()
