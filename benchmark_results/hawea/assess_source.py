"""Rebuild later boundary data from the ORC archive. This step uses no later heads."""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from assess_tangent import DATES, OUT, WORK, save
from joint_physics import Joint
from joint_run import SITES

PIN = "1e76483203312c3666c8fc54b441df96a1f33a8d"
PROCESSED = "model_build/processed_input_data/"
BASE = "model_build/base_data/"
DAILY = (
    "water_permit_meter_results_2022-07-20/water_permit_meter_daily_data_2022-07-20.csv"
)
RACE = "Hawea Irrigation Co - Lake Hawea Takes (daily).csv"
LAKE = "Amalgamated Lake Hawea Levels (weekly & daily).csv"
GAUGE = "Hawea River - ORC Gaugings for Gain & Loss Estimation.xlsx"
CODES = ["irrig_code_" + v + ".txt" for v in ("pre_2020", "2020", "2021_on")]


def source(root):
    dest = WORK / "source"
    dest.mkdir(parents=True, exist_ok=True)
    names = [
        PROCESSED + k
        for k in [
            "hillside_flows.csv",
            "river_loc_data.csv",
            "river_stage_data.csv",
            "historical_pumping.csv",
            "race_loc_data.csv",
            "catchment_locs.csv",
            "flowmeter_loc_mapper.csv",
            "zone_near_river.txt",
            "pump_mover.txt",
            *CODES,
        ]
    ]
    names += [
        PROCESSED + f"rch_historical_record_from_historical_unlimited/{i}.nc"
        for i in (2019, 2020, 2021)
    ]
    names += [
        BASE + k
        for k in [
            LAKE,
            RACE,
            GAUGE,
            "River_Level_Hawea.csv",
            "Rainfall_Hawea.csv",
            DAILY,
        ]
    ]
    names += [BASE + "moraine.txt"] + [
        "Scenarios/processed_input_data/adequate_penetration_" + v + ".csv"
        for v in ["long_current", "long_nat", "optimised"]
    ]
    names += ["targets_and_sensitive_sites/processed_data/river_target_locs.txt"]
    rows = []
    for item in names:
        file = dest / Path(item).name
        key = PIN + ":" + item
        blob = subprocess.check_output(
            ["git", "-C", root, "rev-parse", key], text=True
        ).strip()
        if not file.exists():
            with file.open("wb") as out:
                subprocess.run(["git", "-C", root, "show", key], stdout=out, check=True)
        data = file.read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != blob:
            raise ValueError(item)
        rows.append({"file": item, "sha256": hashlib.sha256(data).hexdigest()})
    save(pd.DataFrame(rows), "input_hashes")
    return dest


def series(src, name, fmt="%Y-%m-%d"):
    d = pd.read_csv(src / name, index_col=0)
    d.index = pd.to_datetime(d.index, format=fmt)
    return d


def week(d):
    return d.resample("W-SAT").mean().reindex(DATES + pd.Timedelta(days=6))


def meters(src):
    a = series(src, RACE, "%d/%m/%Y").Combined
    b = pd.read_csv(
        src / Path(DAILY).name, low_memory=False, dtype={"water_meter_no": str}
    )
    b = b[b.water_meter_no.isin(["999", "1054"])]
    b = b.pivot(index="date", columns="water_meter_no", values="total_usage")
    b.index = pd.to_datetime(b.index)
    e = (b.sum(axis=1).reindex(a.index) - a).abs()
    assert len(e) == 2121 and e.max() < 0.0001
    print("race overlap", len(e), e.max())
    x = b.loc[b.index > a.index[-1]]
    assert x.notna().all().all()
    return pd.concat([a, x.sum(axis=1)]).sort_index()


def cells(src):
    pump = pd.read_csv(src / "flowmeter_loc_mapper.csv", index_col=0)
    pump = pump[pump.ibound == 1].drop(["w_068", "w_025"]).copy()
    xy = pump.i.to_numpy(), pump.j.to_numpy()
    pump["near"] = np.loadtxt(src / "zone_near_river.txt")[xy].astype(bool)
    pump.loc[
        np.loadtxt(src / "pump_mover.txt")[xy].astype(bool) & (pump.k == 0), "k"
    ] = 1
    return pump


def gauge_audit(src, dom, loc, pump, daily):
    masks = np.loadtxt(src / "river_target_locs.txt").astype(int)
    code = masks[loc.i, loc.j]
    for k, (a, b) in enumerate([(0, 44), (44, 75), (75, 137)], 1):
        np.testing.assert_array_equal(np.where(code == k)[0], np.arange(a, b))
    dist = np.column_stack(
        [
            np.linalg.norm(
                pump[["i", "j"]].values[:, None] - np.argwhere(masks == i)[None], axis=2
            ).min(1)
            for i in (1, 2, 3)
        ]
    )
    group = np.where((dist.min(1) <= 15) & pump.near, 1 + dist.argmin(1), -1)
    g = pd.read_excel(src / GAUGE, "comp_read", comment="#").iloc[:6]
    ledger = pd.read_csv("results/joint/observations.csv").set_index("name")
    rows = []
    for r in g.itertuples():
        date = pd.Timestamp(r.date)
        k = int(r.shortname[1:])
        period = (date - DATES[0]).days // 7 + 1
        row = ledger.loc[f"riv_h{k}_{period}"]
        adjustment = daily.loc[date, pump.index[group == k]].sum()
        raw = -86400 * r.gain_loss
        rows.append(
            {
                "group": k,
                "date": date,
                "period": period,
                "day_in_week": date.dayofweek + 2,
                "stream_gain_m3_s": r.gain_loss,
                "unadjusted_m3_day": raw,
                "excluded_pumps_m3_day": adjustment,
                "rebuilt_m3_day": raw + adjustment,
                "archived_m3_day": row.measured,
                "difference": raw + adjustment - row.measured,
                "model_m3_day": row.joint,
                "sigma_m3_day": row.sigma,
            }
        )
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    save(table, "gaugings")


def recharge(src, m):
    from netCDF4 import Dataset, num2date

    parts = []
    for year in (2019, 2020, 2021):
        with Dataset(src / f"{year}.nc") as f:
            t = f["time"]
            dates = num2date(t[:], t.units, only_use_cftime_datetimes=False)
            x = np.asarray(f["recharge"][:])[:, m.active[0]]
            assert np.isfinite(x).all()
            parts.append(pd.DataFrame(x, index=pd.DatetimeIndex(dates)))
    d = pd.concat(parts)
    # ORC processes num2date timestamps directly. Check the original convention
    # against model recharge and retain the alternative time alignment for audit.
    a = week(d).to_numpy(dtype=float) * 5
    b = week(d.shift(freq="1D")).to_numpy(dtype=float) * 5
    # ORC ends the calibration extraction at midnight on Saturday (six daily records in the last week).
    a[257] = d.loc["2020-06-21" : pd.Timestamp("2020-06-27")].mean().values * 5
    return a, b


def water(m, f):
    w = f.injection - f.abstraction
    np.add.at(w, f.ids, -f.wells[:, 1])
    return w


def prepare(src):
    m = Joint()
    np.savez_compressed("moraine.npz", mask=np.loadtxt(src / "moraine.txt") == 1)
    values = {"site": SITES}
    for v in ["long_current", "long_nat", "optimised"]:
        rows = pd.read_csv(src / ("adequate_penetration_" + v + ".csv"), index_col=0)
        values[v] = [
            rows.loc[k.replace("h_", "hds_", 1), "adequate_pen"] for k in SITES
        ]
    save(pd.DataFrame(values), "thresholds")
    p = cells(src)
    hill = pd.read_csv(src / "catchment_locs.csv", index_col=0).drop(
        ["Grandview Creek", "John Creek"]
    )
    race = pd.read_csv(src / "race_loc_data.csv", index_col=0)
    raceq = week(meters(src)).values * 0.1 * 1.2
    hillq = week(series(src, "hillside_flows.csv"))
    daily = series(src, "historical_pumping.csv").fillna(0)
    pumpq = week(daily)
    loc = pd.read_csv(src / "river_loc_data.csv", index_col=0)
    gauge_audit(src, m, loc, p, daily)
    p = p[~p.near]

    def ids(df):
        i = m.ids[tuple(df[["k", "i", "j"]].to_numpy(int).T)]
        assert min(i) >= 0
        return i

    stages = week(series(src, "river_stage_data.csv"))[loc.index].values
    flow = (
        week(series(src, "River_Level_Hawea.csv", "%d/%m/%Y")).Flow_Camphill_L_s * 86.4
    )
    streams = np.column_stack(
        [flow, 10 * flow, hillq["Grandview Creek"], hillq["John Creek"]]
    )
    d = pd.read_csv(src / LAKE)
    d.index = pd.to_datetime(d.date, dayfirst=True, format="mixed")
    lake = week(d.iloc[:, 1].resample("D").interpolate()).values - 1 / 3
    rain = week(series(src, "Rainfall_Hawea.csv", "%d/%m/%Y")).Rainfall.values * 7
    hq = (
        1.2
        * hillq[hill.index].values
        / hill.groupby(level=0).i.transform("size").values
    )
    hh, rr, pp = map(ids, [hill, race, p])
    pump = pumpq[p.index].values
    rch, alt = recharge(src, m)

    def wel(i):
        w = np.zeros(m.n)
        np.add.at(w, hh, hq[i])
        np.add.at(w, rr, raceq[i] / len(rr))
        np.add.at(w, pp, -pump[i])
        return w

    print("count excluded", cells(src).near.sum(), "represented", len(p))
    rows = []
    for i in range(206, 258):
        f = m.period(i + 1)
        diff = wel(i) - water(m, f)
        rows.append(
            {
                "period": i + 1,
                "max_stage_m": np.max(abs(f.stage - stages[i])),
                "lake_m": f.lake[f.ghb > 0][0] - lake[i],
                "inflow": np.max(abs(streams[i] - f.inflow[[0, 154, 373, 404]])),
                "wel_max": abs(diff).max(),
                "wel_l1": abs(diff).sum(),
                "well_total": wel(i).sum(),
                "dw_well_total": water(m, f).sum(),
                "rch": np.abs(f.recharge[: m.unconf] - rch[i]).sum(),
                "rch_alt": np.abs(f.recharge[: m.unconf] - alt[i]).sum(),
                "dw_rch": f.recharge.sum(),
            }
        )
    audit = pd.DataFrame(rows)
    print(audit.describe().round(5).to_string())
    save(audit, "overlap")
    if audit.rch_alt.mean() < audit.rch.mean():
        rch = alt
    rates = []
    flags = []
    # Use only complete weeks of available boundary data.
    for i in range(258, 344):
        w = i - 258
        ref = m.period(207 + w % 52)
        complete = w < 52
        met = w < 78
        well = wel(i) if complete else water(m, ref)
        water_in = streams[i].copy()
        if not complete:
            water_in[2:] = ref.inflow[[373, 404]]
        if not met:
            water_in[:2] = ref.inflow[[0, 154]]
        stage = stages[i] if met else ref.stage
        level = lake[i] if met else ref.lake[ref.ghb > 0][0]
        r = rch[i] if met else ref.recharge[: m.unconf]
        rates.append((well, r, stage, level, water_in))
        flags.append(
            {
                "week": w + 1,
                "start": DATES[i],
                "end": DATES[i] + pd.Timedelta(days=6),
                "lake_river_recharge": met,
                "well_hill_race": complete,
                "fallback_period": 0 if complete else 207 + w % 52,
                "rain_mm": rain[i] if met else np.nan,
                "lake_m": level,
                "camphill_m3_day": water_in[0],
                "recharge_m3_day": r.sum(),
                "net_well_m3_day": well.sum(),
                "meter_pumps_m3_day": pump[i].sum() if complete else np.nan,
                "races_m3_day": raceq[i] if complete else np.nan,
                "hills_m3_day": hq[i].sum() if complete else np.nan,
            }
        )
    save(pd.DataFrame(flags), "forcing")
    data = dict(
        zip(
            ["well", "recharge", "stage", "lake", "inflow"],
            map(np.asarray, zip(*rates)),
        )
    )
    for k, x in data.items():
        if not np.isfinite(x).all():
            raise ValueError(k)
    np.savez_compressed("later_forcing.npz", **data)
    np.savez_compressed(
        "irrigated.npz", mask=np.array([np.loadtxt(src / n) >= 0 for n in CODES])
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    prepare(source(sys.argv[1]))
