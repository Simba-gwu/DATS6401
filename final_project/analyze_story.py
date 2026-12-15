"""Phase 2: exploratory analysis and story discovery.

Reads only the Phase 1 tables in data/processed/ and writes compact results to
analysis/. Every number in analysis/story_findings.md comes from these outputs.

Run from the repository root:
    python final_project/analyze_story.py

Definitions used throughout (also in story_findings.md):
* Comparison window: January–October of each year (the latest complete month is
  October 2026, so whole-year totals would compare 12 months with 10).
* Year-over-year (YoY) % for a month = (trips this year - trips in the same
  calendar month last year) / trips in that same month last year * 100.
* Decline: a month whose trips are below the same calendar month one year
  earlier. A sustained decline is a run of 3 or more consecutive such months.
* Recovered to the prior-year level: after a sustained decline, YoY is >= 0 for
  at least 2 consecutive months.
* Recovered to the 2024 level: trips are >= the same calendar month of 2024.
  Rising from one month to the next is NOT recovery, because ridership is
  seasonal.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
from pandas.tseries.holiday import USFederalHolidayCalendar

FINAL = Path(__file__).resolve().parent
PROCESSED = FINAL / "data" / "processed"
OUT = FINAL / "analysis"
FIGS = OUT / "figures"
STATES_ZIP = FINAL.parent / "week9_10" / "data" / "us_states_2023.zip"

YEARS = [2024, 2025, 2026]
WINDOW_MONTHS = range(1, 11)          # January–October
RIDERS = ["member", "casual"]
AM_PEAK, PM_PEAK = (7, 8, 9), (16, 17, 18)
MIN_STATION_BASELINE = 2000           # departures in Jan–Oct of the base year
# Okabe–Ito colours: colour-blind safe; member = blue, casual = orange.
COLORS = {"member": "#0072B2", "casual": "#E69F00", "all": "#555555"}

KEY: dict = {}   # headline numbers -> key_numbers.json


def pct(new, old):
    return 100.0 * (new - old) / old


def save(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.4f")
    return frame


# ---------------------------------------------------------------- load + verify
def load() -> dict[str, pd.DataFrame]:
    t = {name: pd.read_parquet(PROCESSED / f"{name}.parquet") for name in [
        "daily_trips", "hourly_trips", "monthly_summary", "yoy_matched_months",
        "station_activity_monthly", "stations", "duration_hist_monthly", "dockless_grid_monthly"]}
    for frame in t.values():   # nullable/pyarrow ints -> plain numpy for arithmetic
        for col in frame.columns:
            if str(frame[col].dtype) in ("Int64", "int64[pyarrow]"):
                frame[col] = frame[col].astype("int64")
            if str(frame[col].dtype) == "Float64":
                frame[col] = frame[col].astype("float64")
            if str(frame[col].dtype) == "string":
                frame[col] = frame[col].astype(str)
    return t


def verify(t: dict) -> dict:
    """Task 1: confirm coverage and definitions before analysing."""
    report = json.loads((PROCESSED / "validation_report.json").read_text())
    daily = t["daily_trips"]
    days = daily.groupby("date")["trips"].sum()
    full_range = pd.date_range("2024-01-01", "2026-10-31", freq="D")
    checks = {
        "validation_overall_status": report["overall_status"],
        "validation_failures": [c["check"] for c in report["checks"] if c["status"] == "fail"],
        "validation_warnings": [c["check"] for c in report["checks"] if c["status"] == "warn"],
        "date_min": str(days.index.min().date()), "date_max": str(days.index.max().date()),
        "days_expected": len(full_range), "days_present": int(days.index.nunique()),
        "rider_values": sorted(daily["member_casual"].unique()),
        "bike_values": sorted(daily["rideable_type"].unique()),
        "all_months_complete": bool(t["monthly_summary"]["complete_calendar"].all()),
        "total_trips": int(daily["trips"].sum()),
        "share_trips_with_start_station": float(daily["trips_with_start_station"].sum() / daily["trips"].sum()),
    }
    assert checks["days_present"] == checks["days_expected"], "calendar gap"
    assert not checks["validation_failures"], "Phase 1 validation has failures"
    assert set(checks["rider_values"]) == set(RIDERS)
    return checks


# ------------------------------------------------------------- monthly + yearly
def monthly_tables(t: dict) -> pd.DataFrame:
    m = t["monthly_summary"].groupby(["month", "year", "month_num", "member_casual"], as_index=False)["trips"].sum()
    wide = m.pivot_table(index=["month", "year", "month_num"], columns="member_casual", values="trips").reset_index()
    wide.columns.name = None
    wide["all"] = wide["member"] + wide["casual"]
    wide["days"] = pd.to_datetime(wide["month"]).dt.days_in_month
    wide["casual_share_pct"] = 100 * wide["casual"] / wide["all"]
    wide["member_share_pct"] = 100 * wide["member"] / wide["all"]
    save(wide, "monthly_trips")
    long = wide.melt(id_vars=["month", "year", "month_num", "days"], value_vars=["member", "casual", "all"],
                     var_name="rider", value_name="trips")
    long["trips_per_day"] = long["trips"] / long["days"]
    return long


def yearly_matched(long: pd.DataFrame) -> pd.DataFrame:
    """Task 2.1: Jan–Oct totals per year, with per-day normalisation (2024 is a leap year)."""
    w = long.loc[long["month_num"].isin(WINDOW_MONTHS)]
    y = w.groupby(["year", "rider"], as_index=False).agg(trips=("trips", "sum"), days=("days", "sum"))
    y["trips_per_day"] = y["trips"] / y["days"]
    y = y.sort_values(["rider", "year"])
    y["pct_vs_prior_year"] = y.groupby("rider")["trips"].transform(lambda s: pct(s, s.shift()))
    y["pct_per_day_vs_prior_year"] = y.groupby("rider")["trips_per_day"].transform(lambda s: pct(s, s.shift()))
    base = y.loc[y["year"] == 2024].set_index("rider")["trips"]
    y["pct_vs_2024"] = y.apply(lambda r: pct(r["trips"], base[r["rider"]]), axis=1)
    y["window"] = "Jan-Oct"
    save(y, "yearly_jan_oct")
    for _, r in y.iterrows():
        KEY[f"janoct_{r['year']}_{r['rider']}"] = int(r["trips"])
    # Share of the 2024->2025 and 2025->2026 change contributed by each rider type.
    piv = y.pivot(index="year", columns="rider", values="trips")
    contrib = []
    for a, b in [(2024, 2025), (2025, 2026), (2024, 2026)]:
        total = piv.loc[b, "all"] - piv.loc[a, "all"]
        for rider in RIDERS:
            change = piv.loc[b, rider] - piv.loc[a, rider]
            contrib.append({"from": a, "to": b, "rider": rider, "change": int(change),
                            "total_change": int(total)})
    save(pd.DataFrame(contrib), "change_contribution_jan_oct")
    return y


def yoy_tables(long: pd.DataFrame, t: dict) -> pd.DataFrame:
    """Task 2.4: month-by-month YoY, raw and per day, plus a 3-month rolling version."""
    long = long.sort_values(["rider", "year", "month_num"])
    prior = long.assign(year=long["year"] + 1)[["year", "month_num", "rider", "trips", "trips_per_day"]] \
        .rename(columns={"trips": "prior_trips", "trips_per_day": "prior_trips_per_day"})
    y = long.merge(prior, on=["year", "month_num", "rider"], how="inner")
    y["yoy_pct"] = pct(y["trips"], y["prior_trips"])
    y["yoy_pct_per_day"] = pct(y["trips_per_day"], y["prior_trips_per_day"])
    base24 = long.loc[long["year"] == 2024, ["month_num", "rider", "trips"]].rename(columns={"trips": "trips_2024"})
    y = y.merge(base24, on=["month_num", "rider"], how="left")
    y["index_vs_2024"] = 100 * y["trips"] / y["trips_2024"]
    # Rolling 3-month YoY: sum of the last 3 months vs the same 3 months a year earlier.
    full = long.sort_values(["rider", "month"]).copy()
    full["roll3"] = full.groupby("rider")["trips"].transform(lambda s: s.rolling(3).sum())
    roll_prior = full.assign(year=full["year"] + 1)[["year", "month_num", "rider", "roll3"]].rename(columns={"roll3": "roll3_prior"})
    y = y.merge(full[["year", "month_num", "rider", "roll3"]], on=["year", "month_num", "rider"]) \
         .merge(roll_prior, on=["year", "month_num", "rider"], how="left")
    y["yoy_pct_roll3"] = pct(y["roll3"], y["roll3_prior"])
    y = y.sort_values(["rider", "month"])
    save(y[["month", "year", "month_num", "rider", "prior_trips", "trips", "yoy_pct", "yoy_pct_per_day",
            "yoy_pct_roll3", "trips_2024", "index_vs_2024"]], "yoy_by_month")

    # Cross-check against the Phase 1 table (independent computation path).
    p1 = t["yoy_matched_months"].rename(columns={"member_casual": "rider"})
    chk = y.merge(p1, on=["year", "month_num", "rider"], suffixes=("", "_p1"))
    assert len(chk) == len(p1) == 66, "YoY row count mismatch"
    assert np.allclose(chk["yoy_pct"], chk["pct_change"]), "YoY % disagrees with Phase 1"
    assert (chk["prior_trips"] == chk["prior_year_trips"]).all(), "YoY denominator disagrees with Phase 1"
    return y


def decline_recovery(yoy: pd.DataFrame) -> pd.DataFrame:
    """Apply the decline/recovery definitions to each rider type."""
    rows = []
    for rider in RIDERS + ["all"]:
        s = yoy.loc[yoy["rider"] == rider].sort_values("month").reset_index(drop=True)
        neg = s["yoy_pct"] < 0
        run_id = (neg != neg.shift()).cumsum()
        runs = s.loc[neg].groupby(run_id[neg]).agg(start=("month", "first"), end=("month", "last"), n=("month", "size"))
        sustained = runs.loc[runs["n"] >= 3]
        if sustained.empty:
            rows.append({"rider": rider, "sustained_decline": False})
            continue
        first = sustained.iloc[0]
        seg = s.loc[(s["month"] >= first["start"]) & (s["month"] <= first["end"])]
        trough = seg.loc[seg["yoy_pct"].idxmin()]
        after = s.loc[s["month"] > first["end"]]
        nonneg = after["yoy_pct"] >= 0
        rec_prior = None
        for i in range(len(after) - 1):
            if nonneg.iloc[i] and nonneg.iloc[i + 1]:
                rec_prior = after["month"].iloc[i]
                break
        latest = s.iloc[-1]
        y26 = s.loc[s["year"] == 2026]
        rows.append({
            "rider": rider, "sustained_decline": True,
            "decline_start": first["start"], "decline_end": first["end"], "decline_months": int(first["n"]),
            "trough_month": trough["month"], "trough_yoy_pct": round(trough["yoy_pct"], 2),
            "lost_trips_in_decline_run": int((seg["trips"] - seg["prior_trips"]).sum()),
            "recovered_to_prior_year_from": rec_prior,
            "latest_month": latest["month"], "latest_yoy_pct": round(latest["yoy_pct"], 2),
            "latest_index_vs_2024": round(latest["index_vs_2024"], 1),
            "yoy_change_trough_to_latest_pp": round(latest["yoy_pct"] - trough["yoy_pct"], 2),
            "months_2026_at_or_above_2024": int((y26["index_vs_2024"] >= 100).sum()),
            "months_2026_at_or_above_2025": int((y26["yoy_pct"] >= 0).sum()),
            "first_2026_month_at_or_above_2025": (y26.loc[y26["yoy_pct"] >= 0, "month"].min()
                                                  if (y26["yoy_pct"] >= 0).any() else None),
            "aug_oct_2026_vs_2025_pct": round(pct(y26.loc[y26["month_num"].between(8, 10), "trips"].sum(),
                                                  y26.loc[y26["month_num"].between(8, 10), "prior_trips"].sum()), 2),
            "aug_oct_2026_vs_2024_pct": round(pct(y26.loc[y26["month_num"].between(8, 10), "trips"].sum(),
                                                  y26.loc[y26["month_num"].between(8, 10), "trips_2024"].sum()), 2),
        })
    out = save(pd.DataFrame(rows), "decline_recovery_summary")
    KEY["decline_recovery"] = out.to_dict(orient="records")
    return out


# ---------------------------------------------------------- weekday / weekend
def day_types(t: dict) -> pd.DataFrame:
    """Task 2.6: average trips per day by day type, so months with more weekend
    days are not favoured. Federal holidays are their own category."""
    d = t["daily_trips"].groupby(["date", "member_casual"], as_index=False)["trips"].sum()
    hol = set(USFederalHolidayCalendar().holidays("2024-01-01", "2026-10-31"))
    d["day_type"] = np.where(d["date"].isin(hol), "federal holiday",
                             np.where(d["date"].dt.dayofweek >= 5, "weekend", "weekday"))
    d["year"], d["month_num"] = d["date"].dt.year, d["date"].dt.month
    w = d.loc[d["month_num"].isin(WINDOW_MONTHS)]
    g = w.groupby(["year", "member_casual", "day_type"]).agg(trips=("trips", "sum"), days=("date", "nunique")).reset_index()
    g["trips_per_day"] = g["trips"] / g["days"]
    g = g.sort_values(["member_casual", "day_type", "year"])
    g["pct_vs_prior_year"] = g.groupby(["member_casual", "day_type"])["trips_per_day"].transform(lambda s: pct(s, s.shift()))
    save(g, "daytype_jan_oct")
    monthly = d.groupby(["year", "month_num", "member_casual", "day_type"]).agg(
        trips=("trips", "sum"), days=("date", "nunique")).reset_index()
    monthly["trips_per_day"] = monthly["trips"] / monthly["days"]
    save(monthly, "daytype_monthly")
    # Weekend-to-weekday ratio of per-day trips.
    r = g.pivot_table(index=["year", "member_casual"], columns="day_type", values="trips_per_day").reset_index()
    r["weekend_to_weekday_ratio"] = r["weekend"] / r["weekday"]
    save(r, "weekend_weekday_ratio")
    return g


def hourly_profiles(t: dict) -> pd.DataFrame:
    """Task 2.7: average trips per day at each start hour, by rider and day type."""
    h = t["hourly_trips"].groupby(["date", "hour", "member_casual"], as_index=False)["trips"].sum()
    hol = set(USFederalHolidayCalendar().holidays("2024-01-01", "2026-10-31"))
    h["day_type"] = np.where(h["date"].isin(hol) | (h["date"].dt.dayofweek >= 5), "weekend/holiday", "weekday")
    h["year"], h["month_num"] = h["date"].dt.year, h["date"].dt.month
    h = h.loc[h["month_num"].isin(WINDOW_MONTHS)]
    # Divide by the number of calendar days of that type (not days with trips at that hour).
    cal = pd.DataFrame({"date": pd.date_range("2024-01-01", "2026-10-31")})
    cal = cal.loc[cal["date"].dt.month.isin(WINDOW_MONTHS)]
    cal["day_type"] = np.where(cal["date"].isin(hol) | (cal["date"].dt.dayofweek >= 5), "weekend/holiday", "weekday")
    ndays = cal.groupby([cal["date"].dt.year.rename("year"), "day_type"]).size().rename("days").reset_index()
    p = h.groupby(["year", "member_casual", "day_type", "hour"], as_index=False)["trips"].sum().merge(ndays, on=["year", "day_type"])
    p["trips_per_day"] = p["trips"] / p["days"]
    p["share_of_daytype_trips_pct"] = 100 * p["trips"] / p.groupby(["year", "member_casual", "day_type"])["trips"].transform("sum")
    save(p, "hourly_profile_jan_oct")
    wk = p.loc[p["day_type"] == "weekday"]
    peaks = wk.groupby(["year", "member_casual"]).apply(lambda g: pd.Series({
        "am_peak_share_pct": g.loc[g["hour"].isin(AM_PEAK), "share_of_daytype_trips_pct"].sum(),
        "pm_peak_share_pct": g.loc[g["hour"].isin(PM_PEAK), "share_of_daytype_trips_pct"].sum(),
        "am_peak_trips_per_weekday": g.loc[g["hour"].isin(AM_PEAK), "trips_per_day"].sum(),
        "pm_peak_trips_per_weekday": g.loc[g["hour"].isin(PM_PEAK), "trips_per_day"].sum(),
        "offpeak_trips_per_weekday": g.loc[~g["hour"].isin(AM_PEAK + PM_PEAK), "trips_per_day"].sum(),
        "busiest_hour": int(g.loc[g["trips_per_day"].idxmax(), "hour"]),
    }), include_groups=False).reset_index().sort_values(["member_casual", "year"])
    for col in ["am_peak_trips_per_weekday", "pm_peak_trips_per_weekday", "offpeak_trips_per_weekday"]:
        peaks[col.replace("trips_per_weekday", "pct_vs_prior")] = peaks.groupby("member_casual")[col].transform(lambda s: pct(s, s.shift()))
    save(peaks, "weekday_peak_summary")
    return p


# ---------------------------------------------------------------- geography
def station_jurisdiction(stations: pd.DataFrame) -> pd.Series:
    try:
        import geopandas as gpd
        states = gpd.read_file(f"zip://{STATES_ZIP}")[["STUSPS", "geometry"]]
        pts = gpd.GeoDataFrame(stations[["station_id"]], geometry=gpd.points_from_xy(stations["lon"], stations["lat"]),
                               crs="EPSG:4326").to_crs(states.crs)
        joined = gpd.sjoin(pts, states, how="left", predicate="within")
        return joined.drop_duplicates("station_id").set_index("station_id")["STUSPS"].fillna("unknown")
    except Exception as error:  # geography still works without the jurisdiction split
        print(f"  jurisdiction lookup skipped: {error}")
        return pd.Series("unknown", index=stations["station_id"])


def geography(t: dict) -> dict:
    """Task 2.8: station departures, Jan–Oct, on a stable panel of stations."""
    act = t["station_activity_monthly"].copy()
    act["year"], act["month_num"] = act["month"].str[:4].astype(int), act["month"].str[5:].astype(int)
    act = act.loc[act["month_num"].isin(WINDOW_MONTHS)]
    st = t["stations"].copy()
    st["jurisdiction"] = st["station_id"].map(station_jurisdiction(st))

    # Stable panel: stations with at least one departure in EVERY Jan–Oct month of all three years.
    per_month = act.groupby(["station_id", "month"])["departures"].sum()
    months_active = (per_month > 0).groupby(level=0).sum()
    n_months = len(YEARS) * len(WINDOW_MONTHS)
    panel = set(months_active.loc[months_active == n_months].index)

    dep = act.groupby(["station_id", "year", "member_casual"], as_index=False)["departures"].sum()
    dep["in_panel"] = dep["station_id"].isin(panel)
    dep = dep.merge(st[["station_id", "station_name", "lat", "lon", "jurisdiction"]], on="station_id", how="left")

    cov = dep.groupby(["year", "member_casual", "in_panel"], as_index=False)["departures"].sum()
    cov["share_pct"] = 100 * cov["departures"] / cov.groupby(["year", "member_casual"])["departures"].transform("sum")
    save(cov, "panel_coverage")
    KEY["panel_stations"] = len(panel)
    KEY["stations_active_any_janoct"] = int(dep["station_id"].nunique())

    # Share of trips that start at a station at all (dockless trips cannot be placed at stations).
    d = t["daily_trips"].assign(year=lambda x: x["date"].dt.year, m=lambda x: x["date"].dt.month)
    d = d.loc[d["m"].isin(WINDOW_MONTHS)].groupby(["year", "member_casual"])[["trips", "trips_with_start_station"]].sum().reset_index()
    d["share_with_start_station_pct"] = 100 * d["trips_with_start_station"] / d["trips"]
    save(d, "station_start_share")

    jur = dep.loc[dep["in_panel"]].groupby(["jurisdiction", "year", "member_casual"], as_index=False)["departures"].sum()
    jur = jur.sort_values(["jurisdiction", "member_casual", "year"])
    jur["pct_vs_prior_year"] = jur.groupby(["jurisdiction", "member_casual"])["departures"].transform(lambda s: pct(s, s.shift()))
    jur["pct_vs_2024"] = jur.groupby(["jurisdiction", "member_casual"])["departures"].transform(lambda s: pct(s, s.iloc[0]))
    jur_counts = st.loc[st["station_id"].isin(panel)].groupby("jurisdiction").size().rename("panel_stations").reset_index()
    jur = jur.merge(jur_counts, on="jurisdiction")
    save(jur, "jurisdiction_panel_departures")

    # Station-level change on the panel (both rider types summed and separately).
    wide = dep.loc[dep["in_panel"]].pivot_table(index=["station_id", "station_name", "lat", "lon", "jurisdiction"],
                                                columns=["member_casual", "year"], values="departures", fill_value=0)
    wide.columns = [f"{r}_{y}" for r, y in wide.columns]
    wide = wide.reset_index()
    for y in YEARS:
        wide[f"all_{y}"] = wide[f"member_{y}"] + wide[f"casual_{y}"]
    for r in RIDERS + ["all"]:
        for a, b in [(2024, 2025), (2025, 2026), (2024, 2026)]:
            wide[f"{r}_pct_{a}_{b}"] = np.where(wide[f"{r}_{a}"] > 0, pct(wide[f"{r}_{b}"], wide[f"{r}_{a}"]), np.nan)
            wide[f"{r}_chg_{a}_{b}"] = wide[f"{r}_{b}"] - wide[f"{r}_{a}"]
    save(wide, "station_change_panel")

    big = wide.loc[wide["all_2024"] >= MIN_STATION_BASELINE]
    summ = []
    for r in RIDERS + ["all"]:
        for a, b in [(2024, 2025), (2025, 2026), (2024, 2026)]:
            sub = wide.loc[wide[f"{r}_{a}"] >= 200]   # avoid % on tiny bases
            summ.append({"rider": r, "from": a, "to": b, "stations_compared": len(sub),
                         "share_of_stations_declining_pct": 100 * (sub[f"{r}_{b}"] < sub[f"{r}_{a}"]).mean(),
                         "median_station_pct_change": sub[f"{r}_pct_{a}_{b}"].median(),
                         "panel_total_pct_change": pct(wide[f"{r}_{b}"].sum(), wide[f"{r}_{a}"].sum())})
    save(pd.DataFrame(summ), "station_change_distribution")

    # Largest absolute losses/gains 2024->2025 and 2025->2026 among high-volume stations.
    movers = []
    for r in RIDERS:
        for a, b in [(2024, 2025), (2025, 2026)]:
            col = f"{r}_chg_{a}_{b}"
            sel = big.sort_values(col)
            for label, part in [("largest_loss", sel.head(10)), ("largest_gain", sel.tail(10).iloc[::-1])]:
                for _, row in part.iterrows():
                    movers.append({"rider": r, "from": a, "to": b, "type": label, "station_id": row["station_id"],
                                   "station_name": row["station_name"], "jurisdiction": row["jurisdiction"],
                                   "before": int(row[f"{r}_{a}"]), "after": int(row[f"{r}_{b}"]),
                                   "change": int(row[col]), "pct": row[f"{r}_pct_{a}_{b}"]})
    save(pd.DataFrame(movers), "station_top_movers")

    # When did the share of trips starting at a station change? (monthly)
    ms = t["monthly_summary"].groupby(["month", "member_casual"], as_index=False)[["trips", "trips_with_start_station"]].sum()
    ms["share_with_start_station_pct"] = 100 * ms["trips_with_start_station"] / ms["trips"]
    save(ms, "station_start_share_monthly")

    # ALL trip starts (station + dockless) on the 0.01-degree grid, so a shift between
    # docked and dockless parking does not look like a geographic change.
    st_grid = act.merge(st[["station_id", "lat", "lon"]], on="station_id")
    st_grid = st_grid.assign(lat=st_grid["lat"].round(2), lon=st_grid["lon"].round(2)) \
        .groupby(["year", "member_casual", "lat", "lon"], as_index=False)["departures"].sum() \
        .rename(columns={"departures": "starts"})
    dk = t["dockless_grid_monthly"]
    dk = dk.loc[dk["endpoint"] == "start"].copy()
    dk["year"], dk["month_num"] = dk["month"].str[:4].astype(int), dk["month"].str[5:].astype(int)
    dk = dk.loc[dk["month_num"].isin(WINDOW_MONTHS)]
    dk = dk.groupby(["year", "member_casual", "lat", "lon"], as_index=False)["trips"].sum().rename(columns={"trips": "starts"})
    grid = pd.concat([st_grid, dk]).groupby(["year", "member_casual", "lat", "lon"], as_index=False)["starts"].sum()
    gtot = grid.groupby(["year", "member_casual"])["starts"].sum()
    ttot = t["daily_trips"].loc[t["daily_trips"]["date"].dt.month.isin(WINDOW_MONTHS)] \
        .groupby([t["daily_trips"]["date"].dt.year.rename("year"), "member_casual"])["trips"].sum()
    KEY["grid_starts_share_of_trips_pct"] = {f"{y}_{r}": round(100 * gtot[(y, r)] / ttot[(y, r)], 2) for y, r in gtot.index}
    gw = grid.pivot_table(index=["lat", "lon"], columns=["member_casual", "year"], values="starts", fill_value=0)
    gw.columns = [f"{r}_{y}" for r, y in gw.columns]
    gw = gw.reset_index()
    cells = pd.DataFrame({"station_id": gw.index.astype(str), "lat": gw["lat"], "lon": gw["lon"]})
    gw["jurisdiction"] = station_jurisdiction(cells).values
    for r in RIDERS:
        for a, b in [(2024, 2025), (2025, 2026), (2024, 2026)]:
            gw[f"{r}_pct_{a}_{b}"] = np.where(gw[f"{r}_{a}"] > 0, pct(gw[f"{r}_{b}"], gw[f"{r}_{a}"]), np.nan)
    save(gw, "grid_all_starts_change")
    gj = grid.merge(gw[["lat", "lon", "jurisdiction"]], on=["lat", "lon"]) \
        .groupby(["jurisdiction", "year", "member_casual"], as_index=False)["starts"].sum() \
        .sort_values(["jurisdiction", "member_casual", "year"])
    gj["pct_vs_prior_year"] = gj.groupby(["jurisdiction", "member_casual"])["starts"].transform(lambda s: pct(s, s.shift()))
    gj["pct_vs_2024"] = gj.groupby(["jurisdiction", "member_casual"])["starts"].transform(lambda s: pct(s, s.iloc[0]))
    save(gj, "jurisdiction_all_starts")
    gsum = []
    for r in RIDERS:
        for a, b in [(2024, 2025), (2025, 2026), (2024, 2026)]:
            sub = gw.loc[gw[f"{r}_{a}"] >= 500]
            gsum.append({"rider": r, "from": a, "to": b, "cells_compared": len(sub),
                         "share_of_cells_declining_pct": 100 * (sub[f"{r}_{b}"] < sub[f"{r}_{a}"]).mean(),
                         "median_cell_pct_change": sub[f"{r}_pct_{a}_{b}"].median(),
                         "starts_in_compared_cells_share_pct": 100 * sub[f"{r}_{a}"].sum() / gw[f"{r}_{a}"].sum()})
    save(pd.DataFrame(gsum), "grid_change_distribution")

    # Does a station's casual change track its member change? (correlation of % changes)
    corr = {}
    for a, b in [(2024, 2025), (2025, 2026)]:
        sub = big.loc[(big[f"member_{a}"] >= 200) & (big[f"casual_{a}"] >= 200)]
        corr[f"{a}_{b}"] = {"stations": len(sub),
                            "spearman_member_vs_casual_pct_change": float(sub[f"member_pct_{a}_{b}"].corr(sub[f"casual_pct_{a}_{b}"], method="spearman"))}
    KEY["station_member_casual_change_correlation"] = corr
    return {"panel": panel, "wide": wide, "jur": jur}


# ---------------------------------------------------------- context measures
def context_measures(t: dict) -> None:
    """Possible confounders: bike mix, duration, station network size."""
    m = t["monthly_summary"]
    w = m.loc[m["month_num"].isin(WINDOW_MONTHS)]
    mix = w.groupby(["year", "member_casual", "rideable_type"], as_index=False).agg(
        trips=("trips", "sum"), duration=("duration_min_sum", "sum"))
    mix["share_pct"] = 100 * mix["trips"] / mix.groupby(["year", "member_casual"])["trips"].transform("sum")
    mix["mean_duration_min"] = mix["duration"] / mix["trips"]
    save(mix.drop(columns="duration"), "bike_mix_jan_oct")
    hist = t["duration_hist_monthly"].copy()
    hist["year"], hist["month_num"] = hist["month"].str[:4].astype(int), hist["month"].str[5:].astype(int)
    hist = hist.loc[hist["month_num"].isin(WINDOW_MONTHS)]
    med = []
    for (y, r), g in hist.groupby(["year", "member_casual"]):
        g = g.groupby("duration_bin_min")["trips"].sum().sort_index()
        med.append({"year": y, "member_casual": r,
                    "median_duration_min_bin": int(g.index[(g.cumsum() >= g.sum() / 2).argmax()])})
    save(pd.DataFrame(med), "median_duration_jan_oct")
    # Segment decomposition: rider x bike type x where the trip started (station / no station).
    seg = m[["month", "year", "month_num", "member_casual", "rideable_type"]].assign(
        station=m["trips_with_start_station"], no_station=m["trips"] - m["trips_with_start_station"])
    seg = seg.melt(id_vars=["month", "year", "month_num", "member_casual", "rideable_type"],
                   value_vars=["station", "no_station"], var_name="start_location", value_name="trips")
    save(seg.sort_values(["month", "member_casual", "rideable_type", "start_location"]), "segments_monthly")
    sy = seg.loc[seg["month_num"].isin(WINDOW_MONTHS)].groupby(
        ["year", "member_casual", "rideable_type", "start_location"], as_index=False)["trips"].sum()
    sy = sy.sort_values(["member_casual", "rideable_type", "start_location", "year"])
    keys = ["member_casual", "rideable_type", "start_location"]
    sy["change_vs_prior_year"] = sy.groupby(keys)["trips"].diff()
    sy["pct_vs_prior_year"] = sy.groupby(keys)["trips"].transform(lambda s: pct(s, s.shift()))
    sy["pct_vs_2024"] = sy.groupby(keys)["trips"].transform(lambda s: pct(s, s.iloc[0]))
    rider_change = sy.groupby(["member_casual", "year"])["change_vs_prior_year"].transform("sum")
    sy["share_of_rider_change_pct"] = 100 * sy["change_vs_prior_year"] / rider_change
    save(sy, "segments_jan_oct")
    by_bike = sy.groupby(["year", "member_casual", "rideable_type"], as_index=False)["trips"].sum()
    by_bike["pct_vs_2024"] = by_bike.groupby(["member_casual", "rideable_type"])["trips"].transform(lambda s: pct(s, s.iloc[0]))
    save(by_bike, "bike_type_jan_oct")
    # The month the member dockless share stepped down.
    mon = seg.loc[(seg["member_casual"] == "member") & (seg["start_location"] == "no_station")] \
        .groupby("month")["trips"].sum()
    step = mon.pct_change() * 100
    KEY["largest_monthly_drop_member_no_station"] = {"month": step.idxmin(), "pct": round(step.min(), 2),
                                                     "from": int(mon.shift().loc[step.idxmin()]), "to": int(mon.loc[step.idxmin()])}

    act = t["station_activity_monthly"]
    net = act.loc[act["departures"] > 0].groupby("month")["station_id"].nunique().rename("stations_with_departures").reset_index()
    save(net, "active_stations_monthly")


# ---------------------------------------------------------------- figures
def figures(long: pd.DataFrame, yoy: pd.DataFrame, prof: pd.DataFrame, geo: dict) -> None:
    """Quick-look previews (not the final app)."""
    FIGS.mkdir(exist_ok=True)
    cfg = dict(include_plotlyjs="cdn", full_html=True)
    sub = long.loc[long["rider"].isin(RIDERS)].copy()
    sub["date"] = pd.to_datetime(sub["month"])
    px.line(sub, x="date", y="trips", color="rider", color_discrete_map=COLORS, markers=True,
            title="Monthly trips by rider type, Jan 2024 – Oct 2026").write_html(FIGS / "01_monthly_trips.html", **cfg)
    yy = yoy.loc[yoy["rider"].isin(RIDERS)].copy()
    yy["date"] = pd.to_datetime(yy["month"])
    fig = px.bar(yy, x="date", y="yoy_pct", color="rider", barmode="group", color_discrete_map=COLORS,
                 title="Year-over-year % change vs same month one year earlier")
    fig.add_hline(y=0, line_color="black")
    fig.write_html(FIGS / "02_yoy_pct.html", **cfg)
    ix = yoy.loc[(yoy["rider"].isin(RIDERS)) & (yoy["year"] >= 2025)].copy()
    fig = px.line(ix, x="month_num", y="index_vs_2024", color="rider", line_dash="year", color_discrete_map=COLORS,
                  markers=True, title="Trips as % of the same month in 2024 (100 = 2024 level)")
    fig.add_hline(y=100, line_color="black")
    fig.write_html(FIGS / "03_index_vs_2024.html", **cfg)
    pf = prof.loc[prof["day_type"] == "weekday"]
    px.line(pf, x="hour", y="trips_per_day", color="member_casual", line_dash="year", color_discrete_map=COLORS,
            title="Average weekday trips by start hour, Jan–Oct").write_html(FIGS / "04_weekday_hours.html", **cfg)
    w = geo["wide"].loc[geo["wide"]["all_2024"] >= MIN_STATION_BASELINE].copy()
    w["size"] = w["all_2024"]
    fig = px.scatter_map(w, lat="lat", lon="lon", color="casual_pct_2024_2026", size="size", size_max=14,
                         color_continuous_scale="RdBu", range_color=(-60, 60), hover_name="station_name",
                         zoom=11, title="Casual departures, Jan–Oct 2026 vs 2024 (% change, panel stations)")
    fig.update_layout(map_style="carto-positron")
    fig.write_html(FIGS / "05_station_change_map.html", **cfg)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    t = load()
    print("Task 1: verifying inputs ...")
    KEY["verification"] = verify(t)
    print("Task 2: monthly, yearly, YoY ...")
    long = monthly_tables(t)
    yearly = yearly_matched(long)
    yoy = yoy_tables(long, t)
    decline_recovery(yoy)
    print("Task 2: day types and hours ...")
    day_types(t)
    prof = hourly_profiles(t)
    print("Task 2: geography ...")
    geo = geography(t)
    context_measures(t)
    print("Figures ...")
    figures(long, yoy, prof, geo)

    # Task 5 checks: denominators and totals.
    y = yearly.pivot(index="year", columns="rider", values="trips")
    assert (y["member"] + y["casual"] == y["all"]).all(), "rider totals do not add up"
    m = pd.read_csv(OUT / "monthly_trips.csv")
    assert np.allclose(m["casual_share_pct"] + m["member_share_pct"], 100)
    assert m["all"].sum() == KEY["verification"]["total_trips"], "monthly total != daily total"
    jo = long.loc[(long["year"] == 2025) & long["month_num"].isin(WINDOW_MONTHS) & (long["rider"] == "all"), "trips"].sum()
    assert jo == KEY["janoct_2025_all"]
    print("All analysis checks passed.")

    (OUT / "key_numbers.json").write_text(json.dumps(KEY, indent=2, default=str), encoding="utf-8")
    print(f"Outputs written to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
