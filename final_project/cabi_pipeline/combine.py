"""Combine per-file interim aggregates into the small tables the app reads.

Rides are attributed to their START date. Because a monthly file may hold a few
rides that started in the previous month, the same calendar date can receive
rows from two files; those are different rides (duplicates were removed while
aggregating), so they are summed here. Rides starting outside the analysis
window are dropped and counted.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config


def _months(start: str, end: str) -> list[str]:
    return [p.strftime("%Y%m") for p in pd.period_range(
        pd.Period(f"{start[:4]}-{start[4:]}", "M"), pd.Period(f"{end[:4]}-{end[4:]}", "M"), freq="M")]


def _read_all(files: list[str], name: str) -> pd.DataFrame:
    frames = [pd.read_parquet(config.INTERIM_DIR / m / f"{name}.parquet") for m in files]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _resum(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return frame.groupby(keys, observed=True, as_index=False).sum(numeric_only=True)


def _quantile_from_hist(hist: pd.DataFrame, q: float) -> float:
    """Quantile (minutes) from 1-minute bins; returns the bin's lower edge."""
    hist = hist.sort_values("duration_bin_min")
    cum = hist["trips"].cumsum()
    target = q * hist["trips"].sum()
    return float(hist.loc[cum >= target, "duration_bin_min"].iloc[0])


def combine(start: str, end: str, files: list[str]) -> dict:
    window = (pd.Timestamp(f"{start[:4]}-{start[4:]}-01"),
              pd.Timestamp(f"{end[:4]}-{end[4:]}-01") + pd.offsets.MonthBegin(1))
    window_months = {m[:4] + "-" + m[4:] for m in _months(start, end)}
    out = config.PROCESSED_DIR
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {}

    # ---- daily / hourly trips ----
    daily = _read_all(files, "daily")
    inside = daily["date"].ge(window[0]) & daily["date"].lt(window[1])
    result["valid_trips_outside_window_dropped"] = int(daily.loc[~inside, "trips"].sum())
    daily = _resum(daily.loc[inside], ["date", "member_casual", "rideable_type"])
    daily["year"] = daily["date"].dt.year.astype("int16")
    daily["month"] = daily["date"].dt.month.astype("int8")
    daily["day_of_week"] = daily["date"].dt.day_name()
    daily = daily.sort_values(["date", "member_casual", "rideable_type"])
    daily.to_parquet(out / "daily_trips.parquet", index=False)

    hourly = _read_all(files, "hourly")
    hourly = hourly.loc[hourly["date"].ge(window[0]) & hourly["date"].lt(window[1])]
    hourly = _resum(hourly, ["date", "hour", "member_casual", "rideable_type"]).sort_values(
        ["date", "hour", "member_casual", "rideable_type"])
    hourly.to_parquet(out / "hourly_trips.parquet", index=False)

    # ---- calendar coverage: does every day in each month have recorded trips? ----
    all_days = pd.DataFrame({"date": pd.date_range(window[0], window[1] - pd.Timedelta(days=1), freq="D")})
    per_day = daily.groupby("date", as_index=False)["trips"].sum()
    per_day = all_days.merge(per_day, on="date", how="left").fillna({"trips": 0})
    per_day["month"] = per_day["date"].dt.strftime("%Y-%m")
    coverage = per_day.groupby("month").agg(
        days_in_month=("date", "size"),
        days_with_trips=("trips", lambda s: int((s > 0).sum())),
        min_daily_trips=("trips", "min"),
    ).reset_index()
    coverage["complete_calendar"] = coverage["days_in_month"].eq(coverage["days_with_trips"])
    result["days_without_trips"] = per_day.loc[per_day["trips"].eq(0), "date"].dt.strftime("%Y-%m-%d").tolist()

    # ---- monthly summary (by rider type and bike type) ----
    daily["month_label"] = daily["date"].dt.strftime("%Y-%m")
    monthly = daily.groupby(["month_label", "member_casual", "rideable_type"], as_index=False)[[
        "trips", "duration_min_sum", "trips_with_start_station", "trips_with_end_station",
        "station_to_station_trips", "round_trips"]].sum().rename(columns={"month_label": "month"})
    monthly["year"] = monthly["month"].str[:4].astype("int16")
    monthly["month_num"] = monthly["month"].str[5:].astype("int8")
    monthly["mean_duration_min"] = monthly["duration_min_sum"] / monthly["trips"]
    monthly["trips_without_start_station"] = monthly["trips"] - monthly["trips_with_start_station"]
    monthly = monthly.merge(coverage[["month", "complete_calendar"]], on="month", how="left")
    daily = daily.drop(columns="month_label")

    # ---- duration histogram + medians ----
    hist = _read_all(files, "duration_hist")
    hist = _resum(hist.loc[hist["start_month"].isin(window_months)],
                  ["start_month", "member_casual", "rideable_type", "duration_bin_min"]
                  ).rename(columns={"start_month": "month"})
    hist.to_parquet(out / "duration_hist_monthly.parquet", index=False)
    medians = (hist.groupby(["month", "member_casual", "rideable_type"])
               .apply(lambda g: _quantile_from_hist(g, 0.5), include_groups=False)
               .rename("median_duration_min").reset_index())
    monthly = monthly.merge(medians, on=["month", "member_casual", "rideable_type"], how="left")
    monthly = monthly.sort_values(["month", "member_casual", "rideable_type"])
    monthly.to_parquet(out / "monthly_summary.parquet", index=False)

    # ---- year-over-year on MATCHING calendar months only ----
    mt = monthly.groupby(["year", "month_num", "member_casual"], as_index=False)["trips"].sum()
    mt_all = mt.groupby(["year", "month_num"], as_index=False)["trips"].sum().assign(member_casual="all")
    mt = pd.concat([mt, mt_all], ignore_index=True)
    complete = set(coverage.loc[coverage["complete_calendar"], "month"])
    mt["complete"] = (mt["year"].astype(str) + "-" + mt["month_num"].astype(str).str.zfill(2)).isin(complete)
    prior = mt.assign(year=mt["year"] + 1).rename(columns={"trips": "prior_year_trips", "complete": "prior_complete"})
    yoy = mt.merge(prior, on=["year", "month_num", "member_casual"], how="inner")
    yoy = yoy.loc[yoy["complete"] & yoy["prior_complete"]].drop(columns=["complete", "prior_complete"])
    yoy["prior_year"] = yoy["year"] - 1
    yoy["change"] = yoy["trips"] - yoy["prior_year_trips"]
    yoy["pct_change"] = 100 * yoy["change"] / yoy["prior_year_trips"]
    yoy = yoy[["month_num", "member_casual", "prior_year", "year", "prior_year_trips", "trips", "change", "pct_change"]]
    yoy.sort_values(["year", "month_num", "member_casual"]).to_parquet(out / "yoy_matched_months.parquet", index=False)

    # ---- station activity and station dimension ----
    act = _read_all(files, "station_activity")
    act = _resum(act.loc[act["start_month"].isin(window_months)],
                 ["start_month", "station_id", "member_casual", "rideable_type"]
                 ).rename(columns={"start_month": "month"})
    act.to_parquet(out / "station_activity_monthly.parquet", index=False)

    names = _resum(_read_all(files, "station_names"), ["station_id", "station_name"])
    names = names.sort_values(["station_id", "n"], ascending=[True, False])
    name_main = names.drop_duplicates("station_id")[["station_id", "station_name"]]
    name_count = names.groupby("station_id").size().rename("n_names_seen").reset_index()
    coords = _resum(_read_all(files, "station_coords"), ["station_id", "lat", "lon"])
    coords = coords.sort_values(["station_id", "n"], ascending=[True, False])
    coord_main = coords.drop_duplicates("station_id")[["station_id", "lat", "lon"]]
    active = act.assign(volume=act["departures"] + act["arrivals"]).groupby("station_id").agg(
        first_month=("month", "min"), last_month=("month", "max"), months_active=("month", "nunique"),
    ).reset_index()
    stations = active.merge(name_main, on="station_id", how="left") \
                     .merge(name_count, on="station_id", how="left") \
                     .merge(coord_main, on="station_id", how="left")
    stations["has_coordinates"] = stations["lat"].notna()
    stations.sort_values("station_id").to_parquet(out / "stations.parquet", index=False)
    result["stations_total"] = int(len(stations))
    result["stations_without_coordinates"] = stations.loc[~stations["has_coordinates"], "station_id"].tolist()

    # ---- routes: frequent routes per month and rider type, with coverage share ----
    routes = _read_all(files, "routes")
    routes = _resum(routes.loc[routes["start_month"].isin(window_months)],
                    ["start_month", "member_casual", "start_station_id", "end_station_id"]
                    ).rename(columns={"start_month": "month"})
    routes = routes.sort_values(["month", "member_casual", "trips"], ascending=[True, True, False])
    routes["rank"] = routes.groupby(["month", "member_casual"]).cumcount() + 1
    top = routes.loc[routes["trips"] >= config.MIN_ROUTE_TRIPS]
    top.to_parquet(out / "routes_monthly.parquet", index=False)
    route_cov = routes.groupby(["month", "member_casual"]).agg(
        station_to_station_trips=("trips", "sum"), distinct_routes=("trips", "size")).reset_index()
    route_cov = route_cov.merge(
        top.groupby(["month", "member_casual"])["trips"].sum().rename("trips_in_kept_routes").reset_index(),
        on=["month", "member_casual"], how="left").fillna({"trips_in_kept_routes": 0})
    route_cov["kept_routes_share"] = route_cov["trips_in_kept_routes"] / route_cov["station_to_station_trips"]
    route_cov.to_parquet(out / "route_coverage_monthly.parquet", index=False)

    # ---- rides that start/end away from stations, on the 0.01-degree grid ----
    dock = _read_all(files, "dockless")
    dock = _resum(dock.loc[dock["start_month"].isin(window_months)],
                  ["start_month", "member_casual", "rideable_type", "endpoint", "lat", "lon"]
                  ).rename(columns={"start_month": "month"})
    dock.to_parquet(out / "dockless_grid_monthly.parquet", index=False)

    # ---- per-file coverage / exclusions table ----
    rows = []
    for m in files:
        man = json.loads((config.INTERIM_DIR / m / "manifest.json").read_text())
        c = man["counts"]
        rows.append({
            "file_month": m, "file_split_convention": man["file_split_convention"],
            "first_start": man["first_start"], "last_start": man["last_start"],
            "rows_read": c.get("rows_read", 0), "valid_trips": c.get("valid_trips", 0),
            "duplicate_ride_id_within_file": c.get("duplicate_ride_id_within_file", 0),
            "duplicate_of_previous_file": c.get("duplicate_of_previous_file", 0),
            "excluded_bad_timestamp": c.get("excluded_bad_timestamp", 0),
            "excluded_invalid_rider_type": c.get("excluded_invalid_rider_type", 0),
            "excluded_negative_duration": c.get("excluded_negative_duration", 0),
            "excluded_under_1_min": c.get("excluded_under_1_min", 0),
            "excluded_over_24_h": c.get("excluded_over_24_h", 0),
            "valid_missing_start_station": c.get("valid_missing_start_station", 0),
            "valid_missing_end_station": c.get("valid_missing_end_station", 0),
            "valid_missing_end_coords": c.get("valid_missing_end_coords", 0),
            "valid_start_coords_outside_region": c.get("valid_start_coords_outside_region", 0),
            "valid_end_coords_outside_region": c.get("valid_end_coords_outside_region", 0),
            "raw_rows_starting_in_other_months": sum(v for k, v in man["raw_rows_by_start_month"].items() if k != m),
        })
    file_cov = pd.DataFrame(rows)
    file_cov.to_csv(out / "file_coverage.csv", index=False)
    coverage.to_csv(out / "calendar_coverage.csv", index=False)

    result["window"] = [window[0].strftime("%Y-%m-%d"), (window[1] - pd.Timedelta(days=1)).strftime("%Y-%m-%d")]
    result["valid_trips_in_window"] = int(daily["trips"].sum())
    result["first_trip_date"] = daily["date"].min().strftime("%Y-%m-%d")
    result["last_trip_date"] = daily["date"].max().strftime("%Y-%m-%d")
    result["yoy_pairs"] = int(len(yoy))
    return result
