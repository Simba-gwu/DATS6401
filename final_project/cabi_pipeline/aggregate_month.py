"""Aggregate ONE monthly trip file in chunks, so raw rides never all sit in memory.

Every valid ride is attributed to the calendar date and hour on which it
STARTED, whichever monthly file it was published in. (Some monthly files are
split by start time and some by end time, so a file can contain a few rides that
started in the previous month.) Outputs are small aggregate tables written to
data/interim/<YYYYMM>/ plus a manifest.json with counts used for validation.
"""
from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

STRING_COLS = ["ride_id", "rideable_type", "start_station_name", "start_station_id",
               "end_station_name", "end_station_id", "member_casual"]
COORD_COLS = ["start_lat", "start_lng", "end_lat", "end_lng"]


def _csv_member(archive: zipfile.ZipFile) -> str:
    names = [n for n in archive.namelist()
             if n.lower().endswith(".csv") and not n.startswith("__MACOSX/")]
    if not names:
        raise ValueError("ZIP contains no CSV file")
    if len(names) > 1:
        print(f"  note: {len(names)} CSVs in ZIP, using the largest")
    return max(names, key=lambda n: archive.getinfo(n).file_size)


def _clean_ids(series: pd.Series) -> pd.Series:
    out = series.astype("string").str.strip()
    return out.mask(out.eq(""))


def _in_bbox(lat: pd.Series, lon: pd.Series) -> pd.Series:
    return (lat.between(*config.LAT_RANGE) & lon.between(*config.LON_RANGE)).fillna(False)


def _duration_bin(minutes: pd.Series) -> pd.Series:
    low, high = config.DURATION_OVERFLOW_EDGES
    bins = np.floor(minutes).astype("int64")
    bins = np.where(minutes >= high, high, np.where(minutes >= low, low, bins))
    return pd.Series(bins, index=minutes.index, dtype="int16")


def _group_count(frame: pd.DataFrame, keys: list[str], name: str = "trips") -> pd.DataFrame:
    return frame.groupby(keys, observed=True, dropna=False).size().rename(name).reset_index()


def _sum_up(parts: list[pd.DataFrame], keys: list[str]) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame(columns=keys)
    combined = pd.concat(parts, ignore_index=True)
    return combined.groupby(keys, observed=True, dropna=False, as_index=False).sum()


def aggregate_month(month: str, zip_path: Path, out_dir: Path,
                    previous_boundary_ids: set[str] | None = None,
                    previous_month: str | None = None) -> dict:
    """Read one monthly ZIP chunk by chunk and write aggregate tables."""
    month_start = pd.Timestamp(f"{month[:4]}-{month[4:]}-01")
    next_month_start = month_start + pd.offsets.MonthBegin(1)
    boundary_from = next_month_start - pd.Timedelta(days=config.BOUNDARY_DAYS)
    previous_boundary_ids = previous_boundary_ids or set()

    counts: Counter = Counter()
    start_months: Counter = Counter()
    end_months: Counter = Counter()
    rideable_values: Counter = Counter()
    rider_values: Counter = Counter()
    seen_ids: set[str] = set()
    boundary_ids: list[pd.Series] = []
    first_start = last_start = None
    parts: dict[str, list[pd.DataFrame]] = {k: [] for k in [
        "daily", "hourly", "duration", "departures", "arrivals", "routes",
        "names", "coords", "dockless"]}

    with zipfile.ZipFile(zip_path) as archive:
        member = _csv_member(archive)
        with archive.open(member) as stream:
            header = pd.read_csv(stream, nrows=0).columns.str.strip().tolist()
        missing = sorted(set(config.REQUIRED_COLUMNS) - set(header))
        if missing:
            raise ValueError(f"{zip_path.name}: missing required columns {missing}")
        extra = sorted(set(header) - set(config.REQUIRED_COLUMNS))

        with archive.open(member) as stream:
            reader = pd.read_csv(
                stream, usecols=config.REQUIRED_COLUMNS, chunksize=config.CHUNK_ROWS,
                dtype={c: "string" for c in STRING_COLS}, encoding_errors="replace",
            )
            for chunk in reader:
                counts["rows_read"] += len(chunk)
                for col in STRING_COLS:
                    chunk[col] = _clean_ids(chunk[col])
                for col in COORD_COLS:
                    chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
                chunk["started_at"] = pd.to_datetime(chunk["started_at"], format="ISO8601", errors="coerce")
                chunk["ended_at"] = pd.to_datetime(chunk["ended_at"], format="ISO8601", errors="coerce")
                rider_values.update(chunk["member_casual"].fillna("<missing>").tolist())
                rideable_values.update(chunk["rideable_type"].fillna("<missing>").tolist())

                # File split convention is judged on the raw rows, before duplicates are removed.
                start_months.update(chunk["started_at"].dropna().dt.strftime("%Y%m").tolist())
                end_months.update(chunk["ended_at"].dropna().dt.strftime("%Y%m").tolist())

                # --- duplicates: inside this file, then against the previous file's edge ---
                ids = chunk["ride_id"]
                counts["missing_ride_id"] += int(ids.isna().sum())
                dup_inside = ids.notna() & (ids.duplicated() | ids.isin(seen_ids))
                counts["duplicate_ride_id_within_file"] += int(dup_inside.sum())
                seen_ids.update(ids.dropna().tolist())
                dup_prev = ids.isin(previous_boundary_ids) & ~dup_inside
                counts["duplicate_of_previous_file"] += int(dup_prev.sum())
                chunk = chunk.loc[~(dup_inside | dup_prev)]

                # --- timestamps and coverage bookkeeping ---
                bad_time = chunk["started_at"].isna() | chunk["ended_at"].isna()
                counts["excluded_bad_timestamp"] += int(bad_time.sum())
                chunk = chunk.loc[~bad_time].copy()
                if len(chunk):
                    lo, hi = chunk["started_at"].min(), chunk["started_at"].max()
                    first_start = lo if first_start is None else min(first_start, lo)
                    last_start = hi if last_start is None else max(last_start, hi)
                boundary_ids.append(chunk.loc[chunk["started_at"] >= boundary_from, "ride_id"].dropna())

                # --- validity rules (mutually exclusive, applied in this order) ---
                chunk["duration_min"] = (chunk["ended_at"] - chunk["started_at"]).dt.total_seconds() / 60
                bad_rider = ~chunk["member_casual"].isin(config.RIDER_TYPES)
                negative = ~bad_rider & (chunk["duration_min"] < 0)
                too_short = ~bad_rider & ~negative & (chunk["duration_min"] < config.MIN_DURATION_MIN)
                too_long = ~bad_rider & (chunk["duration_min"] > config.MAX_DURATION_MIN)
                counts["excluded_invalid_rider_type"] += int(bad_rider.sum())
                counts["excluded_negative_duration"] += int(negative.sum())
                counts["excluded_under_1_min"] += int(too_short.sum())
                counts["excluded_over_24_h"] += int(too_long.sum())
                trips = chunk.loc[~(bad_rider | negative | too_short | too_long)].copy()
                counts["valid_trips"] += len(trips)
                if trips.empty:
                    continue

                # --- derived fields ---
                trips["rideable_type"] = trips["rideable_type"].fillna("unknown")
                trips["date"] = trips["started_at"].dt.normalize()
                trips["hour"] = trips["started_at"].dt.hour.astype("int8")
                trips["start_month"] = trips["started_at"].dt.strftime("%Y-%m")
                has_start = trips["start_station_id"].notna()
                has_end = trips["end_station_id"].notna()
                trips["has_start_station"] = has_start
                trips["has_end_station"] = has_end
                trips["station_to_station"] = has_start & has_end
                trips["round_trip"] = has_start & has_end & trips["start_station_id"].eq(trips["end_station_id"])
                start_ok = _in_bbox(trips["start_lat"], trips["start_lng"])
                end_ok = _in_bbox(trips["end_lat"], trips["end_lng"])
                counts["valid_missing_start_station"] += int((~has_start).sum())
                counts["valid_missing_end_station"] += int((~has_end).sum())
                counts["valid_missing_start_coords"] += int(trips["start_lat"].isna().sum())
                counts["valid_missing_end_coords"] += int(trips["end_lat"].isna().sum())
                counts["valid_start_coords_outside_region"] += int((trips["start_lat"].notna() & ~start_ok).sum())
                counts["valid_end_coords_outside_region"] += int((trips["end_lat"].notna() & ~end_ok).sum())

                base = ["date", "member_casual", "rideable_type"]
                daily = trips.groupby(base, observed=True).agg(
                    trips=("ride_id", "size"),
                    duration_min_sum=("duration_min", "sum"),
                    trips_with_start_station=("has_start_station", "sum"),
                    trips_with_end_station=("has_end_station", "sum"),
                    station_to_station_trips=("station_to_station", "sum"),
                    round_trips=("round_trip", "sum"),
                ).reset_index()
                parts["daily"].append(daily)
                parts["hourly"].append(_group_count(trips, ["date", "hour", "member_casual", "rideable_type"]))
                trips["duration_bin_min"] = _duration_bin(trips["duration_min"])
                parts["duration"].append(_group_count(
                    trips, ["start_month", "member_casual", "rideable_type", "duration_bin_min"]))

                # Station activity: departures at the start station, arrivals at the end
                # station. One trip can add one departure AND one arrival, so station
                # activity totals are not trip totals.
                parts["departures"].append(_group_count(
                    trips.loc[has_start].rename(columns={"start_station_id": "station_id"}),
                    ["start_month", "station_id", "member_casual", "rideable_type"], "departures"))
                parts["arrivals"].append(_group_count(
                    trips.loc[has_end].rename(columns={"end_station_id": "station_id"}),
                    ["start_month", "station_id", "member_casual", "rideable_type"], "arrivals"))
                parts["routes"].append(_group_count(
                    trips.loc[trips["station_to_station"]],
                    ["start_month", "member_casual", "start_station_id", "end_station_id"]))

                # Station names and coordinates, from both trip ends with valid points.
                for end, ok in (("start", start_ok), ("end", end_ok)):
                    sid = f"{end}_station_id"
                    sel = trips.loc[trips[sid].notna()]
                    parts["names"].append(_group_count(
                        sel.rename(columns={sid: "station_id", f"{end}_station_name": "station_name"}),
                        ["station_id", "station_name"], "n"))
                    sel = trips.loc[trips[sid].notna() & ok]
                    coords = pd.DataFrame({
                        "station_id": sel[sid],
                        "lat": sel[f"{end}_lat"].round(5),
                        "lon": sel[f"{end}_lng"].round(5),
                    })
                    parts["coords"].append(_group_count(coords, ["station_id", "lat", "lon"], "n"))

                    # Rides that start/end away from a station ("dockless" parking).
                    free = trips.loc[trips[sid].isna() & ok]
                    grid = pd.DataFrame({
                        "start_month": free["start_month"],
                        "member_casual": free["member_casual"],
                        "rideable_type": free["rideable_type"],
                        "endpoint": end,
                        "lat": free[f"{end}_lat"].round(config.DOCKLESS_GRID_DECIMALS),
                        "lon": free[f"{end}_lng"].round(config.DOCKLESS_GRID_DECIMALS),
                    })
                    parts["dockless"].append(_group_count(
                        grid, ["start_month", "member_casual", "rideable_type", "endpoint", "lat", "lon"]))

    tables = {
        "daily": _sum_up(parts["daily"], ["date", "member_casual", "rideable_type"]),
        "hourly": _sum_up(parts["hourly"], ["date", "hour", "member_casual", "rideable_type"]),
        "duration_hist": _sum_up(parts["duration"], ["start_month", "member_casual", "rideable_type", "duration_bin_min"]),
        "routes": _sum_up(parts["routes"], ["start_month", "member_casual", "start_station_id", "end_station_id"]),
        "station_names": _sum_up(parts["names"], ["station_id", "station_name"]),
        "station_coords": _sum_up(parts["coords"], ["station_id", "lat", "lon"]),
        "dockless": _sum_up(parts["dockless"], ["start_month", "member_casual", "rideable_type", "endpoint", "lat", "lon"]),
    }
    keys = ["start_month", "station_id", "member_casual", "rideable_type"]
    dep = _sum_up(parts["departures"], keys)
    arr = _sum_up(parts["arrivals"], keys)
    activity = dep.merge(arr, on=keys, how="outer")
    for col in ("departures", "arrivals"):
        if col not in activity:
            activity[col] = 0
        activity[col] = activity[col].fillna(0).astype("int64")
    tables["station_activity"] = activity
    ids = pd.concat(boundary_ids, ignore_index=True) if boundary_ids else pd.Series(dtype="string")
    tables["boundary_ids"] = pd.DataFrame({"ride_id": ids.astype("string")})

    # Which convention does this file use? (start = split by start time, end = by end time)
    own = month
    if set(start_months) == {own} and set(end_months) - {own}:
        convention = "split_by_start_time"
    elif set(end_months) == {own} and set(start_months) - {own}:
        convention = "split_by_end_time"
    elif set(start_months) == {own} and set(end_months) == {own}:
        convention = "no_cross_month_rides"
    else:
        convention = "mixed_or_unknown"

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(out_dir / f"{name}.parquet", index=False)

    excluded = sum(v for k, v in counts.items() if k.startswith("excluded_"))
    manifest = {
        "pipeline_version": config.PIPELINE_VERSION,
        "month_file": month,
        "csv_member": member,
        "extra_columns_ignored": extra,
        "counts": dict(counts),
        "excluded_total": excluded,
        "raw_rows_by_start_month": dict(sorted(start_months.items())),
        "raw_rows_by_end_month": dict(sorted(end_months.items())),
        "file_split_convention": convention,
        "rider_type_values": dict(rider_values),
        "rideable_type_values": dict(rideable_values),
        "first_start": str(first_start),
        "last_start": str(last_start),
        "boundary_ids_saved": int(len(ids)),
        "previous_file_checked": previous_month,
        "previous_file_boundary_ids_checked": int(len(previous_boundary_ids)),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
