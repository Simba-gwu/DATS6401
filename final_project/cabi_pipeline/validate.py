"""Consistency checks on the processed outputs. Results go to validation_report.*"""
from __future__ import annotations

import json

import pandas as pd

from . import config

PASS, WARN, FAIL, INFO = "pass", "warn", "fail", "info"


def _check(results: list, name: str, status: str, detail: str) -> None:
    results.append({"check": name, "status": status, "detail": detail})


def validate(requested: list[str], processed_files: list[str], published: set[str],
             combine_result: dict) -> dict:
    out = config.PROCESSED_DIR
    results: list[dict] = []

    missing_pub = [m for m in requested if m not in published]
    _check(results, "requested months published on official source",
           PASS if not missing_pub else FAIL,
           "all published" if not missing_pub else f"not published: {missing_pub}")
    not_done = [m for m in requested if m not in processed_files]
    _check(results, "requested months processed", PASS if not not_done else FAIL,
           f"{len(processed_files)} of {len(requested)} processed" + (f"; missing {not_done}" if not_done else ""))

    manifests = {m: json.loads((config.INTERIM_DIR / m / "manifest.json").read_text()) for m in processed_files}

    # Row reconciliation inside every file.
    bad = []
    for m, man in manifests.items():
        c = man["counts"]
        accounted = (c.get("valid_trips", 0) + c.get("duplicate_ride_id_within_file", 0)
                     + c.get("duplicate_of_previous_file", 0)
                     + sum(v for k, v in c.items() if k.startswith("excluded_")))
        if accounted != c.get("rows_read", 0):
            bad.append(f"{m}: read {c.get('rows_read')} vs accounted {accounted}")
    _check(results, "every raw row is either valid, excluded, or a removed duplicate",
           PASS if not bad else FAIL, "all files reconcile" if not bad else "; ".join(bad))

    dup_in = {m: man["counts"].get("duplicate_ride_id_within_file", 0) for m, man in manifests.items()}
    dup_in = {m: v for m, v in dup_in.items() if v}
    _check(results, "duplicate ride_id within a file", PASS if not dup_in else WARN,
           "none found" if not dup_in else f"removed (kept first copy): {dup_in}")

    dup_prev = {m: man["counts"].get("duplicate_of_previous_file", 0) for m, man in manifests.items()}
    dup_prev = {m: v for m, v in dup_prev.items() if v}
    checked = [m for m, man in manifests.items() if man["previous_file_boundary_ids_checked"] > 0]
    _check(results, "same ride published in two adjacent monthly files",
           PASS if not dup_prev else WARN,
           (f"checked {len(checked)} file boundaries; " +
            ("no shared ride_id found" if not dup_prev else f"duplicates removed: {dup_prev}")))
    if processed_files:
        _check(results, "first file has no previous file to compare against", INFO,
               f"{processed_files[0]} not compared with {pd.Period(processed_files[0][:4] + '-' + processed_files[0][4:], 'M') - 1}; "
               "rides starting before the window are dropped anyway")

    conventions = {m: man["file_split_convention"] for m, man in manifests.items()}
    _check(results, "monthly file split convention", INFO,
           "; ".join(f"{k}: {len(v)} files" for k, v in
                     pd.Series(conventions).groupby(pd.Series(conventions)).groups.items()))
    # An end-time file followed by a start-time file means rides that START in the
    # earlier month and END in the later one belong to neither file (source gap).
    gaps_at = [f"{a}->{b}" for a, b in zip(processed_files, processed_files[1:])
               if conventions[a] == "split_by_end_time" and conventions[b] == "split_by_start_time"]
    spill = [sum(v for k, v in manifests[m]["raw_rows_by_start_month"].items() if k != m)
             for m in processed_files if conventions[m] == "split_by_end_time"]
    scale = (f"; at other boundaries, files split by end time carried {min(spill)}–{max(spill)} "
             "cross-month rides, a rough guide to the size of each gap") if spill else ""
    _check(results, "month boundaries where cross-midnight rides may be absent from the source",
           PASS if not gaps_at else WARN,
           "none" if not gaps_at else
           f"{gaps_at}: rides starting late on the last day of the first month and ending in the next "
           f"month are in neither file and cannot be recovered{scale}")
    if processed_files:
        last = processed_files[-1]
        if conventions[last] == "split_by_end_time":
            _check(results, "last day of window completeness", WARN,
                   f"{last} is split by end time: rides starting on its last day and ending in the "
                   "next month are in the next (unprocessed) file, so the final day is slightly undercounted")
        else:
            _check(results, "last day of window completeness", PASS,
                   f"{last} is {conventions[last]}; rides starting on its last day are included")

    # Totals agree across tables.
    daily = pd.read_parquet(out / "daily_trips.parquet")
    hourly = pd.read_parquet(out / "hourly_trips.parquet")
    monthly = pd.read_parquet(out / "monthly_summary.parquet")
    hist = pd.read_parquet(out / "duration_hist_monthly.parquet")
    act = pd.read_parquet(out / "station_activity_monthly.parquet")
    cov = pd.read_parquet(out / "route_coverage_monthly.parquet")
    dock = pd.read_parquet(out / "dockless_grid_monthly.parquet")
    total = int(daily["trips"].sum())

    file_valid = sum(man["counts"].get("valid_trips", 0) for man in manifests.values())
    expected = file_valid - combine_result["valid_trips_outside_window_dropped"]
    _check(results, "valid trips in files minus out-of-window = trips in app tables",
           PASS if expected == total else FAIL, f"{file_valid:,} - {combine_result['valid_trips_outside_window_dropped']:,} = {expected:,}; tables: {total:,}")
    for name, value in [("hourly", int(hourly["trips"].sum())), ("monthly", int(monthly["trips"].sum())),
                        ("duration histogram", int(hist["trips"].sum()))]:
        _check(results, f"{name} total equals daily total", PASS if value == total else FAIL, f"{value:,} vs {total:,}")

    dep, arr = int(act["departures"].sum()), int(act["arrivals"].sum())
    want_dep, want_arr = int(daily["trips_with_start_station"].sum()), int(daily["trips_with_end_station"].sum())
    _check(results, "station departures equal trips with a start station",
           PASS if dep == want_dep else FAIL, f"{dep:,} vs {want_dep:,}")
    _check(results, "station arrivals equal trips with an end station",
           PASS if arr == want_arr else FAIL, f"{arr:,} vs {want_arr:,}")
    s2s, want_s2s = int(cov["station_to_station_trips"].sum()), int(daily["station_to_station_trips"].sum())
    _check(results, "route totals equal station-to-station trips",
           PASS if s2s == want_s2s else FAIL, f"{s2s:,} vs {want_s2s:,}")
    _check(results, "kept routes cover share of station-to-station trips", INFO,
           f"routes with >= {config.MIN_ROUTE_TRIPS} trips per month and rider type cover "
           f"{cov['kept_routes_share'].min():.0%}–{cov['kept_routes_share'].max():.0%} of those trips "
           f"(overall {cov['trips_in_kept_routes'].sum() / cov['station_to_station_trips'].sum():.0%})")
    no_start = total - want_dep
    dock_start = int(dock.loc[dock["endpoint"] == "start", "trips"].sum())
    _check(results, "trips without a start station are mapped on the dockless grid",
           PASS if dock_start <= no_start else FAIL,
           f"{dock_start:,} of {no_start:,} ({dock_start / max(no_start, 1):.2%}) have usable start coordinates")

    riders = sorted(daily["member_casual"].unique())
    _check(results, "rider types limited to member/casual", PASS if set(riders) <= set(config.RIDER_TYPES) else FAIL,
           f"values: {riders}")

    gaps = combine_result["days_without_trips"]
    _check(results, "every calendar day in the window has trips", PASS if not gaps else WARN,
           "no gaps" if not gaps else f"{len(gaps)} days with zero trips: {gaps}")

    per_day = daily.groupby("date")["trips"].sum()
    rolling = per_day.rolling(29, center=True, min_periods=15).median()
    low = per_day[per_day < 0.25 * rolling]
    _check(results, "unusually low days (under 25% of surrounding 29-day median)", INFO,
           "none" if low.empty else
           "flagged for review, may be weather or data gaps (NOT interpreted): " +
           ", ".join(f"{d:%Y-%m-%d} ({v:,})" for d, v in low.items()))

    no_coords = combine_result["stations_without_coordinates"]
    _check(results, "stations with coordinates", PASS if not no_coords else WARN,
           f"{combine_result['stations_total'] - len(no_coords)} of {combine_result['stations_total']} stations geolocated"
           + (f"; no valid coordinates: {no_coords}" if no_coords else ""))

    status = FAIL if any(r["status"] == FAIL for r in results) else (
        WARN if any(r["status"] == WARN for r in results) else PASS)
    report = {"overall_status": status, "checks": results}
    (out / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Validation report", "", f"Overall status: **{status.upper()}**", "",
             "| Status | Check | Detail |", "|---|---|---|"]
    lines += [f"| {r['status']} | {r['check']} | {r['detail'].replace('|', '/')} |" for r in results]
    (out / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
