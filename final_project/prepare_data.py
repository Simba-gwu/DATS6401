"""Download, aggregate, combine and validate Capital Bikeshare trip history.

Run from the repository root:
    python final_project/prepare_data.py                      # Jan 2024 - Oct 2026
    python final_project/prepare_data.py --start 202401 --end 202611
    python final_project/prepare_data.py --delete-zips        # save disk space
    python final_project/prepare_data.py --combine-only       # rebuild app tables from cache

Monthly files are processed one at a time, in chunks. A month already processed
by the same pipeline version from the same source file (same S3 ETag) is
skipped, so re-runs only download what is new or changed.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cabi_pipeline import config  # noqa: E402
from cabi_pipeline.aggregate_month import aggregate_month  # noqa: E402
from cabi_pipeline.combine import combine  # noqa: E402
from cabi_pipeline.download import download_month, list_published_months  # noqa: E402
from cabi_pipeline.validate import validate  # noqa: E402


def month_list(start: str, end: str) -> list[str]:
    return [p.strftime("%Y%m") for p in pd.period_range(
        f"{start[:4]}-{start[4:]}", f"{end[:4]}-{end[4:]}", freq="M")]


def is_cached(month: str, listing: dict | None, previous_month: str | None) -> bool:
    """A month is reusable only if built by this pipeline version, from the same
    source file, and deduplicated against the same previous file."""
    folder = config.INTERIM_DIR / month
    try:
        manifest = json.loads((folder / "manifest.json").read_text())
        provenance = json.loads((folder / "provenance.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    if manifest.get("pipeline_version") != config.PIPELINE_VERSION:
        return False
    if manifest.get("previous_file_checked") != previous_month:
        return False
    return listing is None or provenance.get("source_etag") == listing.get("etag")


def load_boundary_ids(month: str) -> set[str]:
    path = config.INTERIM_DIR / month / "boundary_ids.parquet"
    if not path.exists():
        return set()
    return set(pd.read_parquet(path)["ride_id"].dropna().tolist())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default=config.DEFAULT_START, help="first month YYYYMM")
    parser.add_argument("--end", default=config.DEFAULT_END, help="last month YYYYMM")
    parser.add_argument("--force", action="store_true", help="re-download and re-aggregate every month")
    parser.add_argument("--delete-zips", action="store_true", help="delete each ZIP after it is aggregated")
    parser.add_argument("--combine-only", action="store_true",
                        help="skip download/aggregation; rebuild processed tables from data/interim")
    args = parser.parse_args()
    for value in (args.start, args.end):
        if len(value) != 6 or not value.isdigit() or not 1 <= int(value[4:]) <= 12:
            parser.error("months must be YYYYMM, e.g. 202401")
    if args.start > args.end:
        parser.error("--start must not be after --end")

    requested = month_list(args.start, args.end)
    started = time.time()
    print(f"Requested months: {requested[0]} to {requested[-1]} ({len(requested)} files)")

    published: dict[str, dict] = {}
    if args.combine_only:
        print("Combine-only: not contacting the source.")
    else:
        print("Checking the official bucket listing ...")
        published = list_published_months()
        newest = max(published) if published else None
        print(f"  {len(published)} monthly files published; newest is {newest}")
        later = [m for m in published if m > args.end]
        if later:
            print(f"  note: newer months also exist but are outside the window: {sorted(later)}")

    errors: dict[str, str] = {}
    processed: list[str] = []
    for i, month in enumerate(requested):
        folder = config.INTERIM_DIR / month
        if args.combine_only:
            if (folder / "manifest.json").exists():
                processed.append(month)
            else:
                errors[month] = "no cached aggregate (run without --combine-only)"
            continue
        if month not in published:
            errors[month] = "not published in the official bucket"
            print(f"[{month}] NOT PUBLISHED - skipped")
            continue
        prev = requested[i - 1] if i > 0 and requested[i - 1] in processed else None
        if not args.force and is_cached(month, published[month], prev):
            print(f"[{month}] cached aggregate is current - skipped")
            processed.append(month)
            continue
        print(f"[{month}] processing")
        try:
            prov = download_month(month, published[month], force=args.force)
            prev_ids = load_boundary_ids(prev) if prev else set()
            t0 = time.time()
            manifest = aggregate_month(month, config.RAW_DIR / Path(prov["local_zip"]).name, folder,
                                       prev_ids, prev)
            prov["processed_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            (folder / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
            c = manifest["counts"]
            print(f"  {c['rows_read']:,} rows -> {c['valid_trips']:,} valid trips "
                  f"({manifest['file_split_convention']}, {time.time() - t0:.0f}s)")
            processed.append(month)
            if args.delete_zips:
                (config.RAW_DIR / Path(prov["local_zip"]).name).unlink(missing_ok=True)
        except Exception as error:  # keep going; report at the end
            errors[month] = f"{type(error).__name__}: {error}"
            print(f"  ERROR {errors[month]}")

    if not processed:
        print("Nothing processed; stopping.")
        return 1

    print("Combining monthly aggregates ...")
    result = combine(args.start, args.end, processed)
    print("Validating ...")
    report = validate(requested, processed, set(published) if published else set(processed), result)

    files = []
    for month in processed:
        prov = json.loads((config.INTERIM_DIR / month / "provenance.json").read_text())
        man = json.loads((config.INTERIM_DIR / month / "manifest.json").read_text())
        prov.update({"rows_read": man["counts"]["rows_read"], "valid_trips": man["counts"]["valid_trips"],
                     "file_split_convention": man["file_split_convention"],
                     "first_start": man["first_start"], "last_start": man["last_start"]})
        files.append(prov)
    provenance = {
        "title": "DC Mobility Intelligence - Capital Bikeshare aggregates",
        "source": "Capital Bikeshare System Data (official monthly trip-history files)",
        "source_page": config.SOURCE_PAGE,
        "source_bucket": config.SOURCE_BASE,
        "license": config.LICENSE_PAGE,
        "pipeline_version": config.PIPELINE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "requested_window": [requested[0], requested[-1]],
        "attribution_rule": "each ride is counted once, on the local date/hour it started",
        "validity_rules": {
            "min_duration_min": config.MIN_DURATION_MIN, "max_duration_min": config.MAX_DURATION_MIN,
            "rider_types": list(config.RIDER_TYPES),
            "region_bbox": {"lat": config.LAT_RANGE, "lon": config.LON_RANGE},
        },
        "coverage": {k: v for k, v in result.items() if k != "stations_without_coordinates"},
        "errors": errors,
        "validation_status": report["overall_status"],
        "files": files,
    }
    (config.PROCESSED_DIR / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    print(f"\nDone in {time.time() - started:.0f}s. Validation: {report['overall_status'].upper()}")
    for r in report["checks"]:
        if r["status"] != "pass":
            print(f"  [{r['status']}] {r['check']}: {r['detail'][:300]}")
    print(f"Coverage: {result['first_trip_date']} to {result['last_trip_date']}, "
          f"{result['valid_trips_in_window']:,} valid trips")
    if errors:
        print("Errors:", json.dumps(errors, indent=2))
    print(f"App tables: {config.PROCESSED_DIR}")
    return 0 if report["overall_status"] != "fail" else 2


if __name__ == "__main__":
    sys.exit(main())
