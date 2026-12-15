"""Shared settings for the pipeline. Change values here, not inside the steps."""
from __future__ import annotations

from pathlib import Path

# Bump when aggregation logic changes so cached monthly outputs are rebuilt.
PIPELINE_VERSION = "1.0.1"

FINAL_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = FINAL_DIR / "data"
RAW_DIR = DATA_DIR / "raw"            # downloaded ZIPs (git-ignored)
INTERIM_DIR = DATA_DIR / "interim"    # one folder of aggregates per source file (git-ignored)
PROCESSED_DIR = DATA_DIR / "processed"  # small files the Streamlit app reads (commit these)

SOURCE_BASE = "https://s3.amazonaws.com/capitalbikeshare-data"
SOURCE_LISTING = SOURCE_BASE + "/?list-type=2"
SOURCE_PAGE = "https://capitalbikeshare.com/system-data"
LICENSE_PAGE = "https://capitalbikeshare.com/data-license-agreement"

DEFAULT_START = "202401"
DEFAULT_END = "202610"

REQUIRED_COLUMNS = [
    "ride_id", "rideable_type", "started_at", "ended_at",
    "start_station_name", "start_station_id", "end_station_name", "end_station_id",
    "start_lat", "start_lng", "end_lat", "end_lng", "member_casual",
]
RIDER_TYPES = ("member", "casual")

CHUNK_ROWS = 200_000

# Trip validity rules (documented in README). Short trips are usually false
# starts or re-docks; very long ones are usually unreturned or lost bikes.
MIN_DURATION_MIN = 1.0
MAX_DURATION_MIN = 24 * 60.0

# Generous bounding box around the Capital Bikeshare service region.
LAT_RANGE = (38.5, 39.5)
LON_RANGE = (-78.2, -76.3)

# Duration histogram: 1-minute bins up to 120 minutes, then two overflow bins.
# Bin label = lower edge in minutes (120 means 120-179, 180 means 180-1440).
DURATION_FINE_MAX = 120
DURATION_OVERFLOW_EDGES = (120, 180)

# Dockless coordinates are published rounded to 0.01 degree; aggregate at that grid.
DOCKLESS_GRID_DECIMALS = 2

# Ride IDs kept from the end of each file to detect the same ride in the next file.
BOUNDARY_DAYS = 3

# Station-to-station routes: full detail stays in interim (git-ignored); the app
# gets routes with at least this many trips in a month for one rider type, and the
# share of station-to-station trips they cover is recorded.
MIN_ROUTE_TRIPS = 5
