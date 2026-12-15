"""Discover and download official monthly Capital Bikeshare trip-history ZIPs."""
from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import requests

from . import config

S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
MONTH_FILE = re.compile(r"^(\d{6})-capitalbikeshare-tripdata\.zip$")


def file_name(month: str) -> str:
    return f"{month}-capitalbikeshare-tripdata.zip"


def source_url(month: str) -> str:
    return f"{config.SOURCE_BASE}/{file_name(month)}"


def list_published_months() -> dict[str, dict]:
    """Read the public S3 bucket listing and return {YYYYMM: object info}.

    Only files named YYYYMM-capitalbikeshare-tripdata.zip are monthly files;
    older yearly/quarterly archives are ignored.
    """
    found: dict[str, dict] = {}
    token = None
    while True:
        params = {"list-type": "2"}
        if token:
            params["continuation-token"] = token
        response = requests.get(config.SOURCE_BASE + "/", params=params, timeout=(20, 60))
        response.raise_for_status()
        root = ET.fromstring(response.content)
        for item in root.findall("s3:Contents", S3_NS):
            key = item.findtext("s3:Key", default="", namespaces=S3_NS)
            match = MONTH_FILE.match(key)
            if match:
                found[match.group(1)] = {
                    "key": key,
                    "last_modified": item.findtext("s3:LastModified", namespaces=S3_NS),
                    "size_bytes": int(item.findtext("s3:Size", default="0", namespaces=S3_NS)),
                    "etag": (item.findtext("s3:ETag", default="", namespaces=S3_NS) or "").strip('"'),
                }
        if root.findtext("s3:IsTruncated", namespaces=S3_NS) == "true":
            token = root.findtext("s3:NextContinuationToken", namespaces=S3_NS)
        else:
            return found


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_month(month: str, listing_info: dict | None = None, force: bool = False) -> dict:
    """Download one monthly ZIP (or reuse a complete local copy) and describe it."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    destination = config.RAW_DIR / file_name(month)
    expected_size = (listing_info or {}).get("size_bytes")
    reused = (
        not force
        and destination.is_file()
        and destination.stat().st_size > 0
        and (expected_size is None or destination.stat().st_size == expected_size)
    )
    downloaded_at = None
    if not reused:
        url = source_url(month)
        print(f"  downloading {url}")
        partial = destination.with_suffix(".zip.part")
        try:
            with requests.get(url, stream=True, timeout=(20, 300)) as response:
                response.raise_for_status()
                with partial.open("wb") as handle:
                    for block in response.iter_content(chunk_size=1024 * 1024):
                        handle.write(block)
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        downloaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if expected_size is not None and destination.stat().st_size != expected_size:
            raise IOError(
                f"{destination.name}: size {destination.stat().st_size} does not match "
                f"bucket listing {expected_size}"
            )
    else:
        print(f"  using local copy {destination.name}")
    return {
        "month_file": month,
        "source_url": source_url(month),
        "local_zip": str(destination.relative_to(config.FINAL_DIR)),
        "zip_size_bytes": destination.stat().st_size,
        "zip_sha256": sha256_of(destination),
        "source_last_modified": (listing_info or {}).get("last_modified"),
        "source_etag": (listing_info or {}).get("etag"),
        "downloaded_at_utc": downloaded_at,
        "reused_local_copy": reused,
    }
