"""Download NDBC historical archives (yearly + monthly files) for model training.

Archives are cached in data/cache/ (not committed: anyone can re-create them
with `python -m waveforecaster.history`). Same column format as the realtime feed.
"""

from __future__ import annotations

import argparse
import gzip
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from .config import REPO_ROOT, STATIONS
from .ndbc import parse_realtime

log = logging.getLogger("waveforecaster.history")

CACHE_DIR = REPO_ROOT / "data" / "cache"
BASE = "https://www.ndbc.noaa.gov/data"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_CODES = "123456789abc"  # NDBC names Oct-Dec files a/b/c


def archive_urls(station: str, start_year: int, now: datetime) -> list[tuple[str, str]]:
    """(cache filename, url) for every yearly and monthly archive to try."""
    urls = [
        (f"{station}h{y}.txt.gz", f"{BASE}/historical/stdmet/{station}h{y}.txt.gz")
        for y in range(start_year, now.year)
    ]
    for m in range(now.month):  # this year's months published so far
        name = f"{station}{MONTH_CODES[m]}{now.year}.txt.gz"
        urls.append((name, f"{BASE}/stdmet/{MONTHS[m]}/{name}"))
    return urls


def download(station: str, start_year: int = 2015, cache: Path = CACHE_DIR) -> list[Path]:
    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, url in archive_urls(station, start_year, datetime.now(timezone.utc)):
        path = cache / name
        if not path.exists():
            resp = requests.get(url, timeout=60)
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            path.write_bytes(resp.content)
        paths.append(path)
    log.info("%s: %d archive files", station, len(paths))
    return paths


def load_history(station: str, cache: Path = CACHE_DIR) -> pd.DataFrame:
    """Parse every cached archive for a station into one DataFrame."""
    frames = []
    for path in sorted(cache.glob(f"{station}*.txt.gz")):
        with gzip.open(path, "rt") as f:
            text = f.read()
        df = parse_realtime(text)
        # Archives use 99/999/9999 instead of "MM" for missing values.
        num = df.columns.drop("time_utc")
        df[num] = df[num].mask(df[num].isin([99.0, 999.0, 9999.0]))
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates("time_utc").sort_values("time_utc").reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations", nargs="+", default=list(STATIONS))
    parser.add_argument("--start-year", type=int, default=2015)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for station in args.stations:
        download(station, args.start_year)
    from . import outlook

    from .config import OUTLOOK_POINTS

    for point in set(OUTLOOK_POINTS.values()):
        from . import seastate

        # ECMWF WAM hindcast (outlook + model test inputs) and ERA5 history (model
        # training inputs). If a refresh fails, keep going with the cached copy.
        for name, fetch in (("ECMWF hindcast", outlook.hindcast), ("ERA5", seastate.era5)):
            try:
                fetch(refresh=True, point=point)
            except Exception as exc:  # noqa: BLE001
                logging.warning("%s refresh failed for %s (%s); using cache", name, point, exc)


if __name__ == "__main__":
    main()
