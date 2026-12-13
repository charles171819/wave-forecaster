"""Command-line entry point: pull the latest data for every tracked buoy.

    python -m waveforecaster.collect            # fetch + store
    python -m waveforecaster.collect --build-db # also rebuild data/buoys.sqlite
"""

from __future__ import annotations

import argparse
import logging
import sys

from .config import STATIONS
from .ndbc import fetch_realtime
from .storage import build_sqlite, merge_observations

log = logging.getLogger("waveforecaster.collect")


def collect(stations: list[str]) -> dict[str, int]:
    """Fetch and store each station. A failing buoy doesn't stop the others."""
    results: dict[str, int] = {}
    for station in stations:
        try:
            df = fetch_realtime(station)
            added = merge_observations(station, df)
            latest = df.dropna(subset=["wave_height_m"]).tail(1)
            latest_txt = (
                f"latest {latest['wave_height_m'].iloc[0]} m at "
                f"{latest['time_utc'].iloc[0]:%Y-%m-%d %H:%M}Z"
                if not latest.empty
                else "no wave data"
            )
            log.info("%s: %d new rows (%s)", station, added, latest_txt)
            results[station] = added
        except Exception:  # noqa: BLE001 - log and continue with other buoys
            log.exception("%s: failed", station)
            results[station] = -1
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations", nargs="+", default=list(STATIONS))
    parser.add_argument("--build-db", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    results = collect(args.stations)
    if args.build_db:
        log.info("Built %s", build_sqlite(args.stations))
    # Fail the run only if every station failed (e.g. NDBC is down).
    return 1 if all(v < 0 for v in results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
