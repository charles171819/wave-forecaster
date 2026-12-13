"""Project-wide settings: which buoys we track and where data lives."""

from pathlib import Path

# Target buoy plus nearby "upstream" buoys. Swell reaching the eastern Strait of
# Juan de Fuca usually passes the outer coast first, so these are useful
# leading indicators for the forecasting model.
STATIONS: dict[str, str] = {
    "46267": "Angeles Point, WA (target)",
    "46087": "Neah Bay, WA (strait entrance)",
    "46088": "New Dungeness, WA (eastern strait)",
    "46041": "Cape Elizabeth, WA (outer coast)",
}

TARGET_STATION = "46267"
# Buoys we forecast for (each has spots in spots.py). The rest are inputs only.
TARGETS = ["46267", "46087"]

REALTIME_URL = "https://www.ndbc.noaa.gov/data/realtime2/{station}.txt"

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
DB_PATH = REPO_ROOT / "data" / "buoys.sqlite"
