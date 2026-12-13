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
    "46211": "Grays Harbor, WA (Westport)",
}

TARGET_STATION = "46267"
# Buoys we forecast for (each has spots in spots.py). The rest are inputs only.
TARGETS = ["46267", "46087", "46211"]

# Input buoys used by each target's model (swell passes these first).
INPUTS = {
    "46267": ["46267", "46087", "46088", "46041"],
    "46087": ["46087", "46267", "46088", "46041"],
    "46211": ["46211", "46041"],
}

# NOAA tide station and ECMWF outlook point for each target.
TIDE_STATIONS = {"46267": "9444090", "46211": "9441102"}  # Port Angeles, Westport
OUTLOOK_POINTS = {"46267": (48.5, -125.0), "46087": (48.5, -125.0), "46211": (46.9, -124.4)}

REALTIME_URL = "https://www.ndbc.noaa.gov/data/realtime2/{station}.txt"

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
DB_PATH = REPO_ROOT / "data" / "buoys.sqlite"
