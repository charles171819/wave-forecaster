"""Project-wide settings: which buoys we track and where data lives."""

from pathlib import Path

# Target buoy plus nearby "upstream" buoys. Swell reaching the eastern Strait of
# Juan de Fuca usually passes the outer coast first, so these are useful
# leading indicators for the forecasting model.
STATIONS: dict[str, str] = {
    "46267": "Angeles Point, WA (target)",
    "46087": "Neah Bay, WA (strait entrance)",
    "46088": "New Dungeness, WA (eastern strait)",
    "46041": "Cape Elizabeth, WA (outer coast, La Push)",
    "46211": "Grays Harbor, WA (Westport)",
    "46224": "Oceanside Offshore, CA (Tamarack)",
    "46258": "Mission Bay West, CA (Pacific Beach)",
    "46254": "Scripps Nearshore, CA (Scripps Pier)",
    "46225": "Torrey Pines Outer, CA",
}

TARGET_STATION = "46267"
# Buoys we forecast for (each has spots in spots.py). The rest are inputs only.
TARGETS = ["46267", "46087", "46041", "46211", "46224", "46258", "46254"]

# Input buoys used by each target's model (swell passes these first).
INPUTS = {
    "46267": ["46267", "46087", "46088", "46041"],
    "46087": ["46087", "46267", "46088", "46041"],
    "46041": ["46041", "46087", "46211"],
    "46211": ["46211", "46041"],
    "46224": ["46224", "46225", "46258"],
    "46258": ["46258", "46225", "46224"],
    "46254": ["46254", "46225", "46258"],
}

# NOAA tide station and ECMWF outlook point for each target.
TIDE_STATIONS = {"46267": "9444090", "46211": "9441102",  # Port Angeles, Westport
                 "46087": "9443090",  # Neah Bay (closest NOAA station to Jordan River / Sombrio)
                 "46041": "9442396",  # La Push
                 "46224": "9410230", "46258": "9410230", "46254": "9410230"}  # La Jolla
OUTLOOK_POINTS = {"46267": (48.5, -125.0), "46087": (48.5, -125.0), "46211": (46.9, -124.4),
                  "46041": (47.4, -124.8),
                  "46224": (33.0, -117.5), "46258": (33.0, -117.5), "46254": (33.0, -117.5)}

REALTIME_URL = "https://www.ndbc.noaa.gov/data/realtime2/{station}.txt"

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
DB_PATH = REPO_ROOT / "data" / "buoys.sqlite"
