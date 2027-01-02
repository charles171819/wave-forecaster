# 🌊 wave-forecaster

Forecasting ocean wave height 6–48 hours ahead at NOAA buoy
[46267 (Angeles Point, WA)](https://www.ndbc.noaa.gov/station_page.php?station=46267)
in the Strait of Juan de Fuca, using machine learning on live buoy data.

> **Live forecast:** https://charles171819.github.io/wave-forecaster/ (updates hourly)

A phone-friendly page answers the question surfers actually ask: **are there
waves at my spot, and when?** Generic surf apps often rate these spots "good" when
they're flat, because the Strait of Juan de Fuca blocks most open-ocean swell.
This project forecasts from the buoy right next to the breaks and applies local
knowledge about each spot.

It installs like an app: open the link on a phone, tap **Get the app**, and it gets
its own icon, opens full screen, and keeps the last forecast for beaches with no
signal. Share buttons send the whole page or a single spot.

The first screen is a satellite map with each spot colored from dark green (best) to
red (worst), plus an arrow for this hour's forecast wind. The imagery is © ESA WorldCover
project 2021 / contains modified Copernicus Sentinel data (2021) processed by the ESA
WorldCover consortium ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)),
recolored, with open water filled in
([`scripts/build_map_tiles.py`](scripts/build_map_tiles.py)).

## Results

Test period: Jan 2025 – Dec 2026 (data the model never saw in training).
Trained on Apr 2020 – Dec 2024, about 37,000 hourly samples.

### Wave height (quantile XGBoost, median forecast)

Buoy 46267 (Elwha / Crescent). The model combines recent buoy readings with the
ECMWF wave model's offshore forecast (see below).

| Horizon | Model MAE | Persistence MAE | Climatology MAE | Improvement vs persistence | Calls "bigger vs smaller" correctly |
|---|---|---|---|---|---|
| 6 h  | **0.15 m** | 0.20 m | 0.26 m | **26%** | 81% |
| 12 h | **0.17 m** | 0.23 m | 0.26 m | **29%** | 82% |
| 24 h | **0.18 m** | 0.27 m | 0.26 m | **34%** | 84% |
| 48 h | **0.19 m** | 0.32 m | 0.26 m | **41%** | 85% |

### Physics model + learned correction (ECMWF inputs)

The first model only used buoy data, so it couldn't see a swell still out in
the Pacific, and it under-called big days 24–48 h out. Adding the ECMWF wave
forecast for the open ocean at the strait entrance (height, period and direction,
now and at the forecast time) lets the model learn how much of an offshore swell
actually makes it down the Strait to the buoy.

Same test period (2025–2026), same buoy, with vs without the ECMWF inputs
([`scripts/ablation_ecmwf.py`](scripts/ablation_ecmwf.py)):

| Horizon | Big days (≥ 1 m): buoy only | + ECMWF | Persistence | All days: buoy only | + ECMWF |
|---|---|---|---|---|---|
| 12 h | 0.43 m | **0.36 m** (−16%) | 0.43 m | 0.18 m | **0.17 m** |
| 24 h | 0.55 m | **0.37 m** (−32%) | 0.50 m | 0.21 m | **0.18 m** (−17%) |
| 48 h | 0.65 m | **0.40 m** (−39%) | 0.59 m | 0.24 m | **0.19 m** (−23%) |

The open-ocean buoys gain even more from it: at 24 h the
model beats persistence by 65% at Neah Bay, 72% at Westport and 40–45% at the
San Diego buoys (`reports/metrics_<buoy>.json`).

Training uses ERA5 (ECMWF's wave reanalysis, 2015–now), because ECMWF forecasts
are only archived from 2024. Testing feeds the model ECMWF WAM data, the same
source it gets live, with extra random error added to mimic a real 1–2 day
forecast; results barely change with it. WAM reads 15–25% bigger than ERA5, so
live values are first quantile-mapped onto the ERA5 scale (fit on 2024 only). The archived WAM data is closer to an
analysis than a true 48 h forecast, so live accuracy may be a little lower.
The live scorecard will show it.

The model also predicts the 10th–90th percentile range; about 70–74% of real outcomes
fall inside it (ideal: 80%).

### "Waves or flat?" per spot

A spot "has waves" when the buoy reads **≥ 0.6 m (2 ft) with a dominant period
≥ 9 s** (plus a 270°+ swell direction at the Elwha point break). Waves happen about
26% of the time.

| Horizon | Accuracy | "Same as now" accuracy | "Always flat" accuracy | ROC AUC |
|---|---|---|---|---|
| 6 h  | **83%** | 78% | 74% | 0.88 |
| 12 h | **81%** | 77% | 74% | 0.84 |
| 24 h | **76%** | 73% | 74% | 0.75 |
| 48 h | 72% | 68% | 74% | 0.62 |

Neah Bay (46087), for Jordan River and Sombrio: wave height MAE 17–25% lower than
persistence at 6–48 h; Jordan "waves or flat" accuracy 91% at 6 h and 83% at 24 h
(vs 89% / 79% for "same as now").

Honest read: the model is useful out to about a day. At 48 h it ranks
likely-wave hours better than chance but doesn't beat "always flat" on raw
accuracy, so the page shows probabilities ("Maybe") rather than a hard call.

![Forecast error by horizon](reports/mae_by_horizon.png)
![24 h forecast vs observed](reports/forecast_vs_observed_24h.png)

### 15-day outlook

Buoys only see about two days ahead, so days 3–15 come from the ECMWF ocean wave
model (via Open-Meteo), with a learned mapping from its offshore numbers to what
each buoy actually reads (trained on the ECMWF hindcast from Mar 2024, tested on 2026):

| Buoy | Raw ECMWF height error | Scaled raw error | Learned mapping error | Correlation |
|---|---|---|---|---|
| 46267 Angeles Point | 1.36 m | 0.31 m | **0.18 m** | 0.65 |
| 46087 Neah Bay | 0.30 m | 0.25 m | **0.20 m** | 0.95 |
| 46211 Grays Harbor | 0.19 m | 0.16 m | **0.15 m** | 0.98 |

For "waves or flat?" the outlook uses per-spot classifiers on the ECMWF numbers.
An earlier version thresholded the median height and called waves on 38% of days
at Elwha/Crescent versus 25% in reality (the mapping regresses toward the mean).
The classifiers are calibrated: their average probability matches the true rate
(Elwha 24% vs 22%, Jordan 18% vs 20%, Westport 82% vs 83%).

On the open coast (Westport) the offshore model is already close. Inside the
strait the raw offshore number is off by more than a metre on average: the strait
filters out most swell. That gap is exactly what generic surf apps get wrong
here, and what the learned mapping fixes. These scores use ECMWF's analysis, so
real 10-day forecasts carry ECMWF's own error on top.

**A finding from the data:** in summer the buoy reads about as high as in winter,
yet local spots are flat all summer. The difference is wave period. Summer
readings are ~8 s wind chop from afternoon westerlies, while winter brings ~11 s
swell. That's why the spot rules require period as well as height, and likely
why generic apps misfire here.

**What drives the forecast:** current and recent wave height at the buoy, and
the ECMWF offshore swell at the forecast time. Its direction matters most:
only swell lined up with the Strait gets in.

**Known limitation:** the 10–90% range is a bit too narrow (about 70% of
outcomes fall inside it, ideal 80%).

Full numbers: `reports/metrics_<buoy>.json` ([46267](reports/metrics_46267.json), [46087](reports/metrics_46087.json), [46211](reports/metrics_46211.json)).

## How it works

```
NOAA buoy feeds ──► collector ──► data/raw/*.csv ──► features ──► XGBoost models
                    (hourly GitHub Action)                          (retrained weekly)
                                                                          │
NOAA tides + ECMWF wind (NWS backup)───► spot rules (spots.py) ◄──────────────┘
                                             │
                                  site/forecast.json ──► GitHub Pages
```

### Spots

| Spot | Type | Buoy | "Waves" when the buoy reads |
|---|---|---|---|
| Elwha River mouth | point | 46267 | ≥ 2 ft, ≥ 7 s period, swell from 270°+ |
| Crescent Beach | beach | 46267 | ≥ 2 ft, ≥ 7 s period, swell from 270°+ (tide notes: biggest at high tide, big swell + high tide closes out) |
| Twin Rivers | point | 46267 | ≥ 1.6 ft, ≥ 7 s period, swell from 270°+ out on the coast (buoy 46041, then ECMWF turned 14° to match it), good from 2 ft (first guess from one session) |
| Jordan River | point | 46087 | ≥ 8 ft, ≥ 9 s period |
| Neah Bay (Hobuck Beach) | beach | 46087 | ≥ 3 ft, ≥ 8 s, any direction; poor from 7 kt of wind unless offshore; "too big" over ~500 kJ (size and wind limits are first guesses) |
| La Push (First Beach) | beach | 46041 | ≥ 3 ft, ≥ 8 s, south swell only (160–235°); "too big" over ~500 kJ (size and direction limits are first guesses) |
| Westport (the jetty) | jetty | 46211 | ≥ 3 ft, ≥ 8 s; "too big" over ~500 kJ; notes for big tide swings and offshore wind + long period |
| Tamarack (Carlsbad) | beach | 46224 | ≥ 2 ft, ≥ 8 s (first guess) |
| Pacific Beach Pier | beach | 46258 | ≥ 2 ft, ≥ 8 s (first guess) |
| Scripps Pier | beach | 46254 | ≥ 1.6 ft, ≥ 8 s, nearshore buoy (first guess) |
| Sombrio | beach | 46087 | under 7 ft = not worth it, ≥ 7 ft = small, ≥ 8 ft and ≥ 10 s = good; swell from 265° to 315° only |

Elwha, Crescent and Twin rate good once the modelled chance of a good hour reaches 25–30%,
because the median height runs low on big days. Other spots go by the median height.

Rules live in [`spots.py`](src/waveforecaster/spots.py) and are checked against a
session log ([`data/sessions.csv`](data/sessions.csv)).

### Buoys tracked

| Station | Location | Why |
|---|---|---|
| **46267** | Angeles Point, WA | Forecast target |
| 46087 | Neah Bay, WA | Strait entrance: swell arrives here first |
| 46088 | New Dungeness, WA | Eastern strait: local wind-wave signal |
| **46041** | Cape Elizabeth, WA | Outer coast: open-ocean swell, and forecast target for La Push |
| **46211** | Grays Harbor, WA | Forecast target for Westport |

Swell reaching the target passes the outer-coast buoys hours earlier, so they
act as leading indicators for the model.

### Data pipeline

- `src/waveforecaster/ndbc.py` downloads and parses NDBC's realtime text format
  (handles missing `MM` values, UTC timestamps, newest-first ordering).
- `src/waveforecaster/storage.py` merges new rows into monthly CSVs
  (`data/raw/<station>/<YYYY-MM>.csv`). Merges are idempotent and back-fill values
  NDBC adds late.
- `.github/workflows/collect.yml` runs the collector every hour and commits new
  data, so the dataset grows on its own and its full history is versioned in git.
- `python -m waveforecaster.collect --build-db` also builds a SQLite database
  (`data/buoys.sqlite`) for analysis.

## Run it locally

```bash
git clone https://github.com/charles171819/wave-forecaster.git
cd wave-forecaster
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m waveforecaster.collect --build-db
pytest

# Train the forecasting models (downloads ~17 MB of NOAA archives first)
pip install -e ".[ml]"
python -m waveforecaster.history
python -m waveforecaster.train
```

## Roadmap

- [x] **Phase 1: Data pipeline.** Hourly automated collection from 4 buoys, with tests and CI.
- [x] **Phase 2a: Baseline model.** 6 years of history, 61 features (lags, upstream
      buoys, wind, pressure, period, direction, seasonality), XGBoost for 6/12/24/48 h,
      evaluated against persistence and climatology on a held-out period.
- [x] **Spot ratings + live page.** "Waves / Maybe / Flat" per spot for the next
      48 h, with tide notes, hosted on GitHub Pages and updated hourly.
- [x] **More spots.** Jordan River and Sombrio (Vancouver Island) forecast from the Neah Bay buoy.
- [x] **15-day outlook** from the ECMWF wave model, mapped to each buoy.
- [x] **Westport** (Grays Harbor buoy 46211).
- [x] **SoCal spots.** Tamarack, Pacific Beach Pier, Scripps Pier.
- [x] **Phase 2b: Better big-day forecasts.** ECMWF offshore wave inputs:
      big-day error down 32% at 24 h and 39% at 48 h.
- [ ] **Learn from session logs.** Replace hand-set thresholds with a model trained
      on real session ratings.
- [ ] **Accuracy scorecard.** Track the live forecasts against what actually happened.
- [ ] **Phase 4: AI surf report.** Plain-English daily summary generated by an LLM
      from the model output.

## Data source

Observations come from the [NOAA National Data Buoy Center](https://www.ndbc.noaa.gov/)
(public domain).

## License

MIT
