"""Study area, grid, dates and artefact paths for the hotspot project."""

from math import cos, radians
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
CRIME_DATA = DATA_DIR / "crimes_by_cell_month.csv"
SOURCE_LOG = DATA_DIR / "data_source.json"
REPORT_FIGURE = ROOT / "reports" / "figures" / "latest_forecast.png"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "hotspot_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
FORECASTS_PATH = MODELS_DIR / "forecasts.csv"

# Central London bounding polygon (lat, lng). Sized to stay below the
# police.uk API limit of 10,000 crimes per request (~6-8k per month here).
POLYGON = [
    (51.492, -0.155),
    (51.492, -0.105),
    (51.528, -0.105),
    (51.528, -0.155),
]
LAT_MIN, LAT_MAX = min(p[0] for p in POLYGON), max(p[0] for p in POLYGON)
LNG_MIN, LNG_MAX = min(p[1] for p in POLYGON), max(p[1] for p in POLYGON)

GRID_CELL_METRES = 250
METRES_PER_DEG_LAT = 111_320.0
METRES_PER_DEG_LNG = 111_320.0 * cos(radians(51.51))
LAT_STEP = GRID_CELL_METRES / METRES_PER_DEG_LAT
LNG_STEP = GRID_CELL_METRES / METRES_PER_DEG_LNG
N_LAT = int((LAT_MAX - LAT_MIN) / LAT_STEP + 1e-9) + 1
N_LNG = int((LNG_MAX - LNG_MIN) / LNG_STEP + 1e-9) + 1

START_MONTH = "2024-01"
END_MONTH = "2026-08"
MIN_HISTORY_MONTHS = 6   # needed for the 6-month rolling features
TEST_MONTHS = 6          # final six forecast months are the untouched holdout

HOTSPOT_QUANTILE = 0.80  # top 20% of cell-months by crime count
RANDOM_STATE = 42

CATEGORIES_OF_INTEREST = [
    "anti-social-behaviour",
    "burglary",
    "bicycle-theft",
    "theft-from-the-person",
    "vehicle-theft",
    "violent-crime",
    "robbery",
    "shoplifting",
]
