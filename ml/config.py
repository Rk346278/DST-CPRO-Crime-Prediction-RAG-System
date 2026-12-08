"""Paths and constants for the cross-city crime prediction pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Dataset paths (strictly separated) ---
CHICAGO_DATA_PATH = PROJECT_ROOT / "Crimes_-_2025_20260805.csv"
BANGALORE_DATA_PATH = PROJECT_ROOT / "data" / "synthetic_bengaluru_crime.csv"

# --- Output paths ---
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
HOTSPOTS_DIR = PROJECT_ROOT / "data" / "hotspots"

XGBOOST_MODEL_PATH = MODELS_DIR / "xgboost_model.joblib"
RANDOM_FOREST_MODEL_PATH = MODELS_DIR / "random_forest_model.joblib"
ARTIFACTS_PATH = MODELS_DIR / "preprocessing_artifacts.joblib"

CHICAGO_HOTSPOTS_PATH = HOTSPOTS_DIR / "chicago_hotspots.csv"
BANGALORE_HOTSPOTS_PATH = HOTSPOTS_DIR / "bangalore_hotspots.csv"

DATASET_REPORT_PATH = REPORTS_DIR / "dataset_report.json"
EVALUATION_REPORT_PATH = REPORTS_DIR / "cross_city_evaluation.json"

# --- Spatial parameters ---
EARTH_RADIUS_KM = 6371.0
DENSITY_RADIUS_KM = 0.5  # radius for historical_crime_density feature
HISTORICAL_DENSITY_WINDOW_DAYS = 30
# A quarter-kilometre Haversine neighbourhood avoids a city-wide percolating
# cluster in dense Chicago data while still representing a walkable hotspot.
DBSCAN_EPS_KM = 0.25
DBSCAN_MIN_SAMPLES = 15

# --- Model features (location-agnostic; NO raw lat/lon) ---
FEATURE_COLUMNS = [
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "month",
    "is_weekend",
    "crime_type_encoded",
    "historical_crime_density_7d",
    "historical_crime_density_14d",
    "historical_crime_density",
    "historical_risk_level",
]

TARGET_COLUMN = "risk_level"

RISK_LEVELS = {0: "LOW", 1: "MEDIUM", 2: "HIGH", 3: "CRITICAL"}

# Map Bangalore synthetic crime types to Chicago Primary Type labels for encoding.
BANGALORE_TO_CHICAGO_CRIME_MAP = {
    "Theft": "THEFT",
    "Burglary": "BURGLARY",
    "Assault": "ASSAULT",
    "Robbery": "ROBBERY",
    "Vehicle Theft": "MOTOR VEHICLE THEFT",
    "Fraud": "DECEPTIVE PRACTICE",
}

RANDOM_STATE = 42
