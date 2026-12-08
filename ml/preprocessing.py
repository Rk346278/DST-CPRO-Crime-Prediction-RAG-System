"""Preprocessing for Chicago (training) and Bangalore (testing) datasets."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from ml.config import (
    BANGALORE_DATA_PATH,
    BANGALORE_TO_CHICAGO_CRIME_MAP,
    CHICAGO_DATA_PATH,
    DENSITY_RADIUS_KM,
)
from ml.spatial import compute_historical_crime_density


@dataclass
class PreprocessingArtifacts:
    """Fitted transforms derived exclusively from Chicago training data."""

    crime_type_encoder: LabelEncoder
    # Outcome cut-offs are fitted only on Chicago's *future* density.
    risk_quantile_thresholds: np.ndarray
    # These cut-offs describe the historical density shown on hotspot maps.
    hotspot_risk_quantile_thresholds: np.ndarray
    density_radius_km: float = DENSITY_RADIUS_KM
    feature_columns: list[str] = field(default_factory=list)


def _extract_temporal_features(df: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
    """Parse timestamps and derive cyclical / calendar features."""
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out[timestamp_col], errors="coerce")
    out = out.dropna(subset=["timestamp"])

    hour = out["timestamp"].dt.hour
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["day_of_week"] = out["timestamp"].dt.dayofweek  # Monday=0
    out["month"] = out["timestamp"].dt.month
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    return out


def _validate_coordinates(df: pd.DataFrame, lat_col: str, lon_col: str) -> pd.DataFrame:
    """Drop rows with missing or zero coordinates."""
    valid = (
        df[lat_col].notna()
        & df[lon_col].notna()
        & (df[lat_col] != 0)
        & (df[lon_col] != 0)
    )
    out = df.loc[valid].copy()
    out = out.rename(columns={lat_col: "latitude", lon_col: "longitude"})
    return out


def _normalize_crime_type(series: pd.Series) -> pd.Series:
    """Uppercase and strip crime type strings."""
    return series.astype(str).str.strip().str.upper()


def preprocess_chicago(
    path: str | None = None,
    compute_density: bool = True,
) -> pd.DataFrame:
    """
    Load and preprocess Chicago crime data (SOURCE/TRAINING).

    Returns a dataframe with a unified schema ready for feature extraction.
    """
    csv_path = path or str(CHICAGO_DATA_PATH)
    raw = pd.read_csv(csv_path, low_memory=False)

    # Deduplicate on ID + Date + coordinates
    raw = raw.drop_duplicates(subset=["ID", "Date", "Latitude", "Longitude"])

    df = _validate_coordinates(raw, "Latitude", "Longitude")
    df = _extract_temporal_features(df, "Date")
    df["crime_type"] = _normalize_crime_type(df["Primary Type"])
    df["source_city"] = "chicago"
    df["record_id"] = df["ID"].astype(str)

    if compute_density:
        df["historical_crime_density"] = compute_historical_crime_density(
            df["latitude"].to_numpy(),
            df["longitude"].to_numpy(),
            radius_km=DENSITY_RADIUS_KM,
        )

    return df.reset_index(drop=True)


def preprocess_bangalore(
    path: str | None = None,
    artifacts: PreprocessingArtifacts | None = None,
    compute_density: bool = True,
) -> pd.DataFrame:
    """
    Load and preprocess Bangalore synthetic data (TARGET/TESTING).

    Crime types are mapped to Chicago-equivalent labels before encoding.
    Encoders must be fitted on Chicago data (passed via ``artifacts``).
    """
    csv_path = path or str(BANGALORE_DATA_PATH)
    raw = pd.read_csv(csv_path)

    raw = raw.drop_duplicates(subset=["incident_id", "timestamp", "latitude", "longitude"])

    df = _validate_coordinates(raw, "latitude", "longitude")
    df = _extract_temporal_features(df, "timestamp")

    # Map Bangalore crime labels to Chicago Primary Type vocabulary
    mapped = df["crime_type"].map(BANGALORE_TO_CHICAGO_CRIME_MAP)
    df["crime_type"] = _normalize_crime_type(mapped.fillna("OTHER OFFENSE"))
    df["source_city"] = "bangalore"
    df["record_id"] = df["incident_id"].astype(str)

    if compute_density:
        df["historical_crime_density"] = compute_historical_crime_density(
            df["latitude"].to_numpy(),
            df["longitude"].to_numpy(),
            radius_km=DENSITY_RADIUS_KM,
        )

    if artifacts is not None:
        df = apply_artifacts(df, artifacts)

    return df.reset_index(drop=True)


def fit_preprocessing_artifacts(chicago_df: pd.DataFrame) -> PreprocessingArtifacts:
    """
    Fit label encoder and risk quantile thresholds on Chicago training data only.
    """
    encoder = LabelEncoder()
    encoder.fit(chicago_df["crime_type"].astype(str))

    outcome_densities = chicago_df["future_crime_density"].to_numpy()
    hotspot_densities = chicago_df["historical_crime_density"].to_numpy()
    thresholds = np.quantile(outcome_densities, [0.25, 0.50, 0.75])
    hotspot_thresholds = np.quantile(hotspot_densities, [0.25, 0.50, 0.75])

    return PreprocessingArtifacts(
        crime_type_encoder=encoder,
        risk_quantile_thresholds=thresholds,
        hotspot_risk_quantile_thresholds=hotspot_thresholds,
        feature_columns=[
            "hour_sin",
            "hour_cos",
            "day_of_week",
            "month",
            "is_weekend",
            "crime_type_encoded",
            "historical_crime_density",
        ],
    )


def apply_artifacts(
    df: pd.DataFrame,
    artifacts: PreprocessingArtifacts,
) -> pd.DataFrame:
    """Transform crime types using the Chicago-fitted encoder."""
    out = df.copy()
    known = set(artifacts.crime_type_encoder.classes_)
    safe_types = out["crime_type"].where(out["crime_type"].isin(known), "OTHER OFFENSE")

    # Ensure fallback class exists in encoder vocabulary
    if "OTHER OFFENSE" not in known:
        safe_types = safe_types.where(safe_types.isin(known), artifacts.crime_type_encoder.classes_[0])

    out["crime_type_encoded"] = artifacts.crime_type_encoder.transform(safe_types.astype(str))
    return out


def build_feature_matrix(df: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    """Extract the model-ready feature matrix."""
    return df[feature_columns].to_numpy(dtype=np.float32)
