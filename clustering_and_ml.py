"""
DBSCAN hotspot detection and XGBoost risk scoring for Bengaluru crime data.

Spatial clustering uses a kilometre-projected coordinate system so DBSCAN
``eps`` is applied in real-world distance units (km).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from xgboost import XGBRegressor

from data_processing import DAY_NAMES

# Bengaluru reference point for lat/lon → km projection.
REF_LATITUDE = 12.9716
REF_LONGITUDE = 77.5946

# DBSCAN parameters (distance in kilometres) tuned for synthetic Bengaluru density.
DBSCAN_EPS_KM = 1.0
DBSCAN_MIN_SAMPLES = 8
DBSCAN_MIN_SAMPLES_FALLBACK = 4
MIN_CLUSTERS_BEFORE_FALLBACK = 2

# Feature columns used to train and serve the risk model.
RISK_FEATURE_COLUMNS = [
    "hour",
    "day_of_week_encoded",
    "is_weekend",
    "incident_count",
    "latitude",
    "longitude",
]


def lat_lon_to_km(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """
    Project WGS-84 coordinates to a local Cartesian plane in kilometres.

    Uses a equirectangular approximation centred on central Bengaluru.
    """
    x_km = (longitude - REF_LONGITUDE) * 111.32 * np.cos(np.radians(REF_LATITUDE))
    y_km = (latitude - REF_LATITUDE) * 111.32
    return np.column_stack([x_km, y_km])


def filter_by_time_window(
    df: pd.DataFrame,
    day_of_week: str,
    hour: int,
) -> pd.DataFrame:
    """
    Return incidents that match the user-selected day of week and hour.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset with temporal features.
    day_of_week : str
        Weekday name, e.g. ``"Monday"``.
    hour : int
        Hour of day (0–23).
    """
    mask = (df["day_of_week"] == day_of_week) & (df["hour"] == hour)
    return df.loc[mask].copy()


def _summarise_clusters(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Aggregate DBSCAN labels into hotspot centroid rows."""
    empty_columns = [
        "cluster_id",
        "latitude",
        "longitude",
        "incident_count",
        "police_station",
    ]
    if "crime_severity" in df.columns:
        empty_columns.append("avg_severity")

    clustered = df.copy()
    clustered["cluster_id"] = labels
    clustered = clustered[clustered["cluster_id"] != -1]

    if clustered.empty:
        return pd.DataFrame(columns=empty_columns)

    agg_map = {
        "latitude": ("latitude", "mean"),
        "longitude": ("longitude", "mean"),
        "incident_count": ("incident_id", "count"),
        "police_station": ("police_station", lambda s: s.mode().iloc[0]),
    }
    if "crime_severity" in clustered.columns:
        agg_map["avg_severity"] = ("crime_severity", "mean")

    return clustered.groupby("cluster_id").agg(**agg_map).reset_index()


def run_dbscan_clustering(
    df: pd.DataFrame,
    eps_km: float = DBSCAN_EPS_KM,
    min_samples: int = DBSCAN_MIN_SAMPLES,
) -> pd.DataFrame:
    """
    Cluster filtered incidents with DBSCAN and summarize hotspot centroids.

    Parameters
    ----------
    df : pd.DataFrame
        Incidents for a single day/hour window.
    eps_km : float
        DBSCAN neighbourhood radius in kilometres (default 1.0 km).
    min_samples : int
        Minimum points required to form a cluster (default 8).
        Falls back to ``DBSCAN_MIN_SAMPLES_FALLBACK`` (4) when fewer than
        ``MIN_CLUSTERS_BEFORE_FALLBACK`` clusters are detected.

    Returns
    -------
    pd.DataFrame
        One row per non-noise cluster with centroid latitude/longitude,
        incident count, and the dominant police station in that cluster.
    """
    empty_columns = [
        "cluster_id",
        "latitude",
        "longitude",
        "incident_count",
        "police_station",
    ]
    if "crime_severity" in df.columns:
        empty_columns.append("avg_severity")

    if df.empty:
        return pd.DataFrame(columns=empty_columns)

    coords_km = lat_lon_to_km(
        df["latitude"].to_numpy(),
        df["longitude"].to_numpy(),
    )

    effective_min = min(min_samples, len(df))
    labels = DBSCAN(eps=eps_km, min_samples=effective_min).fit_predict(coords_km)
    hotspots = _summarise_clusters(df, labels)

    if (
        len(hotspots) < MIN_CLUSTERS_BEFORE_FALLBACK
        and min_samples > DBSCAN_MIN_SAMPLES_FALLBACK
        and len(df) >= DBSCAN_MIN_SAMPLES_FALLBACK
    ):
        labels = DBSCAN(
            eps=eps_km,
            min_samples=DBSCAN_MIN_SAMPLES_FALLBACK,
        ).fit_predict(coords_km)
        hotspots = _summarise_clusters(df, labels)

    return hotspots


def _build_training_frame_from_dbscan(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build supervised training examples by running DBSCAN on every day/hour slice.
    """
    records: list[dict] = []

    for day in DAY_NAMES:
        for hour in range(24):
            filtered = filter_by_time_window(df, day, hour)
            hotspots = run_dbscan_clustering(filtered)
            if hotspots.empty:
                continue

            for _, row in hotspots.iterrows():
                records.append(
                    {
                        "hour": hour,
                        "day_of_week": day,
                        "day_of_week_encoded": DAY_NAMES.index(day),
                        "is_weekend": day in {"Saturday", "Sunday"},
                        "incident_count": row["incident_count"],
                        "latitude": row["latitude"],
                        "longitude": row["longitude"],
                        "avg_severity": row["avg_severity"],
                    }
                )

    return pd.DataFrame(records)


def _build_fallback_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fallback training data using spatial–temporal grid aggregation.

    Used when DBSCAN produces too few clusters for model training on sparse slices.
    """
    working = df.copy()
    working["lat_bin"] = working["latitude"].round(2)
    working["lon_bin"] = working["longitude"].round(2)

    grouped = (
        working.groupby(
            ["hour", "day_of_week", "is_weekend", "lat_bin", "lon_bin"],
            as_index=False,
        )
        .agg(
            incident_count=("incident_id", "count"),
            avg_severity=("crime_severity", "mean"),
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
        )
    )
    grouped["day_of_week_encoded"] = grouped["day_of_week"].map(
        {day: idx for idx, day in enumerate(DAY_NAMES)}
    )
    return grouped


def _assign_risk_scores(training: pd.DataFrame) -> pd.DataFrame:
    """Derive 0–100 risk targets from density and crime severity."""
    if training.empty:
        return training

    count_norm = training["incident_count"] / training["incident_count"].max()
    severity_norm = training["avg_severity"] / training["avg_severity"].max()
    training = training.copy()
    training["risk_score"] = (count_norm * 65 + severity_norm * 35).clip(0, 100)
    return training


def _build_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare labelled training data, preferring DBSCAN-derived clusters and
    falling back to grid aggregation when necessary.
    """
    training = _build_training_frame_from_dbscan(df)
    if training.empty:
        training = _build_fallback_training_frame(df)
    return _assign_risk_scores(training)


def train_risk_model(df: pd.DataFrame) -> XGBRegressor:
    """
    Train an XGBoost regressor to predict hotspot risk scores (0–100).

    Features include time of day, day of week, weekend flag, local incident
    density, and spatial coordinates.
    """
    training = _build_training_frame(df)
    if training.empty:
        raise ValueError("Unable to build training data from the crime dataset.")

    model = XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.5,
        random_state=42,
        objective="reg:squarederror",
    )
    model.fit(training[RISK_FEATURE_COLUMNS], training["risk_score"])
    return model


def predict_hotspot_risk(
    hotspots: pd.DataFrame,
    model: XGBRegressor,
    day_of_week: str,
    hour: int,
) -> pd.DataFrame:
    """
    Attach predicted risk scores to DBSCAN hotspot summaries.

    Returns the input DataFrame with a ``risk_score`` column clipped to [0, 100].
    """
    if hotspots.empty:
        return hotspots.assign(risk_score=pd.Series(dtype=float))

    scored = hotspots.copy()
    scored["hour"] = hour
    scored["day_of_week_encoded"] = DAY_NAMES.index(day_of_week)
    scored["is_weekend"] = day_of_week in {"Saturday", "Sunday"}

    predictions = model.predict(scored[RISK_FEATURE_COLUMNS])
    scored["risk_score"] = np.clip(predictions, 0, 100).round(1)
    return scored


def risk_color(score: float) -> str:
    """Map a risk score to the dashboard color scheme."""
    if score > 70:
        return "red"
    if score >= 40:
        return "orange"
    return "green"


def _assign_hotspot_ids(hotspots: pd.DataFrame) -> pd.DataFrame:
    """Assign sequential Hotspot IDs ranked by descending risk score."""
    if hotspots.empty:
        return hotspots

    ranked = hotspots.sort_values("risk_score", ascending=False).reset_index(drop=True)
    ranked["hotspot_id"] = [f"HS-{index + 1:03d}" for index in range(len(ranked))]
    return ranked


def detect_and_score_hotspots(
    df: pd.DataFrame,
    model: XGBRegressor,
    day_of_week: str,
    hour: int,
    eps_km: float = DBSCAN_EPS_KM,
    min_samples: int = DBSCAN_MIN_SAMPLES,
) -> pd.DataFrame:
    """
    End-to-end helper: filter by time, cluster with DBSCAN, score with XGBoost.

    Returns hotspots with centroid coordinates, incident count, hotspot ID,
    and a predicted risk score scaled 0–100.
    """
    filtered = filter_by_time_window(df, day_of_week, hour)
    hotspots = run_dbscan_clustering(filtered, eps_km=eps_km, min_samples=min_samples)
    scored = predict_hotspot_risk(hotspots, model, day_of_week, hour)
    return _assign_hotspot_ids(scored)
