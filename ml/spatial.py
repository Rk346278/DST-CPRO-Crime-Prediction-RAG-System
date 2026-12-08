"""Spatial utilities: Haversine distance, density, and DBSCAN hotspot detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import BallTree

from ml.config import (
    DBSCAN_EPS_KM,
    DBSCAN_MIN_SAMPLES,
    DENSITY_RADIUS_KM,
    EARTH_RADIUS_KM,
    HISTORICAL_DENSITY_WINDOW_DAYS,
    RISK_LEVELS,
)


def haversine_km(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Pairwise Haversine distance in kilometres."""
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def lat_lon_to_km(
    latitude: np.ndarray,
    longitude: np.ndarray,
    ref_lat: float,
    ref_lon: float,
) -> np.ndarray:
    """
    Project WGS-84 coordinates to a local Cartesian plane in kilometres.

    Uses equirectangular approximation centred on ``(ref_lat, ref_lon)``.
    Suitable for DBSCAN ``eps`` in real-world distance units.
    """
    x_km = (longitude - ref_lon) * 111.32 * np.cos(np.radians(ref_lat))
    y_km = (latitude - ref_lat) * 111.32
    return np.column_stack([x_km, y_km])


def compute_historical_crime_density(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    radius_km: float = DENSITY_RADIUS_KM,
) -> np.ndarray:
    """
    Count neighbouring crimes within ``radius_km`` using Haversine BallTree.

    This feature is coordinate-system agnostic: it measures local relative
    density rather than absolute geographic position.
    """
    coords_rad = np.column_stack([np.radians(latitudes), np.radians(longitudes)])
    tree = BallTree(coords_rad, metric="haversine")
    radius_rad = radius_km / EARTH_RADIUS_KM
    counts = tree.query_radius(coords_rad, r=radius_rad, count_only=True)
    # Subtract self (each point counts itself)
    return np.maximum(counts - 1, 0).astype(np.float32)


def compute_temporal_relative_density(
    df: pd.DataFrame,
    *,
    window_days: int = HISTORICAL_DENSITY_WINDOW_DAYS,
    direction: str = "past",
    radius_km: float = DENSITY_RADIUS_KM,
) -> np.ndarray:
    """Calculate a causal, city-size-normalised local crime density.

    For every incident, this returns the share of all city incidents in the
    preceding (``past``) or following (``future``) complete ``window_days``
    that occurred within ``radius_km``.  The past value is the model input;
    the future value is the evaluation outcome.  Consequently no event can
    use its own or future occurrence to construct its input feature.

    Normalising by the number of incidents in each temporal reference window
    makes the measure comparable across datasets of different sizes, while
    retaining Haversine distance for geography.
    """
    if direction not in {"past", "future"}:
        raise ValueError("direction must be 'past' or 'future'")
    if df.empty:
        return np.array([], dtype=np.float32)

    ordered = df[["timestamp", "latitude", "longitude"]].copy()
    ordered["_original_index"] = np.arange(len(ordered))
    ordered["_day"] = ordered["timestamp"].dt.normalize()
    ordered = ordered.sort_values("_day").reset_index(drop=True)
    days = ordered["_day"].drop_duplicates().sort_values().to_list()
    result = np.zeros(len(ordered), dtype=np.float32)
    radius_rad = radius_km / EARTH_RADIUS_KM

    for day in days:
        current_mask = ordered["_day"] == day
        if direction == "past":
            reference_mask = (ordered["_day"] < day) & (ordered["_day"] >= day - pd.Timedelta(days=window_days))
        else:
            reference_mask = (ordered["_day"] > day) & (ordered["_day"] <= day + pd.Timedelta(days=window_days))

        reference = ordered.loc[reference_mask, ["latitude", "longitude"]].to_numpy()
        query = ordered.loc[current_mask, ["latitude", "longitude"]].to_numpy()
        if len(reference):
            tree = BallTree(np.radians(reference), metric="haversine")
            counts = tree.query_radius(np.radians(query), r=radius_rad, count_only=True)
            result[current_mask.to_numpy()] = counts / len(reference)

    restored = np.empty(len(result), dtype=np.float32)
    restored[ordered["_original_index"].to_numpy()] = result
    return restored


def assign_risk_level(
    densities: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """
    Map crime density to risk levels using pre-computed quantile thresholds.

    Thresholds are computed ONLY from Chicago training data:
      density <= Q25  → LOW (0)
      Q25 < d <= Q50  → MEDIUM (1)
      Q50 < d <= Q75  → HIGH (2)
      d > Q75         → CRITICAL (3)
    """
    q25, q50, q75 = thresholds
    levels = np.zeros(len(densities), dtype=np.int32)
    levels[densities > q25] = 1
    levels[densities > q50] = 2
    levels[densities > q75] = 3
    return levels


def risk_level_label(level: int) -> str:
    return RISK_LEVELS.get(int(level), "UNKNOWN")


def detect_hotspots_dbscan(
    df: pd.DataFrame,
    city: str,
    eps_km: float = DBSCAN_EPS_KM,
    min_samples: int = DBSCAN_MIN_SAMPLES,
    density_thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Run DBSCAN on valid coordinates and summarise crime clusters.

    Returns columns:
      hotspot_id, latitude, longitude, crime_count, dominant_crime,
      risk_score, risk_level
    """
    empty = pd.DataFrame(
        columns=[
            "hotspot_id",
            "latitude",
            "longitude",
            "crime_count",
            "dominant_crime",
            "risk_score",
            "risk_level",
            "risk_level_code",
            "city",
        ]
    )

    if df.empty:
        return empty

    effective_min = min(min_samples, len(df))
    # DBSCAN operates directly on radians using the Haversine metric so its
    # neighbourhood radius represents the same real-world distance in either city.
    coords_rad = np.radians(df[["latitude", "longitude"]].to_numpy())
    labels = DBSCAN(
        eps=eps_km / EARTH_RADIUS_KM,
        min_samples=effective_min,
        metric="haversine",
        algorithm="ball_tree",
        n_jobs=-1,
    ).fit_predict(coords_rad)

    clustered = df.copy()
    clustered["cluster_label"] = labels
    clustered = clustered[clustered["cluster_label"] != -1]

    if clustered.empty:
        return empty

    records: list[dict] = []
    for cluster_id, group in clustered.groupby("cluster_label"):
        crime_counts = group["crime_type"].value_counts()
        dominant = crime_counts.index[0]
        crime_count = len(group)
        avg_density = float(group["historical_crime_density"].mean())

        if density_thresholds is not None:
            risk_level = int(assign_risk_level(np.array([avg_density]), density_thresholds)[0])
        else:
            risk_level = 0

        records.append(
            {
                "hotspot_id": f"{city.upper()}-HS-{int(cluster_id):04d}",
                "latitude": float(group["latitude"].mean()),
                "longitude": float(group["longitude"].mean()),
                "crime_count": crime_count,
                "dominant_crime": dominant,
                "risk_score": round(avg_density, 4),
                "risk_level": risk_level_label(risk_level),
                "risk_level_code": risk_level,
                "city": city,
            }
        )

    hotspots = pd.DataFrame(records)
    hotspots = hotspots.sort_values("crime_count", ascending=False).reset_index(drop=True)
    return hotspots
