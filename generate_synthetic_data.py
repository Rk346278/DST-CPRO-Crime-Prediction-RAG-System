"""
Generate a synthetic Bengaluru crime incident dataset for ML prototyping.

Because actual FIR coordinates are not publicly available in India, this script
simulates realistic incident locations by jittering coordinates around major
police station areas. Output is saved to data/synthetic_bengaluru_crime.csv.
"""

import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RANDOM_SEED = 42
NUM_INCIDENTS = 10_000
YEAR = 2025
OUTPUT_PATH = "data/synthetic_bengaluru_crime.csv"

# Approximate centroids for five major Bengaluru police station jurisdictions.
# Coordinates are rough area centers suitable for PoC spatial clustering.
POLICE_STATIONS = [
    {"name": "Koramangala", "latitude": 12.9352, "longitude": 77.6245},
    {"name": "Indiranagar", "latitude": 12.9784, "longitude": 77.6408},
    {"name": "Whitefield", "latitude": 12.9698, "longitude": 77.7500},
    {"name": "Electronic City", "latitude": 12.8456, "longitude": 77.6603},
    {"name": "Jayanagar", "latitude": 12.9250, "longitude": 77.5938},
]

# Crime types weighted to reflect typical urban incident mix (Theft most common).
CRIME_TYPES = ["Theft", "Burglary", "Assault", "Robbery", "Vehicle Theft", "Fraud"]
CRIME_PROBABILITIES = [0.35, 0.22, 0.15, 0.10, 0.12, 0.06]

# Standard deviation for coordinate jitter (~1 km at Bengaluru latitudes).
COORD_JITTER_STD = 0.01


def generate_timestamps(n: int, year: int, rng: np.random.Generator) -> pd.Series:
    """Return n uniformly random timestamps across the given calendar year."""
    start = datetime(year, 1, 1)
    end = datetime(year, 12, 31, 23, 59, 59)
    span_seconds = int((end - start).total_seconds())

    offsets = rng.integers(0, span_seconds + 1, size=n)
    timestamps = [start + timedelta(seconds=int(offset)) for offset in offsets]
    return pd.Series(timestamps, name="timestamp")


def assign_police_stations(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Randomly assign each incident to one of the configured police stations."""
    station_indices = rng.integers(0, len(POLICE_STATIONS), size=n)
    records = [POLICE_STATIONS[i] for i in station_indices]

    return pd.DataFrame(
        {
            "police_station": [r["name"] for r in records],
            "base_latitude": [r["latitude"] for r in records],
            "base_longitude": [r["longitude"] for r in records],
        }
    )


def jitter_coordinates(
    base_lat: np.ndarray, base_lon: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """
    Add Gaussian noise to base coordinates so incidents appear near, not on,
    the police station centroid.
    """
    latitude = base_lat + rng.normal(0, COORD_JITTER_STD, size=len(base_lat))
    longitude = base_lon + rng.normal(0, COORD_JITTER_STD, size=len(base_lon))
    return latitude, longitude


def assign_crime_types(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample crime types according to configured probability weights."""
    return rng.choice(CRIME_TYPES, size=n, p=CRIME_PROBABILITIES)


def generate_synthetic_crime_data(
    n: int = NUM_INCIDENTS, year: int = YEAR, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Build the full synthetic incident DataFrame."""
    rng = np.random.default_rng(seed)

    stations = assign_police_stations(n, rng)
    latitude, longitude = jitter_coordinates(
        stations["base_latitude"].to_numpy(),
        stations["base_longitude"].to_numpy(),
        rng,
    )

    df = pd.DataFrame(
        {
            "incident_id": np.arange(1, n + 1),
            "timestamp": generate_timestamps(n, year, rng),
            "police_station": stations["police_station"],
            "latitude": np.round(latitude, 6),
            "longitude": np.round(longitude, 6),
            "crime_type": assign_crime_types(n, rng),
        }
    )

    return df


def main() -> None:
    """Generate synthetic data and persist it to CSV."""
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    df = generate_synthetic_crime_data()
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Generated {len(df):,} synthetic incidents for Bengaluru ({YEAR}).")
    print(f"Saved to: {OUTPUT_PATH}")
    print("\nCrime type distribution:")
    print(df["crime_type"].value_counts(normalize=True).mul(100).round(1).astype(str) + "%")
    print("\nPolice station distribution:")
    print(df["police_station"].value_counts())
    print("\nSample rows:")
    print(df.head())


if __name__ == "__main__":
    main()
