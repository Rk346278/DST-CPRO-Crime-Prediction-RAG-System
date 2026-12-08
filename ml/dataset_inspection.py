"""Dataset discovery and inspection report generation."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from ml.config import (
    BANGALORE_DATA_PATH,
    CHICAGO_DATA_PATH,
    DATASET_REPORT_PATH,
    REPORTS_DIR,
)


def _inspect_dataframe(
    name: str,
    path: str,
    date_col: str,
    lat_col: str,
    lon_col: str,
    crime_col: str,
) -> dict[str, Any]:
    """Load a CSV and return structured inspection metadata."""
    df = pd.read_csv(path, low_memory=False)
    dates = pd.to_datetime(df[date_col], errors="coerce")

    valid_coords = (
        df[lat_col].notna()
        & df[lon_col].notna()
        & (df[lat_col] != 0)
        & (df[lon_col] != 0)
    )

    missing = {
        col: int(df[col].isna().sum())
        for col in df.columns
        if df[col].isna().any()
    }

    crime_counts = df[crime_col].value_counts().head(15).to_dict()

    return {
        "dataset_name": name,
        "filename": str(path),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": missing,
        "date_column": date_col,
        "date_range": {
            "min": str(dates.min()),
            "max": str(dates.max()),
            "invalid_dates": int(dates.isna().sum()),
        },
        "coordinates": {
            "latitude_column": lat_col,
            "longitude_column": lon_col,
            "valid_count": int(valid_coords.sum()),
            "latitude_range": [
                float(df.loc[valid_coords, lat_col].min()),
                float(df.loc[valid_coords, lat_col].max()),
            ],
            "longitude_range": [
                float(df.loc[valid_coords, lon_col].min()),
                float(df.loc[valid_coords, lon_col].max()),
            ],
        },
        "crime_column": crime_col,
        "crime_categories_count": int(df[crime_col].nunique()),
        "top_crime_categories": crime_counts,
        "available_features": list(df.columns),
    }


def determine_common_features(
    chicago_report: dict[str, Any],
    bangalore_report: dict[str, Any],
) -> dict[str, Any]:
    """Identify semantically aligned features across both datasets."""
    chicago_cols = set(chicago_report["columns"])
    bangalore_cols = set(bangalore_report["columns"])

    semantic_map = {
        "timestamp": ("Date", "timestamp"),
        "latitude": ("Latitude", "latitude"),
        "longitude": ("Longitude", "longitude"),
        "crime_type": ("Primary Type", "crime_type"),
    }

    aligned = {}
    for concept, (chi_col, ban_col) in semantic_map.items():
        aligned[concept] = {
            "chicago_column": chi_col if chi_col in chicago_cols else None,
            "bangalore_column": ban_col if ban_col in bangalore_cols else None,
        }

    return {
        "semantic_alignment": aligned,
        "model_ready_features": [
            "hour_sin",
            "hour_cos",
            "day_of_week",
            "month",
            "is_weekend",
            "crime_type_encoded",
            "historical_crime_density",
        ],
        "coordinates_for_clustering_only": ["latitude", "longitude"],
        "note": (
            "Raw latitude/longitude are retained for DBSCAN clustering and mapping "
            "but excluded from tree-model feature vectors."
        ),
    }


def generate_dataset_report() -> dict[str, Any]:
    """Inspect both datasets and write a JSON report."""
    chicago = _inspect_dataframe(
        name="Chicago Crime (SOURCE/TRAINING)",
        path=str(CHICAGO_DATA_PATH),
        date_col="Date",
        lat_col="Latitude",
        lon_col="Longitude",
        crime_col="Primary Type",
    )
    bangalore = _inspect_dataframe(
        name="Bangalore Synthetic (TARGET/TESTING)",
        path=str(BANGALORE_DATA_PATH),
        date_col="timestamp",
        lat_col="latitude",
        lon_col="longitude",
        crime_col="crime_type",
    )

    report = {
        "chicago": chicago,
        "bangalore": bangalore,
        "common_features": determine_common_features(chicago, bangalore),
        "ml_workflow": (
            "Chicago Crime Dataset → Preprocessing → Feature Engineering → "
            "Train ML Models (XGBoost/Random Forest) → Cross-city testing on "
            "Bangalore Synthetic Dataset"
        ),
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATASET_REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    return report


def print_dataset_report(report: dict[str, Any]) -> None:
    """Pretty-print the dataset inspection summary."""
    for key in ("chicago", "bangalore"):
        ds = report[key]
        print(f"\n{'=' * 72}")
        print(f"  {ds['dataset_name']}")
        print(f"{'=' * 72}")
        print(f"  File       : {ds['filename']}")
        print(f"  Rows       : {ds['rows']:,}")
        print(f"  Columns    : {len(ds['columns'])}")
        print(f"  Date range : {ds['date_range']['min']} → {ds['date_range']['max']}")
        coords = ds["coordinates"]
        print(
            f"  Coordinates: {coords['valid_count']:,} valid | "
            f"lat {coords['latitude_range']} | lon {coords['longitude_range']}"
        )
        print(f"  Crime types: {ds['crime_categories_count']} categories")
        if ds["missing_values"]:
            print(f"  Missing    : {ds['missing_values']}")
        else:
            print("  Missing    : none")

    print(f"\n{'=' * 72}")
    print("  Common / Model-Ready Features")
    print(f"{'=' * 72}")
    for feat in report["common_features"]["model_ready_features"]:
        print(f"  • {feat}")
    print(f"\n  Report saved → {DATASET_REPORT_PATH}")
