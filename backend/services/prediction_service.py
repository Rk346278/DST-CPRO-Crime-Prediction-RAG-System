"""Fast inference service backed by pre-trained Phase 1 artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from backend.schemas.prediction import PredictionRequest
from ml.config import (
    ARTIFACTS_PATH,
    BANGALORE_DATA_PATH,
    FEATURE_COLUMNS,
    MODELS_DIR,
    XGBOOST_MODEL_PATH,
)
from ml.preprocessing import apply_artifacts, preprocess_bangalore
from ml.spatial import compute_temporal_relative_density, assign_risk_level

DAY_TO_INDEX = {
    "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
    "Friday": 4, "Saturday": 5, "Sunday": 6,
}
BANGALORE_TO_CHICAGO = {
    "THEFT": "THEFT", "BURGLARY": "BURGLARY", "ASSAULT": "ASSAULT",
    "ROBBERY": "ROBBERY", "VEHICLE THEFT": "MOTOR VEHICLE THEFT",
    "FRAUD": "DECEPTIVE PRACTICE",
}

@dataclass
class PredictionService:
    """Loads files once and computes per-request inference without retraining."""

    model: object
    artifacts: object
    area_profiles: pd.DataFrame
    crime_types: list[str]

    @classmethod
    def create(cls) -> "PredictionService":
        artifacts = joblib.load(ARTIFACTS_PATH)
        
        # Load the updated classifier
        model = joblib.load(XGBOOST_MODEL_PATH)

        # Precompute densities for fallback areas
        bangalore = preprocess_bangalore(compute_density=False)
        bangalore["historical_crime_density"] = compute_temporal_relative_density(bangalore, direction="past")
        bangalore["historical_crime_density_7d"] = compute_temporal_relative_density(bangalore, direction="past", window_days=7)
        bangalore["historical_crime_density_14d"] = compute_temporal_relative_density(bangalore, direction="past", window_days=14)
        
        bangalore = apply_artifacts(bangalore, artifacts)
        bangalore["historical_risk_level"] = assign_risk_level(bangalore["historical_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
        
        raw = pd.read_csv(BANGALORE_DATA_PATH)
        bangalore["police_station"] = raw.loc[bangalore.index, "police_station"].values
        bangalore["display_crime_type"] = raw.loc[bangalore.index, "crime_type"].values

        area_profiles = (
            bangalore.groupby(["police_station", "day_of_week", "month"], as_index=False)
            .agg(
                historical_crime_density=("historical_crime_density", "median"),
                historical_crime_density_7d=("historical_crime_density_7d", "median"),
                historical_crime_density_14d=("historical_crime_density_14d", "median"),
                historical_risk_level=("historical_risk_level", "median"),
                latitude=("latitude", "mean"),
                longitude=("longitude", "mean"),
                crime_count=("record_id", "count"),
            )
        )
        
        area_fallback = (
            bangalore.groupby("police_station", as_index=False)
            .agg(
                historical_crime_density=("historical_crime_density", "median"),
                historical_crime_density_7d=("historical_crime_density_7d", "median"),
                historical_crime_density_14d=("historical_crime_density_14d", "median"),
                historical_risk_level=("historical_risk_level", "median"),
                latitude=("latitude", "mean"),
                longitude=("longitude", "mean"),
                crime_count=("record_id", "count"),
            )
        )
        area_profiles.attrs["fallback"] = area_fallback
        crime_types = sorted(raw["crime_type"].dropna().unique().tolist())
        return cls(model=model, artifacts=artifacts, area_profiles=area_profiles, crime_types=crime_types)

    def _crime_type_code(self, submitted_type: str) -> int:
        canonical = BANGALORE_TO_CHICAGO.get(submitted_type.strip().upper(), "OTHER OFFENSE")
        known = set(self.artifacts.crime_type_encoder.classes_)
        if canonical not in known:
            canonical = "OTHER OFFENSE" if "OTHER OFFENSE" in known else self.artifacts.crime_type_encoder.classes_[0]
        return int(self.artifacts.crime_type_encoder.transform([canonical])[0])

    def predict(self, request: PredictionRequest) -> dict:
        started = perf_counter()
        day_index = DAY_TO_INDEX[request.day_of_week]
        rows = self.area_profiles[
            (self.area_profiles["day_of_week"] == day_index)
            & (self.area_profiles["month"] == request.month)
        ].copy()
        
        if rows.empty:
            rows = self.area_profiles.attrs["fallback"].copy()
        rows = rows.reset_index(drop=True)

        crime_code = self._crime_type_code(request.crime_type)
        rows["hour_sin"] = np.sin(2 * np.pi * request.hour / 24)
        rows["hour_cos"] = np.cos(2 * np.pi * request.hour / 24)
        rows["day_of_week"] = day_index
        rows["month"] = request.month
        rows["is_weekend"] = int(day_index >= 5)
        rows["crime_type_encoded"] = crime_code

        matrix = rows[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        
        # Classifier handling
        probabilities = self.model.predict_proba(matrix)
        predicted_codes = probabilities.argmax(axis=1).astype(int)
        
        # Approximate a continuous 0-100 score from probabilities across the 4 classes
        expected_scores = probabilities @ np.arange(probabilities.shape[1])
        expected_scores = (expected_scores / 3.0) * 100.0 # scale to 0-100
            
        rows["risk_level_code"] = predicted_codes
        rows["risk_score"] = expected_scores
        rows["confidence"] = probabilities.max(axis=1)
        
        rows = rows.sort_values(["risk_score"], ascending=False).head(5)

        areas = []
        for rank, (_, row) in enumerate(rows.iterrows(), start=1):
            code = int(row["risk_level_code"])
            score = float(row["risk_score"])
            
            if score > 70:
                risk_level_str = "CRITICAL" if score > 85 else "HIGH"
            elif score >= 40:
                risk_level_str = "MEDIUM"
            else:
                risk_level_str = "LOW"
                
            areas.append({
                "rank": rank,
                "area": str(row["police_station"]),
                "risk_level": risk_level_str,
                "risk_level_code": code,
                "risk_score": round(score, 1),
                "confidence": round(float(row["confidence"]), 4),
                "likely_crime": request.crime_type,
                "latitude": round(float(row["latitude"]), 6),
                "longitude": round(float(row["longitude"]), 6),
                "crime_count": int(row["crime_count"]),
            })

        overall_code = max((item["risk_level_code"] for item in areas), default=0)
        overall_score = max((item["risk_score"] for item in areas), default=0.0)
        
        if overall_score > 70:
            overall_risk = "CRITICAL" if overall_score > 85 else "HIGH"
        elif overall_score >= 40:
            overall_risk = "MEDIUM"
        else:
            overall_risk = "LOW"
            
        return {
            "overall_risk": overall_risk,
            "overall_risk_code": overall_code,
            "selected_conditions": request.model_dump(),
            "top_risky_areas": areas,
            "model": "XGBoost Classifier (Chicago-trained)",
            "inference_time_ms": round((perf_counter() - started) * 1000, 2),
            "inference_note": "Real-time 0-100 risk score inference based on cross-city spatial features.",
        }

    def predict_for_location(
        self,
        location_name: str,
        crime_type: Optional[str] = None,
        day_of_week: Optional[str] = None,
        hour: Optional[int] = None,
        month: Optional[int] = None,
    ) -> dict:
        """Infer or retrieve the ML predicted risk score for a specific locality using the XGBoost model."""
        clean_day = "Friday"
        if day_of_week:
            clean_day_title = day_of_week.strip().capitalize()
            if clean_day_title in DAY_TO_INDEX:
                clean_day = clean_day_title

        clean_hour = hour if (hour is not None and 0 <= hour <= 23) else 20
        clean_month = month if (month is not None and 1 <= month <= 12) else 6
        clean_crime = crime_type.strip() if crime_type else "THEFT"

        day_index = DAY_TO_INDEX[clean_day]
        rows = self.area_profiles[
            (self.area_profiles["day_of_week"] == day_index)
            & (self.area_profiles["month"] == clean_month)
        ].copy()

        if rows.empty:
            rows = self.area_profiles.attrs["fallback"].copy()
        rows = rows.reset_index(drop=True)

        crime_code = self._crime_type_code(clean_crime)
        rows["hour_sin"] = np.sin(2 * np.pi * clean_hour / 24)
        rows["hour_cos"] = np.cos(2 * np.pi * clean_hour / 24)
        rows["day_of_week"] = day_index
        rows["month"] = clean_month
        rows["is_weekend"] = int(day_index >= 5)
        rows["crime_type_encoded"] = crime_code

        matrix = rows[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        probabilities = self.model.predict_proba(matrix)
        predicted_codes = probabilities.argmax(axis=1).astype(int)
        expected_scores = (probabilities @ np.arange(probabilities.shape[1]) / 3.0) * 100.0

        rows["risk_level_code"] = predicted_codes
        rows["risk_score"] = expected_scores
        rows["confidence"] = probabilities.max(axis=1)

        # Match location_name against police_station
        target = location_name.strip().lower()
        matched = rows[rows["police_station"].str.lower() == target]
        if matched.empty:
            matched = rows[rows["police_station"].str.lower().str.contains(target, regex=False)]

        if not matched.empty:
            row = matched.iloc[0]
            score = float(row["risk_score"])
            code = int(row["risk_level_code"])
            conf = float(row["confidence"])
            lat = float(row["latitude"])
            lon = float(row["longitude"])
            station = str(row["police_station"])
            crime_count = int(row["crime_count"])
            hist_density_7d = float(row["historical_crime_density_7d"])
            hist_density_14d = float(row["historical_crime_density_14d"])
            hist_density_30d = float(row["historical_crime_density"])
            matched_idx = matched.index[0]
            row_pos = rows.index.get_loc(matched_idx)
            probs = probabilities[row_pos]
        else:
            score = float(rows["risk_score"].median())
            code = int(round(rows["risk_level_code"].median()))
            conf = float(rows["confidence"].median())
            lat = float(rows["latitude"].mean())
            lon = float(rows["longitude"].mean())
            station = location_name
            crime_count = int(rows["crime_count"].median())
            hist_density_7d = float(rows["historical_crime_density_7d"].median())
            hist_density_14d = float(rows["historical_crime_density_14d"].median())
            hist_density_30d = float(rows["historical_crime_density"].median())
            probs = probabilities.mean(axis=0)

        if score > 70:
            risk_level_str = "CRITICAL" if score > 85 else "HIGH"
        elif score >= 40:
            risk_level_str = "MEDIUM"
        else:
            risk_level_str = "LOW"

        tier_labels = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        class_probabilities = {
            tier_labels[i]: round(float(probs[i]), 4)
            for i in range(min(len(tier_labels), len(probs)))
        }

        return {
            "location_name": station,
            "risk_score": round(score, 1),
            "risk_level": risk_level_str,
            "risk_level_code": code,
            "confidence": round(conf, 4),
            "class_probabilities": class_probabilities,
            "crime_count": crime_count,
            "historical_density_7d": round(hist_density_7d, 5),
            "historical_density_14d": round(hist_density_14d, 5),
            "historical_density_30d": round(hist_density_30d, 5),
            "latitude": round(lat, 6),
            "longitude": round(lon, 6),
            "crime_type": clean_crime,
            "day_of_week": clean_day,
            "hour": clean_hour,
            "month": clean_month,
            "model": "XGBoost Classifier (Chicago-trained)",
        }

    def get_location_ml_context(
        self,
        location_name: str,
        crime_type: Optional[str] = None,
        day_of_week: Optional[str] = None,
        hour: Optional[int] = None,
        month: Optional[int] = None,
    ) -> dict:
        """Return full ML prediction details plus comparative scores across all monitored crime types."""
        primary = self.predict_for_location(
            location_name=location_name,
            crime_type=crime_type,
            day_of_week=day_of_week,
            hour=hour,
            month=month,
        )

        # Evaluate all available crime types for the same locality and temporal window
        comparisons = []
        for ctype in self.crime_types:
            pred = self.predict_for_location(
                location_name=location_name,
                crime_type=ctype,
                day_of_week=day_of_week,
                hour=hour,
                month=month,
            )
            comparisons.append({
                "crime_type": ctype,
                "risk_score": pred["risk_score"],
                "risk_level": pred["risk_level"],
                "confidence": pred["confidence"],
            })

        comparisons.sort(key=lambda x: x["risk_score"], reverse=True)
        primary["crime_type_comparison"] = comparisons
        primary["highest_predicted_crime"] = comparisons[0]["crime_type"] if comparisons else primary["crime_type"]
        return primary
