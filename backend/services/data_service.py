"""Read-only cached data providers for maps, analytics, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ml.config import BANGALORE_DATA_PATH, BANGALORE_HOTSPOTS_PATH, EVALUATION_REPORT_PATH


class DataService:
    def __init__(self) -> None:
        self.hotspots = pd.read_csv(BANGALORE_HOTSPOTS_PATH).fillna(0)
        self.incidents = pd.read_csv(BANGALORE_DATA_PATH)
        self.incidents["timestamp"] = pd.to_datetime(self.incidents["timestamp"])
        self.report = json.loads(Path(EVALUATION_REPORT_PATH).read_text(encoding="utf-8"))

    def hotspot_rows(self) -> list[dict]:
        return self.hotspots.to_dict(orient="records")

    def summary(self) -> dict:
        return {
            "city": "Bangalore",
            "synthetic_incidents": int(len(self.incidents)),
            "hotspots_detected": int(len(self.hotspots)),
            "areas": sorted(self.incidents["police_station"].unique().tolist()),
            "cross_city_disclaimer": self.report["cross_city_disclaimer"],
        }

    def analytics(self) -> dict:
        frame = self.incidents
        hour = frame.groupby(frame["timestamp"].dt.hour).size().reindex(range(24), fill_value=0)
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        day = frame.groupby(frame["timestamp"].dt.day_name()).size().reindex(day_order, fill_value=0)
        month = frame.groupby(frame["timestamp"].dt.month).size().reindex(range(1, 13), fill_value=0)
        types = frame["crime_type"].value_counts()
        risks = self.hotspots.groupby("risk_level").size()
        return {
            "crime_by_hour": [{"hour": int(i), "count": int(v)} for i, v in hour.items()],
            "crime_by_day": [{"day": str(i), "count": int(v)} for i, v in day.items()],
            "crime_by_month": [{"month": int(i), "count": int(v)} for i, v in month.items()],
            "top_crime_categories": [{"type": str(i), "count": int(v)} for i, v in types.items()],
            "risk_distribution": [{"level": str(i), "count": int(v)} for i, v in risks.items()],
        }

    def model_performance(self) -> dict:
        return {
            "training_dataset": self.report["training_dataset"],
            "testing_dataset": self.report["testing_dataset"],
            "cross_city_disclaimer": self.report["cross_city_disclaimer"],
            "xgboost": self.report["xgboost_metrics"],
            "random_forest": self.report["random_forest_metrics"],
            "limitation": (
                "The Bangalore synthetic dataset has a different class distribution from Chicago. "
                "Under unchanged Chicago-derived thresholds, the Bangalore test set contains no MEDIUM examples, lowering macro-F1."
            ),
        }
