"""Train XGBoost Regressor on Chicago Data to output 0-100 Risk Score."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from ml.config import (
    ARTIFACTS_PATH,
    FEATURE_COLUMNS,
    MODELS_DIR,
    RANDOM_STATE,
)
from ml.preprocessing import (
    apply_artifacts,
    build_feature_matrix,
    fit_preprocessing_artifacts,
    preprocess_chicago,
)
from ml.spatial import compute_temporal_relative_density, assign_risk_level

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

XGBOOST_REGRESSOR_PATH = MODELS_DIR / "xgboost_regressor.joblib"


def train_regressor():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Preprocessing Chicago training data...")
    chicago_df = preprocess_chicago(compute_density=False)
    chicago_df["historical_crime_density_7d"] = compute_temporal_relative_density(chicago_df, direction="past", window_days=7)
    chicago_df["historical_crime_density_14d"] = compute_temporal_relative_density(chicago_df, direction="past", window_days=14)
    chicago_df["historical_crime_density"] = compute_temporal_relative_density(chicago_df, direction="past")
    chicago_df["future_crime_density"] = compute_temporal_relative_density(chicago_df, direction="future")

    # A full forward window is required to construct an observed outcome.
    chicago_df = chicago_df[
        chicago_df["timestamp"] <= chicago_df["timestamp"].max() - pd.Timedelta(days=30)
    ].copy()

    logger.info("Fitting artifacts...")
    artifacts = fit_preprocessing_artifacts(chicago_df)
    chicago_df = apply_artifacts(chicago_df, artifacts)

    # Compute a 0-100 risk score based on percentile rank of future_crime_density
    logger.info("Computing 0-100 Risk Score targets based on future density percentiles...")
    # Using rank to distribute scores uniformly between 0 and 100
    ranks = chicago_df["future_crime_density"].rank(pct=True)
    chicago_df["historical_risk_level"] = assign_risk_level(chicago_df["historical_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
    chicago_df["risk_score"] = ranks * 100.0

    X_train = build_feature_matrix(chicago_df, FEATURE_COLUMNS)
    y_train = chicago_df["risk_score"].to_numpy()

    logger.info("Training XGBRegressor on Chicago data...")
    xgb_model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.5,
        random_state=RANDOM_STATE,
        objective="reg:squarederror",
        n_jobs=-1,
    )
    xgb_model.fit(X_train, y_train)

    logger.info("Saving models...")
    joblib.dump(xgb_model, XGBOOST_REGRESSOR_PATH)
    joblib.dump(artifacts, ARTIFACTS_PATH)
    logger.info(f"Saved regressor to {XGBOOST_REGRESSOR_PATH}")


if __name__ == "__main__":
    train_regressor()
