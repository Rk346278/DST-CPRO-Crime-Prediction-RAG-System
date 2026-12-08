"""Model training, evaluation, and Phase 1 orchestration."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier

from ml.config import (
    ARTIFACTS_PATH,
    BANGALORE_HOTSPOTS_PATH,
    CHICAGO_HOTSPOTS_PATH,
    EVALUATION_REPORT_PATH,
    FEATURE_COLUMNS,
    HOTSPOTS_DIR,
    MODELS_DIR,
    RANDOM_FOREST_MODEL_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    XGBOOST_MODEL_PATH,
)
from ml.dataset_inspection import generate_dataset_report, print_dataset_report
from ml.preprocessing import (
    PreprocessingArtifacts,
    apply_artifacts,
    build_feature_matrix,
    fit_preprocessing_artifacts,
    preprocess_bangalore,
    preprocess_chicago,
)
from ml.spatial import assign_risk_level, compute_temporal_relative_density, detect_hotspots_dbscan

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

CROSS_CITY_DISCLAIMER = (
    "The model is trained using historical Chicago crime data and evaluated on "
    "a synthetic Bangalore dataset. This represents a cross-city domain-transfer "
    "experiment."
)


def _document_risk_levels(thresholds: np.ndarray) -> dict:
    q25, q50, q75 = thresholds
    return {
        "method": "Quantile-based classification on 30-day forward relative crime density",
        "quantiles_source": "Chicago training data ONLY",
        "outcome_definition": (
            "For each incident, the target is the share of all city incidents in "
            "the following 30 days that occur within 0.5 km. The model input is a "
            "separate trailing 30-day share, preventing target leakage."
        ),
        "levels": {
            "LOW (0)": f"density <= {q25:.4f} (≤ 25th percentile)",
            "MEDIUM (1)": f"{q25:.4f} < density <= {q50:.4f} (25th–50th percentile)",
            "HIGH (2)": f"{q50:.4f} < density <= {q75:.4f} (50th–75th percentile)",
            "CRITICAL (3)": f"density > {q75:.4f} (> 75th percentile)",
        },
        "thresholds": {"q25": float(q25), "q50": float(q50), "q75": float(q75)},
    }


def _evaluate_model(name: str, model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    y_pred = model.predict(X_test)
    y_test_i = y_test.astype(int)
    y_pred_i = y_pred.astype(int)

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test_i, y_pred_i)),
        "precision_weighted": float(precision_score(y_test_i, y_pred_i, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test_i, y_pred_i, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test_i, y_pred_i, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_test_i, y_pred_i, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test_i, y_pred_i, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test_i, y_pred_i, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test_i, y_pred_i).tolist(),
        "classification_report": classification_report(y_test_i, y_pred_i, zero_division=0),
    }
    return metrics


def _print_metrics(metrics: dict) -> None:
    print(f"\n  Model          : {metrics['model']}")
    print(f"  Accuracy       : {metrics['accuracy']:.4f}")
    print(f"  Precision (wtd): {metrics['precision_weighted']:.4f}")
    print(f"  Recall (wtd)   : {metrics['recall_weighted']:.4f}")
    print(f"  F1 (weighted)  : {metrics['f1_weighted']:.4f}")
    print(f"  F1 (macro)     : {metrics['f1_macro']:.4f}")
    print(f"  Confusion Matrix:")
    for row in metrics["confusion_matrix"]:
        print(f"    {row}")


def run_phase1() -> dict:
    """Execute Phase 1 Steps 1–11: inspect, preprocess, train, evaluate."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)
    Path(EVALUATION_REPORT_PATH).parent.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Dataset inspection ---
    logger.info("Step 1: Inspecting datasets...")
    dataset_report = generate_dataset_report()
    print_dataset_report(dataset_report)

    # --- Steps 2–3: Preprocess Chicago (training source) ---
    logger.info("Steps 2–3: Preprocessing Chicago training data...")
    chicago_df = preprocess_chicago(compute_density=False)
    chicago_df["historical_crime_density_7d"] = compute_temporal_relative_density(chicago_df, direction="past", window_days=7)
    chicago_df["historical_crime_density_14d"] = compute_temporal_relative_density(chicago_df, direction="past", window_days=14)
    chicago_df["historical_crime_density"] = compute_temporal_relative_density(chicago_df, direction="past")
    chicago_df["future_crime_density"] = compute_temporal_relative_density(chicago_df, direction="future")
    # A full forward window is required to construct an observed outcome.
    chicago_df = chicago_df[ chicago_df["timestamp"] <= chicago_df["timestamp"].max() - pd.Timedelta(days=30) ].copy()
    logger.info("  Chicago records after preprocessing: %s", f"{len(chicago_df):,}")

    artifacts = fit_preprocessing_artifacts(chicago_df)
    chicago_df = apply_artifacts(chicago_df, artifacts)
    chicago_df["historical_risk_level"] = assign_risk_level(chicago_df["historical_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
    chicago_df[TARGET_COLUMN] = assign_risk_level(
        chicago_df["future_crime_density"].to_numpy(),
        artifacts.risk_quantile_thresholds,
    )

    risk_doc = _document_risk_levels(artifacts.risk_quantile_thresholds)
    logger.info("Step 5: Chicago future-density risk thresholds: %s", risk_doc["thresholds"])

    # --- Step 4: DBSCAN hotspots — Chicago ---
    logger.info("Step 4: Running DBSCAN on Chicago...")
    chicago_hotspots = detect_hotspots_dbscan(
        chicago_df,
        city="chicago",
        density_thresholds=artifacts.hotspot_risk_quantile_thresholds,
    )
    chicago_hotspots.to_csv(CHICAGO_HOTSPOTS_PATH, index=False)
    logger.info("  Chicago hotspots detected: %s", len(chicago_hotspots))

    # --- Steps 6–7: Train models on Chicago ONLY ---
    logger.info("Steps 6–7: Training XGBoost and Random Forest on Chicago...")
    X_train = build_feature_matrix(chicago_df, FEATURE_COLUMNS)
    y_train = chicago_df[TARGET_COLUMN].to_numpy()

    class_counts = np.bincount(y_train.astype(int), minlength=4)
    logger.info("  Chicago risk_level distribution: %s", class_counts.tolist())

    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.5,
        random_state=RANDOM_STATE,
        objective="multi:softmax",
        num_class=4,
        eval_metric="mlogloss",
        n_jobs=-1,
    )
    xgb_model.fit(X_train, y_train)
    joblib.dump(xgb_model, XGBOOST_MODEL_PATH)
    logger.info("  XGBoost saved → %s", XGBOOST_MODEL_PATH)

    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    rf_model.fit(X_train, y_train)
    joblib.dump(rf_model, RANDOM_FOREST_MODEL_PATH)
    logger.info("  Random Forest saved → %s", RANDOM_FOREST_MODEL_PATH)

    joblib.dump(artifacts, ARTIFACTS_PATH)
    logger.info("  Preprocessing artifacts saved → %s", ARTIFACTS_PATH)

    # --- Step 8: Preprocess Bangalore & evaluate (NO retraining) ---
    logger.info("Step 8: Preprocessing Bangalore test data (NO training)...")
    bangalore_df = preprocess_bangalore(compute_density=False)
    bangalore_df["historical_crime_density_7d"] = compute_temporal_relative_density(bangalore_df, direction="past", window_days=7)
    bangalore_df["historical_crime_density_14d"] = compute_temporal_relative_density(bangalore_df, direction="past", window_days=14)
    bangalore_df["historical_crime_density_7d"] = compute_temporal_relative_density(bangalore_df, direction="past", window_days=7)
    bangalore_df["historical_crime_density_14d"] = compute_temporal_relative_density(bangalore_df, direction="past", window_days=14)
    bangalore_df["historical_crime_density"] = compute_temporal_relative_density(bangalore_df, direction="past")
    bangalore_df["future_crime_density"] = compute_temporal_relative_density(bangalore_df, direction="future")
    bangalore_df = bangalore_df[ bangalore_df["timestamp"] <= bangalore_df["timestamp"].max() - pd.Timedelta(days=30) ].copy()
    bangalore_df = apply_artifacts(bangalore_df, artifacts)
    bangalore_df["historical_risk_level"] = assign_risk_level(bangalore_df["historical_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
    bangalore_df[TARGET_COLUMN] = assign_risk_level(
        bangalore_df["future_crime_density"].to_numpy(),
        artifacts.risk_quantile_thresholds,
    )
    logger.info("  Bangalore records: %s", f"{len(bangalore_df):,}")

    bangalore_hotspots = detect_hotspots_dbscan(
        bangalore_df,
        city="bangalore",
        density_thresholds=artifacts.hotspot_risk_quantile_thresholds,
    )
    bangalore_hotspots.to_csv(BANGALORE_HOTSPOTS_PATH, index=False)
    logger.info("  Bangalore hotspots detected: %s", len(bangalore_hotspots))

    X_test = build_feature_matrix(bangalore_df, FEATURE_COLUMNS)
    y_test = bangalore_df[TARGET_COLUMN].to_numpy()

    test_class_counts = np.bincount(y_test.astype(int), minlength=4)
    logger.info("  Bangalore risk_level distribution (Chicago thresholds): %s", test_class_counts.tolist())

    xgb_metrics = _evaluate_model("XGBoost", xgb_model, X_test, y_test)
    rf_metrics = _evaluate_model("Random Forest", rf_model, X_test, y_test)

    density_transfer_diagnostics = {
        "feature_definition": "Trailing 30-day relative density within 0.5 km",
        "outcome_definition": "Following 30-day relative density within 0.5 km",
        "normalization": "Neighbour count divided by all city incidents in the same 30-day reference window",
        "chicago_training": {
            "historical_density_quantiles": np.quantile(
                chicago_df["historical_crime_density"], [0, 0.25, 0.5, 0.75, 1]
            ).tolist(),
            "future_density_quantiles": np.quantile(
                chicago_df["future_crime_density"], [0, 0.25, 0.5, 0.75, 1]
            ).tolist(),
            "risk_level_counts": class_counts.tolist(),
        },
        "bangalore_testing": {
            "historical_density_quantiles": np.quantile(
                bangalore_df["historical_crime_density"], [0, 0.25, 0.5, 0.75, 1]
            ).tolist(),
            "future_density_quantiles": np.quantile(
                bangalore_df["future_crime_density"], [0, 0.25, 0.5, 0.75, 1]
            ).tolist(),
            "risk_level_counts": test_class_counts.tolist(),
        },
    }

    # --- Steps 9–11: Report ---
    print(f"\n{'=' * 72}")
    print("  CROSS-CITY EVALUATION (Train: Chicago → Test: Bangalore)")
    print(f"{'=' * 72}")
    print(f"\n  {CROSS_CITY_DISCLAIMER}\n")
    _print_metrics(xgb_metrics)
    _print_metrics(rf_metrics)

    evaluation_report = {
        "cross_city_disclaimer": CROSS_CITY_DISCLAIMER,
        "training_dataset": "Chicago Crime (Crimes_-_2025_20260805.csv)",
        "testing_dataset": "Bangalore Synthetic (data/synthetic_bengaluru_crime.csv)",
        "training_samples": int(len(chicago_df)),
        "testing_samples": int(len(bangalore_df)),
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "risk_level_definition": risk_doc,
        "density_transfer_diagnostics": density_transfer_diagnostics,
        "real_time_inference": (
            "Real-time prediction loads the pre-trained model and preprocessing "
            "artifacts. When the user changes inputs (hour, day, crime type), the "
            "backend computes location-agnostic features and returns a prediction "
            "without retraining."
        ),
        "models_saved": {
            "xgboost": str(XGBOOST_MODEL_PATH),
            "random_forest": str(RANDOM_FOREST_MODEL_PATH),
            "artifacts": str(ARTIFACTS_PATH),
        },
        "hotspots_saved": {
            "chicago": str(CHICAGO_HOTSPOTS_PATH),
            "bangalore": str(BANGALORE_HOTSPOTS_PATH),
        },
        "xgboost_metrics": {k: v for k, v in xgb_metrics.items() if k != "classification_report"},
        "random_forest_metrics": {k: v for k, v in rf_metrics.items() if k != "classification_report"},
        "xgboost_classification_report": xgb_metrics["classification_report"],
        "random_forest_classification_report": rf_metrics["classification_report"],
    }

    with open(EVALUATION_REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(evaluation_report, fh, indent=2)

    print(f"\n{'=' * 72}")
    print("  PHASE 1 COMPLETE — Models and reports saved")
    print(f"{'=' * 72}")
    print(f"  models/xgboost_model.joblib")
    print(f"  models/random_forest_model.joblib")
    print(f"  models/preprocessing_artifacts.joblib")
    print(f"  data/hotspots/chicago_hotspots.csv  ({len(chicago_hotspots)} clusters)")
    print(f"  data/hotspots/bangalore_hotspots.csv ({len(bangalore_hotspots)} clusters)")
    print(f"  reports/dataset_report.json")
    print(f"  reports/cross_city_evaluation.json")
    print(f"\n  Waiting for Phase 2 prompt: 'Proceed to Phase 2'")

    return evaluation_report


if __name__ == "__main__":
    run_phase1()
