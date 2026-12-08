import json
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib

from ml.config import PROJECT_ROOT, FEATURE_COLUMNS, TARGET_COLUMN, RANDOM_STATE
from ml.preprocessing import preprocess_chicago, apply_artifacts, build_feature_matrix, fit_preprocessing_artifacts
from ml.spatial import compute_temporal_relative_density, assign_risk_level

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def main():
    logger.info("Running Predictive Baseline Evaluation...")
    
    chicago_df = preprocess_chicago(compute_density=False)
    chicago_df["historical_crime_density_7d"] = compute_temporal_relative_density(chicago_df, direction="past", window_days=7)
    chicago_df["historical_crime_density_14d"] = compute_temporal_relative_density(chicago_df, direction="past", window_days=14)
    chicago_df["historical_crime_density"] = compute_temporal_relative_density(chicago_df, direction="past")
    chicago_df["future_crime_density"] = compute_temporal_relative_density(chicago_df, direction="future")
    chicago_df = chicago_df[chicago_df["timestamp"] <= chicago_df["timestamp"].max() - pd.Timedelta(days=30)].copy()
    
    artifacts = fit_preprocessing_artifacts(chicago_df)
    chicago_df = apply_artifacts(chicago_df, artifacts)
    chicago_df["historical_risk_level"] = assign_risk_level(chicago_df["historical_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
    chicago_df[TARGET_COLUMN] = assign_risk_level(chicago_df["future_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
    
    chicago_df = chicago_df.sort_values("timestamp").reset_index(drop=True)
    X = build_feature_matrix(chicago_df, FEATURE_COLUMNS)
    y = chicago_df[TARGET_COLUMN].to_numpy()
    y_baseline = chicago_df["historical_risk_level"].to_numpy()
    
    tscv = TimeSeriesSplit(n_splits=5)
    
    results = {"XGBoost": [], "Random_Forest": [], "Historical_Persistence_Baseline": []}
    
    for i, (train_index, test_index) in enumerate(tscv.split(X)):
        logger.info(f"Evaluating Fold {i+1}...")
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        y_base_test = y_baseline[test_index]
        
        # Train Models
        xgb_model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.08, random_state=RANDOM_STATE, n_jobs=-1)
        xgb_model.fit(X_train, y_train)
        y_pred_xgb = xgb_model.predict(X_test)
        
        rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        y_pred_rf = rf_model.predict(X_test)
        
        # Evaluate Baseline (Persistence)
        results["Historical_Persistence_Baseline"].append({
            "fold": i+1,
            "accuracy": float(accuracy_score(y_test, y_base_test)),
            "precision": float(precision_score(y_test, y_base_test, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_test, y_base_test, average="weighted", zero_division=0)),
            "f1": float(f1_score(y_test, y_base_test, average="weighted", zero_division=0)),
            "roc_auc": None # Undefined for hard baseline
        })
        
        # Evaluate XGB
        y_prob_xgb = xgb_model.predict_proba(X_test)
        # Check valid classes in y_test for ROC
        classes_present = np.unique(y_test)
        if len(classes_present) == y_prob_xgb.shape[1]:
            xgb_auc = float(roc_auc_score(y_test, y_prob_xgb, multi_class="ovr", average="weighted"))
        else:
            xgb_auc = None
            
        results["XGBoost"].append({
            "fold": i+1,
            "accuracy": float(accuracy_score(y_test, y_pred_xgb)),
            "precision": float(precision_score(y_test, y_pred_xgb, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_test, y_pred_xgb, average="weighted", zero_division=0)),
            "f1": float(f1_score(y_test, y_pred_xgb, average="weighted", zero_division=0)),
            "roc_auc": xgb_auc
        })
        
        # Evaluate RF
        y_prob_rf = rf_model.predict_proba(X_test)
        if len(classes_present) == y_prob_rf.shape[1]:
            rf_auc = float(roc_auc_score(y_test, y_prob_rf, multi_class="ovr", average="weighted"))
        else:
            rf_auc = None
            
        results["Random_Forest"].append({
            "fold": i+1,
            "accuracy": float(accuracy_score(y_test, y_pred_rf)),
            "precision": float(precision_score(y_test, y_pred_rf, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_test, y_pred_rf, average="weighted", zero_division=0)),
            "f1": float(f1_score(y_test, y_pred_rf, average="weighted", zero_division=0)),
            "roc_auc": rf_auc
        })
        
    # Compute Aggregates
    final_report = {}
    for model, folds in results.items():
        final_report[model] = {
            "mean_accuracy": float(np.mean([f["accuracy"] for f in folds])),
            "std_accuracy": float(np.std([f["accuracy"] for f in folds])),
            "mean_precision": float(np.mean([f["precision"] for f in folds])),
            "std_precision": float(np.std([f["precision"] for f in folds])),
            "mean_recall": float(np.mean([f["recall"] for f in folds])),
            "std_recall": float(np.std([f["recall"] for f in folds])),
            "mean_f1": float(np.mean([f["f1"] for f in folds])),
            "std_f1": float(np.std([f["f1"] for f in folds])),
            "mean_roc_auc": float(np.mean([f["roc_auc"] for f in folds if f["roc_auc"] is not None])) if any(f["roc_auc"] for f in folds) else None,
            "folds": folds
        }
        
    with open(PROJECT_ROOT / "reports" / "historical_baseline_comparison.json", "w") as f:
        json.dump(final_report, f, indent=2)
        
    logger.info("Baseline Evaluation Complete.")

if __name__ == "__main__":
    main()
