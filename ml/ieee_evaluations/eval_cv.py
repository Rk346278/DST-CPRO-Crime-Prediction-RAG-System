import json
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

from ml.config import PROJECT_ROOT, FEATURE_COLUMNS, TARGET_COLUMN, RANDOM_STATE
from ml.preprocessing import apply_artifacts, build_feature_matrix, fit_preprocessing_artifacts, preprocess_chicago
from ml.spatial import compute_temporal_relative_density, assign_risk_level

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def main():
    logger.info("Running TimeSeries Cross Validation on Chicago Dataset")
    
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
    
    tscv = TimeSeriesSplit(n_splits=5)
    
    fold_metrics = []
    
    for i, (train_index, test_index) in enumerate(tscv.split(X)):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        xgb_model = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.08,
            random_state=RANDOM_STATE,
            objective="multi:softmax",
            num_class=4,
            n_jobs=-1,
        )
        xgb_model.fit(X_train, y_train)
        y_pred = xgb_model.predict(X_test)
        
        # 4-Class Metrics
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        
        # Binary Metrics (Hotspot [High/Crit = 2,3] vs Non-Hotspot [Low/Med = 0,1])
        y_test_bin = (y_test >= 2).astype(int)
        y_pred_bin = (y_pred >= 2).astype(int)
        bin_acc = accuracy_score(y_test_bin, y_pred_bin)
        bin_f1 = f1_score(y_test_bin, y_pred_bin, average="weighted")
        
        fold_metrics.append({
            "fold": i+1, 
            "4_class_accuracy": acc, 
            "4_class_f1_weighted": f1,
            "binary_accuracy": bin_acc,
            "binary_f1_weighted": bin_f1
        })
        logger.info(f"Fold {i+1} - 4-Class Acc: {acc:.4f}, Binary Acc: {bin_acc:.4f}")
        
    avg_acc = float(np.mean([m["4_class_accuracy"] for m in fold_metrics]))
    avg_bin_acc = float(np.mean([m["binary_accuracy"] for m in fold_metrics]))
    avg_bin_f1 = float(np.mean([m["binary_f1_weighted"] for m in fold_metrics]))
    
    results = {
        "dataset": "Chicago (Time-Series Split)",
        "folds": fold_metrics,
        "mean_4_class_accuracy": avg_acc,
        "mean_binary_accuracy": avg_bin_acc,
        "mean_binary_f1": avg_bin_f1
    }
    
    with open(PROJECT_ROOT / "reports" / "cv_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
