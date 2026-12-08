import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

from ml.config import PROJECT_ROOT, FEATURE_COLUMNS, TARGET_COLUMN, RANDOM_STATE
from ml.preprocessing import apply_artifacts, build_feature_matrix, fit_preprocessing_artifacts, preprocess_chicago
from ml.spatial import compute_temporal_relative_density, assign_risk_level

def main():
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
    
    y_true_all = []
    y_prob_rf_all = []
    y_prob_xgb_all = []
    
    for i, (train_index, test_index) in enumerate(tscv.split(X)):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        y_prob_rf_all.append(rf_model.predict_proba(X_test))
        
        xgb_model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.08, random_state=RANDOM_STATE, n_jobs=-1)
        xgb_model.fit(X_train, y_train)
        y_prob_xgb_all.append(xgb_model.predict_proba(X_test))
        
        y_true_all.append(y_test)
        
    y_true = np.concatenate(y_true_all)
    y_prob_rf = np.vstack(y_prob_rf_all)
    y_prob_xgb = np.vstack(y_prob_xgb_all)
    
    print("RF AUCs:")
    for cls_idx in range(4):
        y_true_binary = (y_true == cls_idx).astype(int)
        fpr, tpr, _ = roc_curve(y_true_binary, y_prob_rf[:, cls_idx])
        print(f"Class {cls_idx}: {auc(fpr, tpr):.6f}")
        
    print("\nXGB AUCs:")
    for cls_idx in range(4):
        y_true_binary = (y_true == cls_idx).astype(int)
        fpr, tpr, _ = roc_curve(y_true_binary, y_prob_xgb[:, cls_idx])
        print(f"Class {cls_idx}: {auc(fpr, tpr):.6f}")

if __name__ == "__main__":
    main()
