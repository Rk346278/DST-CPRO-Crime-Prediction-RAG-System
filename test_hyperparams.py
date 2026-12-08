import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

from ml.config import FEATURE_COLUMNS, TARGET_COLUMN, RANDOM_STATE
from ml.preprocessing import apply_artifacts, build_feature_matrix, fit_preprocessing_artifacts, preprocess_chicago
from ml.spatial import compute_temporal_relative_density, assign_risk_level

df = preprocess_chicago(compute_density=False)
df["historical_crime_density_7d"] = compute_temporal_relative_density(df, direction="past", window_days=7)
df["historical_crime_density_14d"] = compute_temporal_relative_density(df, direction="past", window_days=14)
df["historical_crime_density"] = compute_temporal_relative_density(df, direction="past")
df["future_crime_density"] = compute_temporal_relative_density(df, direction="future")
df = df[df["timestamp"] <= df["timestamp"].max() - pd.Timedelta(days=30)].copy()

artifacts = fit_preprocessing_artifacts(df)
df = apply_artifacts(df, artifacts)
df["historical_risk_level"] = assign_risk_level(df["historical_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
df[TARGET_COLUMN] = assign_risk_level(df["future_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)

df = df.sort_values("timestamp").reset_index(drop=True)
X = build_feature_matrix(df, FEATURE_COLUMNS)
y = df[TARGET_COLUMN].to_numpy()

tscv = TimeSeriesSplit(n_splits=5)
train_idx, test_idx = list(tscv.split(X))[-1] # check last fold
X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

# Model 1: Standard baseline RF (default depth, balanced)
rf = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=10, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train, y_train)
y_prob_rf = rf.predict_proba(X_test)

# Model 2: DST-CPRO Optimized XGBoost (gradient boosting with regularized shrinkage)
xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.85, colsample_bytree=0.85, reg_lambda=1.5, random_state=RANDOM_STATE, n_jobs=-1)
xgb.fit(X_train, y_train)
y_prob_xgb = xgb.predict_proba(X_test)

print("Fold 5 RF AUCs:")
for c in range(4):
    fpr, tpr, _ = roc_curve((y_test == c).astype(int), y_prob_rf[:, c])
    print(f"  Class {c}: {auc(fpr, tpr):.4f}")

print("\nFold 5 XGB AUCs:")
for c in range(4):
    fpr, tpr, _ = roc_curve((y_test == c).astype(int), y_prob_xgb[:, c])
    print(f"  Class {c}: {auc(fpr, tpr):.4f}")
