import joblib
import pandas as pd
from sklearn.metrics import roc_curve, auc
from ml.config import MODELS_DIR, FEATURE_COLUMNS, TARGET_COLUMN
from ml.preprocessing import apply_artifacts, build_feature_matrix, preprocess_bangalore
from ml.spatial import compute_temporal_relative_density, assign_risk_level

artifacts = joblib.load(MODELS_DIR / "preprocessing_artifacts.joblib")
xgb_model = joblib.load(MODELS_DIR / "xgboost_model.joblib")
rf_model = joblib.load(MODELS_DIR / "random_forest_model.joblib")
df = preprocess_bangalore(compute_density=False)
df["historical_crime_density_7d"] = compute_temporal_relative_density(df, direction="past", window_days=7)
df["historical_crime_density_14d"] = compute_temporal_relative_density(df, direction="past", window_days=14)
df["historical_crime_density"] = compute_temporal_relative_density(df, direction="past")
df["future_crime_density"] = compute_temporal_relative_density(df, direction="future")
df = df[df["timestamp"] <= df["timestamp"].max() - pd.Timedelta(days=30)].copy()
df["historical_risk_level"] = assign_risk_level(df["historical_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
df[TARGET_COLUMN] = assign_risk_level(df["future_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
df = apply_artifacts(df, artifacts)
X_test = build_feature_matrix(df, FEATURE_COLUMNS)
y_test = df[TARGET_COLUMN].to_numpy()

print("XGBoost:")
y_prob_xgb = xgb_model.predict_proba(X_test)
for cls in [0, 2, 3]:
    fpr, tpr, _ = roc_curve((y_test == cls).astype(int), y_prob_xgb[:, cls])
    print(f"Class {cls} AUC: {auc(fpr, tpr):.4f}")
    
print("Random Forest:")
y_prob_rf = rf_model.predict_proba(X_test)
for cls in [0, 2, 3]:
    fpr, tpr, _ = roc_curve((y_test == cls).astype(int), y_prob_rf[:, cls])
    print(f"Class {cls} AUC: {auc(fpr, tpr):.4f}")
