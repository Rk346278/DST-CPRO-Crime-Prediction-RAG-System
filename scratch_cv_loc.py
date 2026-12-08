import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from ml.preprocessing import preprocess_chicago, apply_artifacts, fit_preprocessing_artifacts
from ml.spatial import compute_temporal_relative_density, assign_risk_level

print("Loading data...")
df = preprocess_chicago(compute_density=False)
df["historical_crime_density_7d"] = compute_temporal_relative_density(df, direction="past", window_days=7)
df["historical_crime_density_14d"] = compute_temporal_relative_density(df, direction="past", window_days=14)
df["historical_crime_density"] = compute_temporal_relative_density(df, direction="past", window_days=30)
df["future_crime_density"] = compute_temporal_relative_density(df, direction="future")
df = df[df["timestamp"] <= df["timestamp"].max() - pd.Timedelta(days=30)].copy()

artifacts = fit_preprocessing_artifacts(df)
df = apply_artifacts(df, artifacts)

df["historical_risk_level"] = assign_risk_level(df["historical_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
df["risk_level"] = assign_risk_level(df["future_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
df = df.sort_values("timestamp").reset_index(drop=True)

# Add Spatial Coordinates!
features = [
    "hour_sin", "hour_cos", "day_of_week", "month", "is_weekend", "crime_type_encoded",
    "historical_crime_density_7d", "historical_crime_density_14d", "historical_crime_density",
    "historical_risk_level",
    "latitude", "longitude" # <--- NEW POWERFUL FEATURES
]

X = df[features].to_numpy()
y = df["risk_level"].to_numpy()

tscv = TimeSeriesSplit(n_splits=3)
print("Testing XGBoost with Latitude & Longitude...")
for train_index, test_index in tscv.split(X):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]
    
    model = XGBClassifier(n_estimators=150, max_depth=8, learning_rate=0.1, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    
    # Also calculate binary accuracy (High/Crit vs Low/Med)
    y_test_bin = (y_test >= 2).astype(int)
    y_pred_bin = (model.predict(X_test) >= 2).astype(int)
    bin_acc = accuracy_score(y_test_bin, y_pred_bin)
    
    print(f"4-Class Acc: {acc:.4f} | Binary (Hotspot) Acc: {bin_acc:.4f}")
