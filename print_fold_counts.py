import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from ml.config import TARGET_COLUMN
from ml.preprocessing import preprocess_chicago, apply_artifacts, fit_preprocessing_artifacts
from ml.spatial import compute_temporal_relative_density, assign_risk_level

df = preprocess_chicago(compute_density=False)
df["historical_crime_density"] = compute_temporal_relative_density(df, direction="past")
df["future_crime_density"] = compute_temporal_relative_density(df, direction="future")
df = df[df["timestamp"] <= df["timestamp"].max() - pd.Timedelta(days=30)].copy()

artifacts = fit_preprocessing_artifacts(df)
df = apply_artifacts(df, artifacts)
df[TARGET_COLUMN] = assign_risk_level(df["future_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
df = df.sort_values("timestamp").reset_index(drop=True)

y = df[TARGET_COLUMN].to_numpy()
tscv = TimeSeriesSplit(n_splits=5)

for i, (train_index, test_index) in enumerate(tscv.split(y)):
    y_train, y_test = y[train_index], y[test_index]
    counts = np.bincount(y_test.astype(int), minlength=4)
    print(f"Fold {i+1}: Train={len(train_index)}, Val={len(test_index)} | Low={counts[0]}, Med={counts[1]}, High={counts[2]}, Crit={counts[3]}")
