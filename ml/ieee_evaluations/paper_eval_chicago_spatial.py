import json
import logging
import joblib
import numpy as np
import pandas as pd

from ml.config import MODELS_DIR, PROJECT_ROOT, FEATURE_COLUMNS
from ml.preprocessing import apply_artifacts, build_feature_matrix, preprocess_chicago
from ml.spatial import compute_temporal_relative_density, detect_hotspots_dbscan, assign_risk_level, haversine_km

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def main():
    logger.info("Evaluating Spatial Drift for IEEE Paper (CHICAGO ONLY)")
    
    classifier = joblib.load(MODELS_DIR / "xgboost_model.joblib")
    artifacts = joblib.load(MODELS_DIR / "preprocessing_artifacts.joblib")
    
    # Load Chicago and calculate features
    chicago_df = preprocess_chicago(compute_density=False)
    chicago_df["historical_crime_density_7d"] = compute_temporal_relative_density(chicago_df, direction="past", window_days=7)
    chicago_df["historical_crime_density_14d"] = compute_temporal_relative_density(chicago_df, direction="past", window_days=14)
    chicago_df["historical_crime_density"] = compute_temporal_relative_density(chicago_df, direction="past")
    chicago_df["future_crime_density"] = compute_temporal_relative_density(chicago_df, direction="future")
    chicago_df["historical_risk_level"] = assign_risk_level(chicago_df["historical_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
    
    # Split into last 30 days (Month N) and the 30 days before that (Month N-1)
    max_time = chicago_df["timestamp"].max()
    split_time = max_time - pd.Timedelta(days=30)
    start_n_1 = split_time - pd.Timedelta(days=30)
    
    past_df = chicago_df[(chicago_df["timestamp"] > start_n_1) & (chicago_df["timestamp"] <= split_time)].copy()
    future_df = chicago_df[chicago_df["timestamp"] > split_time].copy()
    
    # True Hotspots in Month N
    true_hotspots = detect_hotspots_dbscan(
        future_df, 
        city="chicago_true", 
        density_thresholds=None,
        min_samples=25
    )
    
    # Predict Month N using Month N-1 features
    past_df = apply_artifacts(past_df, artifacts)
    X_test = build_feature_matrix(past_df, FEATURE_COLUMNS)
    y_pred = classifier.predict(X_test)
    
    # Filter HIGH(2) / CRITICAL(3)
    predicted_high_risk_df = past_df[y_pred >= 2].copy()
    
    pred_hotspots = detect_hotspots_dbscan(
        predicted_high_risk_df, 
        city="chicago_pred", 
        density_thresholds=None,
        min_samples=25
    )
    
    top_k = min(20, len(true_hotspots), len(pred_hotspots))
    true_top = true_hotspots.head(top_k)
    pred_top = pred_hotspots.head(top_k)
    
    matches = 0
    total_dist = 0
    
    for _, p_row in pred_top.iterrows():
        lats = np.full(len(true_top), p_row["latitude"])
        lons = np.full(len(true_top), p_row["longitude"])
        dists = haversine_km(lats, lons, true_top["latitude"].to_numpy(), true_top["longitude"].to_numpy())
        min_dist = np.min(dists)
        total_dist += min_dist
        if min_dist < 2.0: # within 2.0 km tolerance
            matches += 1
            
    metrics = {
        "dataset": "Chicago (Month N-1 vs Month N)",
        "top_k_evaluated": int(top_k),
        "hotspots_within_2km": int(matches),
        "intersection_percentage": float((matches / top_k) * 100) if top_k > 0 else 0.0,
        "average_spatial_error_km": float(total_dist / top_k) if top_k > 0 else 0.0
    }
    
    with open(PROJECT_ROOT / "reports" / "paper_chicago_spatial_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
        
    logger.info(f"Chicago Spatial Error: {metrics['average_spatial_error_km']} km")

if __name__ == "__main__":
    main()
