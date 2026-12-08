import json
import logging
import joblib
import numpy as np
import pandas as pd

from ml.config import MODELS_DIR, PROJECT_ROOT, FEATURE_COLUMNS, TARGET_COLUMN
from ml.preprocessing import apply_artifacts, build_feature_matrix, preprocess_bangalore
from ml.spatial import compute_temporal_relative_density, detect_hotspots_dbscan, assign_risk_level, haversine_km

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def main():
    logger.info("Evaluating Realistic Hotspot Prediction Accuracy (Spatial Drift)")
    
    # We will use the classifier for predictions
    classifier = joblib.load(MODELS_DIR / "xgboost_model.joblib")
    artifacts = joblib.load(MODELS_DIR / "preprocessing_artifacts.joblib")
    
    bangalore_df = preprocess_bangalore(compute_density=False)
    bangalore_df["historical_crime_density_7d"] = compute_temporal_relative_density(bangalore_df, direction="past", window_days=7)
    bangalore_df["historical_crime_density_14d"] = compute_temporal_relative_density(bangalore_df, direction="past", window_days=14)
    bangalore_df["historical_crime_density"] = compute_temporal_relative_density(bangalore_df, direction="past")
    bangalore_df["future_crime_density"] = compute_temporal_relative_density(bangalore_df, direction="future")
    
    # We split into Month N-1 (Past) and Month N (Future)
    split_time = bangalore_df["timestamp"].max() - pd.Timedelta(days=30)
    
    past_df = bangalore_df[bangalore_df["timestamp"] <= split_time].copy()
    future_df = bangalore_df[bangalore_df["timestamp"] > split_time].copy()
    
    # Calculate True Hotspots using actual future incidents (Month N)
    true_hotspots = detect_hotspots_dbscan(
        future_df, 
        city="bangalore_true", 
        density_thresholds=None,
        min_samples=5 # lowered because it's only 1 month of data
    )
    
    # Predict future hotspots using past incidents (Month N-1)
    past_df["historical_risk_level"] = assign_risk_level(past_df["historical_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
    past_df = apply_artifacts(past_df, artifacts)
    X_test = build_feature_matrix(past_df, FEATURE_COLUMNS)
    y_pred = classifier.predict(X_test)
    
    # Filter only incidents predicted as HIGH (2) or CRITICAL (3)
    predicted_high_risk_df = past_df[y_pred >= 2].copy()
    
    pred_hotspots = detect_hotspots_dbscan(
        predicted_high_risk_df, 
        city="bangalore_pred", 
        density_thresholds=None,
        min_samples=5
    )
    
    top_k = min(15, len(true_hotspots), len(pred_hotspots))
    true_top = true_hotspots.head(top_k)
    pred_top = pred_hotspots.head(top_k)
    
    # Compute intersection and distance error
    matches = 0
    total_dist = 0
    
    for _, p_row in pred_top.iterrows():
        lats = np.full(len(true_top), p_row["latitude"])
        lons = np.full(len(true_top), p_row["longitude"])
        dists = haversine_km(lats, lons, true_top["latitude"].to_numpy(), true_top["longitude"].to_numpy())
        min_dist = np.min(dists)
        total_dist += min_dist
        if min_dist < 1.0: # within 1.0 km tolerance
            matches += 1
            
    metrics = {
        "evaluation_type": "Spatial Drift (Month N-1 predictions vs Month N reality)",
        "top_k_evaluated": int(top_k),
        "hotspots_within_1km": int(matches),
        "intersection_percentage": float((matches / top_k) * 100) if top_k > 0 else 0.0,
        "average_spatial_error_km": float(total_dist / top_k) if top_k > 0 else 0.0
    }
    
    with open(PROJECT_ROOT / "reports" / "hotspot_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
        
    logger.info(f"Spatial Error: {metrics['average_spatial_error_km']} km")

if __name__ == "__main__":
    main()
