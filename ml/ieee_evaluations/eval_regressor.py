import json
import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from ml.config import MODELS_DIR, FEATURE_COLUMNS, PROJECT_ROOT
from ml.preprocessing import apply_artifacts, build_feature_matrix, preprocess_bangalore
from ml.spatial import compute_temporal_relative_density, assign_risk_level

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def main():
    logger.info("Evaluating XGBoost Regressor")
    
    # Load model and artifacts
    regressor = joblib.load(MODELS_DIR / "xgboost_regressor.joblib")
    artifacts = joblib.load(MODELS_DIR / "preprocessing_artifacts.joblib")
    
    # Load and preprocess Bengaluru test data
    bangalore_df = preprocess_bangalore(compute_density=False)
    bangalore_df["historical_crime_density_7d"] = compute_temporal_relative_density(bangalore_df, direction="past", window_days=7)
    bangalore_df["historical_crime_density_14d"] = compute_temporal_relative_density(bangalore_df, direction="past", window_days=14)
    bangalore_df["historical_crime_density"] = compute_temporal_relative_density(bangalore_df, direction="past")
    bangalore_df["future_crime_density"] = compute_temporal_relative_density(bangalore_df, direction="future")
    bangalore_df = bangalore_df[bangalore_df["timestamp"] <= bangalore_df["timestamp"].max() - pd.Timedelta(days=30)].copy()
    
    # Compute true target (percentile of future_crime_density from testing data)
    # Note: To strictly mirror training, we map the bangalore future_crime_density to the 0-100 score.
    bangalore_df["historical_risk_level"] = assign_risk_level(bangalore_df["historical_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
    bangalore_df["risk_score_true"] = bangalore_df["future_crime_density"].rank(pct=True) * 100.0
    
    bangalore_df = apply_artifacts(bangalore_df, artifacts)
    X_test = build_feature_matrix(bangalore_df, FEATURE_COLUMNS)
    y_true = bangalore_df["risk_score_true"].to_numpy()
    
    # Predict
    y_pred = regressor.predict(X_test)
    
    # Baseline: Historical Mean (Assuming future rank matches historical rank exactly)
    y_baseline = bangalore_df["historical_crime_density"].rank(pct=True) * 100.0
    
    metrics = {
        "xgboost_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "xgboost_mae": float(mean_absolute_error(y_true, y_pred)),
        "xgboost_r2": float(r2_score(y_true, y_pred)),
        "baseline_rmse": float(np.sqrt(mean_squared_error(y_true, y_baseline))),
        "baseline_mae": float(mean_absolute_error(y_true, y_baseline)),
        "baseline_r2": float(r2_score(y_true, y_baseline))
    }
    
    with open(PROJECT_ROOT / "reports" / "regressor_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
        
    logger.info(f"Metrics saved: {metrics}")
    
    # Plot Predicted vs Actual
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.1, color="blue", label="XGBoost")
    sns.lineplot(x=[0, 100], y=[0, 100], color="red", linestyle="--", label="Perfect Fit")
    plt.xlabel("True Risk Score (0-100)")
    plt.ylabel("Predicted Risk Score (0-100)")
    plt.title("XGBoost Regressor: Predicted vs True Risk Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PROJECT_ROOT / "reports" / "figures" / "regressor_scatter.png", dpi=300)
    
if __name__ == "__main__":
    main()
