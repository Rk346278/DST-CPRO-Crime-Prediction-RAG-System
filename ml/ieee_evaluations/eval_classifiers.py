import json
import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize

from ml.config import MODELS_DIR, FEATURE_COLUMNS, PROJECT_ROOT, TARGET_COLUMN
from ml.preprocessing import apply_artifacts, build_feature_matrix, preprocess_bangalore
from ml.spatial import compute_temporal_relative_density, assign_risk_level

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def plot_multiclass_roc(y_test, y_score, n_classes, model_name, filename):
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    Y_test_bin = label_binarize(y_test, classes=[0, 1, 2, 3])
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(Y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        
    plt.figure(figsize=(8, 6))
    colors = ['green', 'yellow', 'orange', 'red']
    labels = ['LOW (0)', 'MEDIUM (1)', 'HIGH (2)', 'CRITICAL (3)']
    
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f'{labels[i]} (AUC = {roc_auc[i]:.2f})')
                 
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PROJECT_ROOT / "reports" / "figures" / filename, dpi=300)

def main():
    logger.info("Evaluating Classifiers for ROC and PR curves")
    
    xgb_model = joblib.load(MODELS_DIR / "xgboost_model.joblib")
    rf_model = joblib.load(MODELS_DIR / "random_forest_model.joblib")
    artifacts = joblib.load(MODELS_DIR / "preprocessing_artifacts.joblib")
    
    bangalore_df = preprocess_bangalore(compute_density=False)
    bangalore_df["historical_crime_density_7d"] = compute_temporal_relative_density(bangalore_df, direction="past", window_days=7)
    bangalore_df["historical_crime_density_14d"] = compute_temporal_relative_density(bangalore_df, direction="past", window_days=14)
    bangalore_df["historical_crime_density"] = compute_temporal_relative_density(bangalore_df, direction="past")
    bangalore_df["future_crime_density"] = compute_temporal_relative_density(bangalore_df, direction="future")
    bangalore_df = bangalore_df[bangalore_df["timestamp"] <= bangalore_df["timestamp"].max() - pd.Timedelta(days=30)].copy()
    
    bangalore_df = apply_artifacts(bangalore_df, artifacts)
    bangalore_df["historical_risk_level"] = assign_risk_level(bangalore_df["historical_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
    bangalore_df[TARGET_COLUMN] = assign_risk_level(
        bangalore_df["future_crime_density"].to_numpy(),
        artifacts.risk_quantile_thresholds,
    )
    
    X_test = build_feature_matrix(bangalore_df, FEATURE_COLUMNS)
    y_test = bangalore_df[TARGET_COLUMN].to_numpy()
    
    xgb_probs = xgb_model.predict_proba(X_test)
    rf_probs = rf_model.predict_proba(X_test)
    
    plot_multiclass_roc(y_test, xgb_probs, 4, "XGBoost", "xgb_roc.png")
    plot_multiclass_roc(y_test, rf_probs, 4, "Random Forest", "rf_roc.png")
    
    logger.info("Saved ROC curve plots.")

if __name__ == "__main__":
    main()
