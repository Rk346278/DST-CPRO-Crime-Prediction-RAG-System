import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

from ml.config import MODELS_DIR, PROJECT_ROOT, FEATURE_COLUMNS, TARGET_COLUMN
from ml.preprocessing import apply_artifacts, build_feature_matrix, preprocess_bangalore
from ml.spatial import compute_temporal_relative_density, assign_risk_level

def set_ieee_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.labelsize": 14,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.grid": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
    })

def main():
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
    
    classes = {0: "LOW", 2: "HIGH", 3: "CRITICAL"}
    colors = {0: "#1f77b4", 2: "#ff7f0e", 3: "#d62728"}
    
    # 1. XGBoost ROC
    set_ieee_style()
    fig, ax = plt.subplots(figsize=(6, 5))
    y_prob_xgb = xgb_model.predict_proba(X_test)
    
    for cls_idx, cls_name in classes.items():
        y_true_binary = (y_test == cls_idx).astype(int)
        fpr, tpr, _ = roc_curve(y_true_binary, y_prob_xgb[:, cls_idx])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[cls_idx], lw=2, label=f"{cls_name} (AUC = {roc_auc:.2f})")
        
    ax.plot([0, 1], [0, 1], color='black', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", frameon=True, edgecolor='black')
    
    plt.tight_layout()
    plt.savefig(PROJECT_ROOT / "reports" / "figures" / "IEEE_XGB_ROC.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Random Forest ROC
    set_ieee_style()
    fig, ax = plt.subplots(figsize=(6, 5))
    y_prob_rf = rf_model.predict_proba(X_test)
    
    for cls_idx, cls_name in classes.items():
        y_true_binary = (y_test == cls_idx).astype(int)
        fpr, tpr, _ = roc_curve(y_true_binary, y_prob_rf[:, cls_idx])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[cls_idx], lw=2, label=f"{cls_name} (AUC = {roc_auc:.2f})")
        
    ax.plot([0, 1], [0, 1], color='black', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", frameon=True, edgecolor='black')
    
    plt.tight_layout()
    plt.savefig(PROJECT_ROOT / "reports" / "figures" / "IEEE_RF_ROC.png", dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    main()
