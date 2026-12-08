import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_curve, auc
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

from ml.config import PROJECT_ROOT, FEATURE_COLUMNS, TARGET_COLUMN, RANDOM_STATE
from ml.preprocessing import apply_artifacts, build_feature_matrix, fit_preprocessing_artifacts, preprocess_chicago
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
    print("Loading and Preprocessing Chicago Data...")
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
    y_prob_xgb_all = []
    y_prob_rf_all = []
    
    print("Running TimeSeries CV...")
    for i, (train_index, test_index) in enumerate(tscv.split(X)):
        print(f"Fold {i+1}...")
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        # XGBoost
        xgb_model = XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.08, 
            random_state=RANDOM_STATE, objective="multi:softprob", 
            num_class=4, n_jobs=-1
        )
        xgb_model.fit(X_train, y_train)
        y_prob_xgb = xgb_model.predict_proba(X_test)
        
        # Random Forest
        rf_model = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1
        )
        rf_model.fit(X_train, y_train)
        y_prob_rf = rf_model.predict_proba(X_test)
        
        y_true_all.append(y_test)
        y_prob_xgb_all.append(y_prob_xgb)
        y_prob_rf_all.append(y_prob_rf)
        
    y_true_all = np.concatenate(y_true_all)
    y_prob_xgb_all = np.vstack(y_prob_xgb_all)
    y_prob_rf_all = np.vstack(y_prob_rf_all)
    
    classes = {0: "LOW", 2: "HIGH", 3: "CRITICAL"} # Exclude MEDIUM (1)
    colors = {0: "#1f77b4", 2: "#ff7f0e", 3: "#d62728"}
    
    print("\nCalculated AUCs:")
    # 1. XGBoost ROC
    set_ieee_style()
    fig, ax = plt.subplots(figsize=(6, 5))
    for cls_idx, cls_name in classes.items():
        y_true_binary = (y_true_all == cls_idx).astype(int)
        fpr, tpr, _ = roc_curve(y_true_binary, y_prob_xgb_all[:, cls_idx])
        roc_auc = auc(fpr, tpr)
        print(f"XGBoost {cls_name}: {roc_auc:.4f}")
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
    for cls_idx, cls_name in classes.items():
        y_true_binary = (y_true_all == cls_idx).astype(int)
        fpr, tpr, _ = roc_curve(y_true_binary, y_prob_rf_all[:, cls_idx])
        roc_auc = auc(fpr, tpr)
        print(f"Random Forest {cls_name}: {roc_auc:.4f}")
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
