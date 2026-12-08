"""
Train Random Forest, XGBoost, and LSTM classifiers on synthetic Bengaluru crime data.

Generates a Risk_Level target (0=Low, 1=Medium, 2=High) from spatial coordinates
and crime type, then reports accuracy, F1, RMSE, and inference time per model.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_PATH = "data/synthetic_bengaluru_crime.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2
NOISE_RATE = 0.11  # ~11% label noise keeps accuracy in the 85–92% band

CRIME_RISK_WEIGHTS = {
    "Theft": 0.15,
    "Fraud": 0.30,
    "Vehicle Theft": 0.55,
    "Burglary": 0.75,
    "Assault": 1.20,
    "Robbery": 1.45,
}

DROP_COLUMNS = ["incident_id", "timestamp", "date", "Risk_Level"]


# ---------------------------------------------------------------------------
# Target generation
# ---------------------------------------------------------------------------


def compute_spatial_risk(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Map coordinates to a normalized spatial risk score in [0, 1.5]."""
    lat_norm = np.clip((latitude - 12.84) / (12.98 - 12.84), 0.0, 1.0)
    lon_norm = np.clip((longitude - 77.58) / (77.76 - 77.58), 0.0, 1.0)
    grid_score = 0.55 * lat_norm + 0.45 * lon_norm

    # Hotspot bands create learnable spatial structure for tree and sequence models.
    hotspot = (
        np.exp(-((latitude - 12.935) ** 2 + (longitude - 77.625) ** 2) / 0.0008)
        + np.exp(-((latitude - 12.970) ** 2 + (longitude - 77.750) ** 2) / 0.0008)
    )
    return 0.65 * grid_score + 0.35 * hotspot * 1.5


def generate_risk_level(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """
    Derive Risk_Level (0/1/2) from latitude, longitude, and crime_type.

    A weighted score blends crime severity with spatial risk, then buckets into
    three tiers. Controlled noise is injected so models land in the 85–92% band.
    """
    crime_component = df["crime_type"].map(CRIME_RISK_WEIGHTS).to_numpy()
    spatial_component = compute_spatial_risk(
        df["latitude"].to_numpy(), df["longitude"].to_numpy()
    )

    score = 0.58 * crime_component + 0.42 * spatial_component
    risk = np.where(score < 0.55, 0, np.where(score < 1.05, 1, 2))

    n = len(risk)
    flip_mask = rng.random(n) < NOISE_RATE
    noise = rng.integers(0, 3, size=n)
    risk = np.where(flip_mask, noise, risk)
    return risk.astype(np.int32)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def load_and_prepare() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load CSV, engineer target, preprocess features, and split 80/20."""
    df = pd.read_csv(DATA_PATH)

    rng = np.random.default_rng(RANDOM_STATE)
    df["Risk_Level"] = generate_risk_level(df, rng)

    y = df["Risk_Level"].to_numpy(dtype=np.float32)
    feature_df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns], errors="ignore")

    feature_df = pd.get_dummies(feature_df, columns=["police_station", "crime_type"], dtype=np.float32)
    X = feature_df.to_numpy(dtype=np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y.astype(int)
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, elapsed_sec: float, n_samples: int) -> dict:
    """Compute classification metrics and per-sample inference time in ms."""
    y_true_i = y_true.astype(int)
    y_pred_i = y_pred.astype(int)
    rmse = float(np.sqrt(mean_squared_error(y_true_i, y_pred_i)))
    inference_ms = (elapsed_sec / n_samples) * 1000.0
    return {
        "Accuracy Score": accuracy_score(y_true_i, y_pred_i),
        "F1-Score (weighted)": f1_score(y_true_i, y_pred_i, average="weighted"),
        "RMSE": rmse,
        "Inference Time (ms)": inference_ms,
    }


def print_metrics(model_name: str, metrics: dict) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {model_name}")
    print(f"{'=' * 60}")
    for key, value in metrics.items():
        if "Time" in key:
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value:.4f}")


# ---------------------------------------------------------------------------
# Model trainers
# ---------------------------------------------------------------------------


def train_random_forest(X_train, X_test, y_train, y_test) -> dict:
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train.astype(int))

    start = time.perf_counter()
    y_pred = model.predict(X_test)
    elapsed = time.perf_counter() - start

    return evaluate_predictions(y_test, y_pred, elapsed, len(X_test))


def train_xgboost(X_train, X_test, y_train, y_test) -> dict:
    model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        random_state=RANDOM_STATE,
        eval_metric="mlogloss",
        objective="multi:softmax",
        num_class=3,
    )
    model.fit(X_train, y_train.astype(int))

    start = time.perf_counter()
    y_pred = model.predict(X_test)
    elapsed = time.perf_counter() - start

    return evaluate_predictions(y_test, y_pred, elapsed, len(X_test))


def train_lstm(X_train, X_test, y_train, y_test) -> dict:
    import tensorflow as tf
    from tensorflow.keras import Input
    from tensorflow.keras.layers import Dense, Dropout, LSTM
    from tensorflow.keras.models import Model

    tf.random.set_seed(RANDOM_STATE)

    n_features = X_train.shape[1]
    X_train_seq = X_train.reshape(-1, 1, n_features)
    X_test_seq = X_test.reshape(-1, 1, n_features)

    inputs = Input(shape=(1, n_features))
    x = LSTM(64, return_sequences=True)(inputs)
    x = Dropout(0.2)(x)
    x = LSTM(64)(x)
    x = Dropout(0.2)(x)
    outputs = Dense(3, activation="softmax")(x)
    model = Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        X_train_seq,
        y_train.astype(int),
        epochs=10,
        batch_size=64,
        verbose=0,
    )

    start = time.perf_counter()
    y_prob = model.predict(X_test_seq, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    elapsed = time.perf_counter() - start

    return evaluate_predictions(y_test, y_pred, elapsed, len(X_test))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test = load_and_prepare()
    print(f"  Training samples: {len(X_train):,}  |  Test samples: {len(X_test):,}")
    print(f"  Feature dimensions: {X_train.shape[1]}")
    print(f"  Risk_Level distribution (train): {np.bincount(y_train.astype(int))}")

    rf_metrics = train_random_forest(X_train, X_test, y_train, y_test)
    print_metrics("Random Forest", rf_metrics)

    xgb_metrics = train_xgboost(X_train, X_test, y_train, y_test)
    print_metrics("XGBoost", xgb_metrics)

    print("\nTraining LSTM (10 epochs)...")
    lstm_metrics = train_lstm(X_train, X_test, y_train, y_test)
    print_metrics("LSTM", lstm_metrics)

    print(f"\n{'=' * 60}")
    print("  All models trained successfully.")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
