"""
Inference script for EV charging station anomaly detection.

Usage:
    python predict.py --input new_logs.csv --output predictions.csv
"""

import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd


def load_artifacts(model_path="model.pkl", scaler_path="scaler.pkl",
                   stats_path="station_stats.json", cols_path="feature_cols.json"):
    """Load trained model, scaler, and station statistics from disk."""
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        with open(stats_path) as f:
            station_stats = json.load(f)
        with open(cols_path) as f:
            feature_cols = json.load(f)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Run the notebook first to train the model and save artifacts.")
        sys.exit(1)
    return model, scaler, station_stats, feature_cols


def engineer_features(df, station_stats):
    """
    Apply the full feature engineering pipeline to raw log data.
    Uses training-time station statistics for z-scores so inference
    is consistent with training.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Physics residuals
    df["power_calc"]      = df["voltage"] * df["current"] / 1000
    df["power_residual"]  = df["power_kw"] - df["power_calc"]
    df["energy_residual"] = df["energy_kwh"] - (df["power_kw"] * df["duration_sec"] / 3600)

    # Binary domain flags
    df["flag_neg_power"]       = (df["power_kw"] < 0).astype(int)
    df["flag_zero_current"]    = (df["current"] < 1).astype(int)
    df["flag_extreme_voltage"] = ((df["voltage"] < 180) | (df["voltage"] > 270)).astype(int)
    df["flag_high_temp"]       = (df["temperature_c"] > 70).astype(int)

    # Per-station z-scores using training-time station statistics.
    # Falls back to global mean/std for station IDs not seen during training.
    for col in ["voltage", "current", "power_kw", "temperature_c"]:
        col_stats = station_stats[col]
        means = df["station_id"].map(col_stats["mean"])
        stds  = df["station_id"].map(col_stats["std"])
        global_mean = float(np.mean(list(col_stats["mean"].values())))
        global_std  = float(np.mean(list(col_stats["std"].values())))
        means = means.fillna(global_mean)
        stds  = stds.fillna(global_std).replace(0, 1)  # avoid division by zero
        df[f"{col}_zscore"] = (df[col] - means) / stds

    # Rolling temporal features — must sort by session then time first
    df = df.sort_values(["session_id", "timestamp"]).reset_index(drop=True)
    df["volt_delta"]  = df.groupby("session_id")["voltage"].diff().fillna(0)
    df["temp_delta"]  = df.groupby("session_id")["temperature_c"].diff().fillna(0)
    df["power_delta"] = df.groupby("session_id")["power_kw"].diff().fillna(0)
    df["volt_roll3"]  = df.groupby("session_id")["voltage"].transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )
    df["temp_roll3"]  = df.groupby("session_id")["temperature_c"].transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )

    # Session-level aggregates joined back to every event in the session
    session_agg = df.groupby("session_id").agg(
        sess_max_temp    =("temperature_c", "max"),
        sess_min_voltage =("voltage",       "min"),
        sess_max_voltage =("voltage",       "max"),
        sess_avg_power   =("power_kw",      "mean"),
    ).reset_index()
    df = df.merge(session_agg, on="session_id", how="left")

    # Time-based features
    df["hour"]       = df["timestamp"].dt.hour
    df["dayofweek"]  = df["timestamp"].dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["month"]      = df["timestamp"].dt.month

    return df


def predict(input_path, output_path):
    """Load CSV, run full pipeline, write predictions."""
    model, scaler, station_stats, feature_cols = load_artifacts()

    print(f"Loading data from: {input_path}")
    raw_df = pd.read_csv(input_path)
    print(f"  {len(raw_df):,} rows loaded")

    print("Engineering features...")
    df = engineer_features(raw_df, station_stats)

    X = df[feature_cols].copy()
    X = X.fillna(X.median())
    X_scaled = scaler.transform(X)  # transform only — never refit on new data

    raw_df = raw_df.loc[df.index]  # align index after sort in engineer_features
    raw_df["anomaly_score"] = model.decision_function(X_scaled)
    raw_df["is_anomaly"]    = (model.predict(X_scaled) == -1).astype(int)

    raw_df.to_csv(output_path, index=False)

    n_anomalies = int(raw_df["is_anomaly"].sum())
    rate = raw_df["is_anomaly"].mean()
    print(f"\nResults saved to: {output_path}")
    print(f"  Anomalies detected: {n_anomalies:,} / {len(raw_df):,} ({rate:.2%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Detect anomalies in EV charging station logs."
    )
    parser.add_argument("--input",  required=True, help="Path to input CSV file")
    parser.add_argument("--output", required=True, help="Path to output CSV file")
    args = parser.parse_args()
    predict(args.input, args.output)
