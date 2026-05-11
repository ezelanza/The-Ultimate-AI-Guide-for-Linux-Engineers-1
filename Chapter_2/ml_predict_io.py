"""
ml_predict_io.py
Predict next-step I/O utilization (regression) using sklearn RandomForest.
CSV expected columns: timestamp, cpu_user, cpu_system, cpu_iowait, read_kb_s, write_kb_s, free_mem_mb, net_in_kbps, net_out_kbps
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

# === CONFIG ===
CSV_PATH = "linux_metrics.csv"
TARGET_COL = "io_util"  # existing metric or derived below
MODEL_OUT = "rf_io_model.joblib"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# === LOAD ===
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

# Example: if io_util doesn't exist, derive a proxy target (read+write normalized)
if TARGET_COL not in df.columns:
    # simple proxy: combined throughput (KB/s) normalized to [0..100]
    df["io_throughput"] = df["read_kb_s"].fillna(0) + df["write_kb_s"].fillna(0)
    # scale by a reasonable max (adjust per your infra)
    df["io_util"] = (df["io_throughput"] / (1024 * 10)) * 100  # assume 10 MB/s ~= 100% (tweak as needed)
    df["io_util"] = df["io_util"].clip(0, 100)

# Create features and predict one-step-ahead target
# shift target up by -1 so each row predicts next row's IO
df["target"] = df["io_util"].shift(-1)
df = df.dropna(subset=["target"]).reset_index(drop=True)

feature_cols = ["cpu_user", "cpu_system", "cpu_iowait", "read_kb_s", "write_kb_s", "free_mem_mb", "net_in_kbps", "net_out_kbps"]

X = df[feature_cols].fillna(0)
y = df["target"].values

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, shuffle=False)

# Pipeline with scaling + RandomForest
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("rf", RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1))
])

pipeline.fit(X_train, y_train)

# Evaluate
y_pred = pipeline.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)

print(f"Test MAE: {mae:.3f}, RMSE: {rmse:.3f}")

# Persist model
joblib.dump(pipeline, MODEL_OUT)
print(f"Saved model to {MODEL_OUT}")

# Example: predict latest (useful in cron)
latest_row = X.tail(1)
pred = pipeline.predict(latest_row)[0]
print(f"Predicted next IO util: {pred:.2f}%")
