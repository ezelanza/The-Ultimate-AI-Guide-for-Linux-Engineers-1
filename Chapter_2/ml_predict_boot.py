import subprocess
import pandas as pd
from sklearn.ensemble import IsolationForest

# --- 1. Data Extraction and Transformation (Cleaning) ---
# Goal: Get all log entries in JSON format to extract time and priority.
try:
    # Requires permission (often run with sudo or user in journal group)
    logs = subprocess.check_output(
        ["journalctl", "-b", "--no-pager", "--output=json"],
        text=True,
        timeout=15 
    )
    # Parse the output: each line is a JSON object (eval() is used for simplicity)
    log_entries = [eval(line) for line in logs.strip().split('\n') if line]
except Exception as e:
    print(f"🚨 Error reading journalctl. Please check permissions or 'journalctl' availability: {e}")
    exit()

services_data = []

for entry in log_entries:
    # Only process entries that have all required fields
    if '_SYSTEMD_UNIT' in entry and '.service' in entry['_SYSTEMD_UNIT'] and 'PRIORITY' in entry:
        try:
            # Service Name (Sample Label)
            service = entry['_SYSTEMD_UNIT']
            
            # Feature 1: Time (Transformation: microseconds to seconds)
            time_sec = int(entry['_MONOTONIC_USEC']) / 1_000_000
            
            # Feature 2: Priority (Conversion: Ensure it's an integer)
            priority = int(entry['PRIORITY'])
            
            services_data.append({"service": service, "time_sec": time_sec, "priority": priority})
        except ValueError:
            # Skip entries with unreadable time or priority
            continue

# Create a DataFrame from the cleaned entries
df_entries = pd.DataFrame(services_data)


# --- 2. Aggregation and Formatting (Structuring X) ---

# Aggregation: Reduce many log lines per service to one summary row per service.
# time_max: The latest (max) time is the closest to the service finishing its startup.
# priority_min: The lowest number (min) is the most critical event logged (0=Emergency).
service_data = df_entries.groupby("service").agg(
    time_max=('time_sec', 'max'),
    priority_min=('priority', 'min') 
).reset_index()

# Formatting: Define the final numerical feature matrix X (Multivariate!)
X = service_data[["time_max", "priority_min"]]

# Check for empty data before training
if X.empty:
    print("\n⚠️ No service data was successfully extracted. Cannot run the model.")
    exit()


# --- 3. Train the Isolation Forest Model ---
# contamination=0.1 means we tell the model to look for the 10% most unusual services.
model = IsolationForest(contamination=0.1, random_state=42)
model.fit(X)


# --- 4. Prediction and Results (The .predict() Step) ---

# model.predict(X) returns 1 (Normal) or -1 (Anomaly) for each service (row).
service_data["anomaly"] = model.predict(X)

# Filter and display the services flagged as anomalies
anomalies = service_data[service_data["anomaly"] == -1]

print("\n" + "="*50)
print("             Isolation Forest Anomaly Results")
print("="*50)
print("Multivariate Features Used: Max Boot Time & Min Log Priority.")

print("\n--- Training Data Sample (Multivariate X) ---")
# Show the numerical data the model trained on
print(X.head())

print("\n🚨 Services Flagged as Anomalies (Breaking the Normal Time/Priority Pattern):")
# Sort by Max Time to easily see which services took the longest
print(anomalies.sort_values(by="time_max", ascending=False))