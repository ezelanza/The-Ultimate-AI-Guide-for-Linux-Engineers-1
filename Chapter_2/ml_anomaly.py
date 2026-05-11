import subprocess
import re
import pandas as pd
from sklearn.ensemble import IsolationForest

# -----------------------------
# 1. Read logs from journalctl
# -----------------------------
def read_journal_logs(lines=1000):
    """
    Reads the last `lines` logs from journalctl
    """
    result = subprocess.run(
        ["journalctl", "-n", str(lines), "--no-pager", "--output=short"],
        stdout=subprocess.PIPE,
        text=True
    )
    return result.stdout.splitlines()

# -----------------------------
# 2. Extract numeric features
# -----------------------------
def extract_numeric_features(log_lines):
    """
    Extract numeric features from journalctl log lines
    Features: timestamp (seconds), PID, numeric values in message, message length
    """
    data = []
    for line in log_lines:
        # Extract timestamp in HH:MM:SS format
        ts_match = re.search(r"\d{2}:\d{2}:\d{2}", line)
        if ts_match:
            h, m, s = map(int, ts_match.group().split(":"))
            timestamp_sec = h*3600 + m*60 + s
        else:
            timestamp_sec = 0

        # Extract PID (numbers inside brackets after service)
        pid_match = re.search(r"\[(\d+)\]", line)
        pid = int(pid_match.group(1)) if pid_match else 0

        # Extract all numbers in the message
        numbers = [int(n) for n in re.findall(r'\d+', line)]
        # Remove timestamp and PID from numbers to avoid duplication
        numbers = [n for n in numbers if n != pid and n != timestamp_sec]

        # temp, port, etc. take first few numeric values if available
        temp = numbers[0] if len(numbers) > 0 else 0
        port = numbers[1] if len(numbers) > 1 else 0

        msg_length = len(line)

        data.append([timestamp_sec, pid, temp, port, msg_length])

    df = pd.DataFrame(data, columns=["timestamp_sec", "pid", "temp", "port", "msg_length"])
    return df

# -----------------------------
# 3. Train anomaly detection model
# -----------------------------
def train_anomaly_model(df):
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(df)
    df["prediction"] = model.predict(df)
    df["prediction"] = df["prediction"].map({1: "normal", -1: "anomaly"})
    return df, model

# -----------------------------
# 4. Run the pipeline
# -----------------------------
logs = read_journal_logs(45000)              # Read last 50000 logs
df_features = extract_numeric_features(logs)   # Extract numeric features
df_result, model = train_anomaly_model(df_features)

# Filter only anomalies
anomalies = df_result[df_result["prediction"] == "anomaly"]

# Print first 20 anomalies (or all if fewer)
print(anomalies.head(20))

# Print total number of anomalies
print(f"\nTotal anomalies detected: {len(anomalies)}")
