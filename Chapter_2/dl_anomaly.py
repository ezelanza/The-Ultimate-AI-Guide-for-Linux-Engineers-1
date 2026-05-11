import subprocess
import re
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

# ============================================================================
# LSTM Autoencoder for Log Anomaly Detection
# ============================================================================
# Key Difference from ml_anomaly.py:
# - ml_anomaly: Analyzes each log independently (IsolationForest)
# - dl_anomaly: Analyzes sequences of 10 consecutive logs (LSTM)
#
# LSTM can detect temporal patterns like:
# - Brute force: failed login -> failed login -> failed login
# - Attack chains: normal activity -> privilege escalation -> data access
# - Gradual degradation: response time increasing over time
# ============================================================================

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
# 3. Create sequences for LSTM
# -----------------------------
def create_sequences(data, sequence_length=10):
    """
    Create sequences of logs for LSTM to learn temporal patterns
    Each sequence contains sequence_length consecutive log entries
    """
    sequences = []
    for i in range(len(data) - sequence_length + 1):
        sequences.append(data[i:i + sequence_length])
    return np.array(sequences)

# -----------------------------
# 4. LSTM Autoencoder Model
# -----------------------------
class LSTMAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, latent_dim=16):
        super(LSTMAutoencoder, self).__init__()
        # Encoder
        self.encoder_lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.encoder_fc = nn.Linear(hidden_dim, latent_dim)
        
        # Decoder
        self.decoder_fc = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(hidden_dim, input_dim, batch_first=True)
    
    def forward(self, x):
        # Encode
        _, (hidden, _) = self.encoder_lstm(x)
        latent = self.encoder_fc(hidden[-1])
        
        # Decode
        decoded = self.decoder_fc(latent)
        decoded = decoded.unsqueeze(1).repeat(1, x.size(1), 1)
        output, _ = self.decoder_lstm(decoded)
        
        return output

# -----------------------------
# 5. Train anomaly detection model
# -----------------------------
def train_anomaly_model(df, sequence_length=10):
    # Normalize data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)
    
    # Create sequences for LSTM (this is the key difference!)
    X_sequences = create_sequences(X_scaled, sequence_length)
    X_tensor = torch.FloatTensor(X_sequences)
    
    # Initialize model
    model = LSTMAutoencoder(input_dim=X_scaled.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Train model
    model.train()
    for epoch in range(50):
        optimizer.zero_grad()
        outputs = model(X_tensor)
        loss = criterion(outputs, X_tensor)
        loss.backward()
        optimizer.step()
    
    # Predict anomalies based on reconstruction error
    model.eval()
    with torch.no_grad():
        reconstructions = model(X_tensor)
        mse = torch.mean((X_tensor - reconstructions) ** 2, dim=(1, 2))
        reconstruction_errors = mse.numpy()
    
    # Set threshold at 95th percentile
    threshold = np.percentile(reconstruction_errors, 95)
    
    # Map sequence-level predictions back to individual logs
    # Each log appears in multiple sequences, so we average its anomaly scores
    log_errors = np.zeros(len(df))
    log_counts = np.zeros(len(df))
    
    for i, error in enumerate(reconstruction_errors):
        for j in range(sequence_length):
            log_idx = i + j
            log_errors[log_idx] += error
            log_counts[log_idx] += 1
    
    log_errors = log_errors / log_counts
    predictions = ["anomaly" if err > threshold else "normal" for err in log_errors]
    
    df["prediction"] = predictions
    return df, model

# -----------------------------
# 6. Run the pipeline
# -----------------------------
logs = read_journal_logs(45000)              # Read last 50000 logs
df_features = extract_numeric_features(logs)   # Extract numeric features

# Train with sequences - LSTM learns patterns across 10 consecutive logs
df_result, model = train_anomaly_model(df_features, sequence_length=10)

# Filter only anomalies
anomalies = df_result[df_result["prediction"] == "anomaly"]

# Print first 20 anomalies (or all if fewer)
print(anomalies.head(20))

# Print total number of anomalies
print(f"\nTotal anomalies detected: {len(anomalies)}")

