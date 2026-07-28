"""
generate_data.py
-----------------
Generates a synthetic fiber-optic-style sensor time series (e.g. vibration
or temperature readings) that mimics real-world monitoring data:

    normal signal = cyclical pattern (sine wave)  +  random sensor noise
    a handful of anomalies (sudden spikes/drops) are injected at random
    points in time to simulate real fault events (leak, impact, intrusion).

The output is saved as a CSV with a proper datetime index, so it can be
used directly for time-series analysis (rolling statistics, resampling,
forecasting, etc.).

Run:
    python generate_data.py
"""

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------------
np.random.seed(42)                 # reproducible results
N_POINTS = 1000                    # number of sensor readings
START_TIME = "2026-07-01 00:00:00" # start of the monitoring window
FREQ = "min"                       # one reading per minute
N_ANOMALIES = 12                   # how many anomalies to inject

# ----------------------------------------------------------------------
# 2. Build the timestamp index
# ----------------------------------------------------------------------
timestamps = pd.date_range(start=START_TIME, periods=N_POINTS, freq=FREQ)

# ----------------------------------------------------------------------
# 3. Build the "normal" signal
#    - a smooth cyclical component (like temperature/vibration drift)
#    - plus small random sensor noise
# ----------------------------------------------------------------------
t = np.arange(N_POINTS)
baseline = 25 + 3 * np.sin(2 * np.pi * t / 150)      # slow cyclical drift
noise = np.random.normal(loc=0, scale=0.5, size=N_POINTS)
signal = baseline + noise

# ----------------------------------------------------------------------
# 4. Inject random anomalies (sudden spikes or drops)
# ----------------------------------------------------------------------
anomaly_indices = np.random.choice(
    np.arange(50, N_POINTS - 50), size=N_ANOMALIES, replace=False
)

is_injected_anomaly = np.zeros(N_POINTS, dtype=bool)

for idx in anomaly_indices:
    direction = np.random.choice([1, -1])          # spike up or drop down
    magnitude = np.random.uniform(4, 8)             # how large the fault is
    signal[idx] += direction * magnitude
    is_injected_anomaly[idx] = True

# ----------------------------------------------------------------------
# 5. Assemble into a DataFrame and save
# ----------------------------------------------------------------------
df = pd.DataFrame({
    "timestamp": timestamps,
    "sensor_reading": np.round(signal, 3),
    "is_injected_anomaly": is_injected_anomaly,   # ground truth, for evaluation only
})

df.to_csv("output/sensor_data.csv", index=False)

print(f"Generated {N_POINTS} readings from {START_TIME}")
print(f"Injected {N_ANOMALIES} synthetic anomalies at indices: {sorted(anomaly_indices.tolist())}")
print("Saved to output/sensor_data.csv")
