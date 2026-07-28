"""
anomaly_detection.py
---------------------
Time-series anomaly detection on sensor data using a rolling
mean/standard-deviation threshold (a classic statistical technique
for real-time signal monitoring).

Technique:
    1. Load the time-indexed sensor readings.
    2. Compute a rolling mean and rolling standard deviation over a
       moving time window (this is the "time-series" part -- it uses
       the temporal order and neighbourhood of each point, not just
       its isolated value).
    3. Flag any point whose distance from the rolling mean exceeds
       N standard deviations as an anomaly.
    4. Evaluate against the injected ground-truth anomalies.
    5. Plot the signal with anomalies highlighted.

Run:
    python anomaly_detection.py
"""

import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------------
WINDOW = 20          # rolling window size (number of readings)
THRESHOLD = 3.0       # flag points beyond N standard deviations

# ----------------------------------------------------------------------
# 2. Load data
# ----------------------------------------------------------------------
df = pd.read_csv("output/sensor_data.csv", parse_dates=["timestamp"])
df = df.set_index("timestamp")

# ----------------------------------------------------------------------
# 3. Rolling statistics (the core time-series step)
# ----------------------------------------------------------------------
df["rolling_mean"] = df["sensor_reading"].rolling(window=WINDOW, center=True).mean()
df["rolling_std"] = df["sensor_reading"].rolling(window=WINDOW, center=True).std()

df["deviation"] = (df["sensor_reading"] - df["rolling_mean"]).abs()
df["z_score"] = df["deviation"] / df["rolling_std"]

# ----------------------------------------------------------------------
# 4. Flag anomalies
# ----------------------------------------------------------------------
df["predicted_anomaly"] = df["z_score"] > THRESHOLD

# ----------------------------------------------------------------------
# 5. Evaluate against ground truth (only possible because this is
#    synthetic data -- in a real deployment you would not have this)
# ----------------------------------------------------------------------
true_positives = ((df["predicted_anomaly"]) & (df["is_injected_anomaly"])).sum()
false_positives = ((df["predicted_anomaly"]) & (~df["is_injected_anomaly"])).sum()
false_negatives = ((~df["predicted_anomaly"]) & (df["is_injected_anomaly"])).sum()
total_injected = df["is_injected_anomaly"].sum()
total_flagged = df["predicted_anomaly"].sum()

precision = true_positives / total_flagged if total_flagged else 0
recall = true_positives / total_injected if total_injected else 0

print("=" * 55)
print("ANOMALY DETECTION SUMMARY")
print("=" * 55)
print(f"Rolling window size       : {WINDOW} readings")
print(f"Z-score threshold         : {THRESHOLD}")
print(f"Total readings            : {len(df)}")
print(f"Injected anomalies        : {total_injected}")
print(f"Flagged anomalies         : {total_flagged}")
print(f"Correctly detected (TP)   : {true_positives}")
print(f"False alarms (FP)         : {false_positives}")
print(f"Missed anomalies (FN)     : {false_negatives}")
print(f"Precision                 : {precision:.2f}")
print(f"Recall                    : {recall:.2f}")
print("=" * 55)

# ----------------------------------------------------------------------
# 6. Save results
# ----------------------------------------------------------------------
df.to_csv("output/anomaly_results.csv")
print("Full results saved to output/anomaly_results.csv")

# ----------------------------------------------------------------------
# 7. Plot
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(df.index, df["sensor_reading"], label="Sensor Reading", color="#1f77b4", linewidth=1)
ax.plot(df.index, df["rolling_mean"], label=f"Rolling Mean (window={WINDOW})",
        color="orange", linewidth=1.5, linestyle="--")

flagged = df[df["predicted_anomaly"]]
ax.scatter(flagged.index, flagged["sensor_reading"], color="red", s=45,
           zorder=5, label="Detected Anomaly")

ax.set_title("Sensor Time-Series Anomaly Detection (Rolling Z-Score Method)", fontsize=13)
ax.set_xlabel("Timestamp")
ax.set_ylabel("Sensor Reading")
ax.legend(loc="upper right")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("output/anomaly_plot.png", dpi=150)
print("Plot saved to output/anomaly_plot.png")
