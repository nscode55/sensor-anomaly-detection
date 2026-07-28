# Real-Time Anomaly Detection for Sensor Signal Monitoring

A time-series anomaly detection project that identifies unusual events (spikes,
drops, faults) in continuous sensor data using rolling statistical thresholding.

## Motivation

Fiber-optic and IoT sensor systems generate continuous streams of time-stamped
readings (temperature, vibration, strain, pressure). Detecting abnormal events
in this data — a pipeline leak, structural stress, or equipment fault — requires
analyzing the signal **over time**, not just looking at individual readings in
isolation. This project simulates that scenario end-to-end: generating a
realistic sensor signal, injecting synthetic fault events, and detecting them
using a rolling mean/standard-deviation approach.

## Project Structure

```
sensor_anomaly_detection/
├── generate_data.py        # Creates synthetic sensor time-series data
├── anomaly_detection.py    # Rolling-window anomaly detection + evaluation + plot
├── requirements.txt
├── README.md
└── output/
    ├── sensor_data.csv         # Generated raw signal (created after running generate_data.py)
    ├── anomaly_results.csv     # Signal + rolling stats + detection flags
    └── anomaly_plot.png        # Visualization of detected anomalies
```

## How It Works

1. **Data generation** (`generate_data.py`)
   - Builds a smooth, cyclical baseline signal (representing normal sensor
     drift, e.g. daily temperature cycles) with added random noise.
   - Randomly injects a set of sudden spikes/drops to simulate real fault
     events.
   - Saves the result as a timestamp-indexed CSV.

2. **Anomaly detection** (`anomaly_detection.py`)
   - Computes a **rolling mean** and **rolling standard deviation** over a
     moving time window — this is the core time-series technique, since it
     uses each point's temporal neighborhood rather than treating readings
     independently.
   - Flags any reading whose deviation from the rolling mean exceeds a
     chosen z-score threshold (default: 3 standard deviations) as an
     anomaly.
   - Evaluates detection performance (precision/recall) against the known
     injected anomalies.
   - Plots the signal with detected anomalies highlighted.

## Usage

```bash
pip install -r requirements.txt
python generate_data.py
python anomaly_detection.py
```

Output plot and result CSVs are written to the `output/` folder.

## Example Output

The detection summary printed to console includes:
- Number of injected vs. flagged anomalies
- True positives, false positives, false negatives
- Precision and recall

The generated plot (`output/anomaly_plot.png`) shows the raw sensor signal,
its rolling mean, and all detected anomalies marked in red.

## Possible Extensions

- Replace the z-score threshold with an adaptive/exponentially-weighted
  moving average (EWMA) for faster response to regime changes.
- Apply to real public sensor datasets (e.g. NASA's SMAP/MSL anomaly
  detection benchmark).
- Compare against a forecasting-based approach (ARIMA / Prophet): predict
  the next value and flag large forecast errors as anomalies.

## Tech Stack

Python, Pandas, NumPy, Matplotlib
