# EV Charging Station Anomaly Detection

This repository contains an unsupervised anomaly detection workflow for EV charging station event logs using Isolation Forest.

## Repository Contents

- `notebook.ipynb`: EDA, feature engineering, model training, and evaluation
- `predict.py`: inference script for scoring new log files
- `charging_logs.csv`: input dataset used for analysis and model training
- `REPORT.md`: technical report
- `AI_USAGE.md`: AI tool usage documentation
- `requirements.txt`: Python dependencies

## Setup

```bash
pip install -r requirements.txt
```

## Training

Open `notebook.ipynb` and run it from top to bottom.

The notebook generates the inference artifacts required by `predict.py`:

- `model.pkl`
- `scaler.pkl`
- `station_stats.json`
- `feature_cols.json`

These files are generated locally and are not committed to the repository.

## Inference

After generating the model artifacts, run:

```bash
python predict.py --input new_logs.csv --output predictions.csv
```

The output file contains the original input rows plus:

- `is_anomaly`: `1` for anomalous events, `0` otherwise
- `anomaly_score`: model score where more negative values indicate stronger anomalies

## Input Schema

The inference script expects a CSV with these columns:

| Column | Type | Description |
|---|---|---|
| `station_id` | string | Charger identifier |
| `timestamp` | datetime | Event timestamp (UTC) |
| `session_id` | string | Session identifier |
| `voltage` | float | Voltage reading (V) |
| `current` | float | Current reading (A) |
| `power_kw` | float | Power delivered (kW) |
| `temperature_c` | float | Internal temperature (C) |
| `duration_sec` | int | Event duration (seconds) |
| `energy_kwh` | float | Energy delivered (kWh) |
| `error_code` | int | Error code (`0` = none) |
| `message` | string | Log message |

## Notes

- The notebook trains the final model and saves all inference artifacts.
- For stations not seen during training, the inference pipeline falls back to a global baseline for station-level z-score features.
- `predictions.csv` is a generated output and is not tracked in git.
