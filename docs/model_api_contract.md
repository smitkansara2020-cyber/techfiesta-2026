# SequenceAttentionRiskModel API Contract

> Scope: AI-layer inference contract (`src/risk_model.py` + `src/sensor_guard.py`). Dashboard/frontend HTTP routes are out of scope.

## 1. Input Schema

`SequenceAttentionRiskModel.predict_full(sensor_readings, n_mc_samples=25, run_mc=False, mc_alert_threshold=0.50)`

Accepts `sensor_readings: List[SensorReading]` (chronological, up to `block_size = 72` hourly steps; shorter sequences are left-padded with zeros).

Each `SensorReading` provides:
| Field | Type | Normalization / Bounds |
|---|---|---|
| `timestamp` | `datetime` (ISO 8601) | Chronological step timestamp |
| `air_temperature_c` | `float` | `(x - 20.0) / 10.0` (guard bounds `[-10.0, 55.0]`) |
| `relative_humidity_pct` | `float` | `(x - 50.0) / 50.0` (guard bounds `[5.0, 100.0]`) |
| `leaf_wetness_minutes` | `float` | `x / 60.0` (guard bounds `[0.0, 60.0]`) |
| `soil_moisture_pct` | `float` | `(x - 30.0) / 20.0` (guard bounds `[0.0, 100.0]`) |
| `solar_radiation_w_m2` | `Optional[float]` | `(x or 0.0) / 800.0` (guard bounds `[0.0, 1400.0]`) |

## 2. Output Schema

```json
{
  "raw_risk": 0.7812,
  "calibrated_risk": 0.7431,
  "mean_risk": 0.7395,
  "std_dev": 0.0214,
  "ci_lower": 0.7012,
  "ci_upper": 0.7810,
  "confidence_rating": "high",
  "attention_saliency": {
    "importance_array": [0.0041, "... (length 72)"],
    "peak_offset": -1,
    "peak_timestamp": "2026-11-22T12:00:00",
    "top_critical_hour_offsets": [-1, -2, -14, -15, -3],
    "timestamp_mapping": [
      {"offset": -72, "timestamp": "2026-11-19T13:00:00", "weight": 0.0041},
      {"offset": -1, "timestamp": "2026-11-22T12:00:00", "weight": 0.1420}
    ],
    "aggregation": "final_layer_mean_across_heads"
  },
  "sensor_guard": {
    "is_healthy": false,
    "total_readings_audited": 72,
    "anomalies_detected": 1,
    "imputed_count": 1,
    "imputed_steps": [4],
    "anomaly_log": ["Step 4: air_temperature_c value 85.0 out of bounds [-10.0, 55.0]."]
  }
}
```

### Field Definitions
- `raw_risk`: Uncalibrated `sigmoid(logit)` in `[0, 1]`.
- `calibrated_risk`: Temperature-scaled `sigmoid(logit / T)` fit on a held-out validation split (`models/calibration_params.json`).
- `mean_risk`, `std_dev`, `ci_lower`, `ci_upper`, `confidence_rating`: Epistemic uncertainty from `n_mc_samples` Monte Carlo dropout passes (`high` if `std_dev <= 0.04`, `moderate` if `<= 0.08`, `low` if `> 0.08`). By default, MC dropout is **alert-trigger-only** (runs when `calibrated_risk >= mc_alert_threshold` or `run_mc=True`).

## 3. Attention Saliency Semantics
- **Aggregation:** Causal self-attention weights are extracted from the **final Transformer block** (`attentions[-1]`, shape `(1, n_head, T, T)`) and **averaged across all `n_head = 4` heads** for the final query token (`row = -1`), then normalized to sum to `1.0`.
- **Offset Convention (`peak_attention_hour_offset = -1`):**
  - `offset = idx - block_size` for `idx in [0, 71]`.
  - **`-1`** (`idx = 71`) = **most recent hour** (the current alert timestamp).
  - **`-2`** (`idx = 70`) = 1 hour before alert.
  - **`-72`** (`idx = 0`) = 71 hours before alert (oldest step in the 72h window).
- **`timestamp_mapping`:** 72-element list aligning each `offset` with its `SensorReading.timestamp` ISO string (`null` for left-padded steps when fewer than 72 readings are supplied).

## 4. SensorSanityGuard Flags & Imputed Steps
`SensorSanityGuard.audit_and_sanitize` runs **inside `_prepare_input_tensor`** prior to every Transformer forward pass:
- `is_healthy` (`bool`): `true` when zero bounds, delta-spike, or frozen-probe anomalies were found.
- `imputed_count` (`int`): Number of time steps clipped/smoothed/imputed.
- `imputed_steps` (`List[int]`): 0-based indices of modified readings in the input sequence.
- `anomaly_log` (`List[str]`): Up to 10 human-readable descriptions of detected hardware faults.
