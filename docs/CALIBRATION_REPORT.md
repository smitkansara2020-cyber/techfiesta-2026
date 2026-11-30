# Probability Calibration Report

- **Method:** Temperature Scaling (`sigmoid(logit / T)`)
- **Fitted Temperature `T`:** `0.6937` (fit on 346 val samples, evaluated on 346 held-out samples)

## Summary Metrics (Held-Out Validation Split)

| Metric | Uncalibrated (Raw) | Calibrated (Temperature Scaling) |
|---|---:|---:|
| **ECE (10 bins)** | `0.09099` | `0.05336` |
| **Brier Score** | `0.05386` | `0.05346` |

## Reliability Diagram (Calibrated)

| Confidence Bin | Count | Avg Confidence | Empirical Accuracy |
|---|---:|---:|---:|
| `[0.0, 0.1]` | 307 | 0.0352 | 0.0163 |
| `[0.1, 0.2]` | 1 | 0.1850 | 0.0000 |
| `[0.2, 0.3]` | 0 | — | — |
| `[0.3, 0.4]` | 1 | 0.3657 | 1.0000 |
| `[0.4, 0.5]` | 0 | — | — |
| `[0.5, 0.6]` | 2 | 0.5357 | 0.5000 |
| `[0.6, 0.7]` | 4 | 0.6593 | 0.2500 |
| `[0.7, 0.8]` | 13 | 0.7454 | 0.5385 |
| `[0.8, 0.9]` | 18 | 0.8583 | 0.4444 |
| `[0.9, 1.0]` | 0 | — | — |
