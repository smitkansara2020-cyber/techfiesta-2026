# Edge Benchmark Report (`SequenceAttentionRiskModel`)

- **PyTorch:** `2.15.0+cpu` | **CUDA Available:** `False`
- **Runs per variant:** `100` | **MC-Dropout `N`:** `25`

## 1. Latency & Memory (CPU vs GPU, FP32 vs INT8 vs TorchScript vs MC-Dropout)

| Variant | Device | p50 Latency (ms) | p95 Latency (ms) | Peak Traced Mem (KB) |
|---|---|---:|---:|---:|
| FP32 Baseline | CPU | 14.195 | 262.747 | 7.63 |
| TorchScript JIT (Default) | CPU | 3.154 | 6.186 | 4.56 |
| Dynamic INT8 | CPU | 9.057 | 40.931 | 7.65 |
| MC-Dropout (N=25) | CPU | 196.619 | 397.588 | 3.88 |
| FP32 Baseline | GPU | N/A (CUDA unavailable) | N/A | N/A |

> **Edge Policy:** Because MC-Dropout runs `N` stochastic forward passes (~196.619 ms p50 vs 14.195 ms single-pass), **MC-Dropout is alert-trigger-only** (executed only when `calibrated_risk >= mc_alert_threshold` or explicitly requested).

## 2. Quantized INT8 vs FP32 Accuracy Comparison

Evaluated on `519` held-out validation windows:

| Model | Accuracy | F1 Score | Mean Abs Prob Diff vs FP32 |
|---|---:|---:|---:|
| FP32 Baseline | 0.9191 | 0.5625 | 0.0000 |
| Dynamic INT8 | 0.921 | 0.5684 | 0.00110 |

- **Accuracy Drop (FP32 - INT8):** `-0.0019`
- **F1 Drop (FP32 - INT8):** `-0.0059`
