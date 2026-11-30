"""Fit temperature scaling on a held-out validation split and write calibration report."""

import json
import os
import sys
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.risk_model import (
    SequenceAttentionRiskModel,
    TemperatureScaler,
    compute_calibration_metrics,
)
from src.train_attention_model import generate_synthetic_training_corpus


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    _, val_dataset = generate_synthetic_training_corpus(num_farms=8, num_days_per_farm=21)
    model = SequenceAttentionRiskModel()
    model.eval()

    logits_list = []
    labels_list = []
    with torch.no_grad():
        for seq, lbl in val_dataset:
            logit, _ = model.forward(seq.unsqueeze(0))
            logits_list.append(float(logit.item()))
            labels_list.append(float(lbl.item()))

    logits = np.array(logits_list, dtype=np.float64)
    labels = np.array(labels_list, dtype=np.float64)
    raw_probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    # Fit temperature scaling on first half of validation split, evaluate on second half
    mid = len(logits) // 2
    scaler = TemperatureScaler(temperature=1.0)
    best_t = scaler.fit(logits[:mid], labels[:mid])

    cal_probs_eval = scaler.transform_logits(logits[mid:])
    raw_probs_eval = raw_probs[mid:]
    eval_labels = labels[mid:]

    raw_metrics = compute_calibration_metrics(raw_probs_eval, eval_labels)
    cal_metrics = compute_calibration_metrics(cal_probs_eval, eval_labels)

    os.makedirs("models", exist_ok=True)
    with open("models/calibration_params.json", "w", encoding="utf-8") as f:
        json.dump({"method": "temperature_scaling", "temperature": round(best_t, 5)}, f, indent=2)

    os.makedirs("docs", exist_ok=True)
    lines = [
        "# Probability Calibration Report",
        "",
        f"- **Method:** Temperature Scaling (`sigmoid(logit / T)`)",
        f"- **Fitted Temperature `T`:** `{best_t:.4f}` (fit on {mid} val samples, evaluated on {len(eval_labels)} held-out samples)",
        "",
        "## Summary Metrics (Held-Out Validation Split)",
        "",
        "| Metric | Uncalibrated (Raw) | Calibrated (Temperature Scaling) |",
        "|---|---:|---:|",
        f"| **ECE (10 bins)** | `{raw_metrics['ece']:.5f}` | `{cal_metrics['ece']:.5f}` |",
        f"| **Brier Score** | `{raw_metrics['brier_score']:.5f}` | `{cal_metrics['brier_score']:.5f}` |",
        "",
        "## Reliability Diagram (Calibrated)",
        "",
        "| Confidence Bin | Count | Avg Confidence | Empirical Accuracy |",
        "|---|---:|---:|---:|",
    ]
    for b in cal_metrics["reliability_bins"]:
        conf_s = f"{b['avg_confidence']:.4f}" if b["avg_confidence"] is not None else "—"
        acc_s = f"{b['empirical_accuracy']:.4f}" if b["empirical_accuracy"] is not None else "—"
        lines.append(f"| `{b['bin']}` | {b['count']} | {conf_s} | {acc_s} |")

    with open("docs/CALIBRATION_REPORT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Fitted T={best_t:.4f} | Raw ECE={raw_metrics['ece']:.5f} -> Cal ECE={cal_metrics['ece']:.5f} | Raw Brier={raw_metrics['brier_score']:.5f} -> Cal Brier={cal_metrics['brier_score']:.5f}")


if __name__ == "__main__":
    main()
