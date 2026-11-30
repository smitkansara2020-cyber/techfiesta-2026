"""Tests for probability calibration (TemperatureScaler, ECE, Brier score, predict_full)."""

import os
import sys
import numpy as np
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.schemas import SensorReading, DeviceStatus
from src.risk_model import (
    SequenceAttentionRiskModel,
    TemperatureScaler,
    compute_calibration_metrics,
)


def test_temperature_scaler_and_metrics():
    rng = np.random.default_rng(42)
    logits = rng.normal(0.0, 2.5, size=200)
    true_probs = 1.0 / (1.0 + np.exp(-logits * 0.6))
    labels = rng.binomial(1, true_probs).astype(np.float64)

    raw_probs = 1.0 / (1.0 + np.exp(-logits))
    raw_m = compute_calibration_metrics(raw_probs, labels, n_bins=10)

    scaler = TemperatureScaler(temperature=1.0)
    t_fit = scaler.fit(logits[:100], labels[:100])
    cal_probs = scaler.transform_logits(logits[100:])
    cal_m = compute_calibration_metrics(cal_probs, labels[100:], n_bins=10)

    assert 0.0 <= raw_m["ece"] <= 1.0
    assert 0.0 <= cal_m["ece"] <= 1.0
    assert 0.0 <= cal_m["brier_score"] <= 1.0
    assert len(cal_m["reliability_bins"]) == 10
    assert t_fit > 0.0
    print(f"[OK] Calibration test passed! T={t_fit:.3f}, ECE={cal_m['ece']:.4f}, Brier={cal_m['brier_score']:.4f}")


def test_predict_full_returns_raw_and_calibrated():
    model = SequenceAttentionRiskModel()
    now = datetime(2026, 11, 22, 12, 0)
    readings = [
        SensorReading(
            reading_id=f"r_{i}",
            farm_id="farm_pilot",
            zone_id="zone_1",
            timestamp=now - timedelta(hours=(71 - i)),
            air_temperature_c=23.0,
            relative_humidity_pct=88.0,
            leaf_wetness_minutes=50.0,
            soil_moisture_pct=35.0,
            solar_radiation_w_m2=150.0,
            device_status=DeviceStatus.OK,
        )
        for i in range(72)
    ]
    out = model.predict_full(readings, n_mc_samples=10, run_mc=True)
    for k in ["raw_risk", "calibrated_risk", "mean_risk", "std_dev", "ci_lower", "ci_upper", "confidence_rating", "attention_saliency", "sensor_guard"]:
        assert k in out, f"Missing key {k}"
    assert 0.0 <= out["raw_risk"] <= 1.0
    assert 0.0 <= out["calibrated_risk"] <= 1.0
    print(f"[OK] predict_full contract passed! raw={out['raw_risk']}, calibrated={out['calibrated_risk']}")


if __name__ == "__main__":
    test_temperature_scaler_and_metrics()
    test_predict_full_returns_raw_and_calibrated()
    print("[ALL CALIBRATION TESTS PASSED]")
