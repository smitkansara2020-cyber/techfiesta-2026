"""Test suite for core AI model enhancements:
1. Temporal Self-Attention Saliency (Explainable AI)
2. Monte Carlo Dropout Uncertainty Estimation (Epistemic Confidence Intervals)
3. Sensor Sanity & Anomaly Defense Layer
"""

import sys
import os
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.schemas import SensorReading, DeviceStatus
from src.risk_model import SequenceAttentionRiskModel
from src.sensor_guard import SensorSanityGuard


def generate_test_readings(n: int = 72) -> list[SensorReading]:
    now = datetime(2026, 11, 22, 12, 0)
    readings = []
    for i in range(n):
        readings.append(SensorReading(
            reading_id=f"read_{i}",
            farm_id="farm_pilot",
            zone_id="zone_test",
            timestamp=now - timedelta(hours=(n - 1 - i)),
            air_temperature_c=22.0 + (i % 5) * 0.5,
            relative_humidity_pct=85.0 if i > 50 else 60.0,
            leaf_wetness_minutes=45.0 if i > 50 else 5.0,
            soil_moisture_pct=32.0,
            solar_radiation_w_m2=200.0,
            device_status=DeviceStatus.OK
        ))
    return readings


def test_temporal_attention_saliency():
    print("[*] Testing Temporal Attention Saliency (XAI)...")
    model = SequenceAttentionRiskModel()
    readings = generate_test_readings(72)
    
    attn_info = model.get_temporal_attention(readings)
    assert "temporal_weights" in attn_info, "Missing temporal_weights"
    assert len(attn_info["temporal_weights"]) == 72, f"Expected 72 weights, got {len(attn_info['temporal_weights'])}"
    assert abs(sum(attn_info["temporal_weights"]) - 1.0) < 0.02, "Temporal weights should sum to ~1.0"
    assert "top_critical_hour_offsets" in attn_info, "Missing top_critical_hour_offsets"
    assert len(attn_info["top_critical_hour_offsets"]) == 5, "Expected top 5 critical hours"
    assert "peak_attention_hour_offset" in attn_info, "Missing peak_attention_hour_offset"
    assert -72 <= attn_info["peak_attention_hour_offset"] <= -1, "Offset must be in [-72, -1]"
    assert attn_info["aggregation"] == "final_layer_mean_across_heads"
    ts_map = attn_info["timestamp_mapping"]
    assert len(ts_map) == 72, "Expected 72 timestamp_mapping entries"
    assert ts_map[-1]["offset"] == -1 and ts_map[-1]["timestamp"] == readings[-1].timestamp.isoformat()
    assert ts_map[0]["offset"] == -72 and ts_map[0]["timestamp"] == readings[0].timestamp.isoformat()
    # Short sequence left-padding check
    short_attn = model.get_temporal_attention(readings[-10:])
    assert len(short_attn["timestamp_mapping"]) == 72
    assert short_attn["timestamp_mapping"][0]["timestamp"] is None
    assert short_attn["timestamp_mapping"][-1]["timestamp"] == readings[-1].timestamp.isoformat()
    assert 0.0 <= attn_info["risk_score"] <= 1.0, "Risk score must be in [0, 1]"
    print(f"[OK] Temporal Attention passed! Peak focus at hour offset: {attn_info['peak_attention_hour_offset']} ({attn_info['peak_timestamp']})")


def test_monte_carlo_uncertainty():
    print("[*] Testing Monte Carlo Dropout Uncertainty Estimation...")
    model = SequenceAttentionRiskModel()
    readings = generate_test_readings(72)
    
    mc_res = model.predict_with_uncertainty(readings, n_samples=20, confidence_level=0.95)
    assert "mean_risk" in mc_res, "Missing mean_risk"
    assert "std_deviation" in mc_res, "Missing std_deviation"
    assert "ci_lower" in mc_res, "Missing ci_lower"
    assert "ci_upper" in mc_res, "Missing ci_upper"
    assert mc_res["ci_lower"] <= mc_res["ci_upper"], "CI lower must be <= CI upper"
    assert mc_res["confidence_rating"] in ["high", "moderate", "low"], "Invalid confidence rating"
    print(f"[OK] Monte Carlo Uncertainty passed! Mean: {mc_res['mean_risk']} +- {mc_res['std_deviation']} [CI: {mc_res['ci_lower']} - {mc_res['ci_upper']}], Rating: {mc_res['confidence_rating']}")


def test_sensor_sanity_guard():
    print("[*] Testing Sensor Sanity & Anomaly Defense Layer...")
    guard = SensorSanityGuard(stuck_tolerance_window=4)
    readings = generate_test_readings(10)
    
    # Inject physical hardware anomalies
    readings[2].air_temperature_c = 85.0   # Out of bounds (>55C)
    readings[4].soil_moisture_pct = -15.0  # Out of bounds (<0%)
    readings[6].air_temperature_c = 42.0   # Rate-of-change spike from 22C
    # Freeze last 4 readings
    for k in range(6, 10):
        readings[k].air_temperature_c = 25.0

    sanitized, report = guard.audit_and_sanitize(readings)
    assert not report["is_healthy"], "Guard should have flagged anomalies"
    assert report["anomalies_detected"] >= 3, f"Expected >=3 anomalies, got {report['anomalies_detected']}"
    assert report["imputed_count"] >= 2, f"Expected >=2 imputed steps, got {report['imputed_count']}"
    
    # Verify sanitized bounds
    for r in sanitized:
        assert -10.0 <= r.air_temperature_c <= 55.0, f"Unsanitized temp: {r.air_temperature_c}"
        assert 0.0 <= r.soil_moisture_pct <= 100.0, f"Unsanitized moisture: {r.soil_moisture_pct}"

    print(f"[OK] Sensor Sanity Guard passed! Detected {report['anomalies_detected']} hardware faults, imputed {report['imputed_count']} steps.")


def test_sensor_guard_wired_into_inference():
    print("[*] Testing SensorSanityGuard wired into Transformer inference path...")
    model = SequenceAttentionRiskModel()
    readings = generate_test_readings(72)
    clean_prob, _ = model.predict_risk(readings)
    assert model.last_guard_report["is_healthy"] is True

    # Inject extreme out-of-bounds hardware faults
    corrupted = [r.model_copy() for r in readings]
    corrupted[10].air_temperature_c = 999.0
    corrupted[25].soil_moisture_pct = -50.0

    full_out = model.predict_full(corrupted, n_mc_samples=5, run_mc=False)
    guard = full_out["sensor_guard"]
    assert guard["is_healthy"] is False, "Inference guard should flag corrupted readings"
    assert guard["imputed_count"] >= 2, f"Expected >=2 imputed steps, got {guard['imputed_count']}"
    assert 10 in guard["imputed_steps"] and 25 in guard["imputed_steps"], f"Missing imputed indices: {guard['imputed_steps']}"
    assert 0.0 <= full_out["raw_risk"] <= 1.0 and 0.0 <= full_out["calibrated_risk"] <= 1.0
    print(f"[OK] End-to-end Guard->Transformer passed! Imputed steps={guard['imputed_steps']}, clean_prob={clean_prob}, guarded_raw={full_out['raw_risk']}")


if __name__ == "__main__":
    test_temporal_attention_saliency()
    test_monte_carlo_uncertainty()
    test_sensor_sanity_guard()
    test_sensor_guard_wired_into_inference()
    print("\n[ALL AI MODEL ENHANCEMENT TESTS PASSED]")
