"""Automated integration tests for Phase 3 (Time-series Attention Risk Model) and Phase 4 (Multimodal Fusion)."""

from datetime import datetime, timedelta
import torch
import numpy as np

from src.schemas import (
    SensorReading, DeviceStatus, VisionInferenceResult, ScoutInspection, FindingType
)
from src.risk_model import TomCastRuleBaseline, ClassicalMLBaseline, SequenceAttentionRiskModel
from src.multimodal_fusion import (
    DiurnalBaselineLearner, MultimodalFusionNetwork, FarmCalibrator, AlertDecisionEngine
)


def test_tomcast_rule():
    readings = []
    base_time = datetime(2026, 6, 1, 0, 0)
    for h in range(24):
        readings.append(SensorReading(
            reading_id=f"r_{h}",
            farm_id="farm_test",
            zone_id="zone_1",
            timestamp=base_time + timedelta(hours=h),
            air_temperature_c=23.0,
            relative_humidity_pct=95.0,
            leaf_wetness_minutes=50.0, # 24 wet hours at 23C -> DSV should be max 4
            soil_moisture_pct=35.0,
            device_status=DeviceStatus.OK
        ))

    dsv_result = TomCastRuleBaseline.calculate_hourly_dsv(readings)
    assert dsv_result["cumulative_dsv"] == 4
    assert dsv_result["risk_level"] == "high"
    assert dsv_result["wet_hours"] == 24


def test_classical_ml_baseline():
    readings = [
        SensorReading(
            reading_id=f"r_{h}",
            farm_id="farm_test",
            zone_id="zone_1",
            timestamp=datetime(2026, 6, 1, h, 0),
            air_temperature_c=22.0 + (h % 3),
            relative_humidity_pct=80.0,
            leaf_wetness_minutes=20.0,
            soil_moisture_pct=30.0,
            device_status=DeviceStatus.OK
        ) for h in range(12)
    ]
    feats = ClassicalMLBaseline.extract_features(readings)
    assert len(feats) == 10
    model = ClassicalMLBaseline()
    risk = model.predict_risk(feats)
    assert 0.0 <= risk <= 1.0


def test_sequence_attention_transformer():
    model = SequenceAttentionRiskModel(input_dim=5, n_embd=64, n_head=4, n_layer=2, block_size=72)
    dummy_input = torch.randn(2, 48, 5) # Batch=2, Time=48, Dim=5
    logits, emb = model(dummy_input)
    assert logits.shape == (2, 1)
    assert emb.shape == (2, 64)

    # Test inference on SensorReading list
    base_ts = datetime(2026, 6, 1, 0, 0)
    readings = [
        SensorReading(
            reading_id=f"r_{h}",
            farm_id="farm_test",
            zone_id="zone_1",
            timestamp=base_ts + timedelta(hours=h),
            air_temperature_c=25.0,
            relative_humidity_pct=85.0,
            leaf_wetness_minutes=45.0,
            soil_moisture_pct=28.0,
            solar_radiation_w_m2=400.0,
            device_status=DeviceStatus.OK
        ) for h in range(30)
    ]
    prob, emb_vec = model.predict_risk(readings)
    assert 0.0 <= prob <= 1.0
    assert len(emb_vec) == 64


def test_multimodal_fusion_and_calibration():
    engine = AlertDecisionEngine(farm_id="farm_pilot")
    
    # 1. Train diurnal baseline
    train_readings = [
        SensorReading(
            reading_id=f"r_{h}",
            farm_id="farm_pilot",
            zone_id="zone_1",
            timestamp=datetime(2026, 6, 1, h % 24, 0),
            air_temperature_c=20.0 + (h % 5),
            relative_humidity_pct=60.0,
            leaf_wetness_minutes=10.0,
            soil_moisture_pct=25.0,
            device_status=DeviceStatus.OK
        ) for h in range(48)
    ]
    engine.baseline_learner.update_with_readings(train_readings)

    # 2. Mock high-risk scenario
    vis_res = VisionInferenceResult(
        image_id="img_01",
        zone_id="zone_1",
        timestamp=datetime(2026, 6, 3, 11, 0),
        target_crop="Tomato",
        target_disease="Early Blight",
        target_pest="Whitefly",
        symptom_detected=False, # Pre-symptomatic!
        symptom_confidence=0.15,
        symptom_uncertain=False,
        pest_count=18,
        pest_boxes=[],
        vision_embedding=[0.05] * 576
    )

    dsv_metrics = {"cumulative_dsv": 3, "wet_hours": 15, "rule_risk_score": 0.75}
    alert = engine.evaluate_zone(
        zone_id="zone_1",
        timestamp=datetime(2026, 6, 3, 11, 0),
        vision_result=vis_res,
        attention_risk_score=0.82,
        attention_embedding=[0.1] * 64,
        dsv_metrics=dsv_metrics,
        recent_sensor_reading=train_readings[-1]
    )

    assert alert.zone_id == "zone_1"
    assert not alert.visible_symptoms_present
    assert alert.pest_count == 18
    # Pre-symptomatic early warning should provide lead time estimate
    assert alert.estimated_lead_time_days is not None
    assert alert.estimated_lead_time_days > 0


if __name__ == "__main__":
    test_tomcast_rule()
    print("TomCast rule test passed!")
    test_classical_ml_baseline()
    print("Classical ML baseline test passed!")
    test_sequence_attention_transformer()
    print("Sequence Attention Transformer test passed!")
    test_multimodal_fusion_and_calibration()
    print("Multimodal Fusion & Alert Engine test passed!")
    print("ALL PHASE 3 & 4 TESTS PASSED!")
