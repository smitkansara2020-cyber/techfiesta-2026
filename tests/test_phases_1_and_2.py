"""Automated integration tests and demonstration for Phase 1 and Phase 2."""

import os
import shutil
from datetime import datetime, timezone

from src.schemas import (
    SensorReading, CameraCapture, ScoutInspection,
    FindingType, DeviceStatus, VisionInferenceResult
)
from src.database import FarmDatabase
from src.simulator import FarmSimulator
from src.vision import VisionPipeline, ImageQualityChecker, WhiteflyPestDetector


def test_schema_serialization():
    reading = SensorReading(
        reading_id="r1",
        farm_id="farm_01",
        zone_id="zone_01",
        timestamp=datetime(2026, 6, 1, 10, 0, 0),
        air_temperature_c=24.5,
        relative_humidity_pct=78.2,
        leaf_wetness_minutes=45.0,
        soil_moisture_pct=32.0,
        device_status=DeviceStatus.OK
    )
    assert reading.air_temperature_c == 24.5
    json_data = reading.model_dump_json()
    assert "leaf_wetness_minutes" in json_data


def test_farm_simulator_and_database():
    test_db_path = "test_farm.db"
    if os.path.exists(test_db_path):
        os.remove(test_db_path)
    
    db = FarmDatabase(db_path=test_db_path)
    sim = FarmSimulator(farm_id="pilot_farm", num_zones=4, seed=123)

    start_date = datetime(2026, 6, 1, 0, 0, 0)
    readings, captures, inspections = sim.generate_season_data(
        start_date=start_date,
        num_days=3,
        outbreak_zone="zone_1",
        outbreak_day=2,
        image_dir="data/test_images"
    )

    assert len(readings) == 3 * 24 * 4  # 3 days * 24 hours * 4 zones
    assert len(captures) == 3 * 4       # 1 per day per zone
    assert len(inspections) > 0

    # Insert into database
    db.insert_sensor_readings(readings)
    for c in captures:
        db.insert_camera_capture(c)
    for ins in inspections:
        db.insert_scout_inspection(ins)

    # Query back
    fetched_readings = db.get_sensor_history(zone_id="zone_1")
    assert len(fetched_readings) == 72
    latest_cam = db.get_latest_camera_capture("zone_1")
    assert latest_cam is not None
    assert os.path.exists(latest_cam.image_path)

    # Clean up test DB and images
    try:
        if os.path.exists(test_db_path):
            os.remove(test_db_path)
    except Exception:
        pass
    if os.path.exists("data/test_images"):
        shutil.rmtree("data/test_images", ignore_errors=True)


def test_vision_pipeline():
    test_img_dir = "data/test_vision"
    os.makedirs(test_img_dir, exist_ok=True)
    sim = FarmSimulator()
    
    healthy_img_path = os.path.join(test_img_dir, "healthy.jpg")
    symptom_img_path = os.path.join(test_img_dir, "symptomatic.jpg")
    blurred_img_path = os.path.join(test_img_dir, "blurred.jpg")

    sim._generate_synthetic_image(healthy_img_path, has_symptoms=False, pest_count=0)
    sim._generate_synthetic_image(symptom_img_path, has_symptoms=True, pest_count=15)
    sim._generate_synthetic_image(blurred_img_path, has_symptoms=False, pest_count=0, blur=True)

    # 1. Quality Gate Check
    is_usable, issues = ImageQualityChecker.assess_quality(blurred_img_path)
    assert not is_usable
    assert "blurred" in issues

    is_usable_clean, issues_clean = ImageQualityChecker.assess_quality(healthy_img_path)
    assert is_usable_clean
    assert len(issues_clean) == 0

    # 2. Whitefly Pest Detection
    pest_count, boxes = WhiteflyPestDetector.detect_pests(symptom_img_path)
    assert pest_count > 5
    assert len(boxes) == pest_count

    # 3. Full Vision Pipeline
    pipeline = VisionPipeline()
    result = pipeline.analyze_capture(
        image_path=symptom_img_path,
        image_id="img_test_01",
        zone_id="zone_1",
        timestamp=datetime.now()
    )
    assert result.target_crop == "Tomato"
    assert result.pest_count == pest_count
    assert result.vision_embedding is not None
    assert len(result.vision_embedding) == 576

    # Clean up
    if os.path.exists(test_img_dir):
        shutil.rmtree(test_img_dir)


if __name__ == "__main__":
    test_schema_serialization()
    print("Schema serialization test passed!")
    test_farm_simulator_and_database()
    print("Farm simulator and database test passed!")
    test_vision_pipeline()
    print("Vision pipeline test passed!")
    print("ALL TESTS PASSED SUCCESSFULLY!")
