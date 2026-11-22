"""Command-line interface (CLI) to trigger on-demand camera captures, test sensor faults, and export reports."""

import argparse
import sys
import os
import json
from datetime import datetime

from src.database import FarmDatabase
from src.schemas import CameraCapture, SensorReading, DeviceStatus
from src.vision import VisionPipeline
from src.risk_model import TomCastRuleBaseline, SequenceAttentionRiskModel
from src.multimodal_fusion import AlertDecisionEngine
from src.grower_assistant import GrowerAssistant
from src.simulator import FarmSimulator


def trigger_retake(zone_id: str):
    """Simulates an on-demand camera capture triggered by grower or scout."""
    print(f"\n[CAMERA COMMAND] Sending on-demand capture command to Camera #{zone_id}...")
    sim = FarmSimulator()
    os.makedirs("data/orchestrator_images", exist_ok=True)
    img_filename = f"{zone_id}_ondemand_{int(datetime.now().timestamp())}.jpg"
    img_path = os.path.join("data/orchestrator_images", img_filename)

    sim._generate_synthetic_image(img_path, has_symptoms=False, pest_count=2, blur=False)
    
    db = FarmDatabase("farm_pipeline.db")
    capture = CameraCapture(
        image_id=f"img_ondemand_{int(datetime.now().timestamp())}",
        farm_id="farm_pilot",
        zone_id=zone_id,
        camera_id=f"cam_{zone_id}",
        timestamp=datetime.now(),
        image_path=img_path,
        distance_cm=40.0,
        is_usable=True,
        quality_issues=[]
    )
    db.insert_camera_capture(capture)
    print(f"[OK] New capture stored: {img_path}")
    
    # Run vision analysis
    vision = VisionPipeline()
    res = vision.analyze_capture(img_path, capture.image_id, zone_id, capture.timestamp)
    print(f"[VISION RESULT] Symptoms detected: {res.symptom_detected} (conf: {res.symptom_confidence}) | Pests: {res.pest_count}")


def generate_scout_audit_report():
    """Generates an audit report summarizing alert accuracy, lead time, and scout outcomes."""
    db = FarmDatabase("farm_pipeline.db")
    inspections = db.get_scout_inspections(farm_id="farm_pilot")
    print("\n" + "=" * 65)
    print("FIELD SCOUTING & ALERT AUDIT LOG")
    print("=" * 65)
    print(f"Total historical inspections recorded: {len(inspections)}")
    
    confirmed = [i for i in inspections if i.target_found]
    clean = [i for i in inspections if not i.target_found]
    print(f"- Confirmed target findings: {len(confirmed)}")
    print(f"- Clean canopy checks: {len(clean)}")
    
    print("\nRecent 5 Inspections:")
    for ins in inspections[-5:]:
        status = "CONFIRMED" if ins.target_found else "CLEAN"
        print(f"  [{ins.timestamp.strftime('%Y-%m-%d %H:%M')}] Zone: {ins.zone_id:8s} | Finding: {status:10s} | Scout: {ins.scout_id}")
    print("=" * 65)


def export_pilot_summary():
    """Exports structured audit JSON for regulatory / extension review."""
    db = FarmDatabase("farm_pipeline.db")
    inspections = db.get_scout_inspections(farm_id="farm_pilot")
    summary = {
        "generated_at": datetime.now().isoformat(),
        "farm_id": "farm_pilot",
        "crop": "Tomato",
        "target_disease": "Early Blight",
        "target_pest": "Whitefly",
        "total_scout_visits": len(inspections),
        "confirmed_cases": sum(1 for i in inspections if i.target_found),
        "clean_checks": sum(1 for i in inspections if not i.target_found),
        "model_version": "sequence_transformer_v1.0"
    }
    with open("pilot_audit_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n[OK] Exported pilot audit summary to pilot_audit_summary.json")


def main():
    parser = argparse.ArgumentParser(description="Crop Disease Early Warning CLI")
    subparsers = parser.add_subparsers(dest="command")

    # Retake command
    retake_parser = subparsers.add_parser("retake", help="Request an on-demand camera capture")
    retake_parser.add_argument("--zone", default="zone_1", help="Zone ID (e.g. zone_1)")

    # Audit report command
    subparsers.add_parser("audit", help="Print scout inspection audit report")

    # Export command
    subparsers.add_parser("export", help="Export audit summary JSON")

    args = parser.parse_args()

    if args.command == "retake":
        trigger_retake(args.zone)
    elif args.command == "audit":
        generate_scout_audit_report()
    elif args.command == "export":
        export_pilot_summary()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
