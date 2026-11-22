"""Grounded Grower Assistant using Advanced Tier 1 & Tier 2 RAG pipeline."""

from typing import List, Dict, Any, Optional
from datetime import datetime

from src.database import FarmDatabase
from src.schemas import ZoneRiskAlert
from src.advanced_rag import AdvancedAgronomyRAG


class GrowerAssistant:
    """
    Field-grounded Assistant that explains alerts using:
    - Tier 1: Small-to-Big Parent Document expansion, Hybrid BM25 + Dense RRF (k=60), and strict Metadata filtering.
    - Tier 2: HyDE hypothesis query expansion and Multi-Hop Corrective RAG (CRAG).
    """

    def __init__(self, db: FarmDatabase):
        self.db = db
        self.rag = AdvancedAgronomyRAG()

    def get_zone_status(self, zone_id: str) -> Dict[str, Any]:
        """Tool: Fetch latest sensor readings, camera capture, and recent scout logs."""
        readings = self.db.get_sensor_history(zone_id=zone_id)
        latest_sensor = readings[-1] if readings else None
        latest_cam = self.db.get_latest_camera_capture(zone_id=zone_id)
        inspections = self.db.get_scout_inspections(zone_id=zone_id)

        return {
            "zone_id": zone_id,
            "latest_temp_c": latest_sensor.air_temperature_c if latest_sensor else None,
            "latest_soil_moisture_pct": latest_sensor.soil_moisture_pct if latest_sensor else None,
            "latest_leaf_wetness_mins": latest_sensor.leaf_wetness_minutes if latest_sensor else None,
            "latest_image_path": latest_cam.image_path if latest_cam else None,
            "is_image_usable": latest_cam.is_usable if latest_cam else None,
            "scout_history_count": len(inspections)
        }

    def explain_alert(self, alert: ZoneRiskAlert) -> Dict[str, Any]:
        """
        Synthesizes an auditable, cited response for the grower:
        1. Formulates technical hypothesis via HyDE.
        2. Retrieves parent document protocols using Hybrid RRF and metadata bounds.
        3. Cross-verifies facts using Multi-Hop CRAG.
        """
        evidence = alert.evidence_summary
        dsv = evidence.get("cumulative_dsv", 0)
        wet_hrs = evidence.get("wet_hours", 0)
        pest_cnt = alert.pest_count

        # Target disease filter
        disease_filter = "early_blight" if (alert.visible_symptoms_present or dsv >= 2) else None
        if pest_cnt >= 8:
            disease_filter = "whitefly"

        # Step 1 & 2: Advanced Hybrid Search with RRF + Metadata Filtering + HyDE
        raw_query = f"Tomato scouting {alert.suggested_action} leaf wetness hours whitefly"
        retrieved_parents = self.rag.search_hybrid_rrf(
            query=raw_query,
            filter_crop="tomato",
            filter_disease=disease_filter,
            top_k=2,
            use_hyde=True
        )

        # Step 3: Multi-Hop CRAG verification with live database sensor facts
        crag_evaluation = self.rag.corrective_evaluator(
            query=raw_query,
            retrieved_results=retrieved_parents,
            live_sensor_data={
                "wet_hours": wet_hrs,
                "cumulative_dsv": dsv,
                "soil_moisture_pct": evidence.get("soil_anomaly_pct", 0.0)
            }
        )

        # Step 4: Synthesize structured explanation with full parent section context
        explanation_lines = []
        explanation_lines.append(f"**Zone {alert.zone_id} Inspection Priority #{alert.inspection_priority} Analysis**")
        explanation_lines.append(f"*RAG Verification Grade: {crag_evaluation['confidence_grade']}*")

        if alert.visible_symptoms_present:
            explanation_lines.append(
                f"- **Observable Symptom:** Field camera confirmed early blight foliar symptoms with {round(alert.visible_symptom_confidence * 100, 1)}% confidence."
            )
        else:
            explanation_lines.append(
                f"- **Pre-Symptomatic Early Warning:** No visual lesions on camera yet. Estimated incubation lead time is **{alert.estimated_lead_time_days or '3-5'} days**."
            )

        explanation_lines.append(
            f"- **Telemetry Evidence:** Sensor history records {wet_hrs} hours of leaf wetness accumulating {dsv} DSV units. "
            f"Soil moisture anomaly: {evidence.get('soil_anomaly_pct', 0.0)}%."
        )

        if pest_cnt > 0:
            explanation_lines.append(
                f"- **Pest Finding:** Computer vision counted {pest_cnt} whiteflies on canopy leaves."
            )

        explanation_lines.append(f"- **Recommended Protocol (from {crag_evaluation['top_source']}):**")
        explanation_lines.append(f"  > \"{crag_evaluation['child_evidence']}\"")
        explanation_lines.append(f"- **Action Plan:** {alert.suggested_action}")

        citations = [
            {"title": c["title"], "source": c["source"], "excerpt": c["matched_child"]}
            for c in crag_evaluation["all_citations"]
        ]

        return {
            "zone_id": alert.zone_id,
            "timestamp": alert.timestamp.isoformat(),
            "explanation": "\n".join(explanation_lines),
            "citations": citations,
            "full_parent_protocol": crag_evaluation["full_context"],
            "structured_alert": alert.model_dump()
        }
