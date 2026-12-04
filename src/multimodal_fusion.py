"""Multimodal fusion engine and farm-specific personalization & calibration."""

import math
import os
from typing import Dict, Any, List, Optional
import numpy as np
import torch
import torch.nn as nn

from src.schemas import VisionInferenceResult, ZoneRiskAlert, ScoutInspection, FindingType


class DiurnalBaselineLearner:
    """
    Learns normal temperature and soil moisture curves by time of day for each zone.
    Computes deviations to identify abnormal microclimatic stress or micro-drainage waterlogging.
    """

    def __init__(self):
        # zone_id -> {hour -> list of historical values}
        self.zone_hourly_stats: Dict[str, Dict[int, Dict[str, List[float]]]] = {}

    def update_with_readings(self, readings):
        for r in readings:
            if r.zone_id not in self.zone_hourly_stats:
                self.zone_hourly_stats[r.zone_id] = {
                    h: {"temp": [], "soil": [], "wetness": []} for h in range(24)
                }
            h = r.timestamp.hour
            self.zone_hourly_stats[r.zone_id][h]["temp"].append(r.air_temperature_c)
            self.zone_hourly_stats[r.zone_id][h]["soil"].append(r.soil_moisture_pct)
            self.zone_hourly_stats[r.zone_id][h]["wetness"].append(r.leaf_wetness_minutes)

    def get_deviation(self, zone_id: str, hour: int, temp: float, soil: float, wetness: float) -> Dict[str, float]:
        if zone_id not in self.zone_hourly_stats or not self.zone_hourly_stats[zone_id][hour]["temp"]:
            return {"temp_anomaly_c": 0.0, "soil_anomaly_pct": 0.0, "wetness_excess_mins": 0.0}

        stats = self.zone_hourly_stats[zone_id][hour]
        mean_temp = float(np.mean(stats["temp"]))
        mean_soil = float(np.mean(stats["soil"]))
        mean_wet = float(np.mean(stats["wetness"]))

        return {
            "temp_anomaly_c": round(temp - mean_temp, 2),
            "soil_anomaly_pct": round(soil - mean_soil, 2),
            "wetness_excess_mins": round(max(0.0, wetness - mean_wet), 1)
        }


class MultimodalFusionNetwork(nn.Module):
    """
    Combines:
    1. Vision embedding (576-dim from MobileNetV3) + pest count
    2. Sequence time-series embedding (64-dim from Attention Transformer) + Tom-Cast DSV rule
    Produces a joint calibrated alert score and lead time estimate.
    """

    def __init__(self, vision_dim: int = 576, sensor_dim: int = 64):
        super().__init__()
        # Cross-projection layers
        self.vis_proj = nn.Sequential(
            nn.Linear(vision_dim + 1, 64), # +1 for pest count
            nn.LayerNorm(64),
            nn.ReLU()
        )
        self.sensor_proj = nn.Sequential(
            nn.Linear(sensor_dim + 1, 64), # +1 for DSV score
            nn.LayerNorm(64),
            nn.ReLU()
        )
        # Joint fused head
        self.joint_classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1) # Unified risk logit
        )

    def forward(
        self,
        vision_emb: torch.Tensor,
        pest_count: torch.Tensor,
        sensor_emb: torch.Tensor,
        dsv_score: torch.Tensor
    ) -> torch.Tensor:
        v_in = torch.cat([vision_emb, pest_count.unsqueeze(-1)], dim=-1)
        s_in = torch.cat([sensor_emb, dsv_score.unsqueeze(-1)], dim=-1)

        v_feat = self.vis_proj(v_in)
        s_feat = self.sensor_proj(s_in)

        joint_feat = torch.cat([v_feat, s_feat], dim=-1)
        logits = self.joint_classifier(joint_feat)
        return logits


class FarmCalibrator:
    """
    Farm-specific calibration layer (Platt scaling / temperature scaling).
    Uses the farm's verified scout inspection outcomes (confirmed cases vs. clean checks)
    to adjust baseline shared probabilities to the specific farm.
    """

    def __init__(self, farm_id: str, db=None):
        self.farm_id = farm_id
        self.db = db
        # Logistic calibration parameters: logit' = scale * logit + bias
        self.scale: float = 1.0
        self.bias: float = 0.0
        self.inspections_count: int = 0
        if self.db is not None and hasattr(self.db, "load_farm_calibration"):
            saved = self.db.load_farm_calibration(farm_id)
            if saved:
                self.scale = saved["scale"]
                self.bias = saved["bias"]
                self.inspections_count = saved["inspections_count"]

    def update_from_scout_records(self, inspections: List[ScoutInspection], predicted_scores: List[float]):
        """Calibrates when at least 5 inspections with mixed clean/confirmed are available."""
        if len(inspections) < 5:
            return

        targets = [1.0 if ins.finding == FindingType.CONFIRMED else 0.0 for ins in inspections]
        if sum(targets) == 0 or sum(targets) == len(targets):
            # No mixed outcomes yet, retain shared model
            return

        # Fit bias via mean residual step and persist to SQLite if db is attached
        err = np.mean(targets) - np.mean(predicted_scores)
        self.bias += float(err * 0.5)
        self.inspections_count = len(inspections)
        if self.db is not None and hasattr(self.db, "save_farm_calibration"):
            self.db.save_farm_calibration(self.farm_id, self.scale, self.bias, self.inspections_count)

    def calibrate(self, raw_prob: float) -> float:
        eps = 1e-6
        raw_prob = max(eps, min(1.0 - eps, raw_prob))
        raw_logit = math.log(raw_prob / (1.0 - raw_prob))
        calibrated_logit = self.scale * raw_logit + self.bias
        calibrated_prob = 1.0 / (1.0 + math.exp(-calibrated_logit))
        return round(float(calibrated_prob), 4)


class AlertDecisionEngine:
    """Combines vision, risk forecasting, and farm calibration to produce actionable, ranked zone alerts."""

    def __init__(self, farm_id: str, db=None, fusion_weights_path: str = "models/multimodal_fusion.pt"):
        self.farm_id = farm_id
        self.calibrator = FarmCalibrator(farm_id=farm_id, db=db)
        self.baseline_learner = DiurnalBaselineLearner()
        self.multimodal_net = MultimodalFusionNetwork()
        if fusion_weights_path and os.path.exists(fusion_weights_path):
            try:
                self.multimodal_net.load_state_dict(
                    torch.load(fusion_weights_path, map_location="cpu", weights_only=True)
                )
            except Exception:
                pass
        self.multimodal_net.eval()

    def evaluate_zone(
        self,
        zone_id: str,
        timestamp,
        vision_result: Optional[VisionInferenceResult],
        attention_risk_score: float,
        attention_embedding: List[float],
        dsv_metrics: Dict[str, Any],
        recent_sensor_reading
    ) -> ZoneRiskAlert:
        """Produces a ranked ZoneRiskAlert with transparent evidence breakdown."""
        # Baseline deviation
        deviation = self.baseline_learner.get_deviation(
            zone_id=zone_id,
            hour=timestamp.hour,
            temp=recent_sensor_reading.air_temperature_c,
            soil=recent_sensor_reading.soil_moisture_pct,
            wetness=recent_sensor_reading.leaf_wetness_minutes
        )

        has_visible = vision_result.symptom_detected if vision_result else False
        vis_conf = vision_result.symptom_confidence if vision_result else 0.0
        pest_cnt = vision_result.pest_count if vision_result else 0

        # Multimodal fusion computation
        if vision_result and vision_result.vision_embedding:
            vis_tensor = torch.tensor([vision_result.vision_embedding], dtype=torch.float32)
            pest_tensor = torch.tensor([float(pest_cnt)], dtype=torch.float32)
            sens_tensor = torch.tensor([attention_embedding], dtype=torch.float32)
            dsv_tensor = torch.tensor([float(dsv_metrics.get("rule_risk_score", 0.0))], dtype=torch.float32)
            with torch.no_grad():
                joint_logit = self.multimodal_net(vis_tensor, pest_tensor, sens_tensor, dsv_tensor)
                raw_fused_risk = torch.sigmoid(joint_logit).item()
            # If vision is negative/pre-symptomatic, prioritize the high attention risk score
            if not has_visible:
                raw_fused_risk = max(raw_fused_risk, attention_risk_score * 0.85)
        else:
            # Fallback to sensor risk + rule
            raw_fused_risk = (attention_risk_score * 0.7) + (dsv_metrics.get("rule_risk_score", 0.0) * 0.3)

        # Apply farm-specific calibration
        calibrated_risk = self.calibrator.calibrate(raw_fused_risk)

        # Estimated lead time in days:
        # High risk with NO visible symptoms yet => early warning window of 3 to 6 days
        lead_time = None
        if not has_visible and calibrated_risk > 0.6:
            lead_time = round(3.5 + (1.0 - calibrated_risk) * 2.0, 1)

        # Priority calculation: rank 1 is highest
        # Combined score considers visible symptoms, pest surge, and future risk
        composite_score = (0.5 * calibrated_risk) + (0.35 * (1.0 if has_visible else 0.0)) + (0.15 * min(1.0, pest_cnt / 20.0))
        priority = max(1, 5 - int(composite_score * 4))

        evidence = {
            "cumulative_dsv": dsv_metrics.get("cumulative_dsv", 0),
            "wet_hours": dsv_metrics.get("wet_hours", 0),
            "temp_anomaly_c": deviation["temp_anomaly_c"],
            "soil_anomaly_pct": deviation["soil_anomaly_pct"],
            "sensor_attention_risk": attention_risk_score,
            "calibrated_fused_risk": calibrated_risk,
            "pest_count_detected": pest_cnt
        }

        # Determine suggested action
        if has_visible:
            suggested = "Urgent field verification: visible lesions detected. Inspect lower canopy."
        elif calibrated_risk >= 0.7:
            suggested = f"Pre-symptomatic alert: High incubation conditions. Inspect for pinpoint lesions within {lead_time or 3} days."
        elif pest_cnt >= 10:
            suggested = "Pest threshold exceeded: Inspect yellow sticky traps and leaf undersides for whitefly."
        else:
            suggested = "Routine monitoring. Normal microclimatic range."

        return ZoneRiskAlert(
            alert_id=f"alert_{zone_id}_{int(timestamp.timestamp())}",
            farm_id=self.farm_id,
            zone_id=zone_id,
            timestamp=timestamp,
            risk_score=calibrated_risk,
            inspection_priority=priority,
            visible_symptoms_present=has_visible,
            visible_symptom_confidence=vis_conf,
            pest_count=pest_cnt,
            estimated_lead_time_days=lead_time,
            evidence_summary=evidence,
            suggested_action=suggested
        )
