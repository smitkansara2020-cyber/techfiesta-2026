"""Data models and schemas for crop disease early warning system."""

from datetime import datetime
from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class DeviceStatus(str, Enum):
    OK = "ok"
    DEGRADED = "degraded"
    OFFLINE = "offline"
    CALIBRATING = "calibrating"


class FindingType(str, Enum):
    CONFIRMED = "confirmed"      # Target disease / pest confirmed by scout
    OTHER_ISSUE = "other_issue"  # Different issue found (e.g. nutrient deficiency)
    CLEAN = "clean"              # No symptoms or pests found (healthy)
    UNVERIFIED = "unverified"    # Scout could not verify (access issue, bad weather, etc.)


class SensorReading(BaseModel):
    """Raw or aggregated environmental sensor reading for a specific zone and timestamp."""
    reading_id: str
    farm_id: str
    zone_id: str
    timestamp: datetime
    air_temperature_c: float = Field(..., description="Air temperature in Celsius")
    relative_humidity_pct: float = Field(..., ge=0.0, le=100.0, description="Relative humidity percentage")
    leaf_wetness_minutes: float = Field(..., ge=0.0, le=60.0, description="Minutes leaf was wet in the preceding hour")
    soil_moisture_pct: float = Field(..., ge=0.0, le=100.0, description="Volumetric water content in root zone %")
    soil_temperature_c: Optional[float] = Field(None, description="Soil temperature in Celsius")
    solar_radiation_w_m2: Optional[float] = Field(None, ge=0.0, description="Solar irradiance W/m^2")
    device_status: DeviceStatus = DeviceStatus.OK


class CameraCapture(BaseModel):
    """Metadata and quality metrics for an image capture from an in-field camera or mobile unit."""
    image_id: str
    farm_id: str
    zone_id: str
    camera_id: str
    timestamp: datetime
    image_path: str
    distance_cm: Optional[float] = Field(None, description="Estimated distance from canopy in cm")
    is_usable: bool = True
    quality_issues: List[str] = Field(default_factory=list, description="E.g. ['too_dark', 'blurred', 'out_of_focus']")


class VisionInferenceResult(BaseModel):
    """Output from the vision model(s) analyzing an image."""
    image_id: str
    zone_id: str
    timestamp: datetime
    target_crop: str
    target_disease: str
    target_pest: str
    symptom_detected: bool
    symptom_confidence: float = Field(..., ge=0.0, le=1.0)
    symptom_uncertain: bool = False
    pest_count: int = Field(default=0, ge=0)
    pest_boxes: List[Dict[str, Any]] = Field(default_factory=list)
    vision_embedding: Optional[List[float]] = None
    gradcam_heatmap_path: Optional[str] = Field(None, description="Path to generated Grad-CAM saliency overlay image")


class ScoutInspection(BaseModel):
    """Ground truth inspection log entered by a field scout."""
    inspection_id: str
    farm_id: str
    zone_id: str
    timestamp: datetime
    scout_id: str
    finding: FindingType
    target_found: bool = False
    disease_severity_pct: Optional[float] = Field(None, ge=0.0, le=100.0)
    pest_count_observed: Optional[int] = Field(None, ge=0)
    notes: Optional[str] = None
    was_alerted_prior: bool = False


class ZoneRiskAlert(BaseModel):
    """Unified alert ranking a zone with separate visible symptom and forward risk indicators."""
    alert_id: str
    farm_id: str
    zone_id: str
    timestamp: datetime
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Calibrated future risk score (0-1)")
    inspection_priority: int = Field(..., ge=1, description="Rank 1 is highest priority")
    visible_symptoms_present: bool = False
    visible_symptom_confidence: float = 0.0
    pest_count: int = 0
    estimated_lead_time_days: Optional[float] = None
    evidence_summary: Dict[str, Any] = Field(
        default_factory=dict,
        description="Detailed factors e.g. continuous wetness hours, temperature history, baseline deviation"
    )
    suggested_action: str
