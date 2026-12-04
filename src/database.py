"""SQLite database management for farm sensor time-series, camera captures, and scout inspections."""

import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

from src.schemas import SensorReading, CameraCapture, ScoutInspection, ZoneRiskAlert, FindingType, DeviceStatus


class FarmDatabase:
    """Manages persistent farm storage in SQLite with JSON evidence and indexing."""

    def __init__(self, db_path: str = "farm_data.db"):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # 1. Sensor Readings
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS sensor_readings (
                reading_id TEXT PRIMARY KEY,
                farm_id TEXT NOT NULL,
                zone_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                air_temperature_c REAL NOT NULL,
                relative_humidity_pct REAL NOT NULL,
                leaf_wetness_minutes REAL NOT NULL,
                soil_moisture_pct REAL NOT NULL,
                soil_temperature_c REAL,
                solar_radiation_w_m2 REAL,
                device_status TEXT NOT NULL
            );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sensor_zone_ts ON sensor_readings(zone_id, timestamp);")

            # 2. Camera Captures
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS camera_captures (
                image_id TEXT PRIMARY KEY,
                farm_id TEXT NOT NULL,
                zone_id TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                image_path TEXT NOT NULL,
                distance_cm REAL,
                is_usable INTEGER NOT NULL,
                quality_issues TEXT
            );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_camera_zone_ts ON camera_captures(zone_id, timestamp);")

            # 3. Scout Inspections
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS scout_inspections (
                inspection_id TEXT PRIMARY KEY,
                farm_id TEXT NOT NULL,
                zone_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                scout_id TEXT NOT NULL,
                finding TEXT NOT NULL,
                target_found INTEGER NOT NULL,
                disease_severity_pct REAL,
                pest_count_observed INTEGER,
                notes TEXT,
                was_alerted_prior INTEGER NOT NULL
            );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_scout_zone_ts ON scout_inspections(zone_id, timestamp);")

            # 4. Zone Risk Alerts
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS zone_alerts (
                alert_id TEXT PRIMARY KEY,
                farm_id TEXT NOT NULL,
                zone_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                risk_score REAL NOT NULL,
                inspection_priority INTEGER NOT NULL,
                visible_symptoms_present INTEGER NOT NULL,
                visible_symptom_confidence REAL NOT NULL,
                pest_count INTEGER NOT NULL,
                estimated_lead_time_days REAL,
                evidence_summary TEXT,
                suggested_action TEXT NOT NULL
            );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_alert_zone_ts ON zone_alerts(zone_id, timestamp);")

            # 5. Farm Calibration State
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS farm_calibration (
                farm_id TEXT PRIMARY KEY,
                scale REAL NOT NULL,
                bias REAL NOT NULL,
                inspections_count INTEGER NOT NULL,
                updated_at TEXT NOT NULL
            );
            """)
            conn.commit()

    def insert_sensor_readings(self, readings: List[SensorReading]):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.executemany("""
                INSERT OR REPLACE INTO sensor_readings (
                    reading_id, farm_id, zone_id, timestamp, air_temperature_c,
                    relative_humidity_pct, leaf_wetness_minutes, soil_moisture_pct,
                    soil_temperature_c, solar_radiation_w_m2, device_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                (
                    r.reading_id, r.farm_id, r.zone_id, r.timestamp.isoformat(),
                    r.air_temperature_c, r.relative_humidity_pct, r.leaf_wetness_minutes,
                    r.soil_moisture_pct, r.soil_temperature_c, r.solar_radiation_w_m2,
                    r.device_status.value
                ) for r in readings
            ])
            conn.commit()

    def insert_camera_capture(self, capture: CameraCapture):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO camera_captures (
                    image_id, farm_id, zone_id, camera_id, timestamp,
                    image_path, distance_cm, is_usable, quality_issues
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                capture.image_id, capture.farm_id, capture.zone_id, capture.camera_id,
                capture.timestamp.isoformat(), capture.image_path, capture.distance_cm,
                1 if capture.is_usable else 0, json.dumps(capture.quality_issues)
            ))
            conn.commit()

    def insert_scout_inspection(self, inspection: ScoutInspection):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO scout_inspections (
                    inspection_id, farm_id, zone_id, timestamp, scout_id,
                    finding, target_found, disease_severity_pct,
                    pest_count_observed, notes, was_alerted_prior
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                inspection.inspection_id, inspection.farm_id, inspection.zone_id,
                inspection.timestamp.isoformat(), inspection.scout_id,
                inspection.finding.value, 1 if inspection.target_found else 0,
                inspection.disease_severity_pct, inspection.pest_count_observed,
                inspection.notes, 1 if inspection.was_alerted_prior else 0
            ))
            conn.commit()

    def insert_zone_alert(self, alert: ZoneRiskAlert):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO zone_alerts (
                    alert_id, farm_id, zone_id, timestamp, risk_score,
                    inspection_priority, visible_symptoms_present,
                    visible_symptom_confidence, pest_count,
                    estimated_lead_time_days, evidence_summary, suggested_action
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                alert.alert_id, alert.farm_id, alert.zone_id, alert.timestamp.isoformat(),
                alert.risk_score, alert.inspection_priority,
                1 if alert.visible_symptoms_present else 0,
                alert.visible_symptom_confidence, alert.pest_count,
                alert.estimated_lead_time_days, json.dumps(alert.evidence_summary),
                alert.suggested_action
            ))
            conn.commit()

    def get_sensor_history(self, zone_id: str, start_time: Optional[datetime] = None, end_time: Optional[datetime] = None) -> List[SensorReading]:
        query = "SELECT * FROM sensor_readings WHERE zone_id = ?"
        params: List[Any] = [zone_id]
        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time.isoformat())
        if end_time:
            query += " AND timestamp <= ?"
            params.append(end_time.isoformat())
        query += " ORDER BY timestamp ASC"

        with self._get_connection() as conn:
            cursor = conn.cursor()
            rows = cursor.execute(query, params).fetchall()
            return [
                SensorReading(
                    reading_id=r["reading_id"],
                    farm_id=r["farm_id"],
                    zone_id=r["zone_id"],
                    timestamp=datetime.fromisoformat(r["timestamp"]),
                    air_temperature_c=r["air_temperature_c"],
                    relative_humidity_pct=r["relative_humidity_pct"],
                    leaf_wetness_minutes=r["leaf_wetness_minutes"],
                    soil_moisture_pct=r["soil_moisture_pct"],
                    soil_temperature_c=r["soil_temperature_c"],
                    solar_radiation_w_m2=r["solar_radiation_w_m2"],
                    device_status=DeviceStatus(r["device_status"])
                ) for r in rows
            ]

    def get_latest_camera_capture(self, zone_id: str) -> Optional[CameraCapture]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            row = cursor.execute(
                "SELECT * FROM camera_captures WHERE zone_id = ? ORDER BY timestamp DESC LIMIT 1",
                (zone_id,)
            ).fetchone()
            if not row:
                return None
            return CameraCapture(
                image_id=row["image_id"],
                farm_id=row["farm_id"],
                zone_id=row["zone_id"],
                camera_id=row["camera_id"],
                timestamp=datetime.fromisoformat(row["timestamp"]),
                image_path=row["image_path"],
                distance_cm=row["distance_cm"],
                is_usable=bool(row["is_usable"]),
                quality_issues=json.loads(row["quality_issues"] or "[]")
            )

    def get_scout_inspections(self, farm_id: Optional[str] = None, zone_id: Optional[str] = None) -> List[ScoutInspection]:
        query = "SELECT * FROM scout_inspections WHERE 1=1"
        params: List[Any] = []
        if farm_id:
            query += " AND farm_id = ?"
            params.append(farm_id)
        if zone_id:
            query += " AND zone_id = ?"
            params.append(zone_id)
        query += " ORDER BY timestamp ASC"

        with self._get_connection() as conn:
            cursor = conn.cursor()
            rows = cursor.execute(query, params).fetchall()
            return [
                ScoutInspection(
                    inspection_id=r["inspection_id"],
                    farm_id=r["farm_id"],
                    zone_id=r["zone_id"],
                    timestamp=datetime.fromisoformat(r["timestamp"]),
                    scout_id=r["scout_id"],
                    finding=FindingType(r["finding"]),
                    target_found=bool(r["target_found"]),
                    disease_severity_pct=r["disease_severity_pct"],
                    pest_count_observed=r["pest_count_observed"],
                    notes=r["notes"],
                    was_alerted_prior=bool(r["was_alerted_prior"])
                ) for r in rows
            ]

    def save_farm_calibration(self, farm_id: str, scale: float, bias: float, inspections_count: int):
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO farm_calibration (farm_id, scale, bias, inspections_count, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (farm_id, float(scale), float(bias), int(inspections_count), datetime.now().isoformat()),
            )
            conn.commit()

    def load_farm_calibration(self, farm_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT scale, bias, inspections_count FROM farm_calibration WHERE farm_id = ?",
                (farm_id,),
            ).fetchone()
            if not row:
                return None
            return {
                "scale": float(row["scale"]),
                "bias": float(row["bias"]),
                "inspections_count": int(row["inspections_count"]),
            }
