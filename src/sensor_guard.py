"""Sensor Sanity & Anomaly Defense Layer for Agronomic IoT.

Prevents sensor hardware failures, stuck ADC values, and physical spikes 
from corrupting downstream PyTorch transformer embeddings.
"""

from typing import List, Dict, Any, Tuple
import numpy as np
from src.schemas import SensorReading


class SensorSanityGuard:
    """
    Validates physical feasibility, detects stuck/frozen sensors, 
    and sanitizes environmental readings prior to ML inference.
    """

    # Physical reality constraints for tomato greenhouses/fields
    BOUNDS = {
        "air_temperature_c": (-10.0, 55.0),
        "relative_humidity_pct": (5.0, 100.0),
        "leaf_wetness_minutes": (0.0, 60.0),
        "soil_moisture_pct": (0.0, 100.0),
        "solar_radiation_w_m2": (0.0, 1400.0)
    }

    # Max plausible 1-hour physical rate-of-change
    MAX_HOURLY_DELTA = {
        "air_temperature_c": 15.0,      # Max 15°C swing in 1 hour
        "relative_humidity_pct": 45.0,  # Max 45% swing in 1 hour
        "soil_moisture_pct": 25.0       # Max 25% change unless massive deluge
    }

    def __init__(self, stuck_tolerance_window: int = 6):
        """
        stuck_tolerance_window: consecutive identical readings flagging a frozen probe.
        """
        self.stuck_window = stuck_tolerance_window

    def audit_and_sanitize(
        self,
        readings: List[SensorReading]
    ) -> Tuple[List[SensorReading], Dict[str, Any]]:
        """
        Audits readings for anomalies, imputes out-of-bounds/stuck noise,
        and returns (sanitized_readings, anomaly_report).
        """
        if not readings:
            return [], {"is_healthy": True, "anomalies_detected": 0, "imputed_count": 0, "imputed_steps": [], "anomaly_log": []}

        anomalies = []
        imputed_count = 0
        imputed_steps: List[int] = []
        sanitized: List[SensorReading] = []

        # Check for frozen/stuck readings across window
        if len(readings) >= self.stuck_window:
            temps = [r.air_temperature_c for r in readings[-self.stuck_window:]]
            if len(set(temps)) == 1:
                anomalies.append(f"Temperature probe frozen at {temps[0]}°C across last {self.stuck_window} hours.")

        prev_r: SensorReading = readings[0]

        for i, r in enumerate(readings):
            curr_dict = r.model_dump()
            is_modified = False

            # 1. Bounds Check & Clipping/Imputation
            for key, (low, high) in self.BOUNDS.items():
                val = curr_dict.get(key)
                if val is not None and (val < low or val > high):
                    anomalies.append(f"Step {i}: {key} value {val} out of bounds [{low}, {high}].")
                    # Impute with clipped boundary or previous valid step
                    curr_dict[key] = max(low, min(high, prev_r.model_dump().get(key, val)))
                    is_modified = True

            # 2. Gradient delta check against previous step
            if i > 0:
                for key, max_delta in self.MAX_HOURLY_DELTA.items():
                    curr_val = curr_dict.get(key)
                    prev_val = prev_r.model_dump().get(key)
                    if curr_val is not None and prev_val is not None:
                        delta = abs(curr_val - prev_val)
                        if delta > max_delta:
                            anomalies.append(f"Step {i}: Physical rate-of-change spike in {key} (Δ={round(delta, 1)} > {max_delta}).")
                            # Smooth spike using moving average with previous valid reading
                            curr_dict[key] = round(0.5 * (curr_val + prev_val), 2)
                            is_modified = True

            if is_modified:
                imputed_count += 1
                imputed_steps.append(i)
                sanitized_reading = SensorReading(**curr_dict)
            else:
                sanitized_reading = r

            sanitized.append(sanitized_reading)
            prev_r = sanitized_reading

        health_status = len(anomalies) == 0
        report = {
            "is_healthy": health_status,
            "total_readings_audited": len(readings),
            "anomalies_detected": len(anomalies),
            "imputed_count": imputed_count,
            "imputed_steps": imputed_steps,
            "anomaly_log": anomalies[:10]  # Cap to top 10 for clean reporting
        }

        return sanitized, report
