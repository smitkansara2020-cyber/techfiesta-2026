"""Realistic multi-zone farm environmental and camera simulator.

Target crop: Tomato (Solanum lycopersicum)
Target disease: Early Blight (Alternaria solani) - driven by prolonged leaf wetness & warm temp (20-30C).
Target pest: Whitefly (Bemisia tabaci) - population surges during hot, dry spells and warm periods.
"""

import math
import random
import os
from datetime import datetime, timedelta
from typing import List, Tuple, Dict, Any
from PIL import Image, ImageDraw, ImageFilter

from src.schemas import SensorReading, CameraCapture, ScoutInspection, FindingType, DeviceStatus


class FarmSimulator:
    """Generates continuous physical sensor series and synthetic field camera captures."""

    def __init__(self, farm_id: str = "farm_alpha", num_zones: int = 4, seed: int = 42):
        self.farm_id = farm_id
        self.num_zones = num_zones
        random.seed(seed)
        
        # Zone profiles: simulate varying drainage and canopy exposure
        # Zone 1 & 2: Low-lying, slow drainage (higher humidity, longer leaf wetness)
        # Zone 3 & 4: Ridge, fast drainage, exposed (dryer, higher pest incidence)
        self.zone_profiles = {
            f"zone_{i+1}": {
                "elevation": "low" if i < 2 else "high",
                "soil_drainage_factor": 0.7 if i < 2 else 1.3,
                "dew_multiplier": 1.4 if i < 2 else 0.8,
                "base_temp_offset": -0.8 if i < 2 else 0.5,
                "soil_type": "clay_loam" if i < 2 else "sandy_loam"
            }
            for i in range(num_zones)
        }

    def generate_season_data(
        self,
        start_date: datetime,
        num_days: int = 14,
        outbreak_zone: str = "zone_1",
        outbreak_day: int = 8,
        image_dir: str = "data/images"
    ) -> Tuple[List[SensorReading], List[CameraCapture], List[ScoutInspection]]:
        """
        Simulates `num_days` of hourly readings.
        Simulates an incubation period starting on `outbreak_day - 4` where weather conditions
        trigger early blight sporulation in `outbreak_zone`. Visible symptoms appear on `outbreak_day`.
        """
        os.makedirs(image_dir, exist_ok=True)
        readings: List[SensorReading] = []
        captures: List[CameraCapture] = []
        inspections: List[ScoutInspection] = []

        total_hours = num_days * 24

        for h in range(total_hours):
            current_time = start_date + timedelta(hours=h)
            day_num = h // 24
            hour_of_day = current_time.hour

            # Diurnal solar & temperature cycle
            # Solar peaks around hour 13
            solar = max(0.0, math.sin((hour_of_day - 6) / 14 * math.pi) * 850.0) if 6 <= hour_of_day <= 20 else 0.0
            
            # Base regional weather: warm days (24-28C), cool nights (16-19C)
            # Days 4-7 have a humid rainy front (triggering early blight)
            is_rainy_spell = (4 <= day_num <= 7)
            
            diurnal_temp = 22.0 + 6.0 * math.sin((hour_of_day - 9) / 24 * 2 * math.pi)
            if is_rainy_spell:
                regional_temp = diurnal_temp - 2.5
                regional_rh = min(98.0, 75.0 + 20.0 * math.sin((hour_of_day - 3) / 24 * 2 * math.pi) + random.uniform(0, 5))
            else:
                regional_temp = diurnal_temp
                regional_rh = max(35.0, 60.0 - 25.0 * math.sin((hour_of_day - 8) / 24 * 2 * math.pi) + random.uniform(-3, 3))

            for zone_id, profile in self.zone_profiles.items():
                zone_temp = regional_temp + profile["base_temp_offset"] + random.uniform(-0.3, 0.3)
                zone_rh = min(100.0, max(20.0, regional_rh * (1.1 if profile["elevation"] == "low" else 0.95)))

                # Leaf wetness: prolonged during rainy spell or night dew
                if is_rainy_spell:
                    if zone_id == outbreak_zone:
                        leaf_wetness_mins = random.uniform(45.0, 60.0)
                    else:
                        leaf_wetness_mins = random.uniform(30.0, 55.0)
                else:
                    # Dew occurs between 22:00 and 07:00 when RH > 85%
                    if (hour_of_day >= 22 or hour_of_day <= 7) and zone_rh > 80:
                        leaf_wetness_mins = min(60.0, random.uniform(20.0, 45.0) * profile["dew_multiplier"])
                    else:
                        leaf_wetness_mins = max(0.0, random.uniform(0.0, 5.0))

                # Soil moisture: drydown curve + rain recharge
                base_soil_moisture = 38.0 if is_rainy_spell else max(18.0, 32.0 - (day_num % 4) * 3.5)
                soil_moisture = max(10.0, min(50.0, base_soil_moisture / profile["soil_drainage_factor"] + random.uniform(-1.0, 1.0)))

                reading = SensorReading(
                    reading_id=f"sens_{zone_id}_{h}",
                    farm_id=self.farm_id,
                    zone_id=zone_id,
                    timestamp=current_time,
                    air_temperature_c=round(zone_temp, 2),
                    relative_humidity_pct=round(zone_rh, 1),
                    leaf_wetness_minutes=round(leaf_wetness_mins, 1),
                    soil_moisture_pct=round(soil_moisture, 1),
                    soil_temperature_c=round(zone_temp - 1.5, 2),
                    solar_radiation_w_m2=round(solar, 1),
                    device_status=DeviceStatus.OK
                )
                readings.append(reading)

            # Camera captures once per day at 11:00 AM (good sunlight)
            if hour_of_day == 11:
                for zone_id in self.zone_profiles.keys():
                    has_symptoms = (zone_id == outbreak_zone and day_num >= outbreak_day)
                    # Pests surge more in dry high zones or on stressed plants
                    pest_count = (random.randint(12, 28) if (zone_id == "zone_3" or has_symptoms) else random.randint(0, 4))
                    
                    img_filename = f"{zone_id}_day{day_num:02d}.jpg"
                    img_path = os.path.join(image_dir, img_filename)
                    
                    self._generate_synthetic_image(
                        filepath=img_path,
                        has_symptoms=has_symptoms,
                        pest_count=pest_count,
                        blur=(random.random() < 0.05), # 5% chance of blur/bad capture
                        too_far=(random.random() < 0.05)
                    )

                    is_usable = True
                    quality_issues = []
                    # Flag quality issues if degraded
                    if random.random() < 0.04:
                        is_usable = False
                        quality_issues.append("blurred")

                    captures.append(CameraCapture(
                        image_id=f"img_{zone_id}_{day_num}",
                        farm_id=self.farm_id,
                        zone_id=zone_id,
                        camera_id=f"cam_{zone_id}",
                        timestamp=current_time,
                        image_path=img_path,
                        distance_cm=45.0,
                        is_usable=is_usable,
                        quality_issues=quality_issues
                    ))

            # Routine scout inspections every 3 days in the afternoon (14:00)
            if hour_of_day == 14 and (day_num % 3 == 0 or day_num == outbreak_day):
                for zone_id in self.zone_profiles.keys():
                    is_target = (zone_id == outbreak_zone and day_num >= outbreak_day)
                    finding = FindingType.CONFIRMED if is_target else FindingType.CLEAN
                    
                    inspections.append(ScoutInspection(
                        inspection_id=f"scout_{zone_id}_{day_num}",
                        farm_id=self.farm_id,
                        zone_id=zone_id,
                        timestamp=current_time,
                        scout_id="scout_sarah",
                        finding=finding,
                        target_found=is_target,
                        disease_severity_pct=(15.0 if is_target else 0.0),
                        pest_count_observed=(random.randint(10, 25) if is_target else random.randint(0, 3)),
                        notes="Concentric brown lesions observed on lower leaves" if is_target else "Canopy healthy",
                        was_alerted_prior=(day_num >= outbreak_day)
                    ))

        return readings, captures, inspections

    def _generate_synthetic_image(
        self,
        filepath: str,
        has_symptoms: bool,
        pest_count: int,
        blur: bool = False,
        too_far: bool = False
    ):
        """Creates a synthetic tomato leaf image with brown target lesions and small whitefly specks."""
        width, height = 320, 240
        # Background: soil / foliage green
        img = Image.new("RGB", (width, height), color=(45, 95, 35))
        draw = ImageDraw.Draw(img)

        # Draw main leaf blade
        leaf_color = (60, 140, 45)
        leaf_polygon = [(40, 120), (120, 40), (260, 60), (290, 150), (220, 210), (100, 200)]
        draw.polygon(leaf_polygon, fill=leaf_color, outline=(30, 90, 25))

        # Leaf veins
        draw.line([(100, 200), (260, 60)], fill=(80, 165, 60), width=3)
        draw.line([(150, 150), (200, 190)], fill=(80, 165, 60), width=2)
        draw.line([(180, 120), (240, 130)], fill=(80, 165, 60), width=2)
        draw.line([(130, 170), (90, 150)], fill=(80, 165, 60), width=2)

        # Draw Early Blight symptoms (concentric dark brown/black target lesions with yellow halo)
        if has_symptoms:
            # Lesion 1
            draw.ellipse([140, 90, 190, 140], fill=(180, 170, 40)) # Yellow halo
            draw.ellipse([147, 97, 183, 133], fill=(85, 45, 20))   # Outer brown ring
            draw.ellipse([155, 105, 175, 125], fill=(50, 25, 10))  # Necrotic center
            
            # Lesion 2
            draw.ellipse([210, 140, 245, 175], fill=(170, 165, 35))
            draw.ellipse([215, 145, 240, 170], fill=(80, 40, 15))

        # Draw pests (Whiteflies - tiny whitish yellowish triangles / dots)
        for _ in range(pest_count):
            px = random.randint(70, 260)
            py = random.randint(60, 190)
            draw.polygon([(px, py-2), (px+3, py+3), (px-3, py+3)], fill=(240, 245, 230))

        if blur:
            img = img.filter(ImageFilter.GaussianBlur(radius=3.5))

        img.save(filepath, format="JPEG", quality=85)
