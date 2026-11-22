"""Unit and visual verification tests for Grad-CAM Explainability."""

import os
import shutil
from datetime import datetime
from src.vision import VisionPipeline
from src.simulator import FarmSimulator


def test_gradcam_generation():
    test_dir = "data/test_gradcam"
    os.makedirs(test_dir, exist_ok=True)
    img_path = os.path.join(test_dir, "symptomatic_leaf.jpg")

    # Generate synthetic leaf with target concentric lesions
    sim = FarmSimulator()
    sim._generate_synthetic_image(img_path, has_symptoms=True, pest_count=5)

    pipeline = VisionPipeline()
    result = pipeline.analyze_capture(
        image_path=img_path,
        image_id="img_gradcam_01",
        zone_id="zone_1",
        timestamp=datetime.now(),
        generate_gradcam=True
    )

    assert result.gradcam_heatmap_path is not None
    assert os.path.exists(result.gradcam_heatmap_path)
    assert os.path.getsize(result.gradcam_heatmap_path) > 0
    print(f"Grad-CAM overlay saved at: {result.gradcam_heatmap_path}")

    # Clean up
    shutil.rmtree(test_dir, ignore_errors=True)


if __name__ == "__main__":
    print("Testing Grad-CAM Saliency Map Generation...")
    test_gradcam_generation()
    print("Grad-CAM Test Passed Successfully!")
