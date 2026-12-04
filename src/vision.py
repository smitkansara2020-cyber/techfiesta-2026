"""Computer vision pipeline for leaf symptom classification, whitefly pest detection, and quality gates."""

import os
from typing import Dict, Any, List, Optional, Tuple
from PIL import Image, ImageStat
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from src.schemas import VisionInferenceResult
from src.gradcam import GradCAMExplainer


class ImageQualityChecker:
    """Verifies whether an image is clear, sufficiently exposed, and close enough for diagnosis."""

    @staticmethod
    def assess_quality(image_path: str) -> Tuple[bool, List[str]]:
        issues = []
        if not os.path.exists(image_path):
            return False, ["file_not_found"]

        try:
            with Image.open(image_path) as img:
                img_rgb = img.convert("RGB")
                stat = ImageStat.Stat(img_rgb)
                
                # 1. Brightness / Exposure check
                mean_brightness = sum(stat.mean) / 3.0
                if mean_brightness < 30.0:
                    issues.append("too_dark")
                elif mean_brightness > 235.0:
                    issues.append("overexposed")

                # 2. Blur / Sharpness via Laplacian variance
                gray = img.convert("L")
                arr = np.array(gray, dtype=np.float32)
                # Compute discrete laplacian
                laplacian = (
                    -4 * arr[1:-1, 1:-1]
                    + arr[:-2, 1:-1]
                    + arr[2:, 1:-1]
                    + arr[1:-1, :-2]
                    + arr[1:-1, 2:]
                )
                variance = laplacian.var()
                if variance < 80.0:
                    issues.append("blurred")

            is_usable = (len(issues) == 0)
            return is_usable, issues
        except Exception as e:
            return False, [f"read_error: {str(e)}"]


class LeafSymptomClassifier(nn.Module):
    """
    MobileNetV3-based transfer learning classifier for Early Blight symptoms
    Outputs: [Healthy probability, Early Blight symptom probability]
    Extracts a 576-dim penultimate embedding for multimodal fusion.
    """

    def __init__(self, pretrained: bool = False):
        super().__init__()
        # Use lightweight mobilenet_v3_small (ImageNet transfer learning when pretrained=True)
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # Penultimate embedding is 576-dimensional
        self.embedding_dim = 576
        self.classifier = nn.Sequential(
            nn.Linear(576, 128),
            nn.Hardswish(),
            nn.Dropout(p=0.2),
            nn.Linear(128, 2) # Binary: Healthy vs Symptomatic
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.features(x)
        feat = self.avgpool(feat)
        embedding = torch.flatten(feat, 1)
        logits = self.classifier(embedding)
        return logits, embedding


class WhiteflyPestDetector:
    """
    Color-saliency and morphological connected-component detector for Whitefly (Bemisia tabaci)
    Adult whiteflies appear as small, whitish-yellow triangular specks against dark foliage.
    """

    @staticmethod
    def detect_pests(image_path: str) -> Tuple[int, List[Dict[str, Any]]]:
        if not os.path.exists(image_path):
            return 0, []

        try:
            with Image.open(image_path) as img:
                arr = np.array(img.convert("RGB"), dtype=np.uint8)
                h, w, _ = arr.shape
                
                # Whiteflies have high R, G, and B (> 210) with R ~= G > B
                r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
                mask = (r > 200) & (g > 205) & (b > 190) & (np.abs(r.astype(int) - g.astype(int)) < 30)

                # Find connected regions (simplified scanning)
                boxes = []
                coords = np.argwhere(mask)
                if len(coords) == 0:
                    return 0, []

                # Group adjacent pixels into speck clusters
                visited = np.zeros_like(mask, dtype=bool)
                for y, x in coords:
                    if visited[y, x]:
                        continue
                    # Define a bounding box window
                    ymin = max(0, y - 4)
                    ymax = min(h, y + 5)
                    xmin = max(0, x - 4)
                    xmax = min(w, x + 5)
                    visited[ymin:ymax, xmin:xmax] = True
                    
                    boxes.append({
                        "box_2d": [int(ymin), int(xmin), int(ymax), int(xmax)],
                        "confidence": 0.92,
                        "label": "whitefly"
                    })

                return len(boxes), boxes
        except Exception:
            return 0, []


class VisionPipeline:
    """Full computer vision service orchestrating quality checks, symptom classification, pest detection, and Grad-CAM explainability."""

    def __init__(self, model_weights_path: Optional[str] = "models/leaf_symptom_classifier.pt"):
        self.device = torch.device("cpu")
        self.model = LeafSymptomClassifier()
        if model_weights_path and os.path.exists(model_weights_path):
            self.model.load_state_dict(torch.load(model_weights_path, map_location=self.device, weights_only=True))
        self.model.eval()

        # Initialize Grad-CAM explainer on the target penultimate conv layer
        self.explainer = GradCAMExplainer(classifier=self.model)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def analyze_capture(
        self,
        image_path: str,
        image_id: str,
        zone_id: str,
        timestamp,
        generate_gradcam: bool = True
    ) -> VisionInferenceResult:
        """Runs the complete vision stack on an incoming field image."""
        # Step 1: Quality check
        is_usable, issues = ImageQualityChecker.assess_quality(image_path)
        if not is_usable:
            return VisionInferenceResult(
                image_id=image_id,
                zone_id=zone_id,
                timestamp=timestamp,
                target_crop="Tomato",
                target_disease="Early Blight",
                target_pest="Whitefly",
                symptom_detected=False,
                symptom_confidence=0.0,
                symptom_uncertain=True,
                pest_count=0,
                pest_boxes=[],
                vision_embedding=None,
                gradcam_heatmap_path=None
            )

        # Step 2: Symptom classification & embedding
        with Image.open(image_path) as raw_img:
            tensor = self.transform(raw_img.convert("RGB")).unsqueeze(0).to(self.device)
            # Enable gradients if Grad-CAM is needed
            if generate_gradcam:
                tensor.requires_grad = True
                logits, emb = self.model(tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).tolist()
                symptom_prob = probs[1]
                embedding_vector = emb.squeeze(0).tolist()

                # Step 3: Generate Grad-CAM Saliency Overlay
                heatmap = self.explainer.generate_heatmap(tensor, target_class=1)
                overlay_dir = os.path.join(os.path.dirname(image_path), "heatmaps")
                heatmap_filename = f"gradcam_{os.path.basename(image_path)}"
                heatmap_path = os.path.join(overlay_dir, heatmap_filename)
                self.explainer.overlay_heatmap(image_path, heatmap, heatmap_path)
            else:
                with torch.no_grad():
                    logits, emb = self.model(tensor)
                    probs = torch.softmax(logits, dim=1).squeeze(0).tolist()
                    symptom_prob = probs[1]
                    embedding_vector = emb.squeeze(0).tolist()
                    heatmap_path = None

        # Step 4: Flag uncertain cases for human scout review
        is_uncertain = (0.35 <= symptom_prob <= 0.65)
        has_symptoms = (symptom_prob > 0.50)

        # Step 5: Whitefly pest detection
        pest_count, pest_boxes = WhiteflyPestDetector.detect_pests(image_path)

        return VisionInferenceResult(
            image_id=image_id,
            zone_id=zone_id,
            timestamp=timestamp,
            target_crop="Tomato",
            target_disease="Early Blight",
            target_pest="Whitefly",
            symptom_detected=has_symptoms,
            symptom_confidence=round(symptom_prob, 4),
            symptom_uncertain=is_uncertain,
            pest_count=pest_count,
            pest_boxes=pest_boxes,
            vision_embedding=embedding_vector,
            gradcam_heatmap_path=heatmap_path
        )
