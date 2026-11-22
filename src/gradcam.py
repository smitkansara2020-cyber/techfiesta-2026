"""Grad-CAM (Gradient-Weighted Class Activation Mapping) for Leaf Symptom Explainability.

Generates transparent visual saliency heatmaps overlaid on field canopy images
to highlight the exact spatial regions (e.g. concentric target rings and necrotic margins)
that triggered the MobileNetV3 model's Early Blight prediction.
"""

import os
from typing import Tuple, Optional
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAMExplainer:
    """Computes Grad-CAM heatmaps for the penultimate convolutional layer of MobileNetV3."""

    def __init__(self, classifier: nn.Module):
        self.model = classifier
        self.model.eval()

        # MobileNetV3 features[-1] is the last convolutional block before pooling
        self.target_layer = self.model.features[-1]

        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None

        # Register forward and backward hooks on target conv layer
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: int = 1 # 1: Early Blight symptom
    ) -> np.ndarray:
        """
        Computes 2D normalized activation map (0.0 to 1.0) for the input tensor.
        input_tensor: shape (1, 3, 224, 224)
        """
        self.model.zero_grad()
        logits, _ = self.model(input_tensor)

        score = logits[0, target_class]
        score.backward(retain_graph=True)

        # Global average pool the gradients over spatial dimensions (H, W)
        # gradients shape: (1, Channels, H, W)
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])

        # Weight the feature channels by corresponding gradient importance
        activations = self.activations[0] # (Channels, H, W)
        for i in range(activations.size(0)):
            activations[i, :, :] *= pooled_gradients[i]

        # ReLU over weighted sum of activation maps (focus on positive evidence)
        heatmap = torch.mean(activations, dim=0).squeeze()
        heatmap = F.relu(heatmap)

        # Normalize heatmap between 0 and 1
        heatmap_np = heatmap.detach().cpu().numpy()
        max_val = np.max(heatmap_np)
        if max_val > 0:
            heatmap_np /= max_val
        else:
            heatmap_np = np.zeros_like(heatmap_np)

        return heatmap_np

    def overlay_heatmap(
        self,
        image_path: str,
        heatmap_2d: np.ndarray,
        output_path: str,
        alpha: float = 0.45
    ) -> str:
        """
        Resizes the activation map to original image dimensions, applies a JET colormap,
        and saves an alpha-blended diagnostic image.
        """
        with Image.open(image_path) as raw_img:
            orig_img = raw_img.convert("RGB")
            w, h = orig_img.size

            # Upsample 2D heatmap to original image resolution
            heatmap_img = Image.fromarray(np.uint8(255 * heatmap_2d)).resize((w, h), Image.Resampling.BILINEAR)
            heatmap_arr = np.array(heatmap_img, dtype=np.float32) / 255.0

            # Jet-like colormap generation without requiring matplotlib:
            # High activation -> Red, Mid -> Yellow/Green, Low -> Blue
            r = np.clip(1.5 - np.abs(heatmap_arr * 4.0 - 3.0), 0.0, 1.0)
            g = np.clip(1.5 - np.abs(heatmap_arr * 4.0 - 2.0), 0.0, 1.0)
            b = np.clip(1.5 - np.abs(heatmap_arr * 4.0 - 1.0), 0.0, 1.0)
            colormap_rgb = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)

            orig_arr = np.array(orig_img, dtype=np.float32)
            # Blend original canopy photo with saliency map where activation > 0.15
            mask = (heatmap_arr > 0.12)[:, :, None]
            blended = np.where(
                mask,
                (1.0 - alpha) * orig_arr + alpha * colormap_rgb,
                orig_arr
            ).astype(np.uint8)

            result_img = Image.fromarray(blended)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            result_img.save(output_path, format="JPEG", quality=90)

        return output_path
