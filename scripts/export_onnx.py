"""Optional ONNX exporter for SequenceAttentionRiskModel (TorchScript remains default)."""

import os
import sys
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.risk_model import SequenceAttentionRiskModel


def export_onnx(output_path: str = "models/edge_export/attention_model.onnx") -> bool:
    try:
        import onnx  # noqa: F401
    except ImportError:
        print("SKIPPED: optional 'onnx' package is not installed (pip install -r requirements-onnx.txt). TorchScript remains default.")
        return False

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    model = SequenceAttentionRiskModel()
    model.eval()
    dummy = torch.randn(1, model.block_size, 5, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["sensor_sequence"],
        output_names=["risk_logits", "sequence_embedding"],
        dynamic_axes={
            "sensor_sequence": {0: "batch_size"},
            "risk_logits": {0: "batch_size"},
            "sequence_embedding": {0: "batch_size"},
        },
        opset_version=14,
    )
    print(f"Exported ONNX model to {output_path} ({os.path.getsize(output_path) / 1024.0:.1f} KB)")
    return True


if __name__ == "__main__":
    export_onnx()
