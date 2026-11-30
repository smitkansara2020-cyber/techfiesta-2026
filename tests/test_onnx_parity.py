"""ONNX vs PyTorch FP32 numerical parity test (skips cleanly if onnxruntime is not installed)."""

import os
import sys
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.risk_model import SequenceAttentionRiskModel
from scripts.export_onnx import export_onnx


def test_onnx_parity():
    try:
        import onnxruntime as ort
    except ImportError:
        print("SKIPPED: optional 'onnxruntime' not installed; TorchScript remains default.")
        return

    onnx_path = "models/edge_export/attention_model.onnx"
    if not os.path.exists(onnx_path):
        ok = export_onnx(onnx_path)
        if not ok:
            print("SKIPPED: ONNX export unavailable without 'onnx' package.")
            return

    model = SequenceAttentionRiskModel()
    model.eval()
    x = torch.randn(2, model.block_size, 5, dtype=torch.float32)
    with torch.no_grad():
        pt_logits, pt_emb = model(x)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_logits, ort_emb = sess.run(None, {"sensor_sequence": x.numpy()})

    max_logit_diff = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
    max_emb_diff = float(np.max(np.abs(pt_emb.numpy() - ort_emb)))
    assert max_logit_diff < 1e-4, f"Logit parity mismatch: {max_logit_diff}"
    assert max_emb_diff < 1e-4, f"Embedding parity mismatch: {max_emb_diff}"
    print(f"[OK] ONNX parity passed! max_logit_diff={max_logit_diff:.2e}, max_emb_diff={max_emb_diff:.2e}")


if __name__ == "__main__":
    test_onnx_parity()
