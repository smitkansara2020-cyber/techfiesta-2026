"""Edge deployment benchmarks and model quantization (INT8 & TorchScript) for field edge nodes.

Benchmarks:
1. Float32 unquantized baseline latency & memory footprint.
2. Dynamic INT8 quantization for CPU edge inference (Raspberry Pi / Jetson Nano / field gateways).
3. TorchScript JIT compilation for zero-dependency edge runtimes.
"""

import time
import os
import torch
import torch.nn as nn
from typing import Dict, Any

from src.risk_model import SequenceAttentionRiskModel
from src.vision import LeafSymptomClassifier


class EdgeOptimizationBenchmarker:
    """Benchmarks latency, throughput, and memory compression on edge-ready architectures."""

    def __init__(self, export_dir: str = "models/edge_export"):
        self.export_dir = export_dir
        os.makedirs(export_dir, exist_ok=True)

    def benchmark_attention_risk_model(self, num_runs: int = 100) -> Dict[str, Any]:
        """Benchmarks the PyTorch Sequence Attention Transformer model on CPU."""
        model_fp32 = SequenceAttentionRiskModel(input_dim=5, n_embd=64, n_head=4, n_layer=2, block_size=72)
        model_fp32.eval()

        # Dummy input: batch 1, 72 time steps, 5 sensor channels
        dummy_input = torch.randn(1, 72, 5, dtype=torch.float32)

        # 1. Float32 Baseline
        # Warmup
        for _ in range(10): _ = model_fp32(dummy_input)
        
        t0 = time.perf_counter()
        for _ in range(num_runs):
            _ = model_fp32(dummy_input)
        fp32_latency_ms = ((time.perf_counter() - t0) / num_runs) * 1000.0

        # Save FP32 model
        fp32_path = os.path.join(self.export_dir, "attention_model_fp32.pt")
        torch.save(model_fp32.state_dict(), fp32_path)
        fp32_size_kb = os.path.getsize(fp32_path) / 1024.0

        # 2. Dynamic INT8 Quantization (Linear layers)
        quantized_model = torch.ao.quantization.quantize_dynamic(
            model_fp32, {nn.Linear}, dtype=torch.qint8
        )
        for _ in range(10): _ = quantized_model(dummy_input)

        t0 = time.perf_counter()
        for _ in range(num_runs):
            _ = quantized_model(dummy_input)
        int8_latency_ms = ((time.perf_counter() - t0) / num_runs) * 1000.0

        int8_path = os.path.join(self.export_dir, "attention_model_int8.pt")
        torch.save(quantized_model.state_dict(), int8_path)
        int8_size_kb = os.path.getsize(int8_path) / 1024.0

        # 3. TorchScript JIT Tracing
        traced_model = torch.jit.trace(model_fp32, dummy_input)
        jit_path = os.path.join(self.export_dir, "attention_model_jit.pt")
        traced_model.save(jit_path)
        jit_size_kb = os.path.getsize(jit_path) / 1024.0

        t0 = time.perf_counter()
        for _ in range(num_runs):
            _ = traced_model(dummy_input)
        jit_latency_ms = ((time.perf_counter() - t0) / num_runs) * 1000.0

        return {
            "model": "SequenceAttentionRiskModel",
            "fp32_latency_ms": round(fp32_latency_ms, 3),
            "fp32_size_kb": round(fp32_size_kb, 1),
            "int8_latency_ms": round(int8_latency_ms, 3),
            "int8_size_kb": round(int8_size_kb, 1),
            "jit_latency_ms": round(jit_latency_ms, 3),
            "jit_size_kb": round(jit_size_kb, 1),
            "quantization_speedup": round(fp32_latency_ms / max(0.001, int8_latency_ms), 2)
        }

    def benchmark_vision_model(self, num_runs: int = 50) -> Dict[str, Any]:
        """Benchmarks the MobileNetV3 leaf symptom classifier."""
        vision_model = LeafSymptomClassifier()
        vision_model.eval()
        dummy_img = torch.randn(1, 3, 224, 224, dtype=torch.float32)

        # FP32
        for _ in range(5): _ = vision_model(dummy_img)
        t0 = time.perf_counter()
        for _ in range(num_runs):
            _ = vision_model(dummy_img)
        fp32_lat = ((time.perf_counter() - t0) / num_runs) * 1000.0

        fp32_path = os.path.join(self.export_dir, "vision_mobilenet_fp32.pt")
        torch.save(vision_model.state_dict(), fp32_path)
        fp32_size_mb = os.path.getsize(fp32_path) / (1024.0 * 1024.0)

        # TorchScript JIT
        traced_vision = torch.jit.trace(vision_model, dummy_img)
        jit_path = os.path.join(self.export_dir, "vision_mobilenet_jit.pt")
        traced_vision.save(jit_path)
        jit_lat = 0.0
        t0 = time.perf_counter()
        for _ in range(num_runs):
            _ = traced_vision(dummy_img)
        jit_lat = ((time.perf_counter() - t0) / num_runs) * 1000.0

        return {
            "model": "LeafSymptomClassifier (MobileNetV3)",
            "fp32_latency_ms": round(fp32_lat, 2),
            "fp32_size_mb": round(fp32_size_mb, 2),
            "jit_latency_ms": round(jit_lat, 2),
            "jit_size_mb": round(os.path.getsize(jit_path) / (1024.0 * 1024.0), 2)
        }


def main():
    print("=" * 70)
    print("EDGE DEPLOYMENT & MODEL QUANTIZATION BENCHMARK")
    print("=" * 70)

    bench = EdgeOptimizationBenchmarker()
    
    print("\n1. Benchmarking Karpathy-Inspired Sequence Attention Transformer...")
    res_att = bench.benchmark_attention_risk_model(num_runs=100)
    print(f"  - FP32 Model  : {res_att['fp32_latency_ms']} ms/sample | File size: {res_att['fp32_size_kb']} KB")
    print(f"  - INT8 Model  : {res_att['int8_latency_ms']} ms/sample | File size: {res_att['int8_size_kb']} KB")
    print(f"  - JIT Traced  : {res_att['jit_latency_ms']} ms/sample | File size: {res_att['jit_size_kb']} KB")
    print(f"  --> Edge Quantization Speedup: {res_att['quantization_speedup']}x")

    print("\n2. Benchmarking MobileNetV3 Vision Classifier...")
    res_vis = bench.benchmark_vision_model(num_runs=50)
    print(f"  - FP32 Model  : {res_vis['fp32_latency_ms']} ms/sample | File size: {res_vis['fp32_size_mb']} MB")
    print(f"  - JIT Traced  : {res_vis['jit_latency_ms']} ms/sample | File size: {res_vis['jit_size_mb']} MB")

    print("\n" + "=" * 70)
    print("ALL EDGE ARTIFACTS SAVED TO models/edge_export/")
    print("=" * 70)


if __name__ == "__main__":
    main()
