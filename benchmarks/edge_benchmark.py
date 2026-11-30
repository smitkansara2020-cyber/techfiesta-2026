"""Real Edge Benchmark: p50/p95 latency, memory, CPU vs GPU, FP32 vs INT8 vs TorchScript,
MC-dropout (configurable N), and INT8 vs FP32 accuracy comparison.
"""

import argparse
import os
import sys
import time
import tracemalloc
import numpy as np
import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.risk_model import SequenceAttentionRiskModel
from src.train_attention_model import generate_synthetic_training_corpus


def measure_latency_and_mem(fn, warmup: int = 10, runs: int = 100):
    for _ in range(warmup):
        fn()
    latencies_ms = []
    tracemalloc.start()
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 3),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "peak_mem_kb": round(peak_bytes / 1024.0, 2),
    }


def evaluate_accuracy(model: nn.Module, val_dataset):
    model.eval()
    probs = []
    labels = []
    with torch.no_grad():
        for seq, lbl in val_dataset:
            logit, _ = model(seq.unsqueeze(0))
            probs.append(float(torch.sigmoid(logit).item()))
            labels.append(float(lbl.item()))
    probs_arr = np.array(probs)
    labels_arr = np.array(labels)
    preds = (probs_arr >= 0.5).astype(np.float32)
    acc = float(np.mean(preds == labels_arr))
    tp = float(np.sum((preds == 1) & (labels_arr == 1)))
    fp = float(np.sum((preds == 1) & (labels_arr == 0)))
    fn = float(np.sum((preds == 0) & (labels_arr == 1)))
    f1 = (2 * tp) / max(1.0, (2 * tp + fp + fn))
    return {"accuracy": round(acc, 4), "f1": round(f1, 4), "probs": probs_arr}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--mc-samples", type=int, default=25)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    model_fp32 = SequenceAttentionRiskModel()
    model_fp32.eval()
    dummy = torch.randn(1, model_fp32.block_size, 5, dtype=torch.float32)

    # 1. FP32 CPU
    fp32_perf = measure_latency_and_mem(lambda: model_fp32(dummy), runs=args.runs)

    # 2. TorchScript JIT (default edge runtime)
    traced = torch.jit.trace(model_fp32, dummy)
    jit_perf = measure_latency_and_mem(lambda: traced(dummy), runs=args.runs)

    # 3. Dynamic INT8 Quantization
    model_int8 = torch.ao.quantization.quantize_dynamic(model_fp32, {nn.Linear}, dtype=torch.qint8)
    int8_perf = measure_latency_and_mem(lambda: model_int8(dummy), runs=args.runs)

    # 4. MC-Dropout (configurable N; alert-trigger-only)
    def run_mc():
        model_fp32.train()
        with torch.no_grad():
            for _ in range(args.mc_samples):
                model_fp32(dummy)
        model_fp32.eval()

    mc_perf = measure_latency_and_mem(run_mc, warmup=3, runs=max(20, args.runs // 4))

    # 5. GPU check
    cuda_available = torch.cuda.is_available()
    gpu_perf = None
    if cuda_available:
        model_gpu = SequenceAttentionRiskModel().cuda().eval()
        dummy_gpu = dummy.cuda()
        gpu_perf = measure_latency_and_mem(lambda: model_gpu(dummy_gpu), runs=args.runs)

    # 6. INT8 vs FP32 Accuracy comparison
    _, val_dataset = generate_synthetic_training_corpus(num_farms=6, num_days_per_farm=21)
    fp32_eval = evaluate_accuracy(model_fp32, val_dataset)
    int8_eval = evaluate_accuracy(model_int8, val_dataset)
    prob_mae = float(np.mean(np.abs(fp32_eval["probs"] - int8_eval["probs"])))
    acc_drop = round(fp32_eval["accuracy"] - int8_eval["accuracy"], 4)
    f1_drop = round(fp32_eval["f1"] - int8_eval["f1"], 4)

    os.makedirs("benchmarks", exist_ok=True)
    report_lines = [
        "# Edge Benchmark Report (`SequenceAttentionRiskModel`)",
        "",
        f"- **PyTorch:** `{torch.__version__}` | **CUDA Available:** `{cuda_available}`",
        f"- **Runs per variant:** `{args.runs}` | **MC-Dropout `N`:** `{args.mc_samples}`",
        "",
        "## 1. Latency & Memory (CPU vs GPU, FP32 vs INT8 vs TorchScript vs MC-Dropout)",
        "",
        "| Variant | Device | p50 Latency (ms) | p95 Latency (ms) | Peak Traced Mem (KB) |",
        "|---|---|---:|---:|---:|",
        f"| FP32 Baseline | CPU | {fp32_perf['p50_ms']} | {fp32_perf['p95_ms']} | {fp32_perf['peak_mem_kb']} |",
        f"| TorchScript JIT (Default) | CPU | {jit_perf['p50_ms']} | {jit_perf['p95_ms']} | {jit_perf['peak_mem_kb']} |",
        f"| Dynamic INT8 | CPU | {int8_perf['p50_ms']} | {int8_perf['p95_ms']} | {int8_perf['peak_mem_kb']} |",
        f"| MC-Dropout (N={args.mc_samples}) | CPU | {mc_perf['p50_ms']} | {mc_perf['p95_ms']} | {mc_perf['peak_mem_kb']} |",
    ]
    if gpu_perf:
        report_lines.append(f"| FP32 Baseline | GPU | {gpu_perf['p50_ms']} | {gpu_perf['p95_ms']} | {gpu_perf['peak_mem_kb']} |")
    else:
        report_lines.append("| FP32 Baseline | GPU | N/A (CUDA unavailable) | N/A | N/A |")

    report_lines.extend([
        "",
        "> **Edge Policy:** Because MC-Dropout runs `N` stochastic forward passes (~"
        f"{mc_perf['p50_ms']} ms p50 vs {fp32_perf['p50_ms']} ms single-pass), **MC-Dropout is alert-trigger-only** "
        "(executed only when `calibrated_risk >= mc_alert_threshold` or explicitly requested).",
        "",
        "## 2. Quantized INT8 vs FP32 Accuracy Comparison",
        "",
        f"Evaluated on `{len(val_dataset)}` held-out validation windows:",
        "",
        "| Model | Accuracy | F1 Score | Mean Abs Prob Diff vs FP32 |",
        "|---|---:|---:|---:|",
        f"| FP32 Baseline | {fp32_eval['accuracy']} | {fp32_eval['f1']} | 0.0000 |",
        f"| Dynamic INT8 | {int8_eval['accuracy']} | {int8_eval['f1']} | {prob_mae:.5f} |",
        "",
        f"- **Accuracy Drop (FP32 - INT8):** `{acc_drop}`",
        f"- **F1 Drop (FP32 - INT8):** `{f1_drop}`",
    ])

    report_path = "benchmarks/EDGE_BENCHMARK_REPORT.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    print(f"Benchmark complete -> {report_path}")
    print(f"FP32 p50={fp32_perf['p50_ms']}ms p95={fp32_perf['p95_ms']}ms | INT8 p50={int8_perf['p50_ms']}ms p95={int8_perf['p95_ms']}ms | MC(N={args.mc_samples}) p50={mc_perf['p50_ms']}ms")
    print(f"Accuracy: FP32={fp32_eval['accuracy']} vs INT8={int8_eval['accuracy']} (drop={acc_drop}, prob_MAE={prob_mae:.5f})")


if __name__ == "__main__":
    main()
