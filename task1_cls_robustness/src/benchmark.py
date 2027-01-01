"""Hardware efficiency benchmark: Params, FLOPs/MACs, Latency, Throughput, and Peak VRAM."""

from __future__ import annotations

import argparse
import gc
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from fvcore.nn import FlopCountAnalysis

from shared.amp_utils import is_native_bf16_supported
from shared.io_utils import save_json
from shared.seed import get_system_info, set_seed
from task1_cls_robustness.src.models import build_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "task1_cls_robustness" / "results" / "benchmark.json"


def _clear_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and is_native_bf16_supported():
        return torch.bfloat16
    return torch.float16


def measure_flops(model: nn.Module, img_size: int = 224) -> dict[str, float]:
    """Compute static MACs (fvcore convention) and 2x FLOPs on a single (1, 3, H, W) input.

    Temporarily disables fused SDPA attention in timm ViT blocks so fvcore accurately accounts
    for QK^T and Attn@V matmuls instead of silently skipping fused attention ops.
    """
    model_cpu = model.to("cpu").eval()
    saved_fused: list[tuple[nn.Module, bool]] = []
    for mod in model_cpu.modules():
        if hasattr(mod, "fused_attn"):
            saved_fused.append((mod, bool(mod.fused_attn)))
            mod.fused_attn = False
    try:
        dummy = torch.randn(1, 3, img_size, img_size)
        flops_analyzer = FlopCountAnalysis(model_cpu, dummy)
        flops_analyzer.unsupported_ops_warnings(False)
        flops_analyzer.uncalled_modules_warnings(False)
        macs = float(flops_analyzer.total())
    finally:
        for mod, old_val in saved_fused:
            mod.fused_attn = old_val
    return {
        "macs": int(macs),
        "macs_g": round(macs / 1e9, 4),
        "flops_2x_g": round((2.0 * macs) / 1e9, 4),
        "convention_note": (
            "fvcore counts 1 MAC (multiply-add) as 1 op; flops_2x_g = 2 * macs_g; "
            "ViT fused_attn disabled during profiling so SDPA attention matmuls are included."
        ),
    }


@torch.inference_mode()
def benchmark_inference(
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    img_size: int,
    use_amp: bool,
    warmup_iters: int,
    measure_iters: int,
) -> dict[str, float]:
    """Benchmark latency, throughput, and peak inference VRAM under fixed precision."""
    model.eval()
    _clear_cuda(device)
    amp_enabled = use_amp and device.type == "cuda"
    dtype = _amp_dtype(device) if amp_enabled else None

    x = torch.randn(batch_size, 3, img_size, img_size, device=device)

    for _ in range(warmup_iters):
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=dtype):
            _ = model(x)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    latencies_ms: list[float] = []
    if device.type == "cuda":
        for _ in range(measure_iters):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            with torch.amp.autocast(device_type="cuda", enabled=amp_enabled, dtype=dtype):
                _ = model(x)
            end_ev.record()
            torch.cuda.synchronize(device)
            latencies_ms.append(float(start_ev.elapsed_time(end_ev)))
        peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    else:
        for _ in range(measure_iters):
            t0 = time.perf_counter()
            _ = model(x)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_vram_mb = 0.0

    latencies_sorted = sorted(latencies_ms)
    mean_ms = statistics.mean(latencies_ms)
    std_ms = statistics.stdev(latencies_ms) if len(latencies_ms) > 1 else 0.0
    median_ms = statistics.median(latencies_ms)
    p95_idx = min(len(latencies_sorted) - 1, int(round(0.95 * (len(latencies_sorted) - 1))))
    p95_ms = latencies_sorted[p95_idx]

    ms_per_img = mean_ms / batch_size
    throughput = 1000.0 / max(ms_per_img, 1e-9)
    return {
        "batch_size": batch_size,
        "precision": str(dtype).replace("torch.", "") if amp_enabled else "fp32",
        "warmup_iters": warmup_iters,
        "measure_iters": measure_iters,
        "mean_ms_per_batch": round(mean_ms, 4),
        "std_ms_per_batch": round(std_ms, 4),
        "median_ms_per_batch": round(median_ms, 4),
        "p95_ms_per_batch": round(p95_ms, 4),
        "ms_per_image": round(ms_per_img, 4),
        "throughput_img_per_sec": round(throughput, 2),
        "peak_vram_mb": peak_vram_mb,
    }


def benchmark_train_step_vram(
    model_name: str,
    device: torch.device,
    batch_size: int = 64,
    img_size: int = 224,
    use_amp: bool = True,
) -> dict[str, Any]:
    """Measure peak VRAM of a realistic training step (forward + backward + AdamW)."""
    _clear_cuda(device)
    model, _ = build_model(model_name, num_classes=10, pretrained=False)
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    criterion = nn.CrossEntropyLoss()

    amp_enabled = use_amp and device.type == "cuda"
    dtype = _amp_dtype(device) if amp_enabled else None

    x = torch.randn(batch_size, 3, img_size, img_size, device=device)
    y = torch.randint(0, 10, (batch_size,), device=device)

    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=dtype):
            out = model(x)
            loss = criterion(out, y)
        loss.backward()
        optimizer.step()

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    )
    del model, optimizer, x, y
    _clear_cuda(device)
    return {
        "batch_size": batch_size,
        "precision": str(dtype).replace("torch.", "") if amp_enabled else "fp32",
        "peak_train_step_vram_mb": peak_vram_mb,
    }


def run_benchmark(
    models: list[str] | None = None,
    batch_sizes: list[int] | None = None,
    img_size: int = 224,
    seed: int = 42,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    fast: bool = False,
) -> dict[str, Any]:
    """Run complete efficiency benchmark across requested models."""
    set_seed(seed, deterministic=False)
    models = models or ["resnet18", "vit_small"]
    batch_sizes = batch_sizes or [1, 32, 64]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results: dict[str, Any] = {
        "system_info": get_system_info(),
        "img_size": img_size,
        "device": str(device),
        "models": {},
    }

    for model_name in models:
        print(f"[Benchmark] Profiling {model_name} on {device} ...")
        model, spec = build_model(model_name, num_classes=10, pretrained=False)
        flops_info = measure_flops(model, img_size=img_size)
        model = model.to(device)

        inf_records: list[dict[str, Any]] = []
        precisions = [False, True] if device.type == "cuda" else [False]
        for use_amp in precisions:
            for bs in batch_sizes:
                if fast:
                    warmup, iters = 3, 10
                else:
                    warmup = 50 if bs == 1 else 20
                    iters = 200 if bs == 1 else 100
                rec = benchmark_inference(
                    model=model,
                    device=device,
                    batch_size=bs,
                    img_size=img_size,
                    use_amp=use_amp,
                    warmup_iters=warmup,
                    measure_iters=iters,
                )
                inf_records.append(rec)
                print(
                    f"  {model_name} | {rec['precision']:>4s} | BS={bs:2d} | "
                    f"{rec['mean_ms_per_batch']:6.2f} ms/batch ({rec['ms_per_image']:5.2f} ms/img, "
                    f"{rec['throughput_img_per_sec']:7.1f} img/s) | VRAM={rec['peak_vram_mb']:.1f} MB"
                )

        del model
        _clear_cuda(device)

        train_vram_records = [
            benchmark_train_step_vram(model_name, device, batch_size=64, img_size=img_size, use_amp=u)
            for u in precisions
        ]

        results["models"][model_name] = {
            "display_name": spec["display_name"],
            "family": spec["family"],
            "source": spec["source"],
            "params_total": spec["params_total"],
            "params_m": round(spec["params_total"] / 1e6, 4),
            "flops": flops_info,
            "inference": inf_records,
            "train_step_vram": train_vram_records,
        }

    save_json(results, output_path)
    print(f"[Benchmark] Saved benchmark results -> {output_path}")
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark ResNet-18 and ViT-Small efficiency (Task 1)")
    p.add_argument("--models", nargs="+", default=["resnet18", "vit_small"], choices=["resnet18", "vit_small"])
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32, 64])
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_PATH))
    p.add_argument("--fast", action="store_true", help="Use tiny warmup/measure iterations for smoke testing")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        models=args.models,
        batch_sizes=args.batch_sizes,
        img_size=args.img_size,
        seed=args.seed,
        output_path=args.output,
        fast=args.fast,
    )
