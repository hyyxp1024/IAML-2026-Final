"""FP16 half-precision & ONNX/INT8 static QDQ quantization benchmark for Task 4.

Tests lightweight trained checkpoints (ResNet-18 Heatmap Keypoint and/or ResNet-18 U-Net Segmentation):
1. GPU PyTorch FP32 vs PyTorch FP16 (latency speedup, VRAM reduction, accuracy delta)
2. CPU ONNX Runtime FP32 vs ONNX INT8 Static QDQ (calibrated on 100 train samples: size MB, latency speedup, accuracy delta)
"""

from __future__ import annotations

import argparse
import gc
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from torch.utils.data import DataLoader

from shared.amp_utils import default_ort_threads
from shared.io_utils import ensure_dir, load_json, save_json
from shared.seed import get_system_info, set_seed
from task4_seg_keypoint.src.data import CocoPersonSegDataset, CocoSinglePersonKeypointDataset
from task4_seg_keypoint.src.keypoint_models import (
    ResNet18HeatmapPose,
    compute_keypoint_metrics,
    decode_heatmaps_argmax_offset,
)
from task4_seg_keypoint.src.seg_models import UNetResNet18
from task4_seg_keypoint.src.train_seg import compute_seg_metrics_from_masks

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "coco2017_person"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "task4_seg_keypoint" / "splits" / "coco_person_2000_500_seed42.json"
DEFAULT_CKPT_ROOT = PROJECT_ROOT / "outputs" / "task4" / "checkpoints"
DEFAULT_ONNX_DIR = PROJECT_ROOT / "outputs" / "task4" / "onnx"
DEFAULT_RESULTS_JSON = PROJECT_ROOT / "task4_seg_keypoint" / "results" / "quantization_results.json"


class NumpyCalibReader(CalibrationDataReader):
    """ONNX static quantization calibration reader over numpy input tensors."""

    def __init__(self, input_name: str, samples: list[np.ndarray]) -> None:
        self.input_name = input_name
        self._iter = iter([{self.input_name: s} for s in samples])

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)


def _export_onnx_and_quantize_int8(
    model_fp32: torch.nn.Module,
    dummy_input: torch.Tensor,
    calib_samples: list[np.ndarray],
    fp32_path: Path,
    int8_path: Path,
) -> tuple[Path, Path]:
    work_dir = ensure_dir(fp32_path.resolve().parent)
    fp32_abs = work_dir / fp32_path.name
    int8_abs = work_dir / int8_path.name
    model_cpu = model_fp32.to("cpu").eval()
    torch.onnx.export(
        model_cpu,
        dummy_input.to("cpu"),
        str(fp32_abs),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )
    reader = NumpyCalibReader("input", calib_samples)
    # Run quantization using pure-ASCII relative paths + relative tempdir to avoid
    # Windows C++ onnx.shape_inference failures on non-ASCII (Chinese) directories.
    old_cwd = os.getcwd()
    old_tempdir = tempfile.tempdir
    try:
        os.chdir(work_dir)
        tempfile.tempdir = "."
        quantize_static(
            model_input=fp32_abs.name,
            model_output=int8_abs.name,
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
        )
    finally:
        tempfile.tempdir = old_tempdir
        os.chdir(old_cwd)
    return fp32_abs, int8_abs


@torch.inference_mode()
def _time_gpu_pytorch(model: torch.nn.Module, x: torch.Tensor, warmup: int, iters: int) -> tuple[float, float]:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        _ = model(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ms: list[float] = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        _ = model(x)
        e.record()
        torch.cuda.synchronize()
        ms.append(float(s.elapsed_time(e)))
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    return round(statistics.mean(ms), 4), peak_vram


def _time_ort_cpu(session: ort.InferenceSession, x_np: np.ndarray, warmup: int, iters: int) -> float:
    inp_name = session.get_inputs()[0].name
    for _ in range(warmup):
        _ = session.run(None, {inp_name: x_np})
    ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = session.run(None, {inp_name: x_np})
        ms.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.mean(ms), 4)


def quantize_keypoint_model(
    ckpt_path: Path,
    manifest: dict[str, Any],
    images_root: Path,
    onnx_dir: Path,
    fast: bool = False,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model_fp32 = ResNet18HeatmapPose(num_keypoints=17, pretrained=False)
    model_fp32.load_state_dict(ckpt["state_dict"])
    model_fp32.eval()

    train_ds = CocoSinglePersonKeypointDataset(manifest["train"], images_root, is_train=False, use_flip_swap=False)
    val_ds = CocoSinglePersonKeypointDataset(manifest["val"], images_root, is_train=False, use_flip_swap=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    n_calib = min(16 if fast else 100, len(train_ds))
    calib_samples = [train_ds[i]["image"].unsqueeze(0).numpy().astype(np.float32) for i in range(n_calib)]

    fp32_onnx, int8_onnx = _export_onnx_and_quantize_int8(
        model_fp32,
        torch.randn(1, 3, 256, 192),
        calib_samples,
        onnx_dir / "pose_resnet18_fp32.onnx",
        onnx_dir / "pose_resnet18_int8.onnx",
    )

    out: dict[str, Any] = {
        "model": "ResNet-18 Heatmap Keypoint",
        "input_shape": [1, 3, 256, 192],
        "onnx_fp32_size_mb": round(fp32_onnx.stat().st_size / (1024**2), 2),
        "onnx_int8_size_mb": round(int8_onnx.stat().st_size / (1024**2), 2),
    }

    warmup, iters = (5, 15) if fast else (30, 100)
    max_b = 2 if fast else 0

    # 1. GPU PyTorch FP32 vs FP16
    if device.type == "cuda":
        m_gpu32 = ResNet18HeatmapPose(num_keypoints=17, pretrained=False).to(device).eval()
        m_gpu32.load_state_dict(ckpt["state_dict"])
        x32 = torch.randn(1, 3, 256, 192, device=device)
        lat32, vram32 = _time_gpu_pytorch(m_gpu32, x32, warmup, iters)

        preds32, gts, orig_gts, orig_bboxes, orig_areas, inv_mats, ws = [], [], [], [], [], [], []
        with torch.inference_mode():
            for step, b in enumerate(val_loader):
                if max_b > 0 and step >= max_b:
                    break
                hm = m_gpu32(b["image"].to(device))
                preds32.append(decode_heatmaps_argmax_offset(hm))
                gts.append(b["coords_px"].numpy())
                orig_gts.append(b["orig_coords_px"].numpy())
                orig_bboxes.append(b["orig_bbox"].numpy())
                orig_areas.append(b["orig_area"].numpy())
                inv_mats.append(b["inv_mat"].numpy())
                ws.append(b["weights"].numpy())
        gts_np = np.concatenate(gts)
        orig_gts_np = np.concatenate(orig_gts)
        orig_bboxes_np = np.concatenate(orig_bboxes)
        orig_areas_np = np.concatenate(orig_areas)
        inv_mats_np = np.concatenate(inv_mats)
        ws_np = np.concatenate(ws)
        met32 = compute_keypoint_metrics(
            np.concatenate(preds32),
            gts_np,
            ws_np,
            inv_mats=inv_mats_np,
            orig_gt_px=orig_gts_np,
            orig_bboxes=orig_bboxes_np,
            orig_areas=orig_areas_np,
        )

        m_gpu16 = m_gpu32.half()
        x16 = x32.half()
        lat16, vram16 = _time_gpu_pytorch(m_gpu16, x16, warmup, iters)
        preds16 = []
        with torch.inference_mode():
            for step, b in enumerate(val_loader):
                if max_b > 0 and step >= max_b:
                    break
                hm = m_gpu16(b["image"].to(device).half())
                preds16.append(decode_heatmaps_argmax_offset(hm))
        met16 = compute_keypoint_metrics(
            np.concatenate(preds16),
            gts_np,
            ws_np,
            inv_mats=inv_mats_np,
            orig_gt_px=orig_gts_np,
            orig_bboxes=orig_bboxes_np,
            orig_areas=orig_areas_np,
        )

        out["gpu_pytorch"] = {
            "fp32": {"latency_ms": lat32, "peak_vram_mb": vram32, "PCK@0.05": met32["PCK@0.05"], "PCK@0.10": met32["PCK@0.10"], "OKS_AP": met32["OKS_AP_50_95"]},
            "fp16": {"latency_ms": lat16, "peak_vram_mb": vram16, "PCK@0.05": met16["PCK@0.05"], "PCK@0.10": met16["PCK@0.10"], "OKS_AP": met16["OKS_AP_50_95"]},
            "speedup_fp16_vs_fp32": round(lat32 / max(lat16, 1e-6), 3),
            "delta_PCK@0.05": round(met16["PCK@0.05"] - met32["PCK@0.05"], 3),
        }

    # 2. CPU ONNX Runtime FP32 vs INT8
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = default_ort_threads(4)
    sess32 = ort.InferenceSession(fp32_onnx.read_bytes(), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    sess8 = ort.InferenceSession(int8_onnx.read_bytes(), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    dummy_np = np.random.randn(1, 3, 256, 192).astype(np.float32)
    ort_lat32 = _time_ort_cpu(sess32, dummy_np, warmup=3 if fast else 10, iters=10 if fast else 50)
    ort_lat8 = _time_ort_cpu(sess8, dummy_np, warmup=3 if fast else 10, iters=10 if fast else 50)

    n_eval = min(16 if fast else len(val_ds), len(val_ds))
    p_o32, p_o8, g_o, og_o, ob_o, oa_o, im_o, w_o = [], [], [], [], [], [], [], []
    for i in range(n_eval):
        item = val_ds[i]
        inp = item["image"].unsqueeze(0).numpy().astype(np.float32)
        hm32 = torch.from_numpy(sess32.run(None, {"input": inp})[0])
        hm8 = torch.from_numpy(sess8.run(None, {"input": inp})[0])
        p_o32.append(decode_heatmaps_argmax_offset(hm32))
        p_o8.append(decode_heatmaps_argmax_offset(hm8))
        g_o.append(item["coords_px"].unsqueeze(0).numpy())
        og_o.append(item["orig_coords_px"].unsqueeze(0).numpy())
        ob_o.append(item["orig_bbox"].unsqueeze(0).numpy())
        oa_o.append(item["orig_area"].unsqueeze(0).numpy())
        im_o.append(item["inv_mat"].unsqueeze(0).numpy())
        w_o.append(item["weights"].unsqueeze(0).numpy())

    g_o_np = np.concatenate(g_o)
    og_o_np = np.concatenate(og_o)
    ob_o_np = np.concatenate(ob_o)
    oa_o_np = np.concatenate(oa_o)
    im_o_np = np.concatenate(im_o)
    w_o_np = np.concatenate(w_o)
    m_o32 = compute_keypoint_metrics(
        np.concatenate(p_o32), g_o_np, w_o_np, inv_mats=im_o_np, orig_gt_px=og_o_np, orig_bboxes=ob_o_np, orig_areas=oa_o_np
    )
    m_o8 = compute_keypoint_metrics(
        np.concatenate(p_o8), g_o_np, w_o_np, inv_mats=im_o_np, orig_gt_px=og_o_np, orig_bboxes=ob_o_np, orig_areas=oa_o_np
    )
    out["cpu_onnx"] = {
        "fp32": {"latency_ms": ort_lat32, "PCK@0.05": m_o32["PCK@0.05"], "PCK@0.10": m_o32["PCK@0.10"], "OKS_AP": m_o32["OKS_AP_50_95"]},
        "int8": {"latency_ms": ort_lat8, "PCK@0.05": m_o8["PCK@0.05"], "PCK@0.10": m_o8["PCK@0.10"], "OKS_AP": m_o8["OKS_AP_50_95"]},
        "speedup_int8_vs_fp32": round(ort_lat32 / max(ort_lat8, 1e-6), 3),
        "size_compression_ratio": round(out["onnx_fp32_size_mb"] / max(out["onnx_int8_size_mb"], 1e-6), 3),
        "delta_PCK@0.05": round(m_o8["PCK@0.05"] - m_o32["PCK@0.05"], 3),
    }
    return out


def quantize_seg_model(
    ckpt_path: Path,
    manifest: dict[str, Any],
    images_root: Path,
    onnx_dir: Path,
    fast: bool = False,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model_fp32 = UNetResNet18(num_classes=2, pretrained=False)
    model_fp32.load_state_dict(ckpt["state_dict"])
    model_fp32.eval()

    train_ds = CocoPersonSegDataset(manifest["train"], images_root, img_size=256, is_train=False)
    val_ds = CocoPersonSegDataset(manifest["val"], images_root, img_size=256, is_train=False)

    n_calib = min(16 if fast else 100, len(train_ds))
    calib_samples = [train_ds[i][0].unsqueeze(0).numpy().astype(np.float32) for i in range(n_calib)]

    fp32_onnx, int8_onnx = _export_onnx_and_quantize_int8(
        model_fp32,
        torch.randn(1, 3, 256, 256),
        calib_samples,
        onnx_dir / "unet_resnet18_fp32.onnx",
        onnx_dir / "unet_resnet18_int8.onnx",
    )

    out: dict[str, Any] = {
        "model": "U-Net (ResNet-18) Segmentation",
        "input_shape": [1, 3, 256, 256],
        "onnx_fp32_size_mb": round(fp32_onnx.stat().st_size / (1024**2), 2),
        "onnx_int8_size_mb": round(int8_onnx.stat().st_size / (1024**2), 2),
    }

    warmup, iters = (5, 15) if fast else (30, 100)
    n_eval = min(16 if fast else len(val_ds), len(val_ds))

    if device.type == "cuda":
        m_gpu32 = UNetResNet18(num_classes=2, pretrained=False).to(device).eval()
        m_gpu32.load_state_dict(ckpt["state_dict"])
        x32 = torch.randn(1, 3, 256, 256, device=device)
        lat32, vram32 = _time_gpu_pytorch(m_gpu32, x32, warmup, iters)

        preds32, gts = [], []
        with torch.inference_mode():
            for i in range(n_eval):
                im, mk = val_ds[i]
                logits = m_gpu32(im.unsqueeze(0).to(device))
                preds32.append(logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8))
                gts.append(mk.numpy().astype(np.uint8))
        met32 = compute_seg_metrics_from_masks(preds32, gts)

        m_gpu16 = m_gpu32.half()
        lat16, vram16 = _time_gpu_pytorch(m_gpu16, x32.half(), warmup, iters)
        preds16 = []
        with torch.inference_mode():
            for i in range(n_eval):
                im, _ = val_ds[i]
                logits = m_gpu16(im.unsqueeze(0).to(device).half())
                preds16.append(logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8))
        met16 = compute_seg_metrics_from_masks(preds16, gts)

        out["gpu_pytorch"] = {
            "fp32": {"latency_ms": lat32, "peak_vram_mb": vram32, "mIoU": met32["mIoU"], "dice": met32["dice"], "boundary_f1": met32["boundary_f1"]},
            "fp16": {"latency_ms": lat16, "peak_vram_mb": vram16, "mIoU": met16["mIoU"], "dice": met16["dice"], "boundary_f1": met16["boundary_f1"]},
            "speedup_fp16_vs_fp32": round(lat32 / max(lat16, 1e-6), 3),
            "delta_mIoU": round(met16["mIoU"] - met32["mIoU"], 3),
        }

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = default_ort_threads(4)
    sess32 = ort.InferenceSession(fp32_onnx.read_bytes(), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    sess8 = ort.InferenceSession(int8_onnx.read_bytes(), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    dummy_np = np.random.randn(1, 3, 256, 256).astype(np.float32)
    ort_lat32 = _time_ort_cpu(sess32, dummy_np, warmup=3 if fast else 10, iters=10 if fast else 50)
    ort_lat8 = _time_ort_cpu(sess8, dummy_np, warmup=3 if fast else 10, iters=10 if fast else 50)

    p32, p8, g_o = [], [], []
    for i in range(n_eval):
        im, mk = val_ds[i]
        inp = im.unsqueeze(0).numpy().astype(np.float32)
        p32.append(sess32.run(None, {"input": inp})[0].argmax(axis=1)[0].astype(np.uint8))
        p8.append(sess8.run(None, {"input": inp})[0].argmax(axis=1)[0].astype(np.uint8))
        g_o.append(mk.numpy().astype(np.uint8))
    m32 = compute_seg_metrics_from_masks(p32, g_o)
    m8 = compute_seg_metrics_from_masks(p8, g_o)

    out["cpu_onnx"] = {
        "fp32": {"latency_ms": ort_lat32, "mIoU": m32["mIoU"], "dice": m32["dice"], "boundary_f1": m32["boundary_f1"]},
        "int8": {"latency_ms": ort_lat8, "mIoU": m8["mIoU"], "dice": m8["dice"], "boundary_f1": m8["boundary_f1"]},
        "speedup_int8_vs_fp32": round(ort_lat32 / max(ort_lat8, 1e-6), 3),
        "size_compression_ratio": round(out["onnx_fp32_size_mb"] / max(out["onnx_int8_size_mb"], 1e-6), 3),
        "delta_mIoU": round(m8["mIoU"] - m32["mIoU"], 3),
    }
    return out


def run_quantization_benchmark(
    data_root: str | Path = DEFAULT_DATA_ROOT,
    split_path: str | Path = DEFAULT_SPLIT_PATH,
    ckpt_root: str | Path = DEFAULT_CKPT_ROOT,
    onnx_dir: str | Path = DEFAULT_ONNX_DIR,
    output_json: str | Path = DEFAULT_RESULTS_JSON,
    seed: int = 42,
    fast: bool = False,
) -> dict[str, Any]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    set_seed(seed, deterministic=False)

    manifest = load_json(split_path)
    images_root = Path(data_root) / "images"
    ckpt_p = Path(ckpt_root)
    onnx_p = ensure_dir(onnx_dir)

    results: dict[str, Any] = {"system_info": get_system_info(), "seed": seed, "models": {}}

    kp_ckpt = ckpt_p / "keypoint" / "heatmap_full" / "best.pt"
    if kp_ckpt.is_file():
        print("[Task4 Quant] Benchmarking FP16 & ONNX INT8 on ResNet-18 Heatmap Keypoint ...")
        results["models"]["keypoint_resnet18_heatmap"] = quantize_keypoint_model(kp_ckpt, manifest, images_root, onnx_p, fast=fast)

    seg_ckpt = ckpt_p / "seg" / "unet_resnet18" / "best.pt"
    if seg_ckpt.is_file():
        print("[Task4 Quant] Benchmarking FP16 & ONNX INT8 on U-Net (ResNet-18) Segmentation ...")
        results["models"]["seg_unet_resnet18"] = quantize_seg_model(seg_ckpt, manifest, images_root, onnx_p, fast=fast)

    save_json(results, output_json)
    print(f"[Task4 Quant] Saved quantization benchmark -> {output_json}")
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FP16 & ONNX INT8 quantization benchmark (Task 4)")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT_PATH))
    p.add_argument("--ckpt-root", type=str, default=str(DEFAULT_CKPT_ROOT))
    p.add_argument("--onnx-dir", type=str, default=str(DEFAULT_ONNX_DIR))
    p.add_argument("--output-json", type=str, default=str(DEFAULT_RESULTS_JSON))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fast", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_quantization_benchmark(
        data_root=a.data_root,
        split_path=a.split_path,
        ckpt_root=a.ckpt_root,
        onnx_dir=a.onnx_dir,
        output_json=a.output_json,
        seed=a.seed,
        fast=a.fast,
    )
