"""Train & evaluate semantic segmentation models (U-Net, DeepLabV3 atrous ablations + DenseCRF, SegFormer)."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from shared.io_utils import ensure_dir, load_json, rel_path_str, save_csv, save_json
from shared.seed import get_system_info, make_generator, seed_worker, set_seed
from task4_seg_keypoint.src.data import CocoPersonSegDataset, IMAGENET_MEAN, IMAGENET_STD
from task4_seg_keypoint.src.seg_models import apply_densecrf_postprocess, build_seg_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "coco2017_person"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "task4_seg_keypoint" / "splits" / "coco_person_2000_500_seed42.json"
DEFAULT_CKPT_DIR = PROJECT_ROOT / "outputs" / "task4" / "checkpoints" / "seg"
DEFAULT_EXAMPLES_NPZ = PROJECT_ROOT / "outputs" / "task4" / "seg" / "seg_examples.npz"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "task4_seg_keypoint" / "results" / "seg"


def compute_boundary_f1(pred_bin: np.ndarray, gt_bin: np.ndarray, tol_px: int = 3) -> float:
    """Csurka et al. Boundary F1 score between binary foreground masks."""
    p = (pred_bin > 0).astype(np.uint8)
    g = (gt_bin > 0).astype(np.uint8)
    if p.sum() == 0 and g.sum() == 0:
        return 1.0
    if p.sum() == 0 or g.sum() == 0:
        return 0.0

    k3 = np.ones((3, 3), dtype=np.uint8)
    p_edge = p - cv2.erode(p, k3, iterations=1)
    g_edge = g - cv2.erode(g, k3, iterations=1)

    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
    p_dil = cv2.dilate(p_edge, k_tol, iterations=1)
    g_dil = cv2.dilate(g_edge, k_tol, iterations=1)

    p_sum = int(p_edge.sum())
    g_sum = int(g_edge.sum())
    if p_sum == 0 or g_sum == 0:
        return 0.0
    prec = float((p_edge & g_dil).sum()) / float(p_sum)
    rec = float((g_edge & p_dil).sum()) / float(g_sum)
    return 0.0 if (prec + rec) == 0.0 else (2.0 * prec * rec / (prec + rec))


def compute_seg_metrics_from_masks(preds: list[np.ndarray], gts: list[np.ndarray], tol_px: int = 3) -> dict[str, float]:
    """Compute dataset-level mIoU (bg+fg), Person IoU, Dice, and mean Boundary F1 (respecting ignore=255)."""
    inter_fg = union_fg = 0
    inter_bg = union_bg = 0
    tp_sum = fp_sum = fn_sum = 0
    bf1_list: list[float] = []

    for pred, gt in zip(preds, gts):
        valid = gt != 255
        p = (pred > 0) & valid
        g = (gt == 1) & valid
        tp = int((p & g).sum())
        fp = int((p & (~g) & valid).sum())
        fn = int(((~p) & g & valid).sum())
        tn = int(((~p) & (~g) & valid).sum())

        inter_fg += tp
        union_fg += tp + fp + fn
        inter_bg += tn
        union_bg += tn + fp + fn
        tp_sum += tp
        fp_sum += fp
        fn_sum += fn
        bf1_list.append(compute_boundary_f1(p.astype(np.uint8), g.astype(np.uint8), tol_px=tol_px))

    iou_fg = inter_fg / max(1, union_fg)
    iou_bg = inter_bg / max(1, union_bg)
    miou = 0.5 * (iou_fg + iou_bg)
    dice = (2.0 * tp_sum) / max(1, 2 * tp_sum + fp_sum + fn_sum)
    return {
        "mIoU": round(100.0 * miou, 3),
        "person_IoU": round(100.0 * iou_fg, 3),
        "bg_IoU": round(100.0 * iou_bg, 3),
        "dice": round(100.0 * dice, 3),
        "boundary_f1": round(100.0 * float(np.mean(bf1_list)), 3),
        "num_images": len(gts),
    }


def _dice_ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets, ignore_index=255)
    valid = (targets != 255).float()
    probs_fg = F.softmax(logits.float(), dim=1)[:, 1] * valid
    tgt_fg = (targets == 1).float() * valid
    inter = (probs_fg * tgt_fg).sum(dim=(1, 2))
    denom = probs_fg.sum(dim=(1, 2)) + tgt_fg.sum(dim=(1, 2)) + 1e-6
    dice_loss = 1.0 - (2.0 * inter / denom).mean()
    return ce + dice_loss


@torch.inference_mode()
def measure_bs1_inference_ms(
    model: nn.Module,
    img_size: int,
    device: torch.device,
    use_amp: bool = True,
    warmup: int = 10,
    iters: int = 50,
) -> float:
    """Measure fair batch_size=1 single-image GPU/CPU inference latency matching SAM's BS=1 timing."""
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_enabled else None)
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms_list: list[float] = []
    for _ in range(iters):
        if device.type == "cuda":
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            with torch.amp.autocast(device_type="cuda", enabled=amp_enabled, dtype=amp_dtype):
                _ = model(x)
            e.record()
            torch.cuda.synchronize(device)
            ms_list.append(float(s.elapsed_time(e)))
        else:
            t0 = time.perf_counter()
            _ = model(x)
            ms_list.append((time.perf_counter() - t0) * 1000.0)
    return round(float(statistics.mean(ms_list)), 3)


def _denorm_rgb(img_chw: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    arr = (img_chw.detach().cpu() * std + mean).clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (arr * 255.0).round().astype(np.uint8)


@torch.inference_mode()
def evaluate_seg_model(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
    run_densecrf: bool = False,
    max_batches: int = 0,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[np.ndarray]]:
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_enabled else None)

    preds: list[np.ndarray] = []
    crf_preds: list[np.ndarray] = []
    gts: list[np.ndarray] = []
    lat_ms_per_img: list[float] = []
    crf_ms_per_img: list[float] = []
    crf_backend = ""

    for step, (imgs, masks) in enumerate(val_loader):
        if max_batches > 0 and step >= max_batches:
            break
        imgs_gpu = imgs.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            logits = model(imgs_gpu)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lat_ms_per_img.append(dt_ms / imgs.size(0))

        probs = F.softmax(logits.float(), dim=1).cpu().numpy()
        pred_bin = probs.argmax(axis=1).astype(np.uint8)
        gt_bin = masks.numpy().astype(np.uint8)

        for i in range(imgs.size(0)):
            preds.append(pred_bin[i])
            gts.append(gt_bin[i])
            if run_densecrf:
                t_c = time.perf_counter()
                rgb = _denorm_rgb(imgs[i])
                c_mask, crf_backend = apply_densecrf_postprocess(rgb, probs[i])
                crf_ms_per_img.append((time.perf_counter() - t_c) * 1000.0)
                crf_preds.append(c_mask)

    base_metrics = compute_seg_metrics_from_masks(preds, gts)
    base_metrics["batched_ms_per_img"] = round(float(statistics.mean(lat_ms_per_img)), 3)
    base_metrics["inference_ms_per_img"] = base_metrics["batched_ms_per_img"]

    crf_metrics: dict[str, Any] | None = None
    if run_densecrf and crf_preds:
        crf_metrics = compute_seg_metrics_from_masks(crf_preds, gts)
        crf_metrics["crf_backend"] = crf_backend
        crf_metrics["crf_extra_ms_per_img"] = round(float(statistics.mean(crf_ms_per_img)), 3)
        crf_metrics["total_ms_per_img"] = round(base_metrics["inference_ms_per_img"] + crf_metrics["crf_extra_ms_per_img"], 3)

    return base_metrics, crf_metrics, preds


def train_and_eval_seg_run(
    run_name: str,
    arch: str,
    atrous_rates: tuple[int, int, int] = (6, 12, 18),
    run_densecrf: bool = False,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-4,
    img_size: int = 256,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    split_path: str | Path = DEFAULT_SPLIT_PATH,
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
    res_dir: str | Path = DEFAULT_RESULTS_DIR,
    num_workers: int = 4,
    seed: int = 42,
    smoke_test: bool = False,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    set_seed(seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_enabled else None)
    need_scaler = amp_enabled and amp_dtype == torch.float16

    manifest = load_json(split_path)
    images_root = Path(data_root) / "images"
    train_ds = CocoPersonSegDataset(manifest["train"], images_root, img_size=img_size, is_train=True)
    val_ds = CocoPersonSegDataset(manifest["val"], images_root, img_size=img_size, is_train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=4 if smoke_test else batch_size,
        shuffle=True,
        num_workers=0 if smoke_test else num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=4 if smoke_test else batch_size,
        shuffle=False,
        num_workers=0 if smoke_test else num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model, meta = build_seg_model(arch=arch, num_classes=2, atrous_rates=atrous_rates, pretrained=not smoke_test)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=need_scaler)
    run_epochs = 1 if smoke_test else epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, run_epochs), eta_min=lr * 0.05)

    run_ckpt_dir = ensure_dir(Path(ckpt_dir) / run_name)
    run_res_dir = ensure_dir(Path(res_dir) / run_name)
    best_ckpt = run_ckpt_dir / "best.pt"

    print(f"\n[Task4 Seg] Starting {run_name} ({meta['display_name']}) | epochs={run_epochs} | bs={batch_size} | img={img_size}")
    history: list[dict[str, Any]] = []
    best_miou = -1.0
    t0 = time.perf_counter()
    max_steps = 2 if smoke_test else 0

    for epoch in range(1, run_epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        loss_sum = 0.0
        n_steps = 0
        for step, (imgs, masks) in enumerate(train_loader):
            if max_steps > 0 and step >= max_steps:
                break
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                logits = model(imgs)
                loss = _dice_ce_loss(logits, masks)
            if need_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            loss_sum += float(loss.item())
            n_steps += 1
        scheduler.step()

        val_m, _, _ = evaluate_seg_model(model, val_loader, device, use_amp=True, run_densecrf=False, max_batches=2 if smoke_test else 0)
        row = {
            "epoch": epoch,
            "lr": round(optimizer.param_groups[0]["lr"], 8),
            "train_loss": round(loss_sum / max(1, n_steps), 5),
            "val_mIoU": val_m["mIoU"],
            "val_dice": val_m["dice"],
            "val_boundary_f1": val_m["boundary_f1"],
            "epoch_time_sec": round(time.perf_counter() - t_ep, 2),
        }
        history.append(row)
        save_csv(history, run_res_dir / "history.csv")

        if val_m["mIoU"] > best_miou:
            best_miou = val_m["mIoU"]
            torch.save(
                {"run_name": run_name, "arch": arch, "atrous_rates": list(atrous_rates), "img_size": img_size, "state_dict": model.state_dict()},
                best_ckpt,
            )
        if epoch == 1 or epoch % 5 == 0 or epoch == run_epochs:
            print(
                f"  Epoch {epoch:02d}/{run_epochs:02d} | loss={row['train_loss']:.4f} | "
                f"mIoU={row['val_mIoU']:5.2f}% Dice={row['val_dice']:5.2f}% BF1={row['val_boundary_f1']:5.2f}%"
            )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    final_m, crf_m, val_preds = evaluate_seg_model(
        model, val_loader, device, use_amp=True, run_densecrf=run_densecrf, max_batches=2 if smoke_test else 0
    )
    bs1_ms = measure_bs1_inference_ms(
        model, img_size=img_size, device=device, use_amp=True, warmup=3 if smoke_test else 15, iters=10 if smoke_test else 50
    )
    final_m["bs1_inference_ms_per_img"] = bs1_ms
    final_m["inference_ms_per_img"] = bs1_ms
    if crf_m is not None:
        crf_m["total_ms_per_img"] = round(bs1_ms + crf_m["crf_extra_ms_per_img"], 3)

    summary: dict[str, Any] = {
        "run_name": run_name,
        **meta,
        "epochs": run_epochs,
        "img_size": img_size,
        "total_train_time_sec": round(time.perf_counter() - t0, 2),
        "metrics": final_m,
        "densecrf_metrics": crf_m,
        "checkpoint": rel_path_str(best_ckpt, PROJECT_ROOT),
    }
    save_json(summary, run_res_dir / "summary.json")
    print(f"[Task4 Seg] Finished {run_name} | mIoU={final_m['mIoU']:.2f}% Dice={final_m['dice']:.2f}% BF1={final_m['boundary_f1']:.2f}%")
    if crf_m:
        print(f"            + DenseCRF ({crf_m['crf_backend']}) | mIoU={crf_m['mIoU']:.2f}% Dice={crf_m['dice']:.2f}% BF1={crf_m['boundary_f1']:.2f}%")
    return summary, val_preds


def run_all_seg_experiments(
    data_root: str | Path = DEFAULT_DATA_ROOT,
    split_path: str | Path = DEFAULT_SPLIT_PATH,
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    examples_npz: str | Path = DEFAULT_EXAMPLES_NPZ,
    num_workers: int = 4,
    seed: int = 42,
    skip_existing: bool = False,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Run U-Net (ResNet-18), DeepLabV3-R50 (3 atrous rates + DenseCRF), and SegFormer-B0."""
    specs = [
        {"run_name": "unet_resnet18", "arch": "unet_resnet18", "atrous_rates": (6, 12, 18), "run_densecrf": False, "epochs": 25, "lr": 3e-4, "bs": 16},
        {"run_name": "deeplabv3_r50_rates_6_12_18", "arch": "deeplabv3_r50", "atrous_rates": (6, 12, 18), "run_densecrf": True, "epochs": 20, "lr": 1e-4, "bs": 12},
        {"run_name": "deeplabv3_r50_rates_2_4_6", "arch": "deeplabv3_r50", "atrous_rates": (2, 4, 6), "run_densecrf": False, "epochs": 20, "lr": 1e-4, "bs": 12},
        {"run_name": "deeplabv3_r50_rates_1_1_1", "arch": "deeplabv3_r50", "atrous_rates": (1, 1, 1), "run_densecrf": False, "epochs": 20, "lr": 1e-4, "bs": 12},
        {"run_name": "segformer_b0", "arch": "segformer_b0", "atrous_rates": (6, 12, 18), "run_densecrf": False, "epochs": 25, "lr": 2e-4, "bs": 16},
    ]
    if smoke_test:
        specs = [specs[0], specs[1], specs[4]]

    all_summaries: dict[str, Any] = {}
    saved_preds: dict[str, list[np.ndarray]] = {}
    res_root = ensure_dir(results_dir)

    manifest = load_json(split_path)
    val_ds_ex = CocoPersonSegDataset(manifest["val"], Path(data_root) / "images", img_size=256, is_train=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for sp in specs:
        rname = sp["run_name"]
        sum_file = res_root / rname / "summary.json"
        ckpt_file = Path(ckpt_dir) / rname / "best.pt"
        if skip_existing and sum_file.is_file() and ckpt_file.is_file():
            print(f"[Task4 Seg] Skipping completed run: {rname} (reloading 6 val examples)")
            all_summaries[rname] = load_json(sum_file)
            ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)
            m_ex, _ = build_seg_model(
                arch=sp["arch"], num_classes=2, atrous_rates=sp["atrous_rates"], pretrained=False
            )
            m_ex.load_state_dict(ckpt["state_dict"])
            m_ex = m_ex.to(device).eval()
            ex_preds: list[np.ndarray] = []
            with torch.inference_mode():
                for i in range(min(6, len(val_ds_ex))):
                    im_t, _ = val_ds_ex[i]
                    logits = m_ex(im_t.unsqueeze(0).to(device))
                    ex_preds.append(logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8))
            saved_preds[rname] = ex_preds
            del m_ex
            continue
        summary, preds = train_and_eval_seg_run(
            run_name=rname,
            arch=sp["arch"],
            atrous_rates=sp["atrous_rates"],
            run_densecrf=sp["run_densecrf"],
            epochs=sp["epochs"],
            batch_size=sp["bs"],
            lr=sp["lr"],
            data_root=data_root,
            split_path=split_path,
            ckpt_dir=ckpt_dir,
            res_dir=res_root,
            num_workers=num_workers,
            seed=seed,
            smoke_test=smoke_test,
        )
        all_summaries[rname] = summary
        saved_preds[rname] = preds

    # Export 6 visual validation examples (RGB, GT mask, and each model's predicted mask)
    n_ex = min(6, len(val_ds_ex), *(len(v) for v in saved_preds.values())) if saved_preds else 0
    if n_ex > 0:
        ex_rgb = np.stack([_denorm_rgb(val_ds_ex[i][0]) for i in range(n_ex)], axis=0)
        ex_gt = np.stack([val_ds_ex[i][1].numpy().astype(np.uint8) for i in range(n_ex)], axis=0)
        npz_dict: dict[str, Any] = {"rgb_uint8": ex_rgb, "gt_mask": ex_gt}
        for rname, plist in saved_preds.items():
            npz_dict[f"pred_{rname}"] = np.stack(plist[:n_ex], axis=0).astype(np.uint8)
        ensure_dir(Path(examples_npz).parent)
        np.savez_compressed(examples_npz, **npz_dict)

    payload = {
        "system_info": get_system_info(),
        "seed": seed,
        "examples_npz": rel_path_str(examples_npz, PROJECT_ROOT),
        "models": all_summaries,
    }
    save_json(payload, res_root / "seg_results.json")
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train & evaluate Task 4 CNN & Transformer segmentation models")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT_PATH))
    p.add_argument("--ckpt-dir", type=str, default=str(DEFAULT_CKPT_DIR))
    p.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--examples-npz", type=str, default=str(DEFAULT_EXAMPLES_NPZ))
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_all_seg_experiments(
        data_root=a.data_root,
        split_path=a.split_path,
        ckpt_dir=a.ckpt_dir,
        results_dir=a.results_dir,
        examples_npz=a.examples_npz,
        num_workers=a.num_workers,
        seed=a.seed,
        skip_existing=a.skip_existing,
        smoke_test=a.smoke_test,
    )
