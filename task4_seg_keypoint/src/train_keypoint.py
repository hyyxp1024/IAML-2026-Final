"""Train & evaluate Task 4 human 17-keypoint models:
1. direct_regression (ResNet-18 direct coordinate regression)
2. heatmap_base (Heatmap + Argmax/offset, no flip-swap, no Bone Loss)
3. heatmap_flipswap (+ horizontal flip with symmetric L/R channel swap)
4. heatmap_boneloss (+ 16-limb Bone Loss via differentiable Soft-Argmax)
5. heatmap_full (+ flip-swap + Bone Loss)
6. Optional zero-shot YOLOv8n-pose lightweight comparison
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from shared.io_utils import ensure_dir, load_json, rel_path_str, save_csv, save_json
from shared.seed import get_system_info, make_generator, seed_worker, set_seed
from task4_seg_keypoint.src.data import CocoSinglePersonKeypointDataset, IMAGENET_MEAN, IMAGENET_STD
from task4_seg_keypoint.src.keypoint_models import (
    ResNet18DirectPose,
    ResNet18HeatmapPose,
    compute_bone_loss,
    compute_keypoint_metrics,
    decode_heatmaps_argmax_offset,
    soft_argmax_2d,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "coco2017_person"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "task4_seg_keypoint" / "splits" / "coco_person_2000_500_seed42.json"
DEFAULT_CKPT_DIR = PROJECT_ROOT / "outputs" / "task4" / "checkpoints" / "keypoint"
DEFAULT_EXAMPLES_NPZ = PROJECT_ROOT / "outputs" / "task4" / "keypoint" / "kp_examples.npz"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "task4_seg_keypoint" / "results" / "keypoint"


def _denorm_rgb(img_chw: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    arr = (img_chw.detach().cpu() * std + mean).clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (arr * 255.0).round().astype(np.uint8)


@torch.inference_mode()
def evaluate_pose_model(
    model: nn.Module,
    mode: str,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
    max_batches: int = 0,
) -> tuple[dict[str, Any], np.ndarray]:
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_enabled else None)

    preds_list: list[np.ndarray] = []
    gts_list: list[np.ndarray] = []
    orig_gts_list: list[np.ndarray] = []
    orig_bbox_list: list[np.ndarray] = []
    orig_area_list: list[np.ndarray] = []
    inv_mat_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    lat_ms: list[float] = []

    for step, batch in enumerate(val_loader):
        if max_batches > 0 and step >= max_batches:
            break
        imgs = batch["image"].to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            out = model(imgs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        lat_ms.append(((time.perf_counter() - t0) * 1000.0) / imgs.size(0))

        if mode == "direct":
            coords_norm = out.float().cpu().numpy()
            pred_px = np.stack([coords_norm[:, :, 0] * 192.0, coords_norm[:, :, 1] * 256.0], axis=-1)
        else:
            pred_px = decode_heatmaps_argmax_offset(out, in_h=256, in_w=192)

        preds_list.append(pred_px)
        gts_list.append(batch["coords_px"].numpy())
        orig_gts_list.append(batch["orig_coords_px"].numpy())
        orig_bbox_list.append(batch["orig_bbox"].numpy())
        orig_area_list.append(batch["orig_area"].numpy())
        inv_mat_list.append(batch["inv_mat"].numpy())
        w_list.append(batch["weights"].numpy())

    pred_all = np.concatenate(preds_list, axis=0)
    gt_all = np.concatenate(gts_list, axis=0)
    orig_gt_all = np.concatenate(orig_gts_list, axis=0)
    orig_bbox_all = np.concatenate(orig_bbox_list, axis=0)
    orig_area_all = np.concatenate(orig_area_list, axis=0)
    inv_mat_all = np.concatenate(inv_mat_list, axis=0)
    w_all = np.concatenate(w_list, axis=0)
    metrics = compute_keypoint_metrics(
        pred_all,
        gt_all,
        w_all,
        in_h=256,
        in_w=192,
        inv_mats=inv_mat_all,
        orig_gt_px=orig_gt_all,
        orig_bboxes=orig_bbox_all,
        orig_areas=orig_area_all,
    )
    metrics["inference_ms_per_person"] = round(float(statistics.mean(lat_ms)), 3)
    return metrics, pred_all


def train_pose_run(
    run_name: str,
    mode: str,  # "direct" | "heatmap"
    use_flip_swap: bool,
    bone_loss_weight: float,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 5e-4,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    split_path: str | Path = DEFAULT_SPLIT_PATH,
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
    res_dir: str | Path = DEFAULT_RESULTS_DIR,
    num_workers: int = 4,
    seed: int = 42,
    smoke_test: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    set_seed(seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_enabled else None)
    need_scaler = amp_enabled and amp_dtype == torch.float16

    manifest = load_json(split_path)
    images_root = Path(data_root) / "images"
    train_ds = CocoSinglePersonKeypointDataset(manifest["train"], images_root, is_train=True, use_flip_swap=use_flip_swap)
    val_ds = CocoSinglePersonKeypointDataset(manifest["val"], images_root, is_train=False, use_flip_swap=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=8 if smoke_test else batch_size,
        shuffle=True,
        num_workers=0 if smoke_test else num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=8 if smoke_test else 64,
        shuffle=False,
        num_workers=0 if smoke_test else num_workers,
        pin_memory=(device.type == "cuda"),
    )

    if mode == "direct":
        model: nn.Module = ResNet18DirectPose(num_keypoints=17, pretrained=not smoke_test)
    else:
        model = ResNet18HeatmapPose(num_keypoints=17, pretrained=not smoke_test)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=need_scaler)
    run_epochs = 1 if smoke_test else epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, run_epochs), eta_min=lr * 0.02)

    run_ckpt_dir = ensure_dir(Path(ckpt_dir) / run_name)
    run_res_dir = ensure_dir(Path(res_dir) / run_name)
    best_ckpt = run_ckpt_dir / "best.pt"

    print(
        f"\n[Task4 Keypoint] Starting {run_name} | mode={mode} | flip_swap={use_flip_swap} "
        f"| bone_w={bone_loss_weight} | train_persons={len(train_ds)} | val_persons={len(val_ds)}"
    )
    history: list[dict[str, Any]] = []
    best_pck05 = -1.0
    t0 = time.perf_counter()
    max_steps = 2 if smoke_test else 0

    for epoch in range(1, run_epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        loss_sum = 0.0
        main_loss_sum = 0.0
        bone_loss_sum = 0.0
        n_steps = 0

        # Warm up Bone Loss after initial Gaussian peaks form (epochs 1-2 pure heatmap MSE, linear ramp epochs 3-5)
        if bone_loss_weight > 0.0:
            if run_epochs <= 3:
                eff_bone_w = bone_loss_weight
            elif epoch <= 2:
                eff_bone_w = 0.0
            else:
                eff_bone_w = bone_loss_weight * min(1.0, float(epoch - 2) / 3.0)
        else:
            eff_bone_w = 0.0

        for step, batch in enumerate(train_loader):
            if max_steps > 0 and step >= max_steps:
                break
            imgs = batch["image"].to(device, non_blocking=True)
            hms = batch["heatmaps"].to(device, non_blocking=True)
            coords_norm = batch["coords_norm"].to(device, non_blocking=True)
            weights = batch["weights"].to(device, non_blocking=True)  # (B, 17)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                out = model(imgs)
                if mode == "direct":
                    per_joint = F.smooth_l1_loss(out.float(), coords_norm.float(), reduction="none", beta=0.05).mean(dim=-1)
                    main_loss = (per_joint * weights).sum() / (weights.sum() + 1e-6)
                    pred_coords = out.float()
                else:
                    # Masked heatmap MSE loss weighted by keypoint visibility
                    w_map = weights.view(-1, 17, 1, 1)
                    mse_map = ((out.float() - hms.float()) ** 2) * w_map
                    main_loss = mse_map.sum() / (weights.sum() * hms.shape[-2] * hms.shape[-1] + 1e-6)
                    pred_coords = soft_argmax_2d(out, beta=20.0)

                if eff_bone_w > 0.0:
                    b_loss = compute_bone_loss(pred_coords, coords_norm.float(), weights)
                    loss = main_loss + eff_bone_w * b_loss
                else:
                    b_loss = main_loss.new_tensor(0.0)
                    loss = main_loss

            if need_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            loss_sum += float(loss.item())
            main_loss_sum += float(main_loss.item())
            bone_loss_sum += float(b_loss.item())
            n_steps += 1
        scheduler.step()

        val_m, _ = evaluate_pose_model(model, mode, val_loader, device, use_amp=True, max_batches=2 if smoke_test else 0)
        row = {
            "epoch": epoch,
            "lr": round(optimizer.param_groups[0]["lr"], 8),
            "train_loss": round(loss_sum / max(1, n_steps), 6),
            "train_main_loss": round(main_loss_sum / max(1, n_steps), 6),
            "train_bone_loss": round(bone_loss_sum / max(1, n_steps), 6),
            "eff_bone_w": round(eff_bone_w, 6),
            "val_PCK@0.05": val_m["PCK@0.05"],
            "val_PCK@0.10": val_m["PCK@0.10"],
            "val_OKS_AP": val_m["OKS_AP_50_95"],
            "epoch_time_sec": round(time.perf_counter() - t_ep, 2),
        }
        history.append(row)
        save_csv(history, run_res_dir / "history.csv")

        if val_m["PCK@0.05"] > best_pck05:
            best_pck05 = val_m["PCK@0.05"]
            torch.save(
                {
                    "run_name": run_name,
                    "mode": mode,
                    "use_flip_swap": use_flip_swap,
                    "bone_loss_weight": bone_loss_weight,
                    "state_dict": model.state_dict(),
                },
                best_ckpt,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == run_epochs:
            print(
                f"  Epoch {epoch:02d}/{run_epochs:02d} | loss={row['train_loss']:.5f} | "
                f"PCK@0.05={row['val_PCK@0.05']:5.2f}% PCK@0.10={row['val_PCK@0.10']:5.2f}% OKS_AP={row['val_OKS_AP']:5.2f}%"
            )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    final_m, pred_all = evaluate_pose_model(model, mode, val_loader, device, use_amp=True, max_batches=2 if smoke_test else 0)

    summary = {
        "run_name": run_name,
        "mode": mode,
        "use_flip_swap": use_flip_swap,
        "bone_loss_weight": bone_loss_weight,
        "params_total": int(sum(p.numel() for p in model.parameters())),
        "epochs": run_epochs,
        "total_train_time_sec": round(time.perf_counter() - t0, 2),
        "metrics": final_m,
        "checkpoint": rel_path_str(best_ckpt, PROJECT_ROOT),
    }
    save_json(summary, run_res_dir / "summary.json")
    print(
        f"[Task4 Keypoint] Finished {run_name} | PCK@0.05={final_m['PCK@0.05']:.2f}% "
        f"| Head={final_m['per_part']['head']['PCK@0.05']:.2f}% | Wrists/Ankles={final_m['per_part']['wrists_ankles']['PCK@0.05']:.2f}%"
    )
    return summary, pred_all


def run_all_keypoint_experiments(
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
    specs = [
        {"run_name": "direct_regression", "mode": "direct", "use_flip_swap": True, "bone_loss_weight": 0.0, "epochs": 35, "lr": 3e-4},
        {"run_name": "heatmap_base", "mode": "heatmap", "use_flip_swap": False, "bone_loss_weight": 0.0, "epochs": 35, "lr": 5e-4},
        {"run_name": "heatmap_flipswap", "mode": "heatmap", "use_flip_swap": True, "bone_loss_weight": 0.0, "epochs": 35, "lr": 5e-4},
        # Scale-matched bone_loss_weight=0.001 (~10% of heatmap MSE scale ~0.0015) with epoch 3-5 linear warmup
        {"run_name": "heatmap_boneloss", "mode": "heatmap", "use_flip_swap": False, "bone_loss_weight": 0.001, "epochs": 35, "lr": 5e-4},
        {"run_name": "heatmap_full", "mode": "heatmap", "use_flip_swap": True, "bone_loss_weight": 0.001, "epochs": 35, "lr": 5e-4},
    ]
    if smoke_test:
        specs = [specs[0], specs[1], specs[4]]

    res_root = ensure_dir(results_dir)
    all_summaries: dict[str, Any] = {}
    saved_preds: dict[str, np.ndarray] = {}

    manifest = load_json(split_path)
    val_ds_ex = CocoSinglePersonKeypointDataset(manifest["val"], Path(data_root) / "images", is_train=False, use_flip_swap=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for sp in specs:
        rname = sp["run_name"]
        sum_file = res_root / rname / "summary.json"
        ckpt_file = Path(ckpt_dir) / rname / "best.pt"
        if skip_existing and sum_file.is_file() and ckpt_file.is_file():
            print(f"[Task4 Keypoint] Skipping completed run: {rname} (reloading 6 val examples)")
            all_summaries[rname] = load_json(sum_file)
            ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)
            m_ex: nn.Module = (
                ResNet18DirectPose(num_keypoints=17, pretrained=False)
                if sp["mode"] == "direct"
                else ResNet18HeatmapPose(num_keypoints=17, pretrained=False)
            )
            m_ex.load_state_dict(ckpt["state_dict"])
            m_ex = m_ex.to(device).eval()
            n_e = min(6, len(val_ds_ex))
            if n_e > 0:
                imgs_e = torch.stack([val_ds_ex[i]["image"] for i in range(n_e)], dim=0).to(device)
                with torch.inference_mode():
                    out_e = m_ex(imgs_e)
                if sp["mode"] == "direct":
                    cn = out_e.float().cpu().numpy()
                    saved_preds[rname] = np.stack([cn[:, :, 0] * 192.0, cn[:, :, 1] * 256.0], axis=-1)
                else:
                    saved_preds[rname] = decode_heatmaps_argmax_offset(out_e, in_h=256, in_w=192)
            del m_ex
            continue
        summary, preds = train_pose_run(
            run_name=rname,
            mode=sp["mode"],
            use_flip_swap=sp["use_flip_swap"],
            bone_loss_weight=sp["bone_loss_weight"],
            epochs=sp["epochs"],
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

    # Export 6 cropped single-person examples + GT & model keypoint coordinates for plotting
    n_ex = min(6, len(val_ds_ex), *(len(v) for v in saved_preds.values())) if saved_preds else 0
    if n_ex > 0:
        ex_rgb = np.stack([_denorm_rgb(val_ds_ex[i]["image"]) for i in range(n_ex)], axis=0)
        ex_gt = np.stack([val_ds_ex[i]["coords_px"].numpy() for i in range(n_ex)], axis=0)
        ex_w = np.stack([val_ds_ex[i]["weights"].numpy() for i in range(n_ex)], axis=0)
        npz_dict: dict[str, Any] = {"rgb_uint8": ex_rgb, "gt_coords_px": ex_gt, "weights": ex_w}
        for rname, arr in saved_preds.items():
            npz_dict[f"pred_{rname}"] = arr[:n_ex].astype(np.float32)
        ensure_dir(Path(examples_npz).parent)
        np.savez_compressed(examples_npz, **npz_dict)

    payload = {
        "system_info": get_system_info(),
        "seed": seed,
        "examples_npz": rel_path_str(examples_npz, PROJECT_ROOT),
        "models": all_summaries,
    }
    save_json(payload, res_root / "keypoint_results.json")
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train & evaluate Task 4 keypoint models")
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
    run_all_keypoint_experiments(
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
