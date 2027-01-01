"""Training and evaluation pipeline for Task 1 (CNN vs ViT on Imagenette)."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy

from shared.amp_utils import default_num_workers, get_amp_config
from shared.io_utils import ensure_dir, rel_path_str, save_csv, save_json
from shared.seed import get_system_info, set_seed
from task1_cls_robustness.src.data import IMAGENETTE_DIR_NAME, build_dataloaders
from task1_cls_robustness.src.models import build_model, build_optimizer_param_groups

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "task1_cls_robustness" / "splits" / "imagenette_20pct_seed42.json"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "task1_cls_robustness" / "results" / "runs"
DEFAULT_CKPT_DIR = PROJECT_ROOT / "outputs" / "task1" / "checkpoints"


@dataclass
class TrainConfig:
    model: str = "resnet18"
    data_fraction: str = "100pct"  # "20pct" | "100pct"
    init_mode: str = "finetune"  # "scratch" | "finetune"
    aug_mode: str = "auto"  # "auto" | "strong" | "finetune" | "basic"
    epochs: int = 0  # 0 => auto (100 scratch / 30 finetune)
    warmup_epochs: int = -1  # -1 => auto (10 scratch / 3 finetune)
    batch_size: int = 64
    eval_batch_size: int = 128
    lr: float = -1.0  # <0 => auto
    min_lr_ratio: float = 0.01
    head_lr_mult: float = -1.0  # <0 => auto (1.0 scratch / 5.0 finetune)
    weight_decay: float = -1.0  # <0 => auto (0.05 strong/finetune, 0.0 basic)
    label_smoothing: float = -1.0  # <0 => auto (0.1 strong/finetune, 0.0 basic)
    drop_path_rate: float = -1.0  # <0 => auto (0.1 vit strong, 0.0 basic/resnet)
    mixup_alpha: float = -1.0  # <0 => auto (0.2 strong, 0.0 otherwise)
    cutmix_alpha: float = -1.0  # <0 => auto (0.5 strong, 0.0 otherwise)
    mixup_prob: float = 0.8
    grad_clip: float = 1.0
    img_size: int = 224
    num_workers: int = -1  # <0 => auto based on host CPU cores
    seed: int = 42
    deterministic: bool = False
    use_amp: bool = True
    run_name: str = ""
    data_root: str = str(DEFAULT_DATA_ROOT)
    split_path: str = str(DEFAULT_SPLIT_PATH)
    results_dir: str = str(DEFAULT_RESULTS_DIR)
    checkpoint_dir: str = str(DEFAULT_CKPT_DIR)
    max_steps_per_epoch: int = 0  # >0 for quick smoke test only
    max_eval_batches: int = 0  # >0 for quick smoke test only


def resolve_config(cfg: TrainConfig) -> TrainConfig:
    """Fill sensible per-regime defaults so scratch, finetune, and ablations are reproducible."""
    if cfg.aug_mode == "auto":
        cfg.aug_mode = "strong" if cfg.init_mode == "scratch" else "finetune"

    if cfg.epochs <= 0:
        cfg.epochs = 100 if cfg.init_mode == "scratch" else 30

    if cfg.warmup_epochs < 0:
        cfg.warmup_epochs = min(10, max(1, cfg.epochs // 10)) if cfg.init_mode == "scratch" else min(3, max(1, cfg.epochs // 10))

    if cfg.lr < 0:
        if cfg.init_mode == "finetune":
            cfg.lr = 1e-4
        else:
            cfg.lr = 1e-3 if cfg.model == "resnet18" else 5e-4

    if cfg.head_lr_mult < 0:
        cfg.head_lr_mult = 5.0 if cfg.init_mode == "finetune" else 1.0

    if cfg.weight_decay < 0:
        cfg.weight_decay = 0.0 if cfg.aug_mode == "basic" else 0.05

    if cfg.label_smoothing < 0:
        cfg.label_smoothing = 0.0 if cfg.aug_mode == "basic" else 0.1

    if cfg.drop_path_rate < 0:
        if cfg.model == "vit_small" and cfg.aug_mode != "basic":
            cfg.drop_path_rate = 0.1
        else:
            cfg.drop_path_rate = 0.0

    if cfg.mixup_alpha < 0:
        cfg.mixup_alpha = 0.2 if cfg.aug_mode == "strong" else 0.0
    if cfg.cutmix_alpha < 0:
        cfg.cutmix_alpha = 0.5 if cfg.aug_mode == "strong" else 0.0

    if cfg.num_workers < 0:
        cfg.num_workers = default_num_workers(4)

    if not cfg.run_name:
        suffix = f"_{cfg.aug_mode}" if (cfg.init_mode == "scratch" and cfg.aug_mode != "strong") else ""
        cfg.run_name = f"{cfg.model}_{cfg.data_fraction}_{cfg.init_mode}{suffix}"

    return cfg


def _get_amp_context(device: torch.device, use_amp: bool) -> tuple[bool, torch.dtype | None, bool]:
    return get_amp_config(device, use_amp=use_amp)


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
    max_batches: int = 0,
) -> dict[str, float]:
    """Compute exact clean loss, Top-1 accuracy, and Top-5 accuracy."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct_top1 = 0
    correct_top5 = 0
    total_samples = 0

    for step, (images, targets) in enumerate(loader):
        if max_batches > 0 and step >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            logits = model(images)
            loss = criterion(logits, targets)

        bs = targets.size(0)
        total_loss += float(loss.item()) * bs
        _, pred_top5 = logits.topk(5, dim=1, largest=True, sorted=True)
        correct_top1 += int((pred_top5[:, 0] == targets).sum().item())
        correct_top5 += int((pred_top5 == targets.unsqueeze(1)).any(dim=1).sum().item())
        total_samples += bs

    if total_samples == 0:
        return {"loss": 0.0, "top1_acc": 0.0, "top5_acc": 0.0, "num_samples": 0}
    return {
        "loss": round(total_loss / total_samples, 6),
        "top1_acc": round(100.0 * correct_top1 / total_samples, 4),
        "top5_acc": round(100.0 * correct_top5 / total_samples, 4),
        "num_samples": total_samples,
    }


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def run_training(cfg: TrainConfig) -> dict[str, Any]:
    """Execute one full training run and persist metrics, curves, and checkpoints."""
    cfg = resolve_config(cfg)
    set_seed(cfg.seed, deterministic=cfg.deterministic)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, need_scaler = _get_amp_context(device, cfg.use_amp)

    dataset_dir = Path(cfg.data_root) / IMAGENETTE_DIR_NAME
    use_mixup = (cfg.mixup_alpha > 0.0 or cfg.cutmix_alpha > 0.0) and cfg.mixup_prob > 0.0
    train_loader, train_clean_loader, val_loader, data_meta = build_dataloaders(
        dataset_dir=dataset_dir,
        split_path=cfg.split_path,
        data_fraction=cfg.data_fraction,
        aug_mode=cfg.aug_mode,
        img_size=cfg.img_size,
        batch_size=cfg.batch_size,
        eval_batch_size=cfg.eval_batch_size,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
        drop_last_train=use_mixup,  # timm Mixup requires even batch size
    )

    model, model_meta = build_model(
        model_name=cfg.model,
        num_classes=data_meta["num_classes"],
        pretrained=(cfg.init_mode == "finetune"),
        drop_path_rate=cfg.drop_path_rate,
    )
    model = model.to(device)

    param_groups = build_optimizer_param_groups(
        model=model,
        model_name=cfg.model,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        head_lr_mult=cfg.head_lr_mult,
    )
    optimizer = torch.optim.AdamW(param_groups)
    scaler = torch.amp.GradScaler("cuda", enabled=need_scaler)

    mixup_fn: Mixup | None = None
    if use_mixup:
        mixup_fn = Mixup(
            mixup_alpha=cfg.mixup_alpha,
            cutmix_alpha=cfg.cutmix_alpha,
            prob=cfg.mixup_prob,
            switch_prob=0.5 if (cfg.mixup_alpha > 0 and cfg.cutmix_alpha > 0) else 0.0,
            mode="batch",
            label_smoothing=cfg.label_smoothing,
            num_classes=data_meta["num_classes"],
        )
        train_criterion: nn.Module = SoftTargetCrossEntropy()
    else:
        train_criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    steps_per_epoch = len(train_loader)
    if cfg.max_steps_per_epoch > 0:
        steps_per_epoch = min(steps_per_epoch, cfg.max_steps_per_epoch)
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = steps_per_epoch * cfg.warmup_epochs
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    run_results_dir = ensure_dir(Path(cfg.results_dir) / cfg.run_name)
    run_ckpt_dir = ensure_dir(Path(cfg.checkpoint_dir) / cfg.run_name)
    best_ckpt_path = run_ckpt_dir / "best.pt"
    last_ckpt_path = run_ckpt_dir / "last.pt"

    config_payload = {
        "train_config": asdict(cfg),
        "data_meta": data_meta,
        "model_meta": model_meta,
        "system_info": get_system_info(),
        "amp_enabled": amp_enabled,
        "amp_dtype": str(amp_dtype),
        "use_mixup": use_mixup,
    }
    save_json(config_payload, run_results_dir / "config.json")

    print(
        f"\n[Train] Starting run={cfg.run_name} | model={cfg.model} | data={cfg.data_fraction} ({data_meta['num_train']} imgs) "
        f"| init={cfg.init_mode} | aug={cfg.aug_mode} | epochs={cfg.epochs} | device={device} | amp={amp_dtype}"
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict[str, Any]] = []
    best_val_top1 = -1.0
    best_epoch = 0
    global_step = 0
    t_start_total = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        for step_idx, (images, targets) in enumerate(train_loader):
            if cfg.max_steps_per_epoch > 0 and step_idx >= cfg.max_steps_per_epoch:
                break

            lr_mult = _cosine_lr_multiplier(global_step, total_steps, warmup_steps, cfg.min_lr_ratio)
            for pg, base_lr in zip(optimizer.param_groups, base_lrs):
                pg["lr"] = base_lr * lr_mult

            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            # Safeguard for timm Mixup requiring even batch sizes if last batch is odd
            if mixup_fn is not None and images.size(0) % 2 != 0:
                images = images[:-1]
                targets = targets[:-1]
                if images.size(0) == 0:
                    continue

            if mixup_fn is not None:
                images, targets_for_loss = mixup_fn(images, targets)
                hard_targets = targets_for_loss.argmax(dim=1)
            else:
                targets_for_loss = targets
                hard_targets = targets

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                logits = model(images)
                loss = train_criterion(logits, targets_for_loss)

            if need_scaler:
                scaler.scale(loss).backward()
                if cfg.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if cfg.grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

            bs = images.size(0)
            running_loss += float(loss.item()) * bs
            running_correct += int((logits.argmax(dim=1) == hard_targets).sum().item())
            running_samples += bs
            global_step += 1

        val_metrics = evaluate_model(
            model=model,
            loader=val_loader,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            max_batches=cfg.max_eval_batches,
        )

        ep_sec = time.perf_counter() - t_ep
        train_loss = running_loss / max(1, running_samples)
        train_acc = 100.0 * running_correct / max(1, running_samples)
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
        )

        lr_backbone = optimizer.param_groups[0]["lr"]
        lr_head = optimizer.param_groups[-1]["lr"]

        row = {
            "epoch": epoch,
            "lr_backbone": round(lr_backbone, 8),
            "lr_head": round(lr_head, 8),
            "train_loss": round(train_loss, 6),
            "train_acc_batch": round(train_acc, 4),
            "val_loss": val_metrics["loss"],
            "val_top1_acc": val_metrics["top1_acc"],
            "val_top5_acc": val_metrics["top5_acc"],
            "epoch_time_sec": round(ep_sec, 3),
            "peak_vram_mb": peak_vram_mb,
        }
        history.append(row)
        save_csv(history, run_results_dir / "history.csv")

        is_best = val_metrics["top1_acc"] > best_val_top1
        if is_best:
            best_val_top1 = val_metrics["top1_acc"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_name": cfg.model,
                    "run_name": cfg.run_name,
                    "state_dict": model.state_dict(),
                    "val_top1_acc": best_val_top1,
                    "config": asdict(cfg),
                    "class_names": data_meta["class_names"],
                },
                best_ckpt_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs or is_best:
            marker = " *" if is_best else ""
            print(
                f"  Epoch {epoch:03d}/{cfg.epochs:03d} | lr={lr_backbone:.2e} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:5.2f}% | "
                f"val_loss={val_metrics['loss']:.4f} val_top1={val_metrics['top1_acc']:5.2f}% "
                f"({ep_sec:.1f}s){marker}"
            )

    total_time_sec = time.perf_counter() - t_start_total
    torch.save(
        {
            "epoch": cfg.epochs,
            "model_name": cfg.model,
            "run_name": cfg.run_name,
            "state_dict": model.state_dict(),
            "val_top1_acc": history[-1]["val_top1_acc"],
            "config": asdict(cfg),
            "class_names": data_meta["class_names"],
        },
        last_ckpt_path,
    )

    # Reload best checkpoint to measure exact clean train accuracy & generalization gap
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])
    best_clean_train = evaluate_model(
        model, train_clean_loader, device, amp_enabled, amp_dtype, max_batches=cfg.max_eval_batches
    )
    best_val_verify = evaluate_model(
        model, val_loader, device, amp_enabled, amp_dtype, max_batches=cfg.max_eval_batches
    )

    summary = {
        "run_name": cfg.run_name,
        "model": cfg.model,
        "model_display": model_meta["display_name"],
        "data_fraction": cfg.data_fraction,
        "num_train": data_meta["num_train"],
        "num_val": data_meta["num_val"],
        "init_mode": cfg.init_mode,
        "aug_mode": cfg.aug_mode,
        "epochs": cfg.epochs,
        "seed": cfg.seed,
        "best_epoch": best_epoch,
        "best_val_top1": best_val_verify["top1_acc"],
        "best_val_top5": best_val_verify["top5_acc"],
        "best_val_loss": best_val_verify["loss"],
        "best_clean_train_top1": best_clean_train["top1_acc"],
        "best_clean_train_loss": best_clean_train["loss"],
        "generalization_gap_top1": round(best_clean_train["top1_acc"] - best_val_verify["top1_acc"], 4),
        "last_val_top1": history[-1]["val_top1_acc"],
        "total_train_time_sec": round(total_time_sec, 2),
        "avg_epoch_time_sec": round(total_time_sec / max(1, len(history)), 3),
        "peak_train_vram_mb": history[-1]["peak_vram_mb"],
        "params_total": model_meta["params_total"],
        "best_checkpoint": rel_path_str(best_ckpt_path, PROJECT_ROOT),
    }
    save_json(summary, run_results_dir / "summary.json")
    print(
        f"[Train] Finished {cfg.run_name} | best_epoch={best_epoch} | best_val_top1={summary['best_val_top1']:.2f}% "
        f"| clean_train_top1={summary['best_clean_train_top1']:.2f}% | gap={summary['generalization_gap_top1']:.2f}% "
        f"| time={summary['total_train_time_sec']:.1f}s"
    )
    return summary


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="Train ResNet-18 or ViT-Small on Imagenette (Task 1)")
    p.add_argument("--model", choices=["resnet18", "vit_small"], required=True)
    p.add_argument("--data-fraction", choices=["20pct", "100pct"], required=True)
    p.add_argument("--init-mode", choices=["scratch", "finetune"], required=True)
    p.add_argument("--aug-mode", choices=["auto", "strong", "finetune", "basic"], default="auto")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--warmup-epochs", type=int, default=-1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=-1.0)
    p.add_argument("--head-lr-mult", type=float, default=-1.0)
    p.add_argument("--weight-decay", type=float, default=-1.0)
    p.add_argument("--label-smoothing", type=float, default=-1.0)
    p.add_argument("--drop-path", dest="drop_path_rate", type=float, default=-1.0)
    p.add_argument("--mixup-alpha", type=float, default=-1.0)
    p.add_argument("--cutmix-alpha", type=float, default=-1.0)
    p.add_argument("--mixup-prob", type=float, default=0.8)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--num-workers", type=int, default=default_num_workers(4))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--run-name", type=str, default="")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT_PATH))
    p.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CKPT_DIR))
    p.add_argument("--max-steps-per-epoch", type=int, default=0)
    p.add_argument("--max-eval-batches", type=int, default=0)
    args = p.parse_args()
    return TrainConfig(
        model=args.model,
        data_fraction=args.data_fraction,
        init_mode=args.init_mode,
        aug_mode=args.aug_mode,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        head_lr_mult=args.head_lr_mult,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        drop_path_rate=args.drop_path_rate,
        mixup_alpha=args.mixup_alpha,
        cutmix_alpha=args.cutmix_alpha,
        mixup_prob=args.mixup_prob,
        grad_clip=args.grad_clip,
        img_size=args.img_size,
        num_workers=args.num_workers,
        seed=args.seed,
        deterministic=args.deterministic,
        use_amp=not args.no_amp,
        run_name=args.run_name,
        data_root=args.data_root,
        split_path=args.split_path,
        results_dir=args.results_dir,
        checkpoint_dir=args.checkpoint_dir,
        max_steps_per_epoch=args.max_steps_per_epoch,
        max_eval_batches=args.max_eval_batches,
    )


if __name__ == "__main__":
    run_training(parse_args())
