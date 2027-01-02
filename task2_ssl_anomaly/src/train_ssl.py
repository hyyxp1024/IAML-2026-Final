"""Self-supervised pretraining for Task 2: Conv-VAE / Conv-AE, SimCLR (with ablations), and SimSiam."""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from shared.amp_utils import default_num_workers, get_amp_config
from shared.io_utils import ensure_dir, rel_path_str, save_csv, save_json
from shared.seed import get_system_info, set_seed
from task2_ssl_anomaly.src.data import (
    build_recon_transform,
    build_simclr_transform,
    load_stl10_unlabeled_loader,
)
from task2_ssl_anomaly.src.models import ConvVAE, SimCLRModel, SimSiamModel, nt_xent_loss

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "stl10"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "task2_ssl_anomaly" / "splits" / "stl10_unlabeled_30k_seed42.json"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "task2_ssl_anomaly" / "results" / "pretrain"
DEFAULT_CKPT_DIR = PROJECT_ROOT / "outputs" / "task2" / "checkpoints"


@dataclass
class SSLTrainConfig:
    method: str = "simclr"  # "vae" | "ae" | "simclr" | "simsiam"
    aug_mode: str = "full"  # "full" | "weak" (for simclr/simsiam)
    temperature: float = 0.2  # SimCLR NT-Xent tau
    kl_weight: float = 1e-3  # VAE beta
    latent_dim: int = 128
    epochs: int = 50
    warmup_epochs: int = 5
    batch_size: int = 256
    lr: float = -1.0  # <0 => auto
    weight_decay: float = 1e-4
    num_workers: int = -1  # <0 => auto based on host CPU cores
    seed: int = 42
    use_amp: bool = True
    resume: bool = True
    run_name: str = ""
    data_root: str = str(DEFAULT_DATA_ROOT)
    unlabeled_split_path: str = str(DEFAULT_SPLIT_PATH)
    results_dir: str = str(DEFAULT_RESULTS_DIR)
    checkpoint_dir: str = str(DEFAULT_CKPT_DIR)
    max_steps_per_epoch: int = 0


def resolve_ssl_config(cfg: SSLTrainConfig) -> SSLTrainConfig:
    if cfg.lr < 0:
        if cfg.method in ("vae", "ae"):
            cfg.lr = 1e-3
        else:
            # Standard AdamW base lr for 96x96 ResNet-18 SimCLR/SimSiam at batch_size=256
            cfg.lr = 1e-3 * (cfg.batch_size / 256.0)
    if cfg.num_workers < 0:
        cfg.num_workers = default_num_workers(4)
    if not cfg.run_name:
        if cfg.method == "simclr":
            tau_str = str(cfg.temperature).replace(".", "p")
            cfg.run_name = f"simclr_{cfg.aug_mode}_tau{tau_str}_bs{cfg.batch_size}"
        elif cfg.method == "simsiam":
            cfg.run_name = f"simsiam_{cfg.aug_mode}_bs{cfg.batch_size}"
        else:
            cfg.run_name = f"{cfg.method}_z{cfg.latent_dim}"
    return cfg


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_ratio: float = 0.01) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def run_ssl_pretrain(cfg: SSLTrainConfig) -> dict[str, Any]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    cfg = resolve_ssl_config(cfg)
    set_seed(cfg.seed, deterministic=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, need_scaler = get_amp_config(device, use_amp=cfg.use_amp)

    if cfg.method in ("vae", "ae"):
        tf = build_recon_transform(train=True, img_size=96)
        model: nn.Module = ConvVAE(latent_dim=cfg.latent_dim, variational=(cfg.method == "vae"))
    elif cfg.method == "simclr":
        tf = build_simclr_transform(aug_mode=cfg.aug_mode, img_size=96)
        model = SimCLRModel(proj_dim=128, proj_hidden_dim=512)
    elif cfg.method == "simsiam":
        tf = build_simclr_transform(aug_mode=cfg.aug_mode, img_size=96)
        model = SimSiamModel(proj_dim=512, pred_dim=128)
    else:
        raise ValueError(f"Unsupported method: {cfg.method!r}")

    loader = load_stl10_unlabeled_loader(
        data_root=cfg.data_root,
        unlabeled_split_path=cfg.unlabeled_split_path,
        transform=tf,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
        drop_last=True,
    )
    model = model.to(device)
    if cfg.method == "simsiam":
        # Per Chen & He (CVPR 2021), keep predictor LR constant while applying cosine decay to encoder+projector
        pred_params = list(model.predictor.parameters())
        pred_ids = {id(p) for p in pred_params}
        enc_proj_params = [p for p in model.parameters() if id(p) not in pred_ids]
        param_groups = [
            {"params": enc_proj_params, "lr": cfg.lr, "fix_lr": False},
            {"params": pred_params, "lr": cfg.lr, "fix_lr": True},
        ]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    else:
        optimizer = torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": cfg.lr, "fix_lr": False}],
            weight_decay=cfg.weight_decay,
        )
    scaler = torch.amp.GradScaler("cuda", enabled=need_scaler)

    steps_per_epoch = len(loader)
    if cfg.max_steps_per_epoch > 0:
        steps_per_epoch = min(steps_per_epoch, cfg.max_steps_per_epoch)
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = steps_per_epoch * cfg.warmup_epochs

    run_res_dir = ensure_dir(Path(cfg.results_dir) / cfg.run_name)
    run_ckpt_dir = ensure_dir(Path(cfg.checkpoint_dir) / cfg.run_name)
    ckpt_path = run_ckpt_dir / "model.pt"
    resume_ckpt = run_ckpt_dir / "resume_state.pt"

    save_json({"config": asdict(cfg), "system_info": get_system_info()}, run_res_dir / "config.json")

    history: list[dict[str, Any]] = []
    global_step = 0
    start_epoch = 1
    prior_elapsed_sec = 0.0

    if cfg.resume and cfg.max_steps_per_epoch == 0 and resume_ckpt.is_file():
        st = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model_state_dict"])
        optimizer.load_state_dict(st["optimizer_state_dict"])
        if need_scaler and st.get("scaler_state_dict"):
            scaler.load_state_dict(st["scaler_state_dict"])
        history = list(st.get("history", []))
        global_step = int(st.get("global_step", 0))
        start_epoch = int(st.get("epoch", 0)) + 1
        prior_elapsed_sec = float(st.get("elapsed_sec", 0.0))
        print(f"[Task2 SSL] Resuming {cfg.run_name} from epoch {start_epoch - 1}/{cfg.epochs} (step={global_step})")

    print(
        f"\n[Task2 SSL] Starting {cfg.run_name} | method={cfg.method} | epochs={cfg.epochs} "
        f"| bs={cfg.batch_size} | lr={cfg.lr:.2e} | device={device} | amp={amp_dtype}"
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0_total = time.perf_counter()

    for epoch in range(start_epoch, cfg.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        loss_sum = 0.0
        recon_sum = 0.0
        kl_sum = 0.0
        feat_std_sum = 0.0
        n_batches = 0

        for step_idx, (batch_x, _) in enumerate(loader):
            if cfg.max_steps_per_epoch > 0 and step_idx >= cfg.max_steps_per_epoch:
                break

            cur_lr = _cosine_lr(global_step, total_steps, warmup_steps, cfg.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cfg.lr if pg.get("fix_lr", False) else cur_lr

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                if cfg.method in ("vae", "ae"):
                    x = batch_x.to(device, non_blocking=True)
                    recon, mu, logvar = model(x)
                    loss, recon_mse, kl_val = ConvVAE.compute_loss(x, recon, mu, logvar, kl_weight=cfg.kl_weight)
                    recon_sum += float(recon_mse.item())
                    kl_sum += float(kl_val.item())
                    with torch.no_grad():
                        z_norm = nn.functional.normalize(mu.detach().float(), dim=1)
                        feat_std_sum += float(z_norm.std(dim=0).mean().item())
                elif cfg.method == "simclr":
                    x1, x2 = batch_x
                    x1 = x1.to(device, non_blocking=True)
                    x2 = x2.to(device, non_blocking=True)
                    z1, z2 = model(x1, x2)
                    loss = nt_xent_loss(z1, z2, temperature=cfg.temperature)
                    with torch.no_grad():
                        z_norm = nn.functional.normalize(z1.detach().float(), dim=1)
                        feat_std_sum += float(z_norm.std(dim=0).mean().item())
                else:  # simsiam
                    x1, x2 = batch_x
                    x1 = x1.to(device, non_blocking=True)
                    x2 = x2.to(device, non_blocking=True)
                    p1, p2, z1, z2 = model(x1, x2)
                    loss = SimSiamModel.compute_loss(p1, p2, z1, z2)
                    with torch.no_grad():
                        z_norm = nn.functional.normalize(z1.detach().float(), dim=1)
                        feat_std_sum += float(z_norm.std(dim=0).mean().item())

            if need_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            loss_sum += float(loss.item())
            n_batches += 1
            global_step += 1

        ep_sec = time.perf_counter() - t_ep
        avg_loss = loss_sum / max(1, n_batches)
        avg_std = feat_std_sum / max(1, n_batches)
        peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0

        row: dict[str, Any] = {
            "epoch": epoch,
            "lr": round(optimizer.param_groups[0]["lr"], 8),
            "loss": round(avg_loss, 6),
            "recon_mse": round(recon_sum / max(1, n_batches), 6) if cfg.method in ("vae", "ae") else 0.0,
            "kl_loss": round(kl_sum / max(1, n_batches), 6) if cfg.method == "vae" else 0.0,
            "repr_std": round(avg_std, 6),
            "epoch_time_sec": round(ep_sec, 3),
            "peak_vram_mb": peak_vram,
        }
        history.append(row)
        save_csv(history, run_res_dir / "history.csv")

        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            print(
                f"  Epoch {epoch:03d}/{cfg.epochs:03d} | lr={row['lr']:.2e} | "
                f"loss={row['loss']:.4f} | repr_std={row['repr_std']:.4f} ({ep_sec:.1f}s)"
            )

        if cfg.max_steps_per_epoch == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if need_scaler else None,
                    "history": history,
                    "elapsed_sec": prior_elapsed_sec + (time.perf_counter() - t0_total),
                },
                resume_ckpt,
            )

    total_sec = prior_elapsed_sec + (time.perf_counter() - t0_total)
    torch.save(
        {
            "method": cfg.method,
            "run_name": cfg.run_name,
            "config": asdict(cfg),
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    if resume_ckpt.is_file():
        resume_ckpt.unlink()
    summary = {
        "run_name": cfg.run_name,
        "method": cfg.method,
        "aug_mode": cfg.aug_mode,
        "temperature": cfg.temperature,
        "kl_weight": cfg.kl_weight,
        "latent_dim": cfg.latent_dim,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "final_loss": history[-1]["loss"] if history else 0.0,
        "final_recon_mse": history[-1]["recon_mse"] if history else 0.0,
        "final_kl_loss": history[-1]["kl_loss"] if history else 0.0,
        "final_repr_std": history[-1]["repr_std"] if history else 0.0,
        "total_train_time_sec": round(total_sec, 2),
        "peak_vram_mb": max((r["peak_vram_mb"] for r in history), default=0.0),
        "checkpoint": rel_path_str(ckpt_path, PROJECT_ROOT),
    }
    save_json(summary, run_res_dir / "summary.json")
    print(f"[Task2 SSL] Finished {cfg.run_name} | final_loss={summary['final_loss']:.4f} | time={total_sec:.1f}s")
    return summary


def parse_args() -> SSLTrainConfig:
    p = argparse.ArgumentParser(description="Self-supervised pretraining on STL-10 unlabeled (Task 2)")
    p.add_argument("--method", choices=["vae", "ae", "simclr", "simsiam"], required=True)
    p.add_argument("--aug-mode", choices=["full", "weak"], default="full")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--kl-weight", type=float, default=1e-3)
    p.add_argument("--latent-dim", type=int, default=128)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=-1.0)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=default_num_workers(4))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--run-name", type=str, default="")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--unlabeled-split-path", type=str, default=str(DEFAULT_SPLIT_PATH))
    p.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CKPT_DIR))
    p.add_argument("--max-steps-per-epoch", type=int, default=0)
    a = p.parse_args()
    return SSLTrainConfig(
        method=a.method,
        aug_mode=a.aug_mode,
        temperature=a.temperature,
        kl_weight=a.kl_weight,
        latent_dim=a.latent_dim,
        epochs=a.epochs,
        warmup_epochs=a.warmup_epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        weight_decay=a.weight_decay,
        num_workers=a.num_workers,
        seed=a.seed,
        use_amp=not a.no_amp,
        resume=not a.no_resume,
        run_name=a.run_name,
        data_root=a.data_root,
        unlabeled_split_path=a.unlabeled_split_path,
        results_dir=a.results_dir,
        checkpoint_dir=a.checkpoint_dir,
        max_steps_per_epoch=a.max_steps_per_epoch,
    )


if __name__ == "__main__":
    run_ssl_pretrain(parse_args())
