"""Anomaly detection experiment for Task 2: VAE reconstruction/KL vs SSL feature cosine distance.

Default benchmark: STL-10 one-vs-rest (normal_class=0 'airplane' vs remaining 9 anomaly classes).
Also supports optional --mvtec-dir for an MVTec AD category (e.g., bottle or hazelnut).
Exports ROC curve points (FPR, TPR), AUROC, Average Precision, and sample reconstructions (.npz).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from shared.io_utils import ensure_dir, rel_path_str, save_json
from shared.seed import get_system_info, set_seed
from task2_ssl_anomaly.src.data import (
    MVTecAnomalyDataset,
    STL10_CLASSES,
    build_eval_transform,
    build_recon_transform,
)
from task2_ssl_anomaly.src.eval_downstream import load_ssl_checkpoint
from task2_ssl_anomaly.src.models import ConvVAE, build_pretrained_ssl_encoder

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "stl10"
DEFAULT_CKPT_DIR = PROJECT_ROOT / "outputs" / "task2" / "checkpoints"
DEFAULT_RESULTS_JSON = PROJECT_ROOT / "task2_ssl_anomaly" / "results" / "anomaly_results.json"
DEFAULT_RECON_NPZ = PROJECT_ROOT / "outputs" / "task2" / "anomaly" / "recon_examples.npz"


def _roc_metrics(y_true_anom: np.ndarray, scores: np.ndarray, max_points: int = 200) -> dict[str, Any]:
    """Compute AUROC, AP, and downsampled ROC curve points for JSON storage."""
    auroc = float(roc_auc_score(y_true_anom, scores))
    ap = float(average_precision_score(y_true_anom, scores))
    fpr, tpr, _ = roc_curve(y_true_anom, scores)
    if len(fpr) > max_points:
        idx = np.linspace(0, len(fpr) - 1, max_points).round().astype(int)
        fpr, tpr = fpr[idx], tpr[idx]
    normal_scores = scores[y_true_anom == 0]
    anom_scores = scores[y_true_anom == 1]
    return {
        "auroc": round(auroc, 4),
        "average_precision": round(ap, 4),
        "normal_score_mean": round(float(normal_scores.mean()), 5),
        "normal_score_std": round(float(normal_scores.std()), 5),
        "anomaly_score_mean": round(float(anom_scores.mean()), 5),
        "anomaly_score_std": round(float(anom_scores.std()), 5),
        "roc_fpr": [round(float(v), 5) for v in fpr],
        "roc_tpr": [round(float(v), 5) for v in tpr],
    }


def _build_anomaly_datasets(
    data_root: Path,
    normal_class: int,
    transform: Any,
    mvtec_dir: Path | None = None,
) -> tuple[Any, Any, np.ndarray, str]:
    """Return (normal_train_ds, eval_test_ds, y_true_anom_binary, protocol_name)."""
    if mvtec_dir is not None:
        tr_ds = MVTecAnomalyDataset(mvtec_dir, split="train", transform=transform)
        te_ds = MVTecAnomalyDataset(mvtec_dir, split="test", transform=transform)
        y_anom = np.array([lbl for _, lbl, _ in te_ds.samples], dtype=np.int64)
        return tr_ds, te_ds, y_anom, f"MVTec-AD:{mvtec_dir.name}"

    tr_full = datasets.STL10(root=str(data_root.resolve()), split="train", download=False, transform=transform)
    te_full = datasets.STL10(root=str(data_root.resolve()), split="test", download=False, transform=transform)
    tr_labels = np.asarray(tr_full.labels, dtype=np.int64)
    te_labels = np.asarray(te_full.labels, dtype=np.int64)
    normal_idx = np.where(tr_labels == normal_class)[0].tolist()
    y_anom = (te_labels != normal_class).astype(np.int64)
    return Subset(tr_full, normal_idx), te_full, y_anom, f"STL10-normal_{normal_class}_{STL10_CLASSES[normal_class]}"


def _train_normal_vae(
    base_vae_ckpt: Path | None,
    normal_train_ds: Any,
    device: torch.device,
    epochs: int = 30,
    kl_weight: float = 1e-3,
    batch_size: int = 64,
    lr: float = 5e-4,
    latent_dim: int = 128,
    max_steps: int = 0,
) -> ConvVAE:
    """Train from scratch (base_vae_ckpt=None) or adapt a pretrained VAE strictly on normal-class images."""
    if base_vae_ckpt is not None and base_vae_ckpt.is_file():
        ckpt = torch.load(base_vae_ckpt, map_location=device, weights_only=True)
        model = ConvVAE(latent_dim=int(ckpt["config"]["latent_dim"]), variational=(ckpt["method"] == "vae"))
        model.load_state_dict(ckpt["state_dict"])
    else:
        model = ConvVAE(latent_dim=latent_dim, variational=True)
    model = model.to(device).train()

    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_enabled else None)
    need_scaler = amp_enabled and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=need_scaler)

    loader = DataLoader(normal_train_ds, batch_size=min(batch_size, len(normal_train_ds)), shuffle=True, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        for step, (x, _) in enumerate(loader):
            if max_steps > 0 and step >= max_steps:
                break
            x = x.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                recon, mu, logvar = model(x)
                loss, _, _ = ConvVAE.compute_loss(x, recon, mu, logvar, kl_weight=kl_weight)
            if need_scaler:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
    model.eval()
    return model


def _combine_vae_zscore_using_train_stats(
    mse_train: np.ndarray,
    kl_train: np.ndarray,
    mse_test: np.ndarray,
    kl_test: np.ndarray,
    kl_alpha: float = 0.5,
) -> np.ndarray:
    """Standardize test MSE and KL strictly using normal-train statistics (no test-set leakage)."""
    z_mse = (mse_test - float(mse_train.mean())) / (float(mse_train.std()) + 1e-8)
    z_kl = (kl_test - float(kl_train.mean())) / (float(kl_train.std()) + 1e-8)
    return z_mse + kl_alpha * z_kl


@torch.inference_mode()
def _score_vae(
    model: ConvVAE,
    test_ds: Any,
    device: torch.device,
    batch_size: int = 128,
    max_batches: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-sample reconstruction MSE and KL divergence anomaly scores."""
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    mse_list: list[np.ndarray] = []
    kl_list: list[np.ndarray] = []
    for step, (x, _) in enumerate(loader):
        if max_batches > 0 and step >= max_batches:
            break
        x = x.to(device)
        recon, mu, logvar = model(x)
        mse = ((recon - x) ** 2).mean(dim=(1, 2, 3))
        if logvar is not None:
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        else:
            kl = torch.zeros_like(mse)
        mse_list.append(mse.cpu().numpy())
        kl_list.append(kl.cpu().numpy())
    return np.concatenate(mse_list, axis=0), np.concatenate(kl_list, axis=0)


@torch.inference_mode()
def _score_feature_distance(
    encoder_fn: Any,
    normal_train_ds: Any,
    test_ds: Any,
    device: torch.device,
    batch_size: int = 128,
    k: int = 20,
    max_batches: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cosine distance to normal-class centroid AND mean cosine distance to top-k normal neighbors."""
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_enabled else None)

    tr_loader = DataLoader(normal_train_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    te_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    tr_feats: list[torch.Tensor] = []
    for step, (x, _) in enumerate(tr_loader):
        if max_batches > 0 and step >= max_batches:
            break
        x = x.to(device)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            f = encoder_fn(x)
        tr_feats.append(F.normalize(f.float(), dim=1))
    bank = torch.cat(tr_feats, dim=0)  # (N_norm, D)
    centroid = F.normalize(bank.mean(dim=0, keepdim=True), dim=1)  # (1, D)
    eff_k = min(k, bank.size(0))

    dist_centroid: list[np.ndarray] = []
    dist_knn: list[np.ndarray] = []
    for step, (x, _) in enumerate(te_loader):
        if max_batches > 0 and step >= max_batches:
            break
        x = x.to(device)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            f = encoder_fn(x)
        q = F.normalize(f.float(), dim=1)
        cos_c = (q @ centroid.t()).squeeze(1)
        dist_centroid.append((1.0 - cos_c).cpu().numpy())

        sim_bank = q @ bank.t()
        topk_sim, _ = sim_bank.topk(eff_k, dim=1, largest=True)
        dist_knn.append((1.0 - topk_sim.mean(dim=1)).cpu().numpy())

    return np.concatenate(dist_centroid, axis=0), np.concatenate(dist_knn, axis=0)


@torch.inference_mode()
def _export_recon_examples(
    vae_model: ConvVAE, test_ds: Any, y_anom: np.ndarray, device: torch.device, output_npz: Path
) -> None:
    """Save 4 normal + 4 anomaly original/reconstructed images & pixel error maps for plotting."""
    normal_idx = np.where(y_anom == 0)[0][:4].tolist()
    anom_idx = np.where(y_anom == 1)[0][:4].tolist()
    chosen = normal_idx + anom_idx
    xs = torch.stack([test_ds[i][0] for i in chosen], dim=0).to(device)
    recon, _, _ = vae_model(xs)
    err = ((xs - recon) ** 2).mean(dim=1)  # (8, H, W)
    ensure_dir(output_npz.parent)
    np.savez_compressed(
        output_npz,
        indices=np.array(chosen, dtype=np.int64),
        is_anomaly=np.array([int(y_anom[i]) for i in chosen], dtype=np.int64),
        orig_uint8=(xs.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8),
        recon_uint8=(recon.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8),
        error_map=err.cpu().numpy().astype(np.float32),
    )


def run_anomaly_detection(
    vae_run: str = "vae_z128",
    ssl_runs: list[str] | None = None,
    include_pretrained: bool = True,
    normal_class: int = 0,
    mvtec_dir: str | Path | None = None,
    normal_vae_epochs: int = 30,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    checkpoint_dir: str | Path = DEFAULT_CKPT_DIR,
    output_json: str | Path = DEFAULT_RESULTS_JSON,
    recon_npz: str | Path = DEFAULT_RECON_NPZ,
    seed: int = 42,
    smoke_test: bool = False,
) -> dict[str, Any]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    set_seed(seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_root_p = Path(data_root)
    ckpt_root = Path(checkpoint_dir)
    mvtec_p = Path(mvtec_dir) if mvtec_dir else None
    max_b = 4 if smoke_test else 0

    recon_tf = build_recon_transform(train=False, img_size=96)
    norm_tr_recon, te_recon, y_anom_full, protocol = _build_anomaly_datasets(
        data_root_p, normal_class=normal_class, transform=recon_tf, mvtec_dir=mvtec_p
    )
    print(f"\n[Anomaly] Protocol={protocol} | normal_train={len(norm_tr_recon)} | test={len(te_recon)}")

    methods_out: dict[str, Any] = {}

    # 1. Zero-shot pretrained VAE (trained on unlabeled STL-10)
    vae_ckpt = ckpt_root / vae_run / "model.pt"
    if vae_ckpt.is_file():
        vae_unlab, _ = load_ssl_checkpoint(vae_ckpt, device)
        mse_u_tr, kl_u_tr = _score_vae(vae_unlab, norm_tr_recon, device, max_batches=max_b)
        mse_u, kl_u = _score_vae(vae_unlab, te_recon, device, max_batches=max_b)
        y_eval = y_anom_full[: len(mse_u)]
        if len(np.unique(y_eval)) >= 2:
            methods_out[f"{vae_run}_unlabeled_mse"] = _roc_metrics(y_eval, mse_u)
            methods_out[f"{vae_run}_unlabeled_kl"] = _roc_metrics(y_eval, kl_u)
            methods_out[f"{vae_run}_unlabeled_mse_plus_kl"] = _roc_metrics(y_eval, mse_u + 1e-3 * kl_u)
            comb_u = _combine_vae_zscore_using_train_stats(mse_u_tr, kl_u_tr, mse_u, kl_u, kl_alpha=0.5)
            methods_out[f"{vae_run}_unlabeled_mse_kl_zscore"] = _roc_metrics(y_eval, comb_u)
            print(
                f"  {vae_run} (unlabeled) | MSE AUROC={methods_out[f'{vae_run}_unlabeled_mse']['auroc']:.4f} "
                f"| MSE+KL={methods_out[f'{vae_run}_unlabeled_mse_plus_kl']['auroc']:.4f} "
                f"| Z-score(train-stats)={methods_out[f'{vae_run}_unlabeled_mse_kl_zscore']['auroc']:.4f}"
            )
        del vae_unlab

    # 2a. Pure one-class VAE trained strictly from scratch on normal-class images only (zero anomaly exposure)
    scratch_epochs = 2 if smoke_test else max(50, normal_vae_epochs)
    print(f"[Anomaly] Training strict normal-only scratch VAE ({scratch_epochs} epochs) ...")
    scratch_vae = _train_normal_vae(
        base_vae_ckpt=None,
        normal_train_ds=norm_tr_recon,
        device=device,
        epochs=scratch_epochs,
        lr=1e-3,
        max_steps=2 if smoke_test else 0,
    )
    mse_s_tr, kl_s_tr = _score_vae(scratch_vae, norm_tr_recon, device, max_batches=max_b)
    mse_s, kl_s = _score_vae(scratch_vae, te_recon, device, max_batches=max_b)
    y_eval = y_anom_full[: len(mse_s)]
    if len(np.unique(y_eval)) >= 2:
        methods_out["vae_normal_scratch_mse"] = _roc_metrics(y_eval, mse_s)
        methods_out["vae_normal_scratch_kl"] = _roc_metrics(y_eval, kl_s)
        comb_s = _combine_vae_zscore_using_train_stats(mse_s_tr, kl_s_tr, mse_s, kl_s, kl_alpha=0.5)
        methods_out["vae_normal_scratch_mse_kl_zscore"] = _roc_metrics(y_eval, comb_s)
        print(
            f"  VAE (normal-scratch) | MSE AUROC={methods_out['vae_normal_scratch_mse']['auroc']:.4f} "
            f"| KL AUROC={methods_out['vae_normal_scratch_kl']['auroc']:.4f} "
            f"| Combined(train-stats)={methods_out['vae_normal_scratch_mse_kl_zscore']['auroc']:.4f}"
        )
    if len(np.unique(y_anom_full)) >= 2:
        _export_recon_examples(scratch_vae, te_recon, y_anom_full, device, Path(recon_npz))
    del scratch_vae

    # 2b. Normal-class adapted VAE (fine-tuned from unlabeled pretrained VAE; compare against scratch one-class)
    if vae_ckpt.is_file():
        print(f"[Anomaly] Adapting pretrained VAE on normal-only images ({2 if smoke_test else normal_vae_epochs} epochs) ...")
        norm_vae = _train_normal_vae(
            base_vae_ckpt=vae_ckpt,
            normal_train_ds=norm_tr_recon,
            device=device,
            epochs=2 if smoke_test else normal_vae_epochs,
            max_steps=2 if smoke_test else 0,
        )
        mse_n_tr, kl_n_tr = _score_vae(norm_vae, norm_tr_recon, device, max_batches=max_b)
        mse_n, kl_n = _score_vae(norm_vae, te_recon, device, max_batches=max_b)
        y_eval = y_anom_full[: len(mse_n)]
        if len(np.unique(y_eval)) >= 2:
            methods_out["vae_normal_adapted_mse"] = _roc_metrics(y_eval, mse_n)
            methods_out["vae_normal_adapted_kl"] = _roc_metrics(y_eval, kl_n)
            comb_n = _combine_vae_zscore_using_train_stats(mse_n_tr, kl_n_tr, mse_n, kl_n, kl_alpha=0.5)
            methods_out["vae_normal_adapted_mse_kl_zscore"] = _roc_metrics(y_eval, comb_n)
            print(
                f"  VAE (normal-adapted) | MSE AUROC={methods_out['vae_normal_adapted_mse']['auroc']:.4f} "
                f"| KL AUROC={methods_out['vae_normal_adapted_kl']['auroc']:.4f} "
                f"| Combined(train-stats)={methods_out['vae_normal_adapted_mse_kl_zscore']['auroc']:.4f}"
            )
        del norm_vae

    # 3. Contrastive & SSL feature-distance anomaly detection
    if ssl_runs is None:
        ssl_runs = sorted(
            d.name for d in ckpt_root.iterdir() if d.is_dir() and (d / "model.pt").is_file()
        ) if ckpt_root.is_dir() else []

    for run_name in ssl_runs:
        ckpt_path = ckpt_root / run_name / "model.pt"
        if not ckpt_path.is_file():
            continue
        model, meta = load_ssl_checkpoint(ckpt_path, device)
        tf = build_eval_transform(img_size=meta["img_size"], normalize=meta["normalize"])
        tr_ds, te_ds, y_a, _ = _build_anomaly_datasets(data_root_p, normal_class=normal_class, transform=tf, mvtec_dir=mvtec_p)
        d_cent, d_knn = _score_feature_distance(model.encode_features, tr_ds, te_ds, device, max_batches=max_b)
        y_e = y_a[: len(d_cent)]
        if len(np.unique(y_e)) >= 2:
            methods_out[f"{run_name}_cosine_centroid"] = _roc_metrics(y_e, d_cent)
            methods_out[f"{run_name}_cosine_knn20"] = _roc_metrics(y_e, d_knn)
            print(
                f"  {run_name:32s} | Centroid AUROC={methods_out[f'{run_name}_cosine_centroid']['auroc']:.4f} "
                f"| kNN-20 AUROC={methods_out[f'{run_name}_cosine_knn20']['auroc']:.4f}"
            )
        del model

    if include_pretrained:
        for pre_name in ["mae_vit_base", "dino_vit_small"]:
            model, spec = build_pretrained_ssl_encoder(pre_name)
            model = model.to(device)
            tf = build_eval_transform(img_size=spec["img_size"], normalize=spec["normalize"])
            tr_ds, te_ds, y_a, _ = _build_anomaly_datasets(data_root_p, normal_class=normal_class, transform=tf, mvtec_dir=mvtec_p)
            d_cent, d_knn = _score_feature_distance(model, tr_ds, te_ds, device, batch_size=64, max_batches=max_b)
            y_e = y_a[: len(d_cent)]
            if len(np.unique(y_e)) >= 2:
                methods_out[f"{pre_name}_cosine_centroid"] = _roc_metrics(y_e, d_cent)
                methods_out[f"{pre_name}_cosine_knn20"] = _roc_metrics(y_e, d_knn)
                print(
                    f"  {pre_name:32s} | Centroid AUROC={methods_out[f'{pre_name}_cosine_centroid']['auroc']:.4f} "
                    f"| kNN-20 AUROC={methods_out[f'{pre_name}_cosine_knn20']['auroc']:.4f}"
                )
            del model

    payload = {
        "system_info": get_system_info(),
        "seed": seed,
        "protocol": protocol,
        "normal_class": normal_class,
        "zscore_stats_source": "normal_train_only",
        "recon_examples_npz": rel_path_str(recon_npz, PROJECT_ROOT),
        "methods": methods_out,
    }
    save_json(payload, output_json)
    print(f"[Anomaly] Saved results -> {output_json}")
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anomaly detection evaluation for Task 2 (VAE vs SSL distance)")
    p.add_argument("--vae-run", type=str, default="vae_z128")
    p.add_argument("--ssl-runs", nargs="+", default=None)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--normal-class", type=int, default=0)
    p.add_argument("--mvtec-dir", type=str, default=None)
    p.add_argument("--normal-vae-epochs", type=int, default=30)
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CKPT_DIR))
    p.add_argument("--output-json", type=str, default=str(DEFAULT_RESULTS_JSON))
    p.add_argument("--recon-npz", type=str, default=str(DEFAULT_RECON_NPZ))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_anomaly_detection(
        vae_run=a.vae_run,
        ssl_runs=a.ssl_runs,
        include_pretrained=not a.no_pretrained,
        normal_class=a.normal_class,
        mvtec_dir=a.mvtec_dir,
        normal_vae_epochs=a.normal_vae_epochs,
        data_root=a.data_root,
        checkpoint_dir=a.checkpoint_dir,
        output_json=a.output_json,
        recon_npz=a.recon_npz,
        seed=a.seed,
        smoke_test=a.smoke_test,
    )
