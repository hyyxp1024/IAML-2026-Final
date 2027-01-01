"""Downstream evaluation for Task 2: Linear Probing, k-NN (k=20, cosine), PCA, MAE/DINO, and Scratch Supervised."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision import datasets

from shared.io_utils import ensure_dir, load_json, rel_path_str, save_csv, save_json
from shared.seed import get_system_info, set_seed
from task2_ssl_anomaly.src.data import (
    build_eval_transform,
    build_supervised_train_transform,
    load_stl10_labeled_loaders,
)
from task2_ssl_anomaly.src.models import (
    ConvVAE,
    SimCLRModel,
    SimSiamModel,
    SupervisedResNet18,
    build_pretrained_ssl_encoder,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "stl10"
DEFAULT_UNLABELED_SPLIT = PROJECT_ROOT / "task2_ssl_anomaly" / "splits" / "stl10_unlabeled_30k_seed42.json"
DEFAULT_LABELED_SPLIT = PROJECT_ROOT / "task2_ssl_anomaly" / "splits" / "stl10_labeled_splits_seed42.json"
DEFAULT_CKPT_DIR = PROJECT_ROOT / "outputs" / "task2" / "checkpoints"
DEFAULT_FEAT_CACHE = PROJECT_ROOT / "outputs" / "task2" / "features"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "task2_ssl_anomaly" / "results"


def load_ssl_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    method = ckpt["method"]
    cfg = ckpt["config"]
    if method in ("vae", "ae"):
        model: nn.Module = ConvVAE(latent_dim=int(cfg["latent_dim"]), variational=(method == "vae"))
        norm_mode = "none"
    elif method == "simclr":
        model = SimCLRModel(proj_dim=128, proj_hidden_dim=512)
        norm_mode = "stl10"
    elif method == "simsiam":
        model = SimSiamModel(proj_dim=512, pred_dim=128)
        norm_mode = "stl10"
    else:
        raise ValueError(f"Unknown checkpoint method: {method!r}")

    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    meta = {"method": method, "run_name": ckpt["run_name"], "img_size": 96, "normalize": norm_mode}
    return model, meta


@torch.inference_mode()
def extract_features_for_encoder(
    encoder_fn: Any,
    data_root: Path,
    img_size: int,
    normalize: str,
    device: torch.device,
    batch_size: int = 128,
    num_workers: int = 4,
    max_batches: int = 0,
) -> dict[str, np.ndarray]:
    """Extract frozen features for STL-10 train (5,000) and test (8,000)."""
    tf = build_eval_transform(img_size=img_size, normalize=normalize)
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_enabled else None)

    out: dict[str, np.ndarray] = {}
    for split in ("train", "test"):
        ds = datasets.STL10(root=str(data_root.resolve()), split=split, download=False, transform=tf)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
        feats_list: list[np.ndarray] = []
        labels_list: list[np.ndarray] = []
        for step, (x, y) in enumerate(loader):
            if max_batches > 0 and step >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                f = encoder_fn(x)
            feats_list.append(f.float().cpu().numpy())
            labels_list.append(y.numpy())
        out[f"{split}_features"] = np.concatenate(feats_list, axis=0).astype(np.float32)
        out[f"{split}_labels"] = np.concatenate(labels_list, axis=0).astype(np.int64)
    return out


def extract_pca_features(
    data_root: Path,
    unlabeled_split_path: Path | None = None,
    n_components: int = 128,
    seed: int = 42,
    max_fit_samples: int = 10000,
    max_samples: int = 0,
) -> dict[str, np.ndarray]:
    """Classical PCA baseline fit strictly on unlabeled STL-10 pixels (32x32 RGB) to match SSL protocol."""
    tf = build_eval_transform(img_size=32, normalize="none")
    train_ds = datasets.STL10(root=str(data_root.resolve()), split="train", download=False, transform=tf)
    test_ds = datasets.STL10(root=str(data_root.resolve()), split="test", download=False, transform=tf)

    n_tr = len(train_ds) if max_samples <= 0 else min(max_samples, len(train_ds))
    n_te = len(test_ds) if max_samples <= 0 else min(max_samples, len(test_ds))

    x_tr = np.stack([train_ds[i][0].numpy().reshape(-1) for i in range(n_tr)], axis=0)
    y_tr = np.array([int(train_ds[i][1]) for i in range(n_tr)], dtype=np.int64)
    x_te = np.stack([test_ds[i][0].numpy().reshape(-1) for i in range(n_te)], axis=0)
    y_te = np.array([int(test_ds[i][1]) for i in range(n_te)], dtype=np.int64)

    if unlabeled_split_path is not None and unlabeled_split_path.is_file():
        unlab_ds = datasets.STL10(root=str(data_root.resolve()), split="unlabeled", download=False, transform=tf)
        u_indices = load_json(unlabeled_split_path)["indices"]
        n_fit = min(len(u_indices), max_fit_samples if max_samples <= 0 else min(max_samples, max_fit_samples))
        rng = np.random.default_rng(seed)
        fit_idx = sorted(int(i) for i in rng.choice(u_indices, size=n_fit, replace=False))
        x_fit = np.stack([unlab_ds[i][0].numpy().reshape(-1) for i in fit_idx], axis=0)
    else:
        x_fit = x_tr

    k_comp = min(n_components, x_fit.shape[0] - 1, x_fit.shape[1])
    pca = PCA(n_components=k_comp, random_state=seed)
    pca.fit(x_fit)
    f_tr = pca.transform(x_tr).astype(np.float32)
    f_te = pca.transform(x_te).astype(np.float32)
    return {"train_features": f_tr, "train_labels": y_tr, "test_features": f_te, "test_labels": y_te}


def eval_linear_probe(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray, seed: int = 42
) -> dict[str, float]:
    """L2-regularized multinomial Logistic Regression on standardized frozen features."""
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_train)
    x_te_s = scaler.transform(x_test)

    best_acc = -1.0
    best_c = 1.0
    # Use default L2 regularization (equivalent to C=1.0) without tuning on test set to prevent leakage
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(x_tr_s, y_train)
    preds = clf.predict(x_te_s)
    acc = 100.0 * float((preds == y_test).mean())
    train_acc = 100.0 * float((clf.predict(x_tr_s) == y_train).mean())
    best_acc = acc
    return {
        "linear_probe_test_acc": round(best_acc, 4),
        "linear_probe_train_acc": round(train_acc, 4),
        "C": best_c,
    }


def eval_knn_cosine(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    k: int = 20,
    temperature: float = 0.07,
    num_classes: int = 10,
) -> dict[str, float]:
    """Cosine-similarity k-NN (k=20) with both majority voting and temperature-weighted voting."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = F.normalize(torch.from_numpy(x_train).float().to(device), dim=1)
    tr_y = torch.from_numpy(y_train).long().to(device)
    te = F.normalize(torch.from_numpy(x_test).float().to(device), dim=1)
    te_y = torch.from_numpy(y_test).long().to(device)

    eff_k = min(k, tr.size(0))
    correct_weighted = 0
    correct_majority = 0
    chunk = 1024
    for start in range(0, te.size(0), chunk):
        q = te[start : start + chunk]
        y_gt = te_y[start : start + chunk]
        sim = torch.matmul(q, tr.t())  # (B, N_tr)
        topk_sim, topk_idx = sim.topk(eff_k, dim=1, largest=True, sorted=True)
        topk_labels = tr_y[topk_idx]  # (B, k)

        one_hot = F.one_hot(topk_labels, num_classes=num_classes).float()
        weights = torch.exp(topk_sim / temperature).unsqueeze(-1)
        pred_w = (one_hot * weights).sum(dim=1).argmax(dim=1)
        pred_m = one_hot.sum(dim=1).argmax(dim=1)
        correct_weighted += int((pred_w == y_gt).sum().item())
        correct_majority += int((pred_m == y_gt).sum().item())

    total = max(1, te.size(0))
    return {
        "knn_k": eff_k,
        "knn_cosine_weighted_acc": round(100.0 * correct_weighted / total, 4),
        "knn_cosine_majority_acc": round(100.0 * correct_majority / total, 4),
    }


def train_supervised_scratch_baseline(
    data_root: Path,
    labeled_split_path: Path,
    shot: int,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
    num_workers: int = 4,
    seed: int = 42,
    max_steps_per_epoch: int = 0,
) -> dict[str, Any]:
    """Train identical ResNet-18 96x96 backbone from scratch on shot*10 labeled samples.

    Evaluates strictly ONCE on test_loader after the final epoch (no mid-training test peeking
    or test-set checkpoint selection) to match frozen-encoder downstream evaluation fairly.
    """
    set_seed(seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_enabled else None)
    need_scaler = amp_enabled and amp_dtype == torch.float16

    train_loader, test_loader = load_stl10_labeled_loaders(
        data_root=data_root,
        labeled_split_path=labeled_split_path,
        shot=shot,
        train_transform=build_supervised_train_transform(96),
        eval_transform=build_eval_transform(96, normalize="stl10"),
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
    )

    model = SupervisedResNet18(num_classes=10).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=need_scaler)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    t0 = time.perf_counter()
    for _epoch in range(1, epochs + 1):
        model.train()
        for step, (x, y) in enumerate(train_loader):
            if max_steps_per_epoch > 0 and step >= max_steps_per_epoch:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                loss = criterion(model(x), y)
            if need_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        scheduler.step()

    # Single final-epoch evaluation on test set (zero test peeking)
    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for step, (x, y) in enumerate(test_loader):
            if max_steps_per_epoch > 0 and step >= max_steps_per_epoch:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                pred = model(x).argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += y.size(0)
    final_acc = 100.0 * correct / max(1, total)

    return {
        "encoder": "supervised_scratch_resnet18",
        "shot_per_class": shot,
        "num_train": shot * 10,
        "epochs": epochs,
        "eval_protocol": "final_epoch_only_no_test_peeking",
        "supervised_test_acc": round(final_acc, 4),
        "train_time_sec": round(time.perf_counter() - t0, 2),
    }


def run_downstream_eval(
    ssl_runs: list[str] | None = None,
    include_pretrained: bool = True,
    include_pca: bool = True,
    include_supervised: bool = True,
    shots: list[int] | None = None,
    supervised_epochs: int = 80,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    unlabeled_split_path: str | Path = DEFAULT_UNLABELED_SPLIT,
    labeled_split_path: str | Path = DEFAULT_LABELED_SPLIT,
    checkpoint_dir: str | Path = DEFAULT_CKPT_DIR,
    feat_cache_dir: str | Path = DEFAULT_FEAT_CACHE,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    batch_size: int = 128,
    num_workers: int = 4,
    seed: int = 42,
    smoke_test: bool = False,
) -> dict[str, Any]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    set_seed(seed, deterministic=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root_p = Path(data_root)
    ckpt_root = Path(checkpoint_dir)
    cache_root = ensure_dir(feat_cache_dir)
    res_root = ensure_dir(results_dir)
    shots = shots or [10, 50, 500]
    split_meta = load_json(labeled_split_path)

    if ssl_runs is None:
        ssl_runs = sorted(
            d.name for d in ckpt_root.iterdir() if d.is_dir() and (d / "model.pt").is_file()
        ) if ckpt_root.is_dir() else []

    encoder_feature_files: dict[str, Path] = {}

    # 1. Self-trained SSL checkpoints
    for run_name in ssl_runs:
        ckpt_path = ckpt_root / run_name / "model.pt"
        if not ckpt_path.is_file():
            continue
        print(f"[Downstream] Extracting features for {run_name} ...")
        model, meta = load_ssl_checkpoint(ckpt_path, device)
        feats = extract_features_for_encoder(
            encoder_fn=model.encode_features,
            data_root=data_root_p,
            img_size=meta["img_size"],
            normalize=meta["normalize"],
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            max_batches=4 if smoke_test else 0,
        )
        npz_path = cache_root / f"{run_name}_features.npz"
        np.savez_compressed(npz_path, **feats)
        encoder_feature_files[run_name] = npz_path
        del model

    # 2. Optional open-source pretrained MAE & DINO controls
    if include_pretrained:
        for pre_name in ["mae_vit_base", "dino_vit_small"]:
            print(f"[Downstream] Extracting features for pretrained {pre_name} ...")
            model, spec = build_pretrained_ssl_encoder(pre_name)
            model = model.to(device)
            feats = extract_features_for_encoder(
                encoder_fn=model,
                data_root=data_root_p,
                img_size=spec["img_size"],
                normalize=spec["normalize"],
                device=device,
                batch_size=64,
                num_workers=num_workers,
                max_batches=4 if smoke_test else 0,
            )
            npz_path = cache_root / f"{pre_name}_features.npz"
            np.savez_compressed(npz_path, **feats)
            encoder_feature_files[pre_name] = npz_path
            del model

    # 3. PCA classical baseline (fit strictly on unlabeled STL-10 split)
    if include_pca:
        print("[Downstream] Computing PCA-128 baseline features (fit on unlabeled split) ...")
        unlab_p = Path(unlabeled_split_path) if unlabeled_split_path else None
        feats = extract_pca_features(
            data_root_p,
            unlabeled_split_path=unlab_p,
            n_components=128,
            seed=seed,
            max_samples=500 if smoke_test else 0,
        )
        npz_path = cache_root / "pca_128_features.npz"
        np.savez_compressed(npz_path, **feats)
        encoder_feature_files["pca_128"] = npz_path

    # 4. Evaluate Linear Probing + k-NN across 10 / 50 / 500 shots
    rows: list[dict[str, Any]] = []
    for enc_name, npz_path in encoder_feature_files.items():
        z = np.load(npz_path)
        tr_f, tr_y = z["train_features"], z["train_labels"]
        te_f, te_y = z["test_features"], z["test_labels"]

        for shot in shots:
            if smoke_test:
                # Ensure indices fit within truncated smoke_test features
                idx = np.arange(min(len(tr_y), shot * 10))
            else:
                idx = np.array(split_meta["shots"][f"shot_{shot}"], dtype=np.int64)
            x_tr_sub = tr_f[idx]
            y_tr_sub = tr_y[idx]
            if len(np.unique(y_tr_sub)) < 2:
                continue

            lp = eval_linear_probe(x_tr_sub, y_tr_sub, te_f, te_y, seed=seed)
            knn = eval_knn_cosine(x_tr_sub, y_tr_sub, te_f, te_y, k=20)
            row = {
                "encoder": enc_name,
                "feat_dim": int(tr_f.shape[1]),
                "shot_per_class": shot,
                "num_train": int(len(idx)),
                "linear_probe_test_acc": lp["linear_probe_test_acc"],
                "linear_probe_train_acc": lp["linear_probe_train_acc"],
                "knn_cosine_weighted_acc": knn["knn_cosine_weighted_acc"],
                "knn_cosine_majority_acc": knn["knn_cosine_majority_acc"],
            }
            rows.append(row)
            print(
                f"  {enc_name:32s} | shot={shot:3d} | Linear={row['linear_probe_test_acc']:5.2f}% "
                f"| kNN-20(w)={row['knn_cosine_weighted_acc']:5.2f}% | kNN-20(m)={row['knn_cosine_majority_acc']:5.2f}%"
            )

    # 5. Same-backbone Supervised Scratch baseline
    sup_rows: list[dict[str, Any]] = []
    if include_supervised:
        for shot in shots:
            print(f"[Downstream] Training Supervised Scratch ResNet-18 (shot={shot}/class) ...")
            sup = train_supervised_scratch_baseline(
                data_root=data_root_p,
                labeled_split_path=Path(labeled_split_path),
                shot=shot,
                epochs=2 if smoke_test else supervised_epochs,
                batch_size=32 if smoke_test else 64,
                num_workers=0 if smoke_test else num_workers,
                seed=seed,
                max_steps_per_epoch=2 if smoke_test else 0,
            )
            sup_rows.append(sup)
            print(f"  Supervised Scratch | shot={shot:3d} | Test Top-1={sup['supervised_test_acc']:5.2f}%")

    payload = {
        "system_info": get_system_info(),
        "seed": seed,
        "shots": shots,
        "feature_cache_dir": rel_path_str(cache_root, PROJECT_ROOT),
        "frozen_encoder_results": rows,
        "supervised_scratch_results": sup_rows,
    }
    save_json(payload, res_root / "downstream_results.json")
    if rows:
        save_csv(rows, res_root / "downstream_frozen.csv")
    if sup_rows:
        save_csv(sup_rows, res_root / "downstream_supervised.csv")
    print(f"[Downstream] Saved results -> {res_root / 'downstream_results.json'}")
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Task 2 frozen encoders + scratch supervised baseline")
    p.add_argument("--ssl-runs", nargs="+", default=None)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--no-pca", action="store_true")
    p.add_argument("--no-supervised", action="store_true")
    p.add_argument("--shots", nargs="+", type=int, default=[10, 50, 500])
    p.add_argument("--supervised-epochs", type=int, default=80)
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--unlabeled-split-path", type=str, default=str(DEFAULT_UNLABELED_SPLIT))
    p.add_argument("--labeled-split-path", type=str, default=str(DEFAULT_LABELED_SPLIT))
    p.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CKPT_DIR))
    p.add_argument("--feat-cache-dir", type=str, default=str(DEFAULT_FEAT_CACHE))
    p.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_downstream_eval(
        ssl_runs=a.ssl_runs,
        include_pretrained=not a.no_pretrained,
        include_pca=not a.no_pca,
        include_supervised=not a.no_supervised,
        shots=a.shots,
        supervised_epochs=a.supervised_epochs,
        data_root=a.data_root,
        unlabeled_split_path=a.unlabeled_split_path,
        labeled_split_path=a.labeled_split_path,
        checkpoint_dir=a.checkpoint_dir,
        feat_cache_dir=a.feat_cache_dir,
        results_dir=a.results_dir,
        batch_size=a.batch_size,
        num_workers=a.num_workers,
        seed=a.seed,
        smoke_test=a.smoke_test,
    )
