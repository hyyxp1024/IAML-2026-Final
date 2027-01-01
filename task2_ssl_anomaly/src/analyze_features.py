"""Feature structure analysis for Task 2: t-SNE coordinates, Silhouette, cosine separation, and collapse metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from shared.io_utils import ensure_dir, rel_path_str, save_json
from shared.seed import set_seed
from task2_ssl_anomaly.src.data import STL10_CLASSES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEAT_CACHE = PROJECT_ROOT / "outputs" / "task2" / "features"
DEFAULT_RESULTS_JSON = PROJECT_ROOT / "task2_ssl_anomaly" / "results" / "feature_analysis.json"
DEFAULT_TSNE_NPZ = PROJECT_ROOT / "outputs" / "task2" / "features" / "tsne_embeddings.npz"


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norms


def _collapse_and_separation_metrics(feats: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Compute effective rank (dimensional collapse check) and intra/inter-class cosine separation."""
    z = _l2_normalize(feats.astype(np.float64))
    z_centered = z - z.mean(axis=0, keepdims=True)

    # Covariance singular values -> Effective Rank (Roy & Vetterli 2007; RankMe Garrido et al. 2023)
    _, svals, _ = np.linalg.svd(z_centered, full_matrices=False)
    eigs = (svals**2) / max(1, len(z_centered))
    p = eigs / (eigs.sum() + 1e-12)
    entropy = -np.sum(p * np.log(p + 1e-12))
    effective_rank = float(np.exp(entropy))
    norm_effective_rank = effective_rank / float(len(svals))

    # Feature channel std (standard collapse diagnostic: ~1/sqrt(d) if isotropic, 0 if collapsed)
    channel_std_mean = float(z.std(axis=0).mean())

    # Intra-class vs inter-class cosine similarity
    classes = np.unique(labels)
    centroids = np.stack([_l2_normalize(z[labels == c].mean(axis=0, keepdims=True))[0] for c in classes], axis=0)
    intra_sims = [float((z[labels == c] @ centroids[idx]).mean()) for idx, c in enumerate(classes)]
    inter_mat = centroids @ centroids.T
    mask = ~np.eye(len(classes), dtype=bool)
    inter_mean = float(inter_mat[mask].mean()) if mask.any() else 0.0
    intra_mean = float(np.mean(intra_sims))

    sil = float(silhouette_score(z, labels, metric="cosine")) if len(classes) >= 2 and len(z) > len(classes) else 0.0

    return {
        "feat_dim": int(feats.shape[1]),
        "effective_rank": round(effective_rank, 2),
        "norm_effective_rank": round(norm_effective_rank, 4),
        "channel_std_mean": round(channel_std_mean, 5),
        "silhouette_cosine": round(sil, 4),
        "intra_class_cosine_sim": round(intra_mean, 4),
        "inter_class_centroid_cosine_sim": round(inter_mean, 4),
        "separation_margin": round(intra_mean - inter_mean, 4),
        "top20_singular_values": [round(float(v), 4) for v in svals[:20]],
    }


def run_feature_analysis(
    feat_cache_dir: str | Path = DEFAULT_FEAT_CACHE,
    output_json: str | Path = DEFAULT_RESULTS_JSON,
    tsne_npz: str | Path = DEFAULT_TSNE_NPZ,
    samples_per_class: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Run t-SNE and quantitative collapse/clustering analysis on all cached encoder features."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    set_seed(seed, deterministic=False)

    cache_dir = Path(feat_cache_dir)
    npz_files = sorted(cache_dir.glob("*_features.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No *_features.npz found in {cache_dir}. Run eval_downstream first.")

    # Pick one common stratified test subset so every encoder's t-SNE plots identical images
    first = np.load(npz_files[0])
    base_labels = first["test_labels"]
    rng = np.random.default_rng(seed)
    sub_indices: list[int] = []
    for c in sorted(np.unique(base_labels)):
        c_idx = np.where(base_labels == c)[0]
        k = min(samples_per_class, len(c_idx))
        sub_indices.extend(sorted(int(i) for i in rng.choice(c_idx, size=k, replace=False)))
    sub_idx = np.array(sub_indices, dtype=np.int64)

    summary: dict[str, Any] = {
        "seed": seed,
        "class_names": STL10_CLASSES,
        "tsne_num_samples": int(len(sub_idx)),
        "tsne_npz": rel_path_str(tsne_npz, PROJECT_ROOT),
        "encoders": {},
    }
    npz_payload: dict[str, Any] = {
        "test_indices": sub_idx,
        "labels": base_labels[sub_idx],
    }

    for npz_file in npz_files:
        enc_name = npz_file.name.replace("_features.npz", "")
        z = np.load(npz_file)
        feats_full = z["test_features"]
        labels_full = z["test_labels"]

        if len(feats_full) < len(base_labels):
            idx_use = np.arange(len(feats_full))
        else:
            idx_use = sub_idx
        feats_sub = feats_full[idx_use]
        labels_sub = labels_full[idx_use]

        print(f"[FeatureAnalysis] Analyzing {enc_name} (n={len(feats_sub)}, dim={feats_sub.shape[1]}) ...")
        metrics = _collapse_and_separation_metrics(feats_sub, labels_sub)

        # PCA pre-reduction to 50-d before t-SNE for speed and stability
        feats_norm = _l2_normalize(feats_sub)
        n_pca = min(50, feats_norm.shape[1], feats_norm.shape[0] - 1)
        x_in = PCA(n_components=n_pca, random_state=seed).fit_transform(feats_norm) if n_pca >= 2 else feats_norm
        perp = min(30.0, max(5.0, (len(x_in) - 1) / 3.0))
        emb_2d = TSNE(
            n_components=2,
            perplexity=perp,
            init="pca",
            learning_rate="auto",
            random_state=seed,
        ).fit_transform(x_in)

        npz_payload[f"{enc_name}_tsne2d"] = emb_2d.astype(np.float32)
        summary["encoders"][enc_name] = metrics
        print(
            f"  {enc_name:32s} | eff_rank={metrics['effective_rank']:6.1f} "
            f"| sil={metrics['silhouette_cosine']:+.4f} | margin={metrics['separation_margin']:+.4f}"
        )

    ensure_dir(Path(tsne_npz).parent)
    np.savez_compressed(tsne_npz, **npz_payload)
    save_json(summary, output_json)
    print(f"[FeatureAnalysis] Saved metrics -> {output_json} and embeddings -> {tsne_npz}")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze Task 2 frozen encoder features (t-SNE & collapse metrics)")
    p.add_argument("--feat-cache-dir", type=str, default=str(DEFAULT_FEAT_CACHE))
    p.add_argument("--output-json", type=str, default=str(DEFAULT_RESULTS_JSON))
    p.add_argument("--tsne-npz", type=str, default=str(DEFAULT_TSNE_NPZ))
    p.add_argument("--samples-per-class", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_feature_analysis(
        feat_cache_dir=a.feat_cache_dir,
        output_json=a.output_json,
        tsne_npz=a.tsne_npz,
        samples_per_class=a.samples_per_class,
        seed=a.seed,
    )
