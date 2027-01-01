"""Deep error & mechanism analysis for Task 3:
1. NMS IoU x confidence sweep for Faster R-CNN and YOLOv8s (full test + dense overlapping subset).
2. DETR Object Queries spatial response & confidence distribution statistics.
3. TIDE-style 4-type error taxonomy (Localization, Classification, Background FP, Missed GT + Duplicate).
4. Representative scene selection (small objects, same-class occlusion/overlap, cluttered background).
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms

from shared.io_utils import ensure_dir, load_json, rel_path_str, save_json
from task3_object_detection.src.data import VOC_CLASSES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEST_COCO = PROJECT_ROOT / "data" / "voc2007" / "coco_annotations" / "voc2007_test.json"
DEFAULT_PRED_DIR = PROJECT_ROOT / "outputs" / "task3" / "predictions"
DEFAULT_QUERY_NPZ = PROJECT_ROOT / "outputs" / "task3" / "detr_queries" / "query_stats.npz"
DEFAULT_QUAL_NPZ = PROJECT_ROOT / "outputs" / "task3" / "qualitative" / "scene_cases.npz"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "task3_object_detection" / "results"


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = boxes.copy()
    out[:, 2] = out[:, 0] + out[:, 2]
    out[:, 3] = out[:, 1] + out[:, 3]
    return out


def _box_iou_matrix(boxes1_xyxy: np.ndarray, boxes2_xyxy: np.ndarray) -> np.ndarray:
    if len(boxes1_xyxy) == 0 or len(boxes2_xyxy) == 0:
        return np.zeros((len(boxes1_xyxy), len(boxes2_xyxy)), dtype=np.float32)
    area1 = np.maximum(0.0, boxes1_xyxy[:, 2] - boxes1_xyxy[:, 0]) * np.maximum(0.0, boxes1_xyxy[:, 3] - boxes1_xyxy[:, 1])
    area2 = np.maximum(0.0, boxes2_xyxy[:, 2] - boxes2_xyxy[:, 0]) * np.maximum(0.0, boxes2_xyxy[:, 3] - boxes2_xyxy[:, 1])
    lt = np.maximum(boxes1_xyxy[:, None, :2], boxes2_xyxy[None, :, :2])
    rb = np.minimum(boxes1_xyxy[:, None, 2:], boxes2_xyxy[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter + 1e-8
    return (inter / union).astype(np.float32)


def _box_iof_matrix(boxes1_xyxy: np.ndarray, boxes2_xyxy: np.ndarray) -> np.ndarray:
    """Compute intersection / area(boxes1) for COCO crowd/difficult ignore matching."""
    if len(boxes1_xyxy) == 0 or len(boxes2_xyxy) == 0:
        return np.zeros((len(boxes1_xyxy), len(boxes2_xyxy)), dtype=np.float32)
    area1 = np.maximum(0.0, boxes1_xyxy[:, 2] - boxes1_xyxy[:, 0]) * np.maximum(0.0, boxes1_xyxy[:, 3] - boxes1_xyxy[:, 1])
    lt = np.maximum(boxes1_xyxy[:, None, :2], boxes2_xyxy[None, :, :2])
    rb = np.minimum(boxes1_xyxy[:, None, 2:], boxes2_xyxy[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    return (inter / (area1[:, None] + 1e-8)).astype(np.float32)


def _index_gt(
    gt_data: dict[str, Any],
) -> tuple[dict[int, dict[str, Any]], dict[int, list[dict[str, Any]]], dict[int, list[dict[str, Any]]]]:
    img_map = {int(im["id"]): im for im in gt_data["images"]}
    gt_by_img: dict[int, list[dict[str, Any]]] = {int(im["id"]): [] for im in gt_data["images"]}
    crowd_by_img: dict[int, list[dict[str, Any]]] = {int(im["id"]): [] for im in gt_data["images"]}
    for ann in gt_data["annotations"]:
        img_id = int(ann["image_id"])
        if int(ann.get("iscrowd", 0)) == 1:
            crowd_by_img[img_id].append(ann)
        else:
            gt_by_img[img_id].append(ann)
    return img_map, gt_by_img, crowd_by_img


def _find_dense_overlapping_images(gt_by_img: dict[int, list[dict[str, Any]]]) -> set[int]:
    """Identify images containing >=2 same-class overlapping GT boxes (IoU >= 0.2) or >=5 total objects."""
    dense_ids: set[int] = set()
    for img_id, anns in gt_by_img.items():
        if len(anns) >= 5:
            dense_ids.add(img_id)
            continue
        by_cls: dict[int, list[list[float]]] = defaultdict(list)
        for a in anns:
            by_cls[int(a["category_id"])].append(a["bbox"])
        for boxes_xywh in by_cls.values():
            if len(boxes_xywh) < 2:
                continue
            b_xyxy = _xywh_to_xyxy(np.asarray(boxes_xywh, dtype=np.float32))
            iou = _box_iou_matrix(b_xyxy, b_xyxy)
            np.fill_diagonal(iou, 0.0)
            if float(iou.max()) >= 0.2:
                dense_ids.add(img_id)
                break
    return dense_ids


def classify_detection_errors(
    gt_by_img: dict[int, list[dict[str, Any]]],
    preds: list[dict[str, Any]],
    conf_thresh: float = 0.25,
    img_subset: set[int] | None = None,
    crowd_by_img: dict[int, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Classify every prediction & GT into TP, Localization, Classification, Background FP, Duplicate, and Missed GT.

    Follows VOC/COCOeval difficult/crowd ignore semantics: unmatched predictions overlapping a
    same-class iscrowd/difficult box (IoU >= 0.5 or IoF >= 0.5) are recorded as ignored_difficult
    rather than falsely penalized as background_fp.
    """
    preds_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for p in preds:
        if float(p["score"]) >= conf_thresh:
            img_id = int(p["image_id"])
            if img_subset is None or img_id in img_subset:
                preds_by_img[img_id].append(p)

    counts = {
        "total_gt": 0,
        "total_preds": 0,
        "ignored_difficult": 0,
        "tp": 0,
        "duplicate_fp": 0,
        "localization_err": 0,
        "classification_err": 0,
        "background_fp": 0,
        "missed_gt": 0,
    }

    target_imgs = list(img_subset) if img_subset is not None else list(gt_by_img.keys())
    for img_id in target_imgs:
        gts = gt_by_img.get(img_id, [])
        crowds = crowd_by_img.get(img_id, []) if crowd_by_img is not None else []
        ps = sorted(preds_by_img.get(img_id, []), key=lambda x: -float(x["score"]))
        counts["total_gt"] += len(gts)
        counts["total_preds"] += len(ps)

        if not ps:
            counts["missed_gt"] += len(gts)
            continue

        p_xyxy = _xywh_to_xyxy(np.asarray([p["bbox"] for p in ps], dtype=np.float32))
        p_cls = np.asarray([int(p["category_id"]) for p in ps], dtype=np.int64)

        crowd_ious: np.ndarray | None = None
        crowd_iofs: np.ndarray | None = None
        crowd_cls: np.ndarray | None = None
        if crowds:
            c_xyxy = _xywh_to_xyxy(np.asarray([c["bbox"] for c in crowds], dtype=np.float32))
            crowd_cls = np.asarray([int(c["category_id"]) for c in crowds], dtype=np.int64)
            crowd_ious = _box_iou_matrix(p_xyxy, c_xyxy)
            crowd_iofs = _box_iof_matrix(p_xyxy, c_xyxy)

        def _matches_difficult(pred_idx: int) -> bool:
            if crowd_cls is None or crowd_ious is None or crowd_iofs is None:
                return False
            c_same = crowd_cls == p_cls[pred_idx]
            if not np.any(c_same):
                return False
            best_c_iou = float(crowd_ious[pred_idx, c_same].max())
            best_c_iof = float(crowd_iofs[pred_idx, c_same].max())
            return best_c_iou >= 0.5 or best_c_iof >= 0.5

        if not gts:
            for i in range(len(ps)):
                if _matches_difficult(i):
                    counts["ignored_difficult"] += 1
                else:
                    counts["background_fp"] += 1
            continue

        gt_xyxy = _xywh_to_xyxy(np.asarray([g["bbox"] for g in gts], dtype=np.float32))
        gt_cls = np.asarray([int(g["category_id"]) for g in gts], dtype=np.int64)
        gt_matched = np.zeros(len(gts), dtype=bool)
        ious = _box_iou_matrix(p_xyxy, gt_xyxy)

        for i in range(len(ps)):
            same_mask = gt_cls == p_cls[i]
            same_ious = np.where(same_mask, ious[i], -1.0)
            best_same_idx = int(np.argmax(same_ious))
            best_same_iou = float(same_ious[best_same_idx])

            if best_same_iou >= 0.5:
                if not gt_matched[best_same_idx]:
                    gt_matched[best_same_idx] = True
                    counts["tp"] += 1
                else:
                    counts["duplicate_fp"] += 1
                continue

            # Ignore detections matching difficult/crowd GT objects per VOC/COCOeval convention
            if _matches_difficult(i):
                counts["ignored_difficult"] += 1
                continue

            # Check if overlaps another class strongly (classification error)
            diff_ious = np.where(~same_mask, ious[i], -1.0)
            best_diff_iou = float(diff_ious.max()) if np.any(~same_mask) else 0.0
            if best_diff_iou >= 0.5:
                counts["classification_err"] += 1
            elif best_same_iou >= 0.1:
                counts["localization_err"] += 1
            else:
                max_any_iou = float(ious[i].max())
                if max_any_iou >= 0.1:
                    counts["classification_err"] += 1
                else:
                    counts["background_fp"] += 1

        counts["missed_gt"] += int((~gt_matched).sum())

    tp = counts["tp"]
    effective_preds = max(0, counts["total_preds"] - counts["ignored_difficult"])
    prec = tp / max(1, effective_preds)
    rec = tp / max(1, counts["total_gt"])
    f1 = 2.0 * prec * rec / max(1e-8, prec + rec)
    total_fp = max(1, effective_preds - tp)
    return {
        **counts,
        "effective_preds": effective_preds,
        "conf_thresh": conf_thresh,
        "num_images": len(target_imgs),
        "precision": round(100.0 * prec, 3),
        "recall": round(100.0 * rec, 3),
        "f1": round(100.0 * f1, 3),
        "avg_preds_per_img": round(counts["total_preds"] / max(1, len(target_imgs)), 3),
        "fp_breakdown_pct": {
            "duplicate": round(100.0 * counts["duplicate_fp"] / total_fp, 2),
            "localization": round(100.0 * counts["localization_err"] / total_fp, 2),
            "classification": round(100.0 * counts["classification_err"] / total_fp, 2),
            "background": round(100.0 * counts["background_fp"] / total_fp, 2),
        },
    }


def run_nms_sweep(
    gt_by_img: dict[int, list[dict[str, Any]]],
    raw_preds: list[dict[str, Any]],
    dense_ids: set[int],
    iou_thresholds: list[float] | None = None,
    conf_thresholds: list[float] | None = None,
    crowd_by_img: dict[int, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Apply exact per-image batched_nms across (iou_thresh, conf_thresh) grid on full & dense subsets."""
    iou_thresholds = iou_thresholds or [0.3, 0.45, 0.6, 0.75]
    conf_thresholds = conf_thresholds or [0.05, 0.25, 0.5, 0.7]

    by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for p in raw_preds:
        by_img[int(p["image_id"])].append(p)

    # Pre-convert per-image tensors once
    tensors_by_img: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for img_id, items in by_img.items():
        b_xywh = np.asarray([x["bbox"] for x in items], dtype=np.float32)
        b_xyxy = torch.from_numpy(_xywh_to_xyxy(b_xywh))
        scores = torch.tensor([float(x["score"]) for x in items], dtype=torch.float32)
        labels = torch.tensor([int(x["category_id"]) for x in items], dtype=torch.int64)
        tensors_by_img[img_id] = (b_xyxy, scores, labels)

    sweep_rows: list[dict[str, Any]] = []
    for iou_th in iou_thresholds:
        # Filter by NMS once per IoU threshold, then threshold by confidence
        nms_filtered: list[dict[str, Any]] = []
        for img_id, (b_xyxy, scores, labels) in tensors_by_img.items():
            keep = batched_nms(b_xyxy, scores, labels, iou_th).tolist()
            for k in keep:
                x1, y1, x2, y2 = b_xyxy[k].tolist()
                nms_filtered.append(
                    {
                        "image_id": img_id,
                        "category_id": int(labels[k].item()),
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(scores[k].item()),
                    }
                )
        for conf_th in conf_thresholds:
            full_stats = classify_detection_errors(
                gt_by_img, nms_filtered, conf_thresh=conf_th, img_subset=None, crowd_by_img=crowd_by_img
            )
            dense_stats = classify_detection_errors(
                gt_by_img, nms_filtered, conf_thresh=conf_th, img_subset=dense_ids, crowd_by_img=crowd_by_img
            )
            sweep_rows.append(
                {
                    "nms_iou": iou_th,
                    "conf_thresh": conf_th,
                    "full_precision": full_stats["precision"],
                    "full_recall": full_stats["recall"],
                    "full_f1": full_stats["f1"],
                    "full_duplicate_fp": full_stats["duplicate_fp"],
                    "full_missed_gt": full_stats["missed_gt"],
                    "dense_precision": dense_stats["precision"],
                    "dense_recall": dense_stats["recall"],
                    "dense_f1": dense_stats["f1"],
                    "dense_duplicate_fp": dense_stats["duplicate_fp"],
                    "dense_missed_gt": dense_stats["missed_gt"],
                    "dense_avg_preds": dense_stats["avg_preds_per_img"],
                }
            )
    return sweep_rows


def analyze_detr_queries(query_npz: Path, conf_thresh: float = 0.5) -> dict[str, Any]:
    """Summarize DETR's 100 Object Queries spatial response & confidence distribution."""
    z = np.load(query_npz)
    boxes = z["pred_boxes_cxcywh"]  # (N, 100, 4)
    scores = z["fg_scores"]  # (N, 100)
    labels = z["fg_labels"]  # (N, 100)
    n_imgs, n_queries = scores.shape

    hist_counts, hist_edges = np.histogram(scores.reshape(-1), bins=20, range=(0.0, 1.0))
    per_query: list[dict[str, Any]] = []
    for q in range(n_queries):
        q_scores = scores[:, q]
        active = q_scores >= conf_thresh
        n_active = int(active.sum())
        if n_active > 0:
            ab = boxes[active, q]
            al = labels[active, q]
            vals, cnts = np.unique(al, return_counts=True)
            dom_cls = int(vals[int(np.argmax(cnts))])
            per_query.append(
                {
                    "query_id": q,
                    "active_count": n_active,
                    "active_rate_pct": round(100.0 * n_active / max(1, n_imgs), 2),
                    "mean_score_active": round(float(q_scores[active].mean()), 4),
                    "mean_cx": round(float(ab[:, 0].mean()), 4),
                    "std_cx": round(float(ab[:, 0].std()), 4),
                    "mean_cy": round(float(ab[:, 1].mean()), 4),
                    "std_cy": round(float(ab[:, 1].std()), 4),
                    "mean_area": round(float((ab[:, 2] * ab[:, 3]).mean()), 4),
                    "dominant_class": VOC_CLASSES[dom_cls],
                    "dominant_class_share": round(float(cnts.max()) / float(n_active), 3),
                }
            )
        else:
            per_query.append(
                {
                    "query_id": q,
                    "active_count": 0,
                    "active_rate_pct": 0.0,
                    "mean_score_active": 0.0,
                    "mean_cx": round(float(boxes[:, q, 0].mean()), 4),
                    "std_cx": round(float(boxes[:, q, 0].std()), 4),
                    "mean_cy": round(float(boxes[:, q, 1].mean()), 4),
                    "std_cy": round(float(boxes[:, q, 1].std()), 4),
                    "mean_area": round(float((boxes[:, q, 2] * boxes[:, q, 3]).mean()), 4),
                    "dominant_class": "none",
                    "dominant_class_share": 0.0,
                }
            )

    active_per_img = (scores >= conf_thresh).sum(axis=1)
    return {
        "num_images": int(n_imgs),
        "num_queries": int(n_queries),
        "conf_thresh": conf_thresh,
        "query_stats_npz": rel_path_str(query_npz, PROJECT_ROOT),
        "avg_active_queries_per_img": round(float(active_per_img.mean()), 3),
        "score_histogram": {
            "bin_edges": [round(float(x), 3) for x in hist_edges],
            "counts": [int(c) for c in hist_counts],
        },
        "per_query_summary": per_query,
    }


def select_qualitative_scenes(
    img_map: dict[int, dict[str, Any]],
    gt_by_img: dict[int, list[dict[str, Any]]],
    model_preds: dict[str, list[dict[str, Any]]],
    out_npz: Path,
    conf_thresh: float = 0.35,
    per_scene: int = 3,
) -> dict[str, Any]:
    """Select 3 small-object, 3 same-class overlapping, and 3 cluttered-background images."""
    small_cands: list[tuple[int, int]] = []
    overlap_cands: list[tuple[float, int]] = []
    clutter_cands: list[tuple[int, int]] = []

    for img_id, anns in gt_by_img.items():
        if not anns:
            continue
        n_small = sum(1 for a in anns if float(a["area"]) < 32.0 * 32.0)
        if n_small >= 2:
            small_cands.append((n_small, img_id))

        by_cls: dict[int, list[list[float]]] = defaultdict(list)
        for a in anns:
            by_cls[int(a["category_id"])].append(a["bbox"])
        max_same_iou = 0.0
        for b_list in by_cls.values():
            if len(b_list) >= 2:
                b_xyxy = _xywh_to_xyxy(np.asarray(b_list, dtype=np.float32))
                iou = _box_iou_matrix(b_xyxy, b_xyxy)
                np.fill_diagonal(iou, 0.0)
                max_same_iou = max(max_same_iou, float(iou.max()))
        if max_same_iou >= 0.25:
            overlap_cands.append((max_same_iou, img_id))

        n_classes = len(by_cls)
        if len(anns) >= 6 and n_classes >= 3:
            clutter_cands.append((len(anns) * n_classes, img_id))

    used: set[int] = set()
    chosen: list[tuple[str, int]] = []

    for scene_name, cands in [
        ("small_objects", sorted(small_cands, reverse=True)),
        ("same_class_occlusion", sorted(overlap_cands, reverse=True)),
        ("cluttered_background", sorted(clutter_cands, reverse=True)),
    ]:
        picked = 0
        for _, img_id in cands:
            if img_id not in used:
                chosen.append((scene_name, img_id))
                used.add(img_id)
                picked += 1
                if picked >= per_scene:
                    break
        # Fallback for tiny smoke tests
        if picked == 0:
            for img_id in sorted(gt_by_img.keys()):
                if img_id not in used and gt_by_img[img_id]:
                    chosen.append((scene_name, img_id))
                    used.add(img_id)
                    break

    preds_indexed: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for m_name, plist in model_preds.items():
        d: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for p in plist:
            if float(p["score"]) >= conf_thresh and int(p["image_id"]) in used:
                d[int(p["image_id"])].append(p)
        preds_indexed[m_name] = d

    cases: list[dict[str, Any]] = []
    npz_imgs: dict[str, np.ndarray] = {}
    for slot, (scene, img_id) in enumerate(chosen):
        info = img_map[img_id]
        with Image.open(info["file_name"]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        npz_imgs[f"img_{slot}"] = rgb
        cases.append(
            {
                "slot": slot,
                "scene": scene,
                "image_id": img_id,
                "voc_id": info.get("voc_id", str(img_id)),
                "file_name": info["file_name"],
                "width": int(info["width"]),
                "height": int(info["height"]),
                "gt_boxes": [
                    {
                        "category_id": int(a["category_id"]),
                        "name": VOC_CLASSES[int(a["category_id"]) - 1],
                        "bbox": a["bbox"],
                    }
                    for a in gt_by_img[img_id]
                ],
                "predictions": {
                    m: [
                        {
                            "category_id": int(p["category_id"]),
                            "name": VOC_CLASSES[int(p["category_id"]) - 1],
                            "bbox": p["bbox"],
                            "score": round(float(p["score"]), 4),
                        }
                        for p in sorted(preds_indexed[m].get(img_id, []), key=lambda x: -float(x["score"]))[:30]
                    ]
                    for m in preds_indexed
                },
            }
        )

    ensure_dir(out_npz.parent)
    np.savez_compressed(out_npz, **npz_imgs)
    return {"conf_thresh": conf_thresh, "scene_cases_npz": rel_path_str(out_npz, PROJECT_ROOT), "cases": cases}


def run_error_and_mechanism_analysis(
    test_coco: str | Path = DEFAULT_TEST_COCO,
    pred_dir: str | Path = DEFAULT_PRED_DIR,
    query_npz: str | Path = DEFAULT_QUERY_NPZ,
    qual_npz: str | Path = DEFAULT_QUAL_NPZ,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    gt_data = load_json(test_coco)
    img_map, gt_by_img, crowd_by_img = _index_gt(gt_data)
    dense_ids = _find_dense_overlapping_images(gt_by_img)
    print(f"[Task3 Analysis] Loaded {len(img_map)} test images ({len(dense_ids)} dense/overlapping subset)")

    pred_root = Path(pred_dir)
    res_root = ensure_dir(results_dir)

    # 1. Four-type error taxonomy across all available models (properly ignoring VOC difficult/crowd boxes)
    model_preds: dict[str, list[dict[str, Any]]] = {}
    error_taxonomy: dict[str, Any] = {}
    for m in ["faster_rcnn", "yolov8s", "detr"]:
        p_file = pred_root / f"{m}_test_coco.json"
        if not p_file.is_file():
            continue
        preds = load_json(p_file)
        model_preds[m] = preds
        error_taxonomy[m] = {
            "conf_0p25": classify_detection_errors(gt_by_img, preds, conf_thresh=0.25, crowd_by_img=crowd_by_img),
            "conf_0p50": classify_detection_errors(gt_by_img, preds, conf_thresh=0.50, crowd_by_img=crowd_by_img),
            "dense_conf_0p25": classify_detection_errors(
                gt_by_img, preds, conf_thresh=0.25, img_subset=dense_ids, crowd_by_img=crowd_by_img
            ),
        }
        s25 = error_taxonomy[m]["conf_0p25"]
        print(
            f"  {m:12s} @0.25 | P={s25['precision']:5.2f}% R={s25['recall']:5.2f}% | "
            f"Loc={s25['localization_err']} Cls={s25['classification_err']} Bg={s25['background_fp']} "
            f"Dup={s25['duplicate_fp']} IgnDiff={s25['ignored_difficult']} Miss={s25['missed_gt']}"
        )
    save_json({"dense_subset_count": len(dense_ids), "models": error_taxonomy}, res_root / "error_analysis.json")

    # 2. NMS IoU x conf grid sweep for Faster R-CNN & YOLOv8s
    nms_out: dict[str, Any] = {"dense_subset_count": len(dense_ids), "models": {}}
    for m in ["faster_rcnn", "yolov8s"]:
        raw_file = pred_root / f"{m}_test_raw.json"
        if raw_file.is_file():
            print(f"[Task3 Analysis] Running NMS IoU x conf grid sweep for {m} ...")
            nms_out["models"][m] = run_nms_sweep(gt_by_img, load_json(raw_file), dense_ids, crowd_by_img=crowd_by_img)
    save_json(nms_out, res_root / "nms_sweep.json")

    # 3. DETR Object Queries spatial & confidence analysis
    q_path = Path(query_npz)
    if q_path.is_file():
        print("[Task3 Analysis] Analyzing DETR 100 Object Queries ...")
        detr_q = analyze_detr_queries(q_path, conf_thresh=0.5)
        save_json(detr_q, res_root / "detr_query_analysis.json")

    # 4. Qualitative scene comparison cases (small / occluded / cluttered)
    if model_preds:
        qual = select_qualitative_scenes(img_map, gt_by_img, model_preds, out_npz=Path(qual_npz))
        save_json(qual, res_root / "qualitative_cases.json")
        print(f"[Task3 Analysis] Exported {len(qual['cases'])} qualitative scene cases -> {qual_npz}")

    return error_taxonomy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Task 3 NMS sweep, DETR query analysis, and error taxonomy")
    p.add_argument("--test-coco", type=str, default=str(DEFAULT_TEST_COCO))
    p.add_argument("--pred-dir", type=str, default=str(DEFAULT_PRED_DIR))
    p.add_argument("--query-npz", type=str, default=str(DEFAULT_QUERY_NPZ))
    p.add_argument("--qual-npz", type=str, default=str(DEFAULT_QUAL_NPZ))
    p.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_error_and_mechanism_analysis(
        test_coco=a.test_coco,
        pred_dir=a.pred_dir,
        query_npz=a.query_npz,
        qual_npz=a.qual_npz,
        results_dir=a.results_dir,
    )
