"""3D segmentation validation metrics: DSC, Normalized Surface Dice (NSD), and HD95."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from .label_harmonization import CANONICAL_LABELS


def _extract_surface(mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return mask
    eroded = binary_erosion(mask, border_value=0)
    return mask ^ eroded


def compute_binary_surface_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    *,
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    tolerance_mm: float = 2.0,
) -> dict[str, float]:
    """Compute DSC, NSD (@ tolerance_mm), and HD95 (mm) for one binary class."""
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)

    pred_sum = int(np.sum(pred))
    gt_sum = int(np.sum(gt))
    if pred_sum == 0 and gt_sum == 0:
        return {"dsc": float("nan"), "nsd": float("nan"), "hd95_mm": float("nan")}
    if pred_sum == 0 or gt_sum == 0:
        return {"dsc": 0.0, "nsd": 0.0, "hd95_mm": float("nan")}

    inter = int(np.sum(pred & gt))
    dsc = float(2.0 * inter / (pred_sum + gt_sum))

    # Tight union bounding box is convex, so Euclidean surface distances are identical
    union_coords = np.argwhere(pred | gt)
    lo = np.maximum(union_coords.min(axis=0) - 1, 0)
    hi = np.minimum(union_coords.max(axis=0) + 2, pred.shape)
    sub_pred = pred[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    sub_gt = gt[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]

    pred_surf = _extract_surface(sub_pred)
    gt_surf = _extract_surface(sub_gt)

    # Distance from each foreground voxel to the opposite surface
    dt_gt = distance_transform_edt(~gt_surf, sampling=spacing_mm)
    dt_pred = distance_transform_edt(~pred_surf, sampling=spacing_mm)

    dists_pred_to_gt = dt_gt[pred_surf]
    dists_gt_to_pred = dt_pred[gt_surf]

    all_dists = np.concatenate([dists_pred_to_gt, dists_gt_to_pred])
    nsd = float(np.mean(all_dists <= tolerance_mm)) if all_dists.size > 0 else 0.0
    hd95 = float(np.percentile(all_dists, 95)) if all_dists.size > 0 else float("nan")

    return {"dsc": dsc, "nsd": nsd, "hd95_mm": hd95}


def compute_segmentation_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    *,
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    class_ids: tuple[int, ...] = (1, 2, 3),
    tolerance_mm: float = 2.0,
) -> dict[str, Any]:
    """Compute per-class and macro-mean DSC, NSD, and HD95 across canonical classes."""
    pred = np.asarray(pred_mask, dtype=np.int32)
    gt = np.asarray(gt_mask, dtype=np.int32)

    per_class: dict[str, dict[str, float]] = {}
    dsc_vals: list[float] = []
    nsd_vals: list[float] = []
    hd95_vals: list[float] = []

    for cid in class_ids:
        cname = CANONICAL_LABELS.get(cid, f"class_{cid}")
        m = compute_binary_surface_metrics(
            pred == cid,
            gt == cid,
            spacing_mm=spacing_mm,
            tolerance_mm=tolerance_mm,
        )
        per_class[cname] = m
        if not np.isnan(m["dsc"]):
            dsc_vals.append(m["dsc"])
        if not np.isnan(m["nsd"]):
            nsd_vals.append(m["nsd"])
        if not np.isnan(m["hd95_mm"]):
            hd95_vals.append(m["hd95_mm"])

    mean_metrics = {
        "dsc": float(np.mean(dsc_vals)) if dsc_vals else float("nan"),
        "nsd": float(np.mean(nsd_vals)) if nsd_vals else float("nan"),
        "hd95_mm": float(np.mean(hd95_vals)) if hd95_vals else float("nan"),
    }
    return {"per_class": per_class, "mean": mean_metrics}
