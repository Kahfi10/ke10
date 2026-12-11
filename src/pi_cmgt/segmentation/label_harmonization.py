"""Canonical 4-class spine label harmonization across SPIDER, Spine-Mets-CT-SEG, and TotalSegmentator.

Canonical classes:
  0 = Background
  1 = Vertebral Body (lumbar/thoracic bodies)
  2 = Spinal Canal / Cord
  3 = Sacrum / S1
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

CANONICAL_LABELS: dict[int, str] = {
    0: "background",
    1: "vertebral_body",
    2: "spinal_canal",
    3: "sacrum",
}


def harmonize_spider_mask(mask_arr: np.ndarray) -> np.ndarray:
    """Map SPIDER bottom-up labels (1..99 vertebrae, 100 canal, 201+ IVD) to canonical classes."""
    arr = np.asarray(mask_arr, dtype=np.int32)
    out = np.zeros_like(arr, dtype=np.uint8)
    out[(arr >= 1) & (arr < 100)] = 1
    out[arr == 100] = 2
    return out


def harmonize_spine_mets_seg_mask(
    mask_arr: np.ndarray,
    sidecar_json: Path | None = None,
) -> np.ndarray:
    """Map Spine-Mets-CT-SEG DICOM-SEG segments using sidecar JSON segment names."""
    arr = np.asarray(mask_arr, dtype=np.int32)
    out = np.zeros_like(arr, dtype=np.uint8)

    segments: dict[str, str] = {}
    if sidecar_json is not None and Path(sidecar_json).exists():
        try:
            payload = json.loads(Path(sidecar_json).read_text(encoding="utf-8"))
            raw_segs = payload.get("segments", {})
            if isinstance(raw_segs, dict):
                segments = {str(k): str(v) for k, v in raw_segs.items()}
        except Exception:
            segments = {}

    unique_ids = [int(v) for v in np.unique(arr) if v > 0]
    for seg_id in unique_ids:
        label_name = segments.get(str(seg_id), "").lower()
        if any(tok in label_name for tok in ("sacrum", "sacral", "s1")):
            out[arr == seg_id] = 3
        elif any(tok in label_name for tok in ("canal", "cord", "thecal", "dura")):
            out[arr == seg_id] = 2
        elif "lesion" in label_name or "tumor" in label_name:
            # Lesions reside within bone; avoid overwriting existing vertebral label unless bg
            mask = (arr == seg_id) & (out == 0)
            out[mask] = 1
        else:
            # Default DICOM-SEG segments in Spine-Mets-CT-SEG are individual vertebrae (C1..L5)
            out[arr == seg_id] = 1

    return out


def merge_sacrum_and_canal(
    base_mask: np.ndarray,
    totalseg_mask: np.ndarray,
    *,
    sacrum_label_in_ts: int = 3,
    canal_label_in_ts: int = 2,
    vertebra_label_in_ts: int = 1,
    fill_vertebra_if_missing: bool = False,
) -> np.ndarray:
    """Merge TotalSegmentator sacrum/canal predictions into base_mask on background voxels only."""
    merged = np.asarray(base_mask, dtype=np.uint8).copy()
    ts = np.asarray(totalseg_mask, dtype=np.int32)

    if fill_vertebra_if_missing and vertebra_label_in_ts > 0:
        vert_mask = (ts == vertebra_label_in_ts) & (merged == 0)
        merged[vert_mask] = 1

    if canal_label_in_ts > 0:
        has_canal = bool(np.any(merged == 2))
        if not has_canal:
            canal_mask = (ts == canal_label_in_ts) & (merged == 0)
            merged[canal_mask] = 2

    if sacrum_label_in_ts > 0:
        has_sacrum = bool(np.any(merged == 3))
        if not has_sacrum:
            sac_mask = (ts == sacrum_label_in_ts) & (merged == 0)
            merged[sac_mask] = 3

    return merged


def extract_totalseg_canonical(
    seg_dir_or_file: Path,
    task: str,
) -> np.ndarray:
    """Convert TotalSegmentator output (directory of masks or multilabel file) to canonical 0..3."""
    import nibabel as nib  # type: ignore[import-not-found]

    path = Path(seg_dir_or_file)
    if path.is_file():
        arr = np.asarray(nib.load(str(path)).get_fdata(), dtype=np.int32)
        out = np.zeros_like(arr, dtype=np.uint8)
        if task == "total_mr":
            # TotalSegmentator total_mr class map: 18=sacrum, 19=vertebrae, 21=spinal_cord
            out[arr == 19] = 1
            out[arr == 21] = 2
            out[arr == 18] = 3
        else:
            # Generic multilabel fallback when ROI files aren't split
            out[arr > 0] = 1
        return out

    # Directory containing <roi_name>.nii.gz files
    out_arr: np.ndarray | None = None
    for nii_file in sorted(path.glob("*.nii.gz")):
        roi = nii_file.name[: -len(".nii.gz")].lower()
        data = np.asarray(nib.load(str(nii_file)).get_fdata()) > 0.5
        if out_arr is None:
            out_arr = np.zeros(data.shape, dtype=np.uint8)
        if "sacrum" in roi:
            out_arr[data] = 3
        elif roi in {"spinal_cord", "spinal_canal"}:
            out_arr[data & (out_arr == 0)] = 2
        elif roi.startswith("vertebra"):
            out_arr[data & (out_arr == 0)] = 1

    if out_arr is None:
        raise FileNotFoundError(f"No TotalSegmentator NIfTI outputs found in {path}")
    return out_arr
