"""GPU-accelerated TotalSegmentator runner for sacrum, canal, and multi-cohort mask completion."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm

from .label_harmonization import (
    extract_totalseg_canonical,
    harmonize_spider_mask,
    harmonize_spine_mets_seg_mask,
    merge_sacrum_and_canal,
)

logger = logging.getLogger(__name__)


def configure_totalseg_cache() -> Path:
    """Persist TotalSegmentator weights under /persist/.totalsegmentator when available."""
    persist = Path("/persist")
    cache_dir = (persist / ".totalsegmentator") if persist.exists() else (Path.home() / ".totalsegmentator")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TOTALSEG_HOME_DIR", str(cache_dir))
    return cache_dir


def dewindow_ct_to_hu(
    norm_arr: np.ndarray,
    window_center: float = 400.0,
    window_width: float = 1800.0,
) -> np.ndarray:
    """Invert linear CT bone window [0, 1] scaling back to approximate Hounsfield Units."""
    low = window_center - (window_width / 2.0)
    return (np.asarray(norm_arr, dtype=np.float32) * float(window_width) + float(low)).astype(
        np.float32, copy=False
    )


def select_representative_volumes(
    clean_manifest_df: pd.DataFrame,
    *,
    max_per_patient_tcga: int = 1,
    include_all_spine_mets: bool = True,
) -> pd.DataFrame:
    """Select representative 3D anatomical series per patient/timepoint for TotalSegmentator.

    Avoids running redundant TotalSegmentator inference on hundreds of DCE/DWI phases
    while ensuring complete coverage across all 350 patients.
    """
    if clean_manifest_df.empty:
        return clean_manifest_df.copy()

    df = clean_manifest_df.copy()
    if "file_bytes" not in df.columns:
        df["file_bytes"] = df["image_nii_path"].map(
            lambda p: Path(str(p)).stat().st_size if Path(str(p)).exists() else 0
        )

    selected_frames: list[pd.DataFrame] = []

    # 1. Spine-Mets-CT-SEG (55 patients, 1 CT each)
    sm = df[df["dataset"] == "spine_mets_ct_seg"]
    if not sm.empty:
        selected_frames.append(sm if include_all_spine_mets else sm.drop_duplicates("patient_id"))

    # 2. SPIDER (218 patients): prefer T2 series and largest volume per patient
    sp = df[df["dataset"] == "spider"].copy()
    if not sp.empty:
        sp["is_t2"] = sp["series_uid"].astype(str).str.lower().str.contains("t2")
        sp = (
            sp.sort_values(["patient_id", "is_t2", "file_bytes"], ascending=[True, False, False])
            .drop_duplicates(subset=["patient_id"], keep="first")
            .drop(columns=["is_t2"])
        )
        selected_frames.append(sp)

    # 3. CC-Tumor-Heterogeneity (23 patients): 1 largest MR per longitudinal timepoint
    cc = df[(df["dataset"] == "cc_tumor_heterogeneity") & (df["modality"].str.upper() == "MR")].copy()
    if not cc.empty:
        if "timepoint_index" not in cc.columns:
            cc["timepoint_index"] = 0
        cc = (
            cc.sort_values(
                ["patient_id", "timepoint_index", "file_bytes"],
                ascending=[True, True, False],
            )
            .drop_duplicates(subset=["patient_id", "timepoint_index"], keep="first")
        )
        selected_frames.append(cc)

    # 4. TCGA-CESC (54 patients): top-K largest anatomical MRIs per patient
    tcga = df[(df["dataset"] == "tcga_cesc") & (df["modality"].str.upper() == "MR")].copy()
    if not tcga.empty:
        tcga = (
            tcga.sort_values(["patient_id", "file_bytes"], ascending=[True, False])
            .groupby("patient_id", as_index=False)
            .head(max_per_patient_tcga)
        )
        selected_frames.append(tcga)

    if not selected_frames:
        return df.iloc[0:0].copy()

    return pd.concat(selected_frames, ignore_index=True)


def _run_totalseg_api(
    input_nii: Path,
    output_dir: Path,
    *,
    task: str,
    roi_subset: list[str],
    fast: bool,
    device: str = "gpu",
) -> None:
    import inspect
    from totalsegmentator.python_api import totalsegmentator  # type: ignore[import-not-found]

    sig = inspect.signature(totalsegmentator)
    kwargs: dict[str, Any] = {
        "task": task,
        "roi_subset": roi_subset,
        "fast": fast,
        "device": device,
        "quiet": True,
    }
    if "nr_thr_resamp" in sig.parameters:
        kwargs["nr_thr_resamp"] = 2
    if "nr_thr_saving" in sig.parameters:
        kwargs["nr_thr_saving"] = 2

    totalsegmentator(str(input_nii), str(output_dir), **kwargs)


def run_totalsegmentator_completion(
    data_root: Path,
    config: dict[str, Any],
    *,
    clean_manifest_csv: Path | None = None,
    fast: bool = False,
    device: str = "gpu",
    limit: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Complete sacrum/canal/vertebrae canonical masks across representative patient scans."""
    data_root = Path(data_root)
    prep_root = data_root / "preprocessed"
    manifest_path = clean_manifest_csv or (prep_root / "preprocessed_manifest_clean.csv")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Clean manifest not found: {manifest_path}")

    configure_totalseg_cache()

    df = pd.read_csv(manifest_path)
    rep_df = select_representative_volumes(df)
    if limit is not None and limit > 0:
        rep_df = rep_df.head(limit).copy()

    ct_win_raw = config.get("preprocessing", {}).get("ct_bone_window", [400, 1800])
    win_center, win_width = float(ct_win_raw[0]), float(ct_win_raw[1])

    harm_dir = prep_root / "harmonized_masks"
    harm_dir.mkdir(parents=True, exist_ok=True)

    completed = 0
    skipped = 0
    failed = 0
    records: list[dict[str, Any]] = []

    for _, row in tqdm(
        rep_df.iterrows(),
        total=len(rep_df),
        desc="Phase2 TotalSegmentator",
        unit="vol",
    ):
        ds = str(row["dataset"])
        pid = str(row["patient_id"])
        suid = str(row["series_uid"])
        mod = str(row["modality"]).upper()
        img_path = Path(str(row["image_nii_path"]))
        base_mask_str = str(row.get("mask_nii_path", "") or "").strip()
        out_mask_path = harm_dir / ds / f"{pid}__{suid}__canonical_mask.nii.gz"
        out_mask_path.parent.mkdir(parents=True, exist_ok=True)

        if out_mask_path.exists() and not overwrite:
            skipped += 1
            records.append(
                {
                    "patient_id": pid,
                    "dataset": ds,
                    "modality": mod,
                    "series_uid": suid,
                    "image_nii_path": str(img_path),
                    "base_mask_path": base_mask_str,
                    "canonical_mask_path": str(out_mask_path),
                    "status": "skipped",
                }
            )
            continue

        try:
            img_nii = nib.load(str(img_path))
            img_arr = np.asarray(img_nii.get_fdata(), dtype=np.float32)

            if base_mask_str and Path(base_mask_str).exists():
                raw_mask_arr = np.asarray(nib.load(base_mask_str).get_fdata())
                if ds == "spider":
                    base_canon = harmonize_spider_mask(raw_mask_arr)
                elif ds == "spine_mets_ct_seg":
                    sidecar = Path(base_mask_str).with_suffix("").with_suffix(".json")
                    base_canon = harmonize_spine_mets_seg_mask(raw_mask_arr, sidecar)
                else:
                    base_canon = np.zeros(img_arr.shape, dtype=np.uint8)
            else:
                base_canon = np.zeros(img_arr.shape, dtype=np.uint8)

            if base_canon.shape != img_arr.shape:
                logger.warning(
                    "Base mask shape %s differs from image %s for %s; using empty base",
                    base_canon.shape,
                    img_arr.shape,
                    pid,
                )
                base_canon = np.zeros(img_arr.shape, dtype=np.uint8)

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                ts_input = img_path
                if mod == "CT":
                    hu_arr = dewindow_ct_to_hu(img_arr, window_center=win_center, window_width=win_width)
                    ts_input = tmp_path / "ct_hu_tmp.nii.gz"
                    nib.save(nib.Nifti1Image(hu_arr, img_nii.affine), str(ts_input))
                    task = "total"
                    rois = ["sacrum", "spinal_cord"]
                    fill_vert = False
                else:
                    task = "total_mr"
                    rois = ["sacrum", "vertebrae", "spinal_cord"]
                    fill_vert = ds in {"cc_tumor_heterogeneity", "tcga_cesc"}

                ts_out_dir = tmp_path / "ts_out"
                ts_out_dir.mkdir(parents=True, exist_ok=True)
                _run_totalseg_api(
                    ts_input,
                    ts_out_dir,
                    task=task,
                    roi_subset=rois,
                    fast=fast,
                    device=device,
                )
                try:
                    ts_canon = extract_totalseg_canonical(ts_out_dir, task=task)
                except FileNotFoundError:
                    ts_canon = np.zeros_like(base_canon)

            merged = merge_sacrum_and_canal(
                base_canon,
                ts_canon,
                fill_vertebra_if_missing=fill_vert,
            )
            nib.save(nib.Nifti1Image(merged.astype(np.uint8), img_nii.affine), str(out_mask_path))
            completed += 1
            records.append(
                {
                    "patient_id": pid,
                    "dataset": ds,
                    "modality": mod,
                    "series_uid": suid,
                    "image_nii_path": str(img_path),
                    "base_mask_path": base_mask_str,
                    "canonical_mask_path": str(out_mask_path),
                    "status": "completed",
                }
            )
        except Exception as exc:
            failed += 1
            logger.warning("TotalSegmentator failed for %s (%s): %s", pid, suid, exc)
            records.append(
                {
                    "patient_id": pid,
                    "dataset": ds,
                    "modality": mod,
                    "series_uid": suid,
                    "image_nii_path": str(img_path),
                    "base_mask_path": base_mask_str,
                    "canonical_mask_path": "",
                    "status": f"failed: {exc}",
                }
            )
        finally:
            if device == "gpu":
                try:
                    import torch  # type: ignore[import-not-found]

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass

    out_manifest = prep_root / "harmonized_segmentation_manifest.csv"
    pd.DataFrame(records).to_csv(out_manifest, index=False)
    return {
        "total_representative": len(rep_df),
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
        "harmonized_manifest_csv": str(out_manifest),
    }


def repair_spine_mets_masks(data_root: Path) -> dict[str, Any]:
    """Re-align Spine-Mets-CT-SEG DICOM-SEG masks via true physical LPS->RAS geometry.

    Preserves existing TotalSegmentator canal (2) and sacrum (3) labels in
    harmonized_masks/ while replacing the misaligned vertebral body mask (1) and
    clearing only Spine-Mets .npz crop caches so SPIDER / TotalSegmentator stay intact.
    """
    import json
    from pi_cmgt.preprocessing.volume_ops import convert_dicom_seg_to_nifti

    data_root = Path(data_root)
    prep_root = data_root / "preprocessed"
    clean_csv = prep_root / "preprocessed_manifest_clean.csv"
    if not clean_csv.exists():
        raise FileNotFoundError(f"Clean manifest not found: {clean_csv}")

    man_df = pd.read_csv(clean_csv)
    sm_df = man_df[man_df["dataset"] == "spine_mets_ct_seg"].copy()
    if sm_df.empty:
        return {"repaired": 0, "skipped": 0, "old_mean_ct": None, "new_mean_ct": None}

    harm_dir = prep_root / "harmonized_masks" / "spine_mets_ct_seg"
    crop_cache_dir = prep_root / "seg_crop_cache"

    repaired = 0
    old_means: list[float] = []
    new_means: list[float] = []

    for _, row in tqdm(sm_df.iterrows(), total=len(sm_df), desc="Repairing Spine-Mets SEG", unit="vol"):
        pid = str(row["patient_id"])
        suid = str(row["series_uid"])
        img_nii = Path(str(row["image_nii_path"]))
        base_mask_str = str(row.get("mask_nii_path", "") or "").strip()
        if not base_mask_str:
            continue
        base_mask_nii = Path(base_mask_str)
        sidecar = base_mask_nii.with_suffix("").with_suffix(".json")
        seg_dcm_path = ""
        if sidecar.exists():
            try:
                seg_dcm_path = str(json.loads(sidecar.read_text(encoding="utf-8")).get("source_seg", ""))
            except Exception:
                seg_dcm_path = ""
        if not seg_dcm_path or not Path(seg_dcm_path).exists():
            raw_pid = pid.replace("SPINE_METS_CT_SEG_", "", 1)
            candidates = sorted((data_root / "raw" / "spine_mets_ct_seg").glob(f"{raw_pid}/**/SEG*/*.dcm"))
            if not candidates:
                candidates = sorted((data_root / "raw" / "spine_mets_ct_seg").glob(f"{raw_pid}/**/*.dcm"))
                candidates = [c for c in candidates if "SEG" in str(c).upper()]
            if candidates:
                seg_dcm_path = str(candidates[0])
        if not seg_dcm_path or not Path(seg_dcm_path).exists():
            logger.warning("Missing source DICOM-SEG for %s; skipping repair", pid)
            continue

        img_obj = nib.load(str(img_nii))
        img_arr = np.asarray(img_obj.get_fdata(dtype=np.float32), dtype=np.float32)

        if base_mask_nii.exists():
            old_arr = np.asarray(nib.load(str(base_mask_nii)).get_fdata(dtype=np.float32)) > 0
            if np.any(old_arr):
                old_means.append(float(np.mean(img_arr[old_arr])))

        convert_dicom_seg_to_nifti(
            seg_dcm_path=Path(seg_dcm_path),
            ref_image_nii=img_nii,
            out_mask_nii=base_mask_nii,
            overwrite=True,
        )

        new_raw_arr = np.asarray(nib.load(str(base_mask_nii)).get_fdata(dtype=np.float32), dtype=np.int32)
        new_base_canon = harmonize_spine_mets_seg_mask(new_raw_arr, sidecar)
        vert_mask = new_base_canon == 1
        if np.any(vert_mask):
            new_means.append(float(np.mean(img_arr[vert_mask])))

        harm_mask_nii = harm_dir / f"{pid}__{suid}__canonical_mask.nii.gz"
        if harm_mask_nii.exists():
            old_harm = np.asarray(nib.load(str(harm_mask_nii)).get_fdata(dtype=np.float32), dtype=np.int32)
            ts_existing = np.zeros_like(old_harm, dtype=np.uint8)
            ts_existing[old_harm == 2] = 2
            ts_existing[old_harm == 3] = 3
            merged = merge_sacrum_and_canal(
                new_base_canon,
                ts_existing,
                fill_vertebra_if_missing=False,
            )
            nib.save(nib.Nifti1Image(merged.astype(np.uint8), img_obj.affine), str(harm_mask_nii))

        npz_path = crop_cache_dir / f"{pid}__{suid}.npz"
        if npz_path.exists():
            npz_path.unlink()
        repaired += 1

    old_mean = round(float(np.mean(old_means)), 4) if old_means else None
    new_mean = round(float(np.mean(new_means)), 4) if new_means else None
    logger.info(
        "Spine-Mets alignment repaired (%d vols) | mean CT intensity in bone mask: %s -> %s",
        repaired,
        old_mean,
        new_mean,
    )
    return {
        "repaired": repaired,
        "old_mean_ct": old_mean,
        "new_mean_ct": new_mean,
    }
