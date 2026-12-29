"""Volume resampling, RAS orientation, N4 bias correction, and format converters."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


_SITK_CONFIGURED = False


def _require_sitk() -> Any:
    global _SITK_CONFIGURED
    try:
        import SimpleITK as sitk  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "SimpleITK is required for 3D medical volume preprocessing. "
            "Install it via 'pip install SimpleITK'."
        ) from exc
    if not _SITK_CONFIGURED:
        # Prevent ITK from spawning 64 internal threads inside every worker process (OOM risk)
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        _SITK_CONFIGURED = True
    return sitk


def normalize_ct_window(
    volume: np.ndarray,
    window_center: float = 400.0,
    window_width: float = 1800.0,
) -> np.ndarray:
    """Apply CT bone windowing and linearly scale intensities to [0.0, 1.0]."""
    if window_width <= 0:
        raise ValueError(f"window_width must be positive, got {window_width}")
    low = window_center - (window_width / 2.0)
    high = window_center + (window_width / 2.0)
    arr = np.asarray(volume, dtype=np.float32)
    clipped = np.clip(arr, low, high)
    scaled = (clipped - low) / (high - low)
    return scaled.astype(np.float32, copy=False)


def normalize_mri_zscore(
    volume: np.ndarray,
    mask: np.ndarray | None = None,
    low_pct: float = 0.5,
    high_pct: float = 99.5,
) -> np.ndarray:
    """Clip percentile outliers and apply foreground Z-score normalization."""
    arr = np.asarray(volume, dtype=np.float32)
    if mask is not None:
        fg_mask = np.asarray(mask) > 0
    else:
        fg_mask = arr > 0

    if not np.any(fg_mask):
        fg_mask = np.ones_like(arr, dtype=bool)

    fg_vals = arr[fg_mask]
    p_low, p_high = np.percentile(fg_vals, [low_pct, high_pct])
    clipped = np.clip(arr, p_low, p_high)

    clipped_fg = clipped[fg_mask]
    mean = float(np.mean(clipped_fg))
    std = float(np.std(clipped_fg))
    if std < 1e-6:
        return np.zeros_like(clipped, dtype=np.float32)
    normed = (clipped - mean) / std
    return normed.astype(np.float32, copy=False)


def resample_sitk_image(
    image: Any,
    target_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    is_label: bool = False,
) -> Any:
    """Reorient a SimpleITK image to canonical RAS and resample to isotropic spacing."""
    sitk = _require_sitk()
    oriented = sitk.DICOMOrient(image, "RAS")

    orig_spacing = np.array(oriented.GetSpacing(), dtype=np.float64)
    orig_size = np.array(oriented.GetSize(), dtype=np.int64)
    tgt_spacing = np.array(target_spacing, dtype=np.float64)

    new_size = np.maximum(
        np.round(orig_size * (orig_spacing / tgt_spacing)).astype(np.int64),
        1,
    )

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(tuple(float(v) for v in tgt_spacing))
    resampler.SetSize([int(v) for v in new_size])
    resampler.SetOutputDirection(oriented.GetDirection())
    resampler.SetOutputOrigin(oriented.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    if is_label:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetOutputPixelType(sitk.sitkUInt16)
    else:
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetOutputPixelType(sitk.sitkFloat32)

    return resampler.Execute(oriented)


def apply_n4_bias_correction(
    image: Any,
    shrink_factor: int = 4,
    num_fitting_levels: int = 4,
    max_iterations: int = 50,
) -> Any:
    """Run N4ITK bias field correction on a 3D MRI SimpleITK image."""
    sitk = _require_sitk()
    img_f32 = sitk.Cast(image, sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(img_f32, 0, 1, 200)

    if shrink_factor > 1:
        shrink = [int(shrink_factor)] * img_f32.GetDimension()
        shrunk_img = sitk.Shrink(img_f32, shrink)
        shrunk_mask = sitk.Shrink(mask, shrink)
    else:
        shrunk_img = img_f32
        shrunk_mask = mask

    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([int(max_iterations)] * int(num_fitting_levels))
    corrector.Execute(shrunk_img, shrunk_mask)

    log_bias_field = corrector.GetLogBiasFieldAsImage(img_f32)
    corrected = img_f32 / sitk.Exp(log_bias_field)
    return sitk.Cast(corrected, sitk.sitkFloat32)


def _normalize_sitk_volume(
    image: Any,
    modality: str,
    ct_window: tuple[float, float] = (400.0, 1800.0),
) -> Any:
    sitk = _require_sitk()
    arr = sitk.GetArrayFromImage(image)
    mod = modality.upper()
    if mod == "CT":
        norm_arr = normalize_ct_window(arr, window_center=ct_window[0], window_width=ct_window[1])
    else:
        norm_arr = normalize_mri_zscore(arr)
    out = sitk.GetImageFromArray(norm_arr)
    out.CopyInformation(image)
    return out


def _write_sidecar(sidecar_path: Path, payload: dict[str, Any]) -> None:
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def convert_spider_case(
    image_mha: Path,
    mask_mha: Path | None,
    out_image_nii: Path,
    out_mask_nii: Path | None,
    *,
    target_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    apply_n4: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Standardize one SPIDER .mha MRI image (and optional mask) to RAS 1mm NIfTI."""
    sitk = _require_sitk()
    out_image_nii = Path(out_image_nii)
    out_image_nii.parent.mkdir(parents=True, exist_ok=True)

    if out_image_nii.exists() and not overwrite:
        if out_mask_nii is None or Path(out_mask_nii).exists():
            return {"status": "skipped", "image_nii": str(out_image_nii)}

    img = sitk.ReadImage(str(image_mha))
    orig_spacing = [round(float(v), 4) for v in img.GetSpacing()]
    orig_size = [int(v) for v in img.GetSize()]

    if apply_n4:
        img = apply_n4_bias_correction(img)
    img_iso = resample_sitk_image(img, target_spacing=target_spacing, is_label=False)
    img_norm = _normalize_sitk_volume(img_iso, modality="MR")
    sitk.WriteImage(img_norm, str(out_image_nii), useCompression=True)

    mask_written = None
    if mask_mha is not None and Path(mask_mha).exists() and out_mask_nii is not None:
        out_mask_nii = Path(out_mask_nii)
        out_mask_nii.parent.mkdir(parents=True, exist_ok=True)
        msk = sitk.ReadImage(str(mask_mha))
        msk_iso = resample_sitk_image(msk, target_spacing=target_spacing, is_label=True)
        sitk.WriteImage(msk_iso, str(out_mask_nii), useCompression=True)
        mask_written = str(out_mask_nii)

    meta = {
        "source_image": str(image_mha),
        "source_mask": str(mask_mha) if mask_mha else None,
        "original_spacing_mm": orig_spacing,
        "original_size": orig_size,
        "target_spacing_mm": list(target_spacing),
        "nifti_size": [int(v) for v in img_norm.GetSize()],
        "orientation": "RAS",
        "n4_applied": apply_n4,
    }
    _write_sidecar(out_image_nii.with_suffix("").with_suffix(".json"), meta)
    return {
        "status": "converted",
        "image_nii": str(out_image_nii),
        "mask_nii": mask_written,
        **meta,
    }


def convert_dicom_series_to_nifti(
    series_dir: Path,
    out_nii: Path,
    *,
    modality: str = "CT",
    target_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ct_window: tuple[float, float] = (400.0, 1800.0),
    apply_n4: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Read a 3D DICOM series directory, standardize to RAS 1mm, normalize, and save .nii.gz."""
    sitk = _require_sitk()
    series_dir = Path(series_dir)
    out_nii = Path(out_nii)
    out_nii.parent.mkdir(parents=True, exist_ok=True)

    if out_nii.exists() and not overwrite:
        return {"status": "skipped", "image_nii": str(out_nii)}

    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(str(series_dir))
    if not dicom_names:
        dicom_names = sorted(str(p) for p in series_dir.glob("*.dcm"))
    if not dicom_names:
        raise FileNotFoundError(f"No DICOM slices found in {series_dir}")

    reader.SetFileNames(dicom_names)
    img = reader.Execute()
    if img.GetDimension() == 4 and img.GetSize()[3] == 1:
        img = img[:, :, :, 0]
    if img.GetDimension() != 3:
        raise ValueError(
            f"Expected 3D volume for {series_dir}, got dimension {img.GetDimension()}"
        )

    orig_spacing = [round(float(v), 4) for v in img.GetSpacing()]
    orig_size = [int(v) for v in img.GetSize()]

    is_mr = modality.upper() == "MR"
    if is_mr and apply_n4:
        img = apply_n4_bias_correction(img)

    img_iso = resample_sitk_image(img, target_spacing=target_spacing, is_label=False)
    img_norm = _normalize_sitk_volume(img_iso, modality=modality, ct_window=ct_window)
    sitk.WriteImage(img_norm, str(out_nii), useCompression=True)

    meta = {
        "source_series_dir": str(series_dir),
        "modality": modality.upper(),
        "slice_count": len(dicom_names),
        "original_spacing_mm": orig_spacing,
        "original_size": orig_size,
        "target_spacing_mm": list(target_spacing),
        "nifti_size": [int(v) for v in img_norm.GetSize()],
        "orientation": "RAS",
        "n4_applied": bool(is_mr and apply_n4),
    }
    _write_sidecar(out_nii.with_suffix("").with_suffix(".json"), meta)
    return {"status": "converted", "image_nii": str(out_nii), **meta}


def _extract_dicom_seg_geometry(ds: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float | None]:
    """Extract (row_cos, col_cos, slice_norm, dx, dy, fallback_dz) from DICOM-SEG metadata."""
    sfg = getattr(ds, "SharedFunctionalGroupsSequence", [None])[0]
    pffg0 = ds.PerFrameFunctionalGroupsSequence[0]

    ori_seq = (getattr(sfg, "PlaneOrientationSequence", None) if sfg else None) or getattr(
        pffg0, "PlaneOrientationSequence", None
    )
    if not ori_seq:
        raise ValueError("DICOM-SEG missing ImageOrientationPatient metadata")
    iop = [float(v) for v in ori_seq[0].ImageOrientationPatient]
    row_cos = np.array(iop[0:3], dtype=np.float64)
    col_cos = np.array(iop[3:6], dtype=np.float64)
    row_cos /= max(float(np.linalg.norm(row_cos)), 1e-12)
    col_cos /= max(float(np.linalg.norm(col_cos)), 1e-12)
    slice_norm = np.cross(row_cos, col_cos)
    slice_norm /= max(float(np.linalg.norm(slice_norm)), 1e-12)

    pm_seq = (getattr(sfg, "PixelMeasuresSequence", None) if sfg else None) or getattr(
        pffg0, "PixelMeasuresSequence", None
    )
    if not pm_seq:
        raise ValueError("DICOM-SEG missing PixelMeasuresSequence metadata")
    pm = pm_seq[0]
    px = [float(v) for v in pm.PixelSpacing]
    dy, dx = px[0], px[1]  # DICOM PixelSpacing is [row_spacing (dY), col_spacing (dX)]

    fallback_dz = None
    for attr in ("SpacingBetweenSlices", "SliceThickness"):
        val = getattr(pm, attr, None)
        if val is not None and float(val) > 0:
            fallback_dz = float(val)
            break
    return row_cos, col_cos, slice_norm, dx, dy, fallback_dz


def convert_dicom_seg_to_nifti(
    seg_dcm_path: Path,
    ref_image_nii: Path,
    out_mask_nii: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert a DICOM-SEG file into a multi-label NIfTI mask physically aligned to ref_image_nii."""
    sitk = _require_sitk()
    try:
        import pydicom  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "pydicom is required to decode DICOM-SEG masks."
        ) from exc

    out_mask_nii = Path(out_mask_nii)
    if out_mask_nii.exists() and not overwrite:
        return {"status": "skipped", "mask_nii": str(out_mask_nii)}

    ds = pydicom.dcmread(str(seg_dcm_path))
    ref_img = sitk.ReadImage(str(ref_image_nii))

    label_map: dict[int, str] = {}
    lesion_seg_ids: set[int] = set()
    for desc in ds.SegmentSequence:
        seg_id = int(desc.SegmentNumber)
        seg_lbl = str(getattr(desc, "SegmentLabel", f"Seg_{seg_id}"))
        label_map[seg_id] = seg_lbl
        low_lbl = seg_lbl.lower()
        if "lesion" in low_lbl or "tumor" in low_lbl:
            lesion_seg_ids.add(seg_id)

    pix = np.asarray(ds.pixel_array)
    if pix.ndim == 2:
        pix = pix[None, ...]

    frames = getattr(ds, "PerFrameFunctionalGroupsSequence", [])
    if len(frames) != int(pix.shape[0]):
        raise ValueError(
            f"Frame count mismatch in {seg_dcm_path}: {len(frames)} metadata vs {pix.shape[0]} pixels"
        )

    row_cos, col_cos, slice_norm, dx, dy, fallback_dz = _extract_dicom_seg_geometry(ds)

    frame_meta: list[tuple[int, int, np.ndarray, float]] = []
    slice_map: dict[float, np.ndarray] = {}
    for f_idx, fg in enumerate(frames):
        seg_num = int(fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        ipp = np.array([float(v) for v in fg.PlanePositionSequence[0].ImagePositionPatient], dtype=np.float64)
        proj = float(np.dot(ipp, slice_norm))
        proj_key = round(proj, 3)
        if proj_key not in slice_map:
            slice_map[proj_key] = ipp
        frame_meta.append((f_idx, seg_num, ipp, proj))

    if not frame_meta:
        raise ValueError(f"No segments decoded from DICOM-SEG: {seg_dcm_path}")

    sorted_keys = sorted(slice_map.keys())
    proj_min = float(sorted_keys[0])
    ipp_0 = slice_map[sorted_keys[0]]

    if len(sorted_keys) > 1:
        diffs = np.diff(np.array(sorted_keys, dtype=np.float64))
        pos_diffs = diffs[diffs > 1e-3]
        if pos_diffs.size > 0:
            min_step = float(np.min(pos_diffs))
            unit_steps = pos_diffs[pos_diffs <= min_step * 1.25]
            inferred_dz = float(np.median(unit_steps))
            if fallback_dz is not None and abs(fallback_dz - inferred_dz) <= 0.15:
                dz = fallback_dz
            else:
                dz = inferred_dz
        else:
            dz = fallback_dz or 1.0
    else:
        dz = fallback_dz or 1.0

    n_z = max(1, int(round((float(sorted_keys[-1]) - proj_min) / dz)) + 1)
    _, rows_h, cols_w = pix.shape
    combined = np.zeros((n_z, rows_h, cols_w), dtype=np.uint16)

    # Write structural bone/canal/sacrum segments first, then lesions only on uncovered voxels
    for pass_lesions in (False, True):
        for f_idx, seg_num, _, proj in frame_meta:
            is_lesion = seg_num in lesion_seg_ids
            if is_lesion != pass_lesions:
                continue
            k = int(np.clip(round((proj - proj_min) / dz), 0, n_z - 1))
            m2d = pix[f_idx] > 0
            if not np.any(m2d):
                continue
            if pass_lesions:
                combined[k][m2d & (combined[k] == 0)] = np.uint16(seg_num)
            else:
                combined[k][m2d] = np.uint16(seg_num)

    del pix
    seg_sitk = sitk.GetImageFromArray(combined)
    seg_sitk.SetOrigin((float(ipp_0[0]), float(ipp_0[1]), float(ipp_0[2])))
    seg_sitk.SetSpacing((float(dx), float(dy), float(dz)))
    seg_sitk.SetDirection(
        (
            float(row_cos[0]),
            float(col_cos[0]),
            float(slice_norm[0]),
            float(row_cos[1]),
            float(col_cos[1]),
            float(slice_norm[1]),
            float(row_cos[2]),
            float(col_cos[2]),
            float(slice_norm[2]),
        )
    )

    seg_resampled = sitk.Resample(
        seg_sitk,
        ref_img,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt16,
    )

    out_mask_nii.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(seg_resampled, str(out_mask_nii), useCompression=True)
    _write_sidecar(
        out_mask_nii.with_suffix("").with_suffix(".json"),
        {"source_seg": str(seg_dcm_path), "segments": label_map},
    )
    return {
        "status": "converted",
        "mask_nii": str(out_mask_nii),
        "segment_count": len(label_map),
        "native_spacing": [round(dx, 4), round(dy, 4), round(dz, 4)],
        "native_slices": n_z,
    }


def convert_rtstruct_to_nifti(
    rtstruct_dcm_path: Path,
    ref_image_nii: Path,
    out_mask_nii: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Rasterize DICOM RTSTRUCT ROI contours onto ref_image_nii physical coordinates."""
    sitk = _require_sitk()
    try:
        import pydicom  # type: ignore[import-not-found]
        from matplotlib.path import Path as MplPath  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "pydicom and matplotlib are required to rasterize RTSTRUCT contours."
        ) from exc

    out_mask_nii = Path(out_mask_nii)
    if out_mask_nii.exists() and not overwrite:
        return {"status": "skipped", "mask_nii": str(out_mask_nii)}

    ds = pydicom.dcmread(str(rtstruct_dcm_path))
    ref_img = sitk.ReadImage(str(ref_image_nii))
    ref_size = ref_img.GetSize()  # (X, Y, Z)
    mask_arr = np.zeros((ref_size[2], ref_size[1], ref_size[0]), dtype=np.uint16)

    roi_names: dict[int, str] = {}
    if hasattr(ds, "StructureSetROISequence"):
        for roi in ds.StructureSetROISequence:
            roi_names[int(roi.ROINumber)] = str(roi.ROIName)

    if hasattr(ds, "ROIContourSequence"):
        for idx, contour_item in enumerate(ds.ROIContourSequence, start=1):
            roi_num = int(getattr(contour_item, "ReferencedROINumber", idx))
            if not hasattr(contour_item, "ContourSequence"):
                continue
            for contour in contour_item.ContourSequence:
                raw = np.asarray(contour.ContourData, dtype=np.float64).reshape(-1, 3)
                if len(raw) < 3:
                    continue
                indices = np.array(
                    [ref_img.TransformPhysicalPointToContinuousIndex(pt.tolist()) for pt in raw]
                )
                z_idx = int(np.round(np.mean(indices[:, 2])))
                if z_idx < 0 or z_idx >= ref_size[2]:
                    continue
                x_min = max(0, int(np.floor(np.min(indices[:, 0]))))
                x_max = min(ref_size[0] - 1, int(np.ceil(np.max(indices[:, 0]))))
                y_min = max(0, int(np.floor(np.min(indices[:, 1]))))
                y_max = min(ref_size[1] - 1, int(np.ceil(np.max(indices[:, 1]))))
                if x_max < x_min or y_max < y_min:
                    continue

                gx, gy = np.meshgrid(
                    np.arange(x_min, x_max + 1), np.arange(y_min, y_max + 1)
                )
                bbox_pts = np.column_stack([gx.ravel(), gy.ravel()])
                poly = MplPath(indices[:, :2])
                inside = poly.contains_points(bbox_pts).reshape(
                    y_max - y_min + 1, x_max - x_min + 1
                )
                mask_arr[z_idx, y_min : y_max + 1, x_min : x_max + 1][inside] = np.uint16(roi_num)

    mask_sitk = sitk.GetImageFromArray(mask_arr)
    mask_sitk.CopyInformation(ref_img)
    out_mask_nii.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(mask_sitk, str(out_mask_nii), useCompression=True)
    _write_sidecar(
        out_mask_nii.with_suffix("").with_suffix(".json"),
        {"source_rtstruct": str(rtstruct_dcm_path), "rois": roi_names},
    )
    return {
        "status": "converted",
        "mask_nii": str(out_mask_nii),
        "roi_count": len(roi_names),
    }
