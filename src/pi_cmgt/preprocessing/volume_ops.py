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


def convert_dicom_seg_to_nifti(
    seg_dcm_path: Path,
    ref_image_nii: Path,
    out_mask_nii: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert a DICOM-SEG file into a multi-label NIfTI mask aligned to ref_image_nii."""
    sitk = _require_sitk()
    try:
        import highdicom as hd  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "highdicom is required to decode DICOM-SEG masks."
        ) from exc

    out_mask_nii = Path(out_mask_nii)
    if out_mask_nii.exists() and not overwrite:
        return {"status": "skipped", "mask_nii": str(out_mask_nii)}

    seg = hd.seg.segread(str(seg_dcm_path))
    ref_img = sitk.ReadImage(str(ref_image_nii))

    # Build combined integer label volume in physical space via segment descriptions
    label_map: dict[int, str] = {}
    segment_numbers = [int(s.SegmentNumber) for s in seg.SegmentSequence]
    for desc in seg.SegmentSequence:
        label_map[int(desc.SegmentNumber)] = str(desc.SegmentLabel)

    frame_uids = seg.get_source_image_uids() if hasattr(seg, "get_source_image_uids") else []
    source_uids = [u[2] for u in frame_uids] if frame_uids else []

    # Decode one segment at a time to avoid allocating a multi-GB 4D array for 25+ vertebrae
    combined: np.ndarray | None = None
    for seg_num in segment_numbers:
        seg_slice = seg.get_pixels_by_source_instance(
            source_sop_instance_uids=source_uids,
            segment_numbers=[seg_num],
            ignore_spatial_locations=True,
        )
        mask_3d = seg_slice[..., 0] > 0
        if combined is None:
            combined = np.zeros(mask_3d.shape, dtype=np.uint16)
        combined[mask_3d] = np.uint16(seg_num)
        del seg_slice, mask_3d

    if combined is None:
        raise ValueError(f"No segments decoded from DICOM-SEG: {seg_dcm_path}")

    seg_sitk = sitk.GetImageFromArray(combined)
    # Resample onto the standardized reference grid using nearest-neighbor
    seg_sitk.SetSpacing(ref_img.GetSpacing())
    seg_sitk.SetOrigin(ref_img.GetOrigin())
    seg_sitk.SetDirection(ref_img.GetDirection())
    if seg_sitk.GetSize() != ref_img.GetSize():
        seg_sitk = sitk.Resample(
            seg_sitk,
            ref_img,
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt16,
        )

    out_mask_nii.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(seg_sitk, str(out_mask_nii), useCompression=True)
    _write_sidecar(
        out_mask_nii.with_suffix("").with_suffix(".json"),
        {"source_seg": str(seg_dcm_path), "segments": label_map},
    )
    return {
        "status": "converted",
        "mask_nii": str(out_mask_nii),
        "segment_count": len(segment_numbers),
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
