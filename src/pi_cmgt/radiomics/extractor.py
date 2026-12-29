"""Trabecular/cortical bone ROI separation and IBSI-compliant 3D radiomics extraction."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    center_of_mass,
    distance_transform_edt,
    label as cc_label,
)

logger = logging.getLogger(__name__)


def erode_trabecular_core(
    vert_mask: np.ndarray,
    *,
    erosion_voxels: int = 3,
    min_voxels: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate intra-vertebral trabecular core from outer cortical shell."""
    mask = np.asarray(vert_mask, dtype=bool)
    if int(np.sum(mask)) == 0:
        return mask, np.zeros_like(mask, dtype=bool)

    trab = mask
    for iters in range(max(1, erosion_voxels), 0, -1):
        eroded = binary_erosion(mask, iterations=iters, border_value=0)
        if int(np.sum(eroded)) >= min_voxels:
            trab = eroded
            break
    else:
        eroded1 = binary_erosion(mask, iterations=1, border_value=0)
        trab = eroded1 if int(np.sum(eroded1)) > 0 else mask

    cortex = mask & (~trab)
    if int(np.sum(cortex)) == 0:
        cortex = mask
    return trab, cortex


def perturb_roi_mask(mask: np.ndarray, shift_voxels: tuple[int, int, int] = (1, 0, 0)) -> np.ndarray:
    """Apply a small spatial perturbation for ICC stability testing."""
    arr = np.asarray(mask, dtype=bool)
    shifted = np.roll(arr, shift=shift_voxels, axis=(0, 1, 2))
    # Slight dilation + shift to simulate realistic segmentation boundary variability
    perturbed = binary_dilation(shifted, iterations=1) & binary_dilation(arr, iterations=1)
    return perturbed if int(np.sum(perturbed)) > 10 else arr


_HAS_PYRADIOMICS: bool | None = None


def _mask_bbox(mask: np.ndarray, *, margin: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Compute tight 3D bounding box [lo, hi) with optional margin without full argwhere allocations."""
    z_any = np.flatnonzero(mask.any(axis=(1, 2)))
    y_any = np.flatnonzero(mask.any(axis=(0, 2)))
    x_any = np.flatnonzero(mask.any(axis=(0, 1)))
    lo = np.maximum(np.array([z_any[0], y_any[0], x_any[0]], dtype=np.int64) - margin, 0)
    hi = np.minimum(
        np.array([z_any[-1], y_any[-1], x_any[-1]], dtype=np.int64) + margin + 1,
        np.array(mask.shape, dtype=np.int64),
    )
    return lo, hi


def _quantize_roi_values(
    vals: np.ndarray,
    *,
    n_bins: int = 32,
) -> np.ndarray:
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    if vmax - vmin < 1e-8:
        return np.zeros(vals.shape, dtype=np.int32)
    scaled = (vals - vmin) / (vmax - vmin)
    q = np.clip(np.floor(scaled * (n_bins - 1e-6)).astype(np.int32), 0, n_bins - 1)
    return q


def _extract_numpy_ibsi_features(
    volume: np.ndarray,
    mask: np.ndarray,
    *,
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    n_bins: int = 32,
) -> dict[str, float]:
    """Pure-NumPy/SciPy IBSI-aligned 3D shape, first-order, and texture features."""
    m = np.asarray(mask, dtype=bool)
    v = np.asarray(volume, dtype=np.float64)
    n_vox = int(np.sum(m))
    if n_vox < 8:
        return {}

    coords = np.argwhere(m)
    z0, y0, x0 = np.maximum(coords.min(axis=0) - 1, 0)
    z1, y1, x1 = np.minimum(coords.max(axis=0) + 2, v.shape)
    sub_v = v[z0:z1, y0:y1, x0:x1]
    sub_m = m[z0:z1, y0:y1, x0:x1]

    vals = sub_v[sub_m]
    voxel_vol = float(spacing_mm[0] * spacing_mm[1] * spacing_mm[2])
    vol_mm3 = float(n_vox * voxel_vol)

    # Surface area via 6-neighbor boundary faces
    surf_faces = 0
    for axis in range(3):
        area_face = voxel_vol / float(spacing_mm[axis])
        pad_shape = list(sub_m.shape)
        pad_shape[axis] += 2
        padded = np.zeros(pad_shape, dtype=bool)
        slc = [slice(None)] * 3
        slc[axis] = slice(1, -1)
        padded[tuple(slc)] = sub_m
        diff = np.abs(np.diff(padded.astype(np.int8), axis=axis))
        surf_faces += float(np.sum(diff)) * area_face
    surface_area = max(float(surf_faces), 1e-6)
    svr = surface_area / max(vol_mm3, 1e-6)
    sphericity = float((np.pi ** (1.0 / 3.0)) * ((6.0 * vol_mm3) ** (2.0 / 3.0)) / surface_area)

    # Principal moments for shape elongation/flatness
    phys_coords = coords * np.array(spacing_mm, dtype=np.float64)
    centered = phys_coords - phys_coords.mean(axis=0, keepdims=True)
    cov = np.cov(centered, rowvar=False) if len(centered) > 3 else np.eye(3)
    eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-9))[::-1]
    major = float(4.0 * np.sqrt(eigvals[0]))
    minor = float(4.0 * np.sqrt(eigvals[1]))
    least = float(4.0 * np.sqrt(eigvals[2]))
    elongation = float(np.sqrt(eigvals[1] / eigvals[0]))
    flatness = float(np.sqrt(eigvals[2] / eigvals[0]))

    # First-order statistics
    mean_v = float(np.mean(vals))
    var_v = float(np.var(vals))
    std_v = max(float(np.sqrt(var_v)), 1e-12)
    diff_m = vals - mean_v
    skew = float(np.mean((diff_m / std_v) ** 3))
    kurt = float(np.mean((diff_m / std_v) ** 4))
    p10, med, p90 = [float(x) for x in np.percentile(vals, [10, 50, 90])]
    p25, p75 = [float(x) for x in np.percentile(vals, [25, 75])]
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    energy = float(np.sum(vals ** 2))
    rms = float(np.sqrt(np.mean(vals ** 2)))

    q_vals = _quantize_roi_values(vals, n_bins=n_bins)
    hist = np.bincount(q_vals, minlength=n_bins).astype(np.float64)
    probs = hist / max(float(hist.sum()), 1.0)
    nz = probs[probs > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))

    # Quantized 3D volume (-1 outside ROI)
    q_vol = np.full(sub_v.shape, -1, dtype=np.int32)
    q_vol[sub_m] = q_vals

    # 3D GLCM averaged across 3 principal orthogonal directions
    glcm = np.zeros((n_bins, n_bins), dtype=np.float64)
    for dz, dy, dx in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        src = q_vol[: sub_v.shape[0] - dz, : sub_v.shape[1] - dy, : sub_v.shape[2] - dx]
        dst = q_vol[dz:, dy:, dx:]
        valid = (src >= 0) & (dst >= 0)
        if np.any(valid):
            s_idx = src[valid]
            d_idx = dst[valid]
            np.add.at(glcm, (s_idx, d_idx), 1.0)
            np.add.at(glcm, (d_idx, s_idx), 1.0)

    glcm_sum = float(glcm.sum())
    if glcm_sum > 0:
        P = glcm / glcm_sum
        ii, jj = np.meshgrid(np.arange(n_bins), np.arange(n_bins), indexing="ij")
        diff_ij = ii - jj
        glcm_contrast = float(np.sum(P * (diff_ij ** 2)))
        glcm_dissim = float(np.sum(P * np.abs(diff_ij)))
        glcm_homog = float(np.sum(P / (1.0 + np.abs(diff_ij))))
        glcm_asm = float(np.sum(P ** 2))
        glcm_energy = float(np.sqrt(glcm_asm))
        mu_i = float(np.sum(ii * P))
        sig_i = max(float(np.sqrt(np.sum(((ii - mu_i) ** 2) * P))), 1e-12)
        glcm_corr = float(np.sum(((ii - mu_i) * (jj - mu_i) * P) / (sig_i ** 2)))
    else:
        glcm_contrast = glcm_dissim = glcm_homog = glcm_asm = glcm_energy = glcm_corr = 0.0

    # Vectorized 3D GLRLM along 3 principal axes (sentinel -1 separates rows so runs never merge)
    max_run = max(sub_v.shape)
    glrlm = np.zeros((n_bins, max_run), dtype=np.float64)
    for axis in (0, 1, 2):
        moved = np.moveaxis(q_vol, axis, -1)
        flat_lines = moved.reshape(-1, moved.shape[-1])
        fg_lines = flat_lines[np.any(flat_lines >= 0, axis=1)]
        if fg_lines.size == 0:
            continue
        sentinel = np.full((fg_lines.shape[0], 1), -1, dtype=np.int32)
        seq = np.concatenate([sentinel, fg_lines], axis=1).ravel()
        seq = np.append(seq, -1)
        changes = np.flatnonzero(seq[1:] != seq[:-1]) + 1
        bounds = np.empty(changes.size + 2, dtype=np.int64)
        bounds[0] = 0
        bounds[1:-1] = changes
        bounds[-1] = seq.size
        seg_vals = seq[bounds[:-1]]
        seg_lens = np.diff(bounds)
        valid_runs = seg_vals >= 0
        if np.any(valid_runs):
            np.add.at(glrlm, (seg_vals[valid_runs], seg_lens[valid_runs] - 1), 1.0)

    nr = float(glrlm.sum())
    if nr > 0:
        rl_idx = np.arange(1, max_run + 1, dtype=np.float64)[None, :]
        sre = float(np.sum(glrlm / (rl_idx ** 2)) / nr)
        lre = float(np.sum(glrlm * (rl_idx ** 2)) / nr)
        gln_rl = float(np.sum(glrlm.sum(axis=1) ** 2) / nr)
        rln = float(np.sum(glrlm.sum(axis=0) ** 2) / nr)
    else:
        sre = lre = gln_rl = rln = 0.0

    # 3D GLSZM (connected zones per present gray level)
    zone_sizes: list[tuple[int, int]] = []
    for g in np.unique(q_vals):
        g_int = int(g)
        g_mask = q_vol == g_int
        labeled, n_comp = cc_label(g_mask)
        if n_comp > 0:
            counts = np.bincount(labeled.ravel())[1:]
            for sz in counts:
                if sz > 0:
                    zone_sizes.append((g_int, int(sz)))
    nz_sz = float(len(zone_sizes))
    if nz_sz > 0:
        sz_arr = np.array([z[1] for z in zone_sizes], dtype=np.float64)
        g_arr = np.array([z[0] for z in zone_sizes], dtype=np.int32)
        sze = float(np.sum(1.0 / (sz_arr ** 2)) / nz_sz)
        lze = float(np.sum(sz_arr ** 2) / nz_sz)
        zone_pct = float(nz_sz / max(n_vox, 1))
        gl_counts = np.bincount(g_arr, minlength=n_bins).astype(np.float64)
        gln_sz = float(np.sum(gl_counts ** 2) / nz_sz)
    else:
        sze = lze = zone_pct = gln_sz = 0.0

    # 3D NGTDM (6-neighborhood mean difference)
    s_i = np.zeros(n_bins, dtype=np.float64)
    n_i = np.zeros(n_bins, dtype=np.float64)
    neighbor_sum = np.zeros(q_vol.shape, dtype=np.float64)
    neighbor_cnt = np.zeros(q_vol.shape, dtype=np.float64)
    for axis in (0, 1, 2):
        for shift in (-1, 1):
            shifted_q = np.roll(q_vol, shift=shift, axis=axis)
            valid_nb = shifted_q >= 0
            # Zero out wrap-around boundary
            slc = [slice(None)] * 3
            slc[axis] = 0 if shift == 1 else -1
            valid_nb[tuple(slc)] = False
            neighbor_sum[valid_nb] += shifted_q[valid_nb]
            neighbor_cnt[valid_nb] += 1.0

    valid_ng = (q_vol >= 0) & (neighbor_cnt > 0)
    if np.any(valid_ng):
        q_valid = q_vol[valid_ng]
        avg_nb = neighbor_sum[valid_ng] / neighbor_cnt[valid_ng]
        abs_diff = np.abs(q_valid.astype(np.float64) - avg_nb)
        np.add.at(s_i, q_valid, abs_diff)
        np.add.at(n_i, q_valid, 1.0)
        p_ng = n_i / max(float(n_i.sum()), 1.0)
        ng_coarseness = float(1.0 / (1e-6 + np.sum(p_ng * s_i)))
        nz_p = p_ng > 0
        n_g_eff = max(int(np.sum(nz_p)), 1)
        pi_grid, pj_grid = np.meshgrid(p_ng, p_ng, indexing="ij")
        ii_ng, jj_ng = np.meshgrid(np.arange(n_bins), np.arange(n_bins), indexing="ij")
        if n_g_eff > 1:
            ng_contrast = float(
                (np.sum(pi_grid * pj_grid * ((ii_ng - jj_ng) ** 2)) / (n_g_eff * (n_g_eff - 1)))
                * (np.sum(s_i) / max(float(n_i.sum()), 1.0))
            )
            denom = np.sum(np.abs(ii_ng * pi_grid - jj_ng * pj_grid)[np.outer(nz_p, nz_p)])
            ng_busyness = float(np.sum(p_ng * s_i) / max(float(denom), 1e-6))
        else:
            ng_contrast = ng_busyness = 0.0
    else:
        ng_coarseness = ng_contrast = ng_busyness = 0.0

    return {
        "shape_VoxelVolume": vol_mm3,
        "shape_SurfaceArea": surface_area,
        "shape_SurfaceVolumeRatio": svr,
        "shape_Sphericity": sphericity,
        "shape_MajorAxisLength": major,
        "shape_MinorAxisLength": minor,
        "shape_LeastAxisLength": least,
        "shape_Elongation": elongation,
        "shape_Flatness": flatness,
        "firstorder_Mean": mean_v,
        "firstorder_Variance": var_v,
        "firstorder_Skewness": skew,
        "firstorder_Kurtosis": kurt,
        "firstorder_Minimum": vmin,
        "firstorder_Maximum": vmax,
        "firstorder_Median": med,
        "firstorder_10Percentile": p10,
        "firstorder_90Percentile": p90,
        "firstorder_InterquartileRange": float(p75 - p25),
        "firstorder_Range": float(vmax - vmin),
        "firstorder_Energy": energy,
        "firstorder_Entropy": entropy,
        "firstorder_RootMeanSquared": rms,
        "glcm_Contrast": glcm_contrast,
        "glcm_Dissimilarity": glcm_dissim,
        "glcm_Homogeneity": glcm_homog,
        "glcm_ASM": glcm_asm,
        "glcm_Energy": glcm_energy,
        "glcm_Correlation": glcm_corr,
        "glrlm_ShortRunEmphasis": sre,
        "glrlm_LongRunEmphasis": lre,
        "glrlm_GrayLevelNonUniformity": gln_rl,
        "glrlm_RunLengthNonUniformity": rln,
        "glszm_SmallAreaEmphasis": sze,
        "glszm_LargeAreaEmphasis": lze,
        "glszm_ZonePercentage": zone_pct,
        "glszm_GrayLevelNonUniformity": gln_sz,
        "ngtdm_Coarseness": ng_coarseness,
        "ngtdm_Contrast": ng_contrast,
        "ngtdm_Busyness": ng_busyness,
    }


def _extract_pyradiomics_features(
    volume: np.ndarray,
    mask_arr: np.ndarray,
    *,
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    bin_width: float,
) -> dict[str, float] | None:
    """Use official PyRadiomics on in-memory arrays if installed; return None if unavailable."""
    global _HAS_PYRADIOMICS
    if _HAS_PYRADIOMICS is False:
        return None
    try:
        import SimpleITK as sitk  # type: ignore[import-not-found]
        from radiomics import featureextractor  # type: ignore[import-not-found]

        _HAS_PYRADIOMICS = True
    except ImportError:
        _HAS_PYRADIOMICS = False
        return None

    # nibabel loads NIfTI arrays as (X, Y, Z), whereas SimpleITK expects (Z, Y, X)
    img_sitk = sitk.GetImageFromArray(np.transpose(volume, (2, 1, 0)).astype(np.float32))
    img_sitk.SetSpacing(tuple(float(s) for s in spacing_mm))
    msk_sitk = sitk.GetImageFromArray(np.transpose(mask_arr, (2, 1, 0)).astype(np.uint8))
    msk_sitk.CopyInformation(img_sitk)

    extractor = featureextractor.RadiomicsFeatureExtractor(
        binWidth=bin_width,
        force2D=False,
        label=1,
    )
    extractor.disableAllFeatures()
    for fclass in ("shape", "firstorder", "glcm", "glrlm", "glszm", "ngtdm"):
        extractor.enableFeatureClassByName(fclass)

    result = extractor.execute(img_sitk, msk_sitk, label=1)
    feats: dict[str, float] = {}
    for k, val in result.items():
        if k.startswith("original_"):
            short_k = k.replace("original_", "", 1)
            try:
                feats[short_k] = float(val)
            except (TypeError, ValueError):
                continue
    return feats


def extract_roi_radiomics(
    volume: np.ndarray,
    mask: np.ndarray,
    *,
    image_nii: Path | None = None,
    affine: np.ndarray | None = None,
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    bin_width: float = 0.05,
    prefer_pyradiomics: bool = True,
) -> dict[str, float]:
    """Extract IBSI radiomics features for a 3D binary ROI mask."""
    if prefer_pyradiomics and (image_nii is not None or affine is not None):
        pyrad = _extract_pyradiomics_features(
            volume, mask, spacing_mm=spacing_mm, bin_width=bin_width
        )
        if pyrad:
            return pyrad
    return _extract_numpy_ibsi_features(volume, mask, spacing_mm=spacing_mm)


def extract_vertebra_instances(
    canonical_mask: np.ndarray,
    *,
    raw_mask: np.ndarray | None = None,
    sidecar_json: Path | None = None,
    dataset: str = "",
) -> list[dict[str, Any]]:
    """Extract ordered individual vertebral body instances + sacrum for radiomics & graph nodes."""
    canon = np.asarray(canonical_mask, dtype=np.int32)
    instances: list[dict[str, Any]] = []

    if dataset == "spider" and raw_mask is not None:
        raw = np.asarray(raw_mask, dtype=np.int32)
        vert_ids = sorted(int(v) for v in np.unique(raw) if 1 <= v < 100)
        for vid in vert_ids:
            m = raw == vid
            if int(np.sum(m)) >= 64:
                instances.append({"node_name": f"V_rel_{vid}", "mask": m})
    elif dataset == "spine_mets_ct_seg" and raw_mask is not None:
        raw = np.asarray(raw_mask, dtype=np.int32)
        segments: dict[str, str] = {}
        if sidecar_json is not None and Path(sidecar_json).exists():
            try:
                segments = {
                    str(k): str(v)
                    for k, v in json.loads(Path(sidecar_json).read_text(encoding="utf-8"))
                    .get("segments", {})
                    .items()
                }
            except Exception:
                segments = {}
        for sid in sorted(int(v) for v in np.unique(raw) if v > 0):
            lname = segments.get(str(sid), f"Seg_{sid}")
            if any(tok in lname.lower() for tok in ("canal", "cord", "sacrum", "sacral")):
                continue
            m = raw == sid
            if int(np.sum(m)) >= 64:
                instances.append({"node_name": lname.strip() or f"Seg_{sid}", "mask": m})
    else:
        # Split connected vertebral bodies along Z
        vert_bin = canon == 1
        labeled, n_comp = cc_label(vert_bin)
        for cid in range(1, n_comp + 1):
            m = labeled == cid
            if int(np.sum(m)) >= 128:
                cz = float(center_of_mass(m)[2])
                instances.append({"node_name": f"V_{cid}", "mask": m, "_z": cz})
        instances.sort(key=lambda item: float(item.get("_z", 0.0)))

    # Add sacrum (canonical label 3)
    sacrum_m = canon == 3
    if int(np.sum(sacrum_m)) >= 64:
        instances.append({"node_name": "Sacrum", "mask": sacrum_m})

    # Fallback: if no split components met min size, use whole canonical vertebral body
    if not instances and int(np.sum(canon == 1)) >= 32:
        instances.append({"node_name": "Vertebral_Merged", "mask": canon == 1})

    return instances


def extract_patient_radiomics(
    *,
    patient_id: str,
    dataset: str,
    modality: str,
    image_nii: Path,
    canonical_mask_nii: Path,
    base_mask_nii: Path | None = None,
    compute_perturbed: bool = False,
    prefer_pyradiomics: bool = True,
) -> list[dict[str, Any]]:
    """Extract trabecular + cortical radiomics and spatial metadata per vertebra for one scan."""
    img_obj = nib.load(str(image_nii))
    vol = np.asarray(img_obj.get_fdata(dtype=np.float32), dtype=np.float32)
    spacing = tuple(float(abs(v)) for v in img_obj.header.get_zooms()[:3])

    canon_arr = np.asarray(nib.load(str(canonical_mask_nii)).get_fdata(dtype=np.float32), dtype=np.int32)
    raw_arr = None
    sidecar = None
    if base_mask_nii is not None and Path(base_mask_nii).exists():
        raw_arr = np.asarray(nib.load(str(base_mask_nii)).get_fdata(dtype=np.float32), dtype=np.int32)
        sidecar = Path(base_mask_nii).with_suffix("").with_suffix(".json")

    fg_union = canon_arr > 0
    if raw_arr is not None:
        fg_union = fg_union | (raw_arr > 0)
    if not np.any(fg_union):
        return []

    # Tight global foreground crop (convex) avoids 512x512x500 EDT & connected-component overhead
    glo, ghi = _mask_bbox(fg_union, margin=4)
    ox, oy, oz = int(glo[0]), int(glo[1]), int(glo[2])
    slc_global = (slice(glo[0], ghi[0]), slice(glo[1], ghi[1]), slice(glo[2], ghi[2]))
    vol = vol[slc_global]
    canon_arr = canon_arr[slc_global]
    if raw_arr is not None:
        raw_arr = raw_arr[slc_global]

    canal_mask = canon_arr == 2
    canal_edt = (
        distance_transform_edt(~canal_mask, sampling=spacing)
        if np.any(canal_mask)
        else None
    )

    instances = extract_vertebra_instances(
        canon_arr, raw_mask=raw_arr, sidecar_json=sidecar, dataset=dataset
    )
    bin_width = 0.02 if modality.upper() == "CT" else 0.25

    rows: list[dict[str, Any]] = []
    for inst in instances:
        v_mask = inst["mask"]
        if not np.any(v_mask):
            continue
        node_name = inst["node_name"]

        # Tight per-vertebra crop (+3 voxels supports erosion/perturbation identically without full-volume ops)
        rlo, rhi = _mask_bbox(v_mask, margin=3)
        slc_roi = (slice(rlo[0], rhi[0]), slice(rlo[1], rhi[1]), slice(rlo[2], rhi[2]))
        sub_vol = vol[slc_roi]
        sub_mask = v_mask[slc_roi]
        sub_canal_edt = canal_edt[slc_roi] if canal_edt is not None else None

        cx_sub, cy_sub, cz_sub = [float(x) for x in center_of_mass(sub_mask)]
        cx = ox + int(rlo[0]) + cx_sub
        cy = oy + int(rlo[1]) + cy_sub
        cz = oz + int(rlo[2]) + cz_sub
        d_canal = (
            float(np.min(sub_canal_edt[sub_mask]))
            if sub_canal_edt is not None
            else float("nan")
        )

        trab_mask, cortex_mask = erode_trabecular_core(sub_mask, erosion_voxels=3)
        trab_feats = extract_roi_radiomics(
            sub_vol,
            trab_mask,
            image_nii=image_nii,
            affine=img_obj.affine,
            spacing_mm=spacing,
            bin_width=bin_width,
            prefer_pyradiomics=prefer_pyradiomics,
        )
        cort_feats = extract_roi_radiomics(
            sub_vol,
            cortex_mask,
            image_nii=image_nii,
            affine=img_obj.affine,
            spacing_mm=spacing,
            bin_width=bin_width,
            prefer_pyradiomics=prefer_pyradiomics,
        )

        row: dict[str, Any] = {
            "patient_id": patient_id,
            "dataset": dataset,
            "modality": modality,
            "node_name": node_name,
            "centroid_x_mm": round(cx * spacing[0], 2),
            "centroid_y_mm": round(cy * spacing[1], 2),
            "centroid_z_mm": round(cz * spacing[2], 2),
            "d_canal_min_mm": round(d_canal, 3) if not np.isnan(d_canal) else float("nan"),
            "is_perturbed": 0,
        }
        for fk, fv in trab_feats.items():
            row[f"trab_{fk}"] = fv
        for fk, fv in cort_feats.items():
            row[f"cort_{fk}"] = fv
        rows.append(row)

        if compute_perturbed:
            pert_trab = perturb_roi_mask(trab_mask)
            pert_cort = perturb_roi_mask(cortex_mask)
            p_trab_feats = extract_roi_radiomics(
                sub_vol,
                pert_trab,
                image_nii=image_nii,
                affine=img_obj.affine,
                spacing_mm=spacing,
                bin_width=bin_width,
                prefer_pyradiomics=prefer_pyradiomics,
            )
            p_cort_feats = extract_roi_radiomics(
                sub_vol,
                pert_cort,
                image_nii=image_nii,
                affine=img_obj.affine,
                spacing_mm=spacing,
                bin_width=bin_width,
                prefer_pyradiomics=prefer_pyradiomics,
            )
            p_row = {
                "patient_id": patient_id,
                "dataset": dataset,
                "modality": modality,
                "node_name": node_name,
                "centroid_x_mm": row["centroid_x_mm"],
                "centroid_y_mm": row["centroid_y_mm"],
                "centroid_z_mm": row["centroid_z_mm"],
                "d_canal_min_mm": row["d_canal_min_mm"],
                "is_perturbed": 1,
            }
            for fk, fv in p_trab_feats.items():
                p_row[f"trab_{fk}"] = fv
            for fk, fv in p_cort_feats.items():
                p_row[f"cort_{fk}"] = fv
            rows.append(p_row)

    return rows
