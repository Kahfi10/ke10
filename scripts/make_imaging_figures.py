"""Generate publication-grade 600 DPI medical imaging figures directly from ComputeHub volumes.

Produces three horizontal single-row figures (zero overlapping/stacked panels) under
<data_root>/outputs/imaging_figures/ (and optionally mirrors into repo docs/figures/):
  - Figure 8 (figure8_imaging_seg_domain_gap): Holdout MRI (SPIDER_118) vs. Holdout/CV
    metastatic spine CT (SPINE_METS_CT_SEG_14636, SPINE_METS_CT_SEG_14293) mid-sagittal
    slices with TotalSegmentator reference vs. 2-Ch SwinUNETR out-of-sample contours.
  - Figure 9 (figure9_imaging_openkbp_dose): OpenKBP representative test case (pt_339)
    comparing clinical IMRT RTDOSE, calibrated Virtual Dose-Field, and signed residual +
    3%/3mm Gamma failure regions.
  - Figure 10 (figure10_imaging_spine_eqd2_and_xai): Spine-Mets CT case (14445) showing
    simulated 25-fraction EQD2 (alpha/beta=3.0 Gy) overlay alongside per-vertebra PI-CMGT
    normalized attention (N_i * a_v) mapped directly onto segmented vertebra centroids.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import zipfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, center_of_mass, distance_transform_edt

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for p_str in (str(REPO_ROOT), str(SRC_DIR)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from pi_cmgt.config import default_computehub_data_root
from pi_cmgt.dosiomics.openkbp_calibrator import (
    _load_official_openkbp_loader,
    _read_voxel_dimensions,
    load_openkbp_sparse_array,
)
from pi_cmgt.dosiomics.virtual_dose import (
    build_anatomical_target_proxy,
    compute_eqd2_map,
    compute_virtual_dose_field,
    evaluate_dose_from_distances,
)
from pi_cmgt.radiomics.extractor import extract_vertebra_instances
from pi_cmgt.segmentation.backbone_trainer import (
    _predict_crop_volume,
    build_segmentation_model,
    crop_to_spine_roi,
)

logger = logging.getLogger(__name__)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
        "font.size": 10.0,
        "axes.titlesize": 10.8,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "figure.facecolor": "white",
        "axes.facecolor": "black",
        "savefig.dpi": 600,
    }
)

# Palette matches manuscript figures (colorblind-aware high-contrast on dark CT/MRI backgrounds)
CYAN = "#38bdf8"
GOLD = "#facc15"
CORAL = "#f87171"
LIME = "#4ade80"
NAVY = "#1d3557"


def _save_fig(fig: plt.Figure, out_dir: Path, name: str, mirror_dir: Path | None = None) -> list[Path]:
    saved: list[Path] = []
    for target_dir in [out_dir] + ([mirror_dir] if mirror_dir is not None else []):
        target_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "svg"):
            dest = target_dir / f"{name}.{ext}"
            fig.savefig(dest, dpi=600 if ext == "png" else None, bbox_inches="tight", pad_inches=0.16, facecolor="white")
            saved.append(dest)
    plt.close(fig)
    return saved


def _draw_card(
    fig: plt.Figure,
    x0: float,
    y0: float,
    w: float,
    h: float,
    *,
    fc: str = "#f8fafc",
    ec: str = "#64748b",
    lw: float = 1.35,
    zorder: int = -10,
) -> FancyBboxPatch:
    """Draw a rounded card border in normalized figure coordinates."""
    patch = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        transform=fig.transFigure,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    fig.add_artist(patch)
    return patch


def _style_image_axes(ax: plt.Axes, ec: str = "#475569") -> None:
    """Keep crisp closed border around CT/MRI panel images."""
    for side in ("top", "bottom", "left", "right"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(ec)
        ax.spines[side].set_linewidth(1.0)
    ax.set_xticks([])
    ax.set_yticks([])


def _window_for_display(arr_2d: np.ndarray, *, is_ct: bool) -> tuple[np.ndarray, float, float]:
    """Return contrast-balanced 2D intensity array and (vmin, vmax)."""
    a = np.asarray(arr_2d, dtype=np.float32)
    if is_ct:
        # Preprocessed CT volumes are already normalized [0.0, 1.0] around W=1800, L=400.
        # Support un-normalized raw HU gracefully if values fall outside [-5, 5].
        if float(np.max(a)) > 5.0 or float(np.min(a)) < -5.0:
            vmin, vmax = -350.0, 950.0
        else:
            vmin, vmax = 0.05, 0.78
        return a, vmin, vmax
    nz = a[np.abs(a) > 1e-6]
    if nz.size >= 32:
        lo, hi = np.percentile(nz, [1.5, 99.0])
        if hi <= lo:
            lo, hi = float(np.min(a)), float(np.max(a)) + 1e-4
        return a, float(lo), float(hi)
    return a, float(np.min(a)), float(np.max(a)) + 1e-4


def _pick_sagittal_x(gt_mask: np.ndarray, pred_mask: np.ndarray | None = None) -> int:
    """Choose the mid-sagittal slice maximizing simultaneous vertebra, canal, and sacrum presence."""
    fg = (gt_mask > 0) | ((pred_mask > 0) if pred_mask is not None else False)
    canal = gt_mask == 2
    sac = gt_mask == 3
    if np.any(canal):
        cx = int(round(float(center_of_mass(canal)[0])))
        x_lo, x_hi = max(0, cx - 5), min(gt_mask.shape[0], cx + 6)
    elif np.any(fg):
        xs = np.flatnonzero(fg.any(axis=(1, 2)))
        cx = int(0.5 * (xs[0] + xs[-1]))
        x_lo, x_hi = max(0, cx - 8), min(gt_mask.shape[0], cx + 9)
    else:
        return gt_mask.shape[0] // 2

    best_x = cx
    best_score = -1.0
    for x in range(x_lo, x_hi):
        sl_gt = gt_mask[x]
        score = (
            1.0 * float(np.sum(sl_gt == 1))
            + 3.0 * float(np.sum(sl_gt == 2))
            + 2.5 * float(np.sum(sl_gt == 3))
        )
        if score > best_score:
            best_score = score
            best_x = x
    return best_x


def _tight_sagittal_crop(
    img_arr: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray | None,
    x_idx: int,
    margin: int = 14,
    min_width_ratio: float = 0.44,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return balanced RAS sagittal slices [Z, Y] plus cropped indices for consistent framing."""
    img_2d = img_arr[x_idx, :, :].T
    gt_2d = gt_mask[x_idx, :, :].T
    pr_2d = pred_mask[x_idx, :, :].T if pred_mask is not None else np.zeros_like(gt_2d)
    union_2d = (gt_2d > 0) | (pr_2d > 0)
    if not np.any(union_2d):
        return img_2d, gt_2d, pr_2d, np.array([0, img_2d.shape[0], 0, img_2d.shape[1]])

    rows = np.flatnonzero(union_2d.any(axis=1))
    cols = np.flatnonzero(union_2d.any(axis=0))
    r0 = max(0, int(rows[0]) - margin)
    r1 = min(img_2d.shape[0], int(rows[-1]) + margin + 1)
    c0 = max(0, int(cols[0]) - margin)
    c1 = min(img_2d.shape[1], int(cols[-1]) + margin + 1)

    # Expand narrow spine crops horizontally so whole-spine CTs keep balanced anatomical context
    h = r1 - r0
    w = c1 - c0
    target_w = int(round(min_width_ratio * h))
    if w < target_w:
        mid_c = (c0 + c1) // 2
        c0 = max(0, mid_c - target_w // 2)
        c1 = min(img_2d.shape[1], c0 + target_w)
        c0 = max(0, c1 - target_w)

    img_c = img_2d[r0:r1, c0:c1]
    gt_c = gt_2d[r0:r1, c0:c1]
    pr_c = pr_2d[r0:r1, c0:c1]

    # Symmetric black pad only if scan edge prevented reaching min_width_ratio
    deficit = target_w - img_c.shape[1]
    pad_l = 0
    if deficit > 0:
        pad_l = deficit // 2
        pad_r = deficit - pad_l
        img_c = np.pad(img_c, ((0, 0), (pad_l, pad_r)), mode="constant", constant_values=float(np.min(img_c)))
        gt_c = np.pad(gt_c, ((0, 0), (pad_l, pad_r)), mode="constant", constant_values=0)
        pr_c = np.pad(pr_c, ((0, 0), (pad_l, pad_r)), mode="constant", constant_values=0)

    return img_c, gt_c, pr_c, np.array([r0, r1, c0, pad_l])


def _draw_contours(
    ax: plt.Axes,
    mask_2d: np.ndarray,
    *,
    linestyle: str,
    linewidth: float,
    alpha: float = 0.95,
) -> None:
    for cid, col in ((1, CYAN), (2, GOLD), (3, CORAL)):
        bin_m = (mask_2d == cid).astype(np.float32)
        if np.any(bin_m > 0.5):
            ax.contour(bin_m, levels=[0.5], colors=[col], linestyles=[linestyle], linewidths=linewidth, alpha=alpha)


def _load_seg_model_for_fold(data_root: Path, fold_id: int, device: str) -> tuple[Any, tuple[int, int, int]]:
    import torch

    ckpt_dir = data_root / "checkpoints" / "segmentation"
    ckpt = ckpt_dir / f"seg_swinunetr_fold_{fold_id}_best.pt"
    if not ckpt.exists():
        alt = sorted(ckpt_dir.glob("seg_swinunetr_fold_*_best.pt"))
        if not alt:
            raise FileNotFoundError(f"No SwinUNETR checkpoints found under {ckpt_dir}")
        ckpt = alt[0]

    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    for ps in ((96, 96, 96), (64, 64, 64)):
        try:
            model = build_segmentation_model(
                arch="swinunetr", in_channels=2, out_channels=4, patch_size=ps
            )
            model.load_state_dict(state, strict=True)
            model = model.to(device).eval()
            return model, ps
        except Exception:
            continue
    model = build_segmentation_model(arch="swinunetr", in_channels=2, out_channels=4, patch_size=(96, 96, 96))
    model.load_state_dict(state, strict=False)
    return model.to(device).eval(), (96, 96, 96)


def _load_crop_for_patient(data_root: Path, patient_id: str) -> tuple[np.ndarray, np.ndarray, str] | None:
    crop_dir = data_root / "preprocessed" / "seg_crop_cache"
    matches = sorted(crop_dir.glob(f"{patient_id}__*.npz"))
    if matches and matches[0].exists():
        with np.load(matches[0]) as d:
            return d["image"].astype(np.float32), d["label"].astype(np.int32), matches[0].name

    harm_csv = data_root / "preprocessed" / "harmonized_segmentation_manifest.csv"
    if harm_csv.exists():
        df = pd.read_csv(harm_csv)
        sub = df[df["patient_id"] == patient_id]
        if not sub.empty:
            row = sub.iloc[0]
            img_arr = np.asarray(nib.load(str(row["image_nii_path"])).get_fdata(), dtype=np.float32)
            lbl_arr = np.asarray(nib.load(str(row["canonical_mask_path"])).get_fdata(), dtype=np.uint8)
            c_img, c_lbl = crop_to_spine_roi(img_arr, lbl_arr, min_size=(96, 96, 96))
            return c_img, c_lbl.astype(np.int32), Path(str(row["image_nii_path"])).name
    return None


def _select_seg_panels(data_root: Path) -> list[dict[str, Any]]:
    """Select Holdout MRI, Holdout CT, and CV-Val CT outlier case deterministically from Phase 2 CSV."""
    seg_csv = data_root / "outputs" / "phase2" / "segmentation_metrics_per_fold.csv"
    preferred = [
        ("SPIDER_118", "holdout_test", 3, "Holdout MRI: SPIDER_118"),
        ("SPINE_METS_CT_SEG_14636", "holdout_test", 3, "Holdout CT: Spine-Mets 14636"),
        ("SPINE_METS_CT_SEG_14293", "cv_val", 2, "CV-Val CT: Spine-Mets 14293"),
    ]
    if not seg_csv.exists():
        return [
            {"patient_id": pid, "eval_split": sp, "model_fold": fd, "title": ttl, "metrics": None}
            for pid, sp, fd, ttl in preferred
        ]

    seg = pd.read_csv(seg_csv)
    panels: list[dict[str, Any]] = []
    # Panel 1: Holdout MRI
    sub_mri = seg[(seg["dataset"] == "spider") & (seg["eval_split"] == "holdout_test")]
    m1 = sub_mri[sub_mri["patient_id"] == "SPIDER_118"]
    if m1.empty and not sub_mri.empty:
        m1 = sub_mri.sort_values("mean_dsc", ascending=False).head(1)
    if not m1.empty:
        r = m1.iloc[0]
        panels.append(
            {
                "patient_id": str(r["patient_id"]),
                "eval_split": str(r["eval_split"]),
                "model_fold": 3,
                "title": f"(a) Holdout MRI ({r['patient_id']})",
                "metrics": r.to_dict(),
                "is_ct": False,
            }
        )

    # Panel 2: Holdout CT with sacral/FOV asymmetry
    sub_ct_ho = seg[(seg["dataset"] == "spine_mets_ct_seg") & (seg["eval_split"] == "holdout_test")]
    m2 = sub_ct_ho[sub_ct_ho["patient_id"] == "SPINE_METS_CT_SEG_14636"]
    if m2.empty and not sub_ct_ho.empty:
        m2 = sub_ct_ho.sort_values("sacrum_hd95_mm", ascending=False).head(1)
    if not m2.empty:
        r = m2.iloc[0]
        pid_short = str(r["patient_id"]).replace("SPINE_METS_CT_SEG_", "SM-")
        panels.append(
            {
                "patient_id": str(r["patient_id"]),
                "eval_split": str(r["eval_split"]),
                "model_fold": 3,
                "title": f"(b) Holdout CT ({pid_short})",
                "metrics": r.to_dict(),
                "is_ct": True,
            }
        )

    # Panel 3: CV-Val CT demonstrating good Vertebral DSC yet >100 mm HD95 truncation/tail
    sub_ct_cv = seg[(seg["dataset"] == "spine_mets_ct_seg") & (seg["eval_split"] == "cv_val")]
    m3 = sub_ct_cv[sub_ct_cv["patient_id"] == "SPINE_METS_CT_SEG_14293"]
    if m3.empty and not sub_ct_cv.empty:
        cand = sub_ct_cv[sub_ct_cv["vertebra_dsc"] > 0.75]
        m3 = (cand if not cand.empty else sub_ct_cv).sort_values("vertebra_hd95_mm", ascending=False).head(1)
    if not m3.empty:
        r = m3.iloc[0]
        pid_short = str(r["patient_id"]).replace("SPINE_METS_CT_SEG_", "SM-")
        m_fold = int(r["fold"]) if int(r["fold"]) >= 0 else 2
        panels.append(
            {
                "patient_id": str(r["patient_id"]),
                "eval_split": str(r["eval_split"]),
                "model_fold": m_fold,
                "title": f"(c) CV-Val CT ({pid_short}, Fold {m_fold})",
                "metrics": r.to_dict(),
                "is_ct": True,
            }
        )
    return panels


def build_figure8_segmentation_domain_gap(
    data_root: Path,
    out_dir: Path,
    *,
    device: str = "cpu",
    mirror_dir: Path | None = None,
) -> list[Path]:
    """Render Figure 8: Framed 1x3 sagittal MRI vs. partial-FOV metastatic CT segmentation cards."""
    import torch

    panels = _select_seg_panels(data_root)
    if not panels:
        raise RuntimeError("No panels available to construct Figure 8")

    model_cache: dict[int, tuple[Any, tuple[int, int, int]]] = {}
    use_amp = device == "cuda"

    n_p = len(panels)
    fig = plt.figure(figsize=(15.6, 6.8), facecolor="white")
    fig.suptitle(
        "Cross-Modality 3D Spine Segmentation Domain Shift: Sagittal MRI vs. Partial-FOV Metastatic CT",
        fontsize=12.8,
        weight="bold",
        color="#111827",
        y=0.96,
    )

    gap = 0.024
    margin_lr = 0.022
    w_card = (1.0 - 2 * margin_lr - gap * (n_p - 1)) / max(1, n_p)
    y_card, h_card = 0.135, 0.755

    for idx, spec in enumerate(panels):
        x_card = margin_lr + idx * (w_card + gap)
        _draw_card(fig, x_card, y_card, w_card, h_card)

        pid = spec["patient_id"]
        met = spec.get("metrics") or {}
        if met:
            v_dsc = float(met.get("vertebra_dsc", float("nan")))
            v_hd = float(met.get("vertebra_hd95_mm", float("nan")))
            s_dsc = float(met.get("sacrum_dsc", float("nan")))
            s_hd = float(met.get("sacrum_hd95_mm", float("nan")))
            c_dsc = float(met.get("canal_dsc", float("nan")))
            subtitle = (
                f"{spec['title']}\n"
                f"Vert {v_dsc:.3f} (HD95 {v_hd:.1f} mm) | Canal {c_dsc:.3f}\n"
                f"Sacrum S1 {s_dsc:.3f} (HD95 {s_hd:.1f} mm)"
            )
        else:
            subtitle = spec["title"]
        fig.text(
            x_card + 0.5 * w_card,
            y_card + h_card - 0.018,
            subtitle,
            ha="center",
            va="top",
            fontsize=8.9,
            weight="bold",
            color="#111827",
            linespacing=1.28,
        )

        ax = fig.add_axes([x_card + 0.014, y_card + 0.018, w_card - 0.028, h_card - 0.140])
        _style_image_axes(ax)

        loaded = _load_crop_for_patient(data_root, pid)
        if loaded is None:
            ax.text(0.5, 0.5, f"Missing volume\n{pid}", ha="center", va="center", color="white", transform=ax.transAxes)
            continue
        img_arr, gt_arr, _ = loaded

        fold_id = int(spec["model_fold"])
        if fold_id not in model_cache:
            model_cache[fold_id] = _load_seg_model_for_fold(data_root, fold_id, device=device)
        model, patch_size = model_cache[fold_id]

        pred_arr = _predict_crop_volume(
            model,
            img_arr,
            is_ct=bool(spec["is_ct"]),
            device=device,
            patch_size=patch_size,
            use_amp=use_amp,
            overlap=0.5,
            blend_mode="gaussian",
            apply_cleanup=True,
        )

        x_idx = _pick_sagittal_x(gt_arr, pred_arr)
        img_2d, gt_2d, pr_2d, _ = _tight_sagittal_crop(
            img_arr, gt_arr, pred_arr, x_idx, margin=14, min_width_ratio=0.45
        )
        disp, vmin, vmax = _window_for_display(img_2d, is_ct=bool(spec["is_ct"]))

        ax.imshow(disp, cmap="gray", origin="lower", aspect="equal", vmin=vmin, vmax=vmax, interpolation="bilinear")
        _draw_contours(ax, gt_2d, linestyle="-", linewidth=1.45, alpha=0.92)
        _draw_contours(ax, pr_2d, linestyle="--", linewidth=1.45, alpha=0.95)

    del model_cache
    if device == "cuda":
        torch.cuda.empty_cache()

    _draw_card(fig, margin_lr, 0.025, 1.0 - 2 * margin_lr, 0.075, fc="white", ec="#cbd5e1", lw=1.0)
    legend_handles = [
        Line2D([0], [0], color="#1f2937", ls="-", lw=1.8, label="Reference Mask (TotalSeg / DICOM-SEG)"),
        Line2D([0], [0], color="#1f2937", ls="--", lw=1.8, label="2-Ch 3D SwinUNETR Prediction (Out-of-Sample)"),
        Line2D([0], [0], color=CYAN, lw=2.4, label="Vertebral Body"),
        Line2D([0], [0], color=GOLD, lw=2.4, label="Spinal Canal"),
        Line2D([0], [0], color=CORAL, lw=2.4, label="Sacrum (S1)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="center",
        ncol=5,
        frameon=False,
        fontsize=8.9,
        bbox_to_anchor=(0.5, 0.0625),
    )

    return _save_fig(fig, out_dir, "figure8_imaging_seg_domain_gap", mirror_dir=mirror_dir)


def _compute_gamma_mask(
    ref_dose: np.ndarray,
    eval_dose: np.ndarray,
    mask: np.ndarray,
    *,
    spacing_mm: tuple[float, float, float],
    dose_pct: float = 3.0,
    dta_mm: float = 3.0,
    dose_threshold_pct: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute binary ROI and per-voxel Gamma pass mask (<= 1.0) on one OpenKBP scan."""
    ref = np.asarray(ref_dose, dtype=np.float32)
    ev = np.asarray(eval_dose, dtype=np.float32)
    max_ref = float(np.max(ref[mask])) if np.any(mask) else float(np.max(ref))
    roi = (ref >= (dose_threshold_pct / 100.0) * max_ref) & mask
    if not np.any(roi) or max_ref <= 1e-6:
        return roi, np.zeros_like(roi, dtype=bool), float("nan")

    dose_crit = max((dose_pct / 100.0) * max_ref, 1e-4)
    dta = max(dta_mm, 1e-4)
    dx, dy, dz = [max(float(s), 1e-3) for s in spacing_mm]
    max_s = 2.2 * dta
    rx, ry, rz = int(np.ceil(max_s / dx)), int(np.ceil(max_s / dy)), int(np.ceil(max_s / dz))

    ref_vals = ref[roi]
    pts_x, pts_y, pts_z = np.nonzero(roi)
    min_g2 = np.full(ref_vals.shape, np.inf, dtype=np.float32)
    sx, sy, sz = ev.shape

    for ox in range(-rx, rx + 1):
        d2x = (ox * dx) ** 2
        if d2x > max_s**2:
            continue
        for oy in range(-ry, ry + 1):
            d2xy = d2x + (oy * dy) ** 2
            if d2xy > max_s**2:
                continue
            for oz in range(-rz, rz + 1):
                d2 = d2xy + (oz * dz) ** 2
                if d2 > max_s**2:
                    continue
                nx, ny, nz = pts_x + ox, pts_y + oy, pts_z + oz
                v = (nx >= 0) & (nx < sx) & (ny >= 0) & (ny < sy) & (nz >= 0) & (nz < sz)
                if not np.any(v):
                    continue
                dd = ev[nx[v], ny[v], nz[v]] - ref_vals[v]
                g2 = (d2 / (dta * dta)) + np.square(dd / dose_crit)
                min_g2[v] = np.minimum(min_g2[v], g2)

    gamma_fail = np.zeros_like(roi, dtype=bool)
    gamma_fail[roi] = min_g2 > 1.0
    pass_rate = float(np.mean(min_g2 <= 1.0))
    return roi, gamma_fail, pass_rate


def _select_openkbp_case(data_root: Path) -> tuple[str, Path, dict[str, float]]:
    openkbp_dir = data_root / "raw" / "openkbp" / "provided-data"
    pat_csv = data_root / "outputs" / "phase3" / "openkbp_patient_metrics.csv"
    chosen_pid = "pt_339"
    chosen_split = "test-pats"
    stats: dict[str, float] = {}

    if pat_csv.exists():
        df = pd.read_csv(pat_csv)
        b = df[df["method"] == "Uncalibrated Baseline"].set_index("patient_id")
        c = df[df["method"] == "Calibrated Virtual Dose-Field"].set_index("patient_id")
        common = b.index.intersection(c.index)
        b, c = b.loc[common], c.loc[common]
        if chosen_pid not in common:
            cand = c[c["openkbp_split"] == "test-pats"].index
            deltas = (c.loc[cand, "mae_gy"] - b.loc[cand, "mae_gy"]).sort_values()
            if len(deltas) > 0:
                chosen_pid = str(deltas.index[0])
                chosen_split = str(c.loc[chosen_pid, "openkbp_split"])
        else:
            chosen_split = str(c.loc[chosen_pid, "openkbp_split"])
        stats = {
            "base_mae": float(b.loc[chosen_pid, "mae_gy"]),
            "cal_mae": float(c.loc[chosen_pid, "mae_gy"]),
            "base_cord": float(b.loc[chosen_pid, "cord_dmax_err_gy"]),
            "cal_cord": float(c.loc[chosen_pid, "cord_dmax_err_gy"]),
            "base_gam": float(b.loc[chosen_pid, "gamma_3pct_3mm"]) * 100.0,
            "cal_gam": float(c.loc[chosen_pid, "gamma_3pct_3mm"]) * 100.0,
        }

    pat_dir = openkbp_dir / chosen_split / chosen_pid
    if not pat_dir.exists():
        for sp in ("test-pats", "validation-pats"):
            cand_dir = openkbp_dir / sp / chosen_pid
            if cand_dir.exists():
                pat_dir = cand_dir
                break
    return chosen_pid, pat_dir, stats


def build_figure9_openkbp_dose_imaging(
    data_root: Path,
    out_dir: Path,
    *,
    mirror_dir: Path | None = None,
) -> list[Path]:
    """Render Figure 9: Clinical IMRT RTDOSE vs. Calibrated Virtual Dose-Field & Gamma Failures."""
    params_path = data_root / "outputs" / "phase3" / "calibrated_dose_params.json"
    if params_path.exists():
        pjson = json.loads(params_path.read_text(encoding="utf-8"))
        cpar = pjson["calibrated_params"]
        mu_eff = float(cpar["mu_eff"])
        alpha_spare = float(cpar["alpha_spare"])
        sigma_canal = float(cpar["sigma_canal"])
    else:
        mu_eff, alpha_spare, sigma_canal = 0.037448, 0.147162, 3.54

    pid, pat_dir, stats = _select_openkbp_case(data_root)
    if not pat_dir.exists():
        raise FileNotFoundError(f"OpenKBP case directory not found: {pat_dir}")

    official_loader = _load_official_openkbp_loader(data_root / "raw" / "openkbp")
    spacing = _read_voxel_dimensions(pat_dir / "voxel_dimensions.csv")

    dose_true = load_openkbp_sparse_array(pat_dir / "dose.csv", is_mask=False, official_loader=official_loader)
    possible_mask = load_openkbp_sparse_array(
        pat_dir / "possible_dose_mask.csv", is_mask=True, official_loader=official_loader
    )
    if not np.any(possible_mask):
        possible_mask = dose_true > 0

    ct_path = pat_dir / "ct.csv"
    has_ct = ct_path.exists()
    ct_vol = (
        load_openkbp_sparse_array(ct_path, is_mask=False, official_loader=official_loader)
        if has_ct
        else np.zeros_like(dose_true)
    )

    ptv_dists: list[tuple[np.ndarray, float]] = []
    union_ptv = np.zeros_like(possible_mask, dtype=bool)
    for fname, presc_gy in (("PTV70.csv", 70.0), ("PTV63.csv", 63.0), ("PTV56.csv", 56.0)):
        fpath = pat_dir / fname
        if fpath.exists():
            m = load_openkbp_sparse_array(fpath, is_mask=True, official_loader=official_loader)
            if np.any(m):
                union_ptv |= m
                ptv_dists.append((distance_transform_edt(~m, sampling=spacing).astype(np.float32), presc_gy))

    cord_path = pat_dir / "SpinalCord.csv"
    if not cord_path.exists():
        cord_path = pat_dir / "Brainstem.csv"
    cord_mask = (
        load_openkbp_sparse_array(cord_path, is_mask=True, official_loader=official_loader)
        if cord_path.exists()
        else np.zeros_like(possible_mask, dtype=bool)
    )
    d_canal = (
        distance_transform_edt(~cord_mask, sampling=spacing).astype(np.float32) if np.any(cord_mask) else None
    )

    dose_cal = evaluate_dose_from_distances(
        ptv_dists, d_canal, mu_eff=mu_eff, alpha_spare=alpha_spare, sigma_canal=sigma_canal
    )
    roi_mask, gamma_fail, live_gam = _compute_gamma_mask(
        dose_true, dose_cal, possible_mask, spacing_mm=spacing
    )

    # Pick axial z-slice where SpinalCord and PTV overlap maximally
    cord_z = cord_mask.any(axis=(0, 1))
    ptv_area_z = union_ptv.sum(axis=(0, 1))
    both_z = np.flatnonzero(cord_z & (ptv_area_z > 0))
    if len(both_z) > 0:
        z_idx = int(both_z[np.argmax(ptv_area_z[both_z])])
    else:
        z_idx = int(np.argmax(ptv_area_z)) if np.any(ptv_area_z > 0) else dose_true.shape[2] // 2

    # Orient slice anatomically (Supine: Anterior TOP, Posterior SpinalCord BOTTOM)
    pm_2d = possible_mask[:, :, z_idx]
    cd_2d = cord_mask[:, :, z_idx]
    ptv_2d = union_ptv[:, :, z_idx]
    dt_2d = dose_true[:, :, z_idx]
    dc_2d = dose_cal[:, :, z_idx]
    ct_2d = ct_vol[:, :, z_idx]
    gf_2d = gamma_fail[:, :, z_idx]

    rot_k = 0
    if np.any(cd_2d) and np.any(pm_2d):
        by, bx = center_of_mass(pm_2d)
        cy, cx = center_of_mass(cd_2d)
        dy, dx = cy - by, cx - bx
        # For origin="lower", smaller row = bottom (posterior)
        if abs(dx) > abs(dy):
            rot_k = 1 if dx > 0 else 3
        else:
            rot_k = 2 if dy > 0 else 0

    def _orient(arr2d: np.ndarray) -> np.ndarray:
        return np.rot90(arr2d, k=rot_k)

    pm_2d = _orient(pm_2d)
    cd_2d = _orient(cd_2d)
    ptv_2d = _orient(ptv_2d)
    dt_2d = _orient(dt_2d)
    dc_2d = _orient(dc_2d)
    ct_2d = _orient(ct_2d)
    gf_2d = _orient(gf_2d)

    # Crop tightly around possible_dose_mask
    rs = np.flatnonzero(pm_2d.any(axis=1))
    cs = np.flatnonzero(pm_2d.any(axis=0))
    r0, r1 = max(0, int(rs[0]) - 6), min(pm_2d.shape[0], int(rs[-1]) + 7)
    c0, c1 = max(0, int(cs[0]) - 6), min(pm_2d.shape[1], int(cs[-1]) + 7)

    ct_c = ct_2d[r0:r1, c0:c1]
    pm_c = pm_2d[r0:r1, c0:c1]
    cd_c = cd_2d[r0:r1, c0:c1]
    ptv_c = ptv_2d[r0:r1, c0:c1]
    dt_c = np.where(pm_c, dt_2d[r0:r1, c0:c1], np.nan)
    dc_c = np.where(pm_c, dc_2d[r0:r1, c0:c1], np.nan)
    res_c = np.where(pm_c, dc_c - dt_c, np.nan)
    gf_c = gf_2d[r0:r1, c0:c1]

    if has_ct and np.any(pm_c):
        vals = ct_c[pm_c]
        lo, hi = np.percentile(vals, [2.0, 98.5])
        if hi <= lo:
            lo, hi = float(np.min(vals)), float(np.max(vals)) + 1.0
        bg_c = np.clip((ct_c - lo) / (hi - lo), 0.0, 1.0)
    else:
        bg_c = pm_c.astype(np.float32) * 0.35

    px_aspect = (spacing[0] / spacing[1]) if rot_k in (0, 2) else (spacing[1] / spacing[0])
    vmax_dose = max(72.0, float(np.nanmax(dt_c)) if np.any(np.isfinite(dt_c)) else 72.0)

    fig = plt.figure(figsize=(16.0, 6.1), facecolor="white")
    mae_str = (
        f"MAE {stats['base_mae']:.2f}→{stats['cal_mae']:.2f} Gy | Cord {stats['base_cord']:.2f}→{stats['cal_cord']:.2f} Gy"
        if stats
        else f"mu={mu_eff:.4f}, alpha={alpha_spare:.3f}, sig={sigma_canal:.2f} mm"
    )
    gam_str = (
        f"3D Gamma 3%/3mm: {stats['base_gam']:.1f}% → {stats['cal_gam']:.1f}%"
        if stats
        else f"Live Gamma Pass: {live_gam * 100.0:.1f}%"
    )
    fig.suptitle(
        f"OpenKBP External Physics Audit ({pid}, Axial z={z_idx}): Bulk Dose Accuracy vs. 3D IMRT Fluence Conformity",
        fontsize=12.6,
        weight="bold",
        color="#111827",
        y=0.96,
    )

    margin_lr, gap = 0.020, 0.022
    w_card = (1.0 - 2 * margin_lr - 2 * gap) / 3.0
    y_card, h_card = 0.140, 0.745
    norm_res = TwoSlopeNorm(vmin=-18.0, vcenter=0.0, vmax=18.0)

    card_specs = [
        (
            "(a) Clinical IMRT RTDOSE Reference\n(Concave Multi-Beam Cord Sparing)",
            np.ma.masked_where(~pm_c | (dt_c < 4.0), dt_c),
            "turbo",
            None,
            (0.0, vmax_dose),
            0.68,
            False,
            "Physical Dose (Gy)",
        ),
        (
            f"(b) Calibrated Virtual Dose (D_virt)\n({mae_str})",
            np.ma.masked_where(~pm_c | (dc_c < 4.0), dc_c),
            "turbo",
            None,
            (0.0, vmax_dose),
            0.68,
            False,
            "Physical Dose (Gy)",
        ),
        (
            f"(c) Signed Residual (D_cal − D_true) & Gamma\n({gam_str})",
            np.ma.masked_invalid(res_c),
            "RdBu_r",
            norm_res,
            None,
            0.78,
            True,
            "Dose Residual (Gy)",
        ),
    ]

    for idx, (ctitle, ov_arr, cmap_name, norm_obj, vlim, alpha_ov, show_gf, cb_lbl) in enumerate(card_specs):
        xc = margin_lr + idx * (w_card + gap)
        _draw_card(fig, xc, y_card, w_card, h_card)
        fig.text(
            xc + 0.5 * w_card,
            y_card + h_card - 0.018,
            ctitle,
            ha="center",
            va="top",
            fontsize=8.9,
            weight="bold",
            color="#111827",
            linespacing=1.28,
        )
        ax = fig.add_axes([xc + 0.012, y_card + 0.022, w_card - 0.072, h_card - 0.125])
        _style_image_axes(ax)
        ax.imshow(bg_c, cmap="gray", origin="lower", aspect=px_aspect, vmin=0.0, vmax=1.0)
        ax.contour(pm_c.astype(np.float32), levels=[0.5], colors=["#94a3b8"], linestyles=[":"], linewidths=0.8)
        im_kw: dict[str, Any] = {"cmap": cmap_name, "origin": "lower", "aspect": px_aspect, "alpha": alpha_ov}
        if norm_obj is not None:
            im_kw["norm"] = norm_obj
        else:
            im_kw["vmin"], im_kw["vmax"] = vlim
        im = ax.imshow(ov_arr, **im_kw)
        if show_gf and np.any(gf_c):
            ax.contour(gf_c.astype(np.float32), levels=[0.5], colors=[GOLD], linewidths=1.35, linestyles=["-"])
        if np.any(ptv_c):
            ax.contour(ptv_c.astype(np.float32), levels=[0.5], colors=[CYAN], linewidths=1.45, linestyles=["-"])
        if np.any(cd_c):
            ax.contour(cd_c.astype(np.float32), levels=[0.5], colors=[LIME], linewidths=1.45, linestyles=["-"])

        cax = fig.add_axes([xc + w_card - 0.052, y_card + 0.055, 0.011, h_card - 0.195])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label(cb_lbl, fontsize=8.4)
        cb.ax.tick_params(labelsize=8.0)

    _draw_card(fig, margin_lr, 0.025, 1.0 - 2 * margin_lr, 0.080, fc="white", ec="#cbd5e1", lw=1.0)
    legend_handles = [
        Line2D([0], [0], color=CYAN, lw=2.2, label="Target PTV Union"),
        Line2D([0], [0], color=LIME, lw=2.2, label="Spinal Cord / Brainstem OAR"),
        Line2D([0], [0], color=GOLD, lw=2.0, label="3%/3mm Gamma Fail Region (Gamma > 1)"),
        Line2D([0], [0], color="#94a3b8", ls=":", lw=1.4, label="Evaluable Body Contour"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="center",
        ncol=4,
        frameon=False,
        fontsize=9.0,
        bbox_to_anchor=(0.5, 0.065),
    )

    return _save_fig(fig, out_dir, "figure9_imaging_openkbp_dose", mirror_dir=mirror_dir)


def _select_xai_ct_case(data_root: Path) -> tuple[str, pd.DataFrame]:
    xai_csv = data_root / "outputs" / "phase4" / "xai_node_attention.csv"
    preferred_pid = "SPINE_METS_CT_SEG_14445"
    if not xai_csv.exists():
        return preferred_pid, pd.DataFrame()
    xn = pd.read_csv(xai_csv)
    sm = xn[xn["dataset"] == "spine_mets_ct_seg"].copy()
    sub = sm[sm["patient_id"] == preferred_pid]
    if sub.empty and not sm.empty:
        counts = sm.groupby("patient_id")["node_name"].count()
        cand = counts[(counts >= 7) & (counts <= 12)]
        chosen = str(cand.index[0]) if not cand.empty else str(counts.index[0])
        sub = sm[sm["patient_id"] == chosen]
        return chosen, sub
    return preferred_pid, sub


def build_figure10_spine_eqd2_and_xai(
    data_root: Path,
    out_dir: Path,
    *,
    mirror_dir: Path | None = None,
) -> list[Path]:
    """Render Figure 10: Simulated 25-fx EQD2 field & vertebra-level XAI attention on Spine-Mets CT."""
    pid, xai_sub = _select_xai_ct_case(data_root)
    harm_csv = data_root / "preprocessed" / "harmonized_segmentation_manifest.csv"
    if not harm_csv.exists():
        raise FileNotFoundError(f"Manifest not found: {harm_csv}")
    df = pd.read_csv(harm_csv)
    row_df = df[df["patient_id"] == pid]
    if row_df.empty:
        raise FileNotFoundError(f"Patient {pid} missing from harmonized_segmentation_manifest.csv")
    row = row_df.iloc[0]

    img_nii = nib.load(str(row["image_nii_path"]))
    canon_nii = nib.load(str(row["canonical_mask_path"]))
    spacing = tuple(float(abs(v)) for v in canon_nii.header.get_zooms()[:3])
    img_arr = np.asarray(img_nii.get_fdata(), dtype=np.float32)
    canon_arr = np.asarray(canon_nii.get_fdata(), dtype=np.int32)

    base_path_str = str(row.get("base_mask_path", "") or "")
    raw_arr = None
    sidecar = None
    if base_path_str and Path(base_path_str).exists():
        raw_arr = np.asarray(nib.load(base_path_str).get_fdata(), dtype=np.int32)
        sidecar = Path(base_path_str).with_suffix("").with_suffix(".json")

    params_path = data_root / "outputs" / "phase3" / "calibrated_dose_params.json"
    if params_path.exists():
        cpar = json.loads(params_path.read_text(encoding="utf-8"))["calibrated_params"]
        mu_eff = float(cpar["mu_eff"])
        alpha_spare = float(cpar["alpha_spare"])
        sigma_canal = float(cpar["sigma_canal"])
    else:
        mu_eff, alpha_spare, sigma_canal = 0.037448, 0.147162, 3.54

    # Compute 25-fx prescription (50 Gy across anatomical central target proxy)
    target_proxy = build_anatomical_target_proxy(canon_arr, dataset="spine_mets_ct_seg", spacing_mm=spacing)
    canal_mask = canon_arr == 2
    phys_dose_25 = compute_virtual_dose_field(
        [(target_proxy, 50.0)],
        canal_mask=canal_mask if np.any(canal_mask) else None,
        mu_eff=mu_eff,
        alpha_spare=alpha_spare,
        sigma_canal=sigma_canal,
        spacing_mm=spacing,
    )
    eqd2_25 = compute_eqd2_map(phys_dose_25, n_fractions=25, alpha_beta=3.0)

    instances = extract_vertebra_instances(
        canon_arr, raw_mask=raw_arr, sidecar_json=sidecar, dataset="spine_mets_ct_seg"
    )
    xai_map: dict[str, dict[str, float]] = {}
    if not xai_sub.empty:
        n_g = float(len(xai_sub))
        for _, xr in xai_sub.iterrows():
            xai_map[str(xr["node_name"])] = {
                "norm_attn": float(xr["node_attention"]) * n_g,
                "risk_frag": float(xr["node_risk_frag"]),
                "eqd2": float(xr["eqd2_fx25_gy"]),
            }

    x_idx = _pick_sagittal_x(canon_arr, None)
    attn_vol = np.full(canon_arr.shape, np.nan, dtype=np.float32)
    for inst in instances:
        nname = str(inst["node_name"])
        m_3d = inst["mask"]
        info = xai_map.get(nname, {"norm_attn": 1.0, "risk_frag": float("nan"), "eqd2": float(np.mean(eqd2_25[m_3d]))})
        attn_vol[m_3d] = float(info["norm_attn"])

    img_2d, eqd2_int, _, crop_meta = _tight_sagittal_crop(
        img_arr, canon_arr, None, x_idx, margin=16, min_width_ratio=0.45
    )
    r0, r1, c0, pad_l = int(crop_meta[0]), int(crop_meta[1]), int(crop_meta[2]), int(crop_meta[3])
    c1 = c0 + (img_2d.shape[1] - pad_l)

    def _apply_same_crop(arr_3d: np.ndarray, fill: float = 0.0) -> np.ndarray:
        sl = arr_3d[x_idx, :, :].T[r0:r1, c0:c1]
        deficit = img_2d.shape[1] - sl.shape[1]
        if deficit > 0:
            pad_r = deficit - pad_l
            return np.pad(sl, ((0, 0), (pad_l, pad_r)), mode="constant", constant_values=fill)
        return sl

    eqd2_2d = _apply_same_crop(eqd2_25, fill=0.0)
    canal_2d = _apply_same_crop(canal_mask.astype(np.float32), fill=0.0) > 0.5
    attn_2d = _apply_same_crop(attn_vol, fill=float("nan"))

    node_centers_2d: list[tuple[float, float, str, dict[str, float]]] = []
    for inst in instances:
        nname = str(inst["node_name"])
        m_3d = inst["mask"]
        info = xai_map.get(nname, {"norm_attn": 1.0, "risk_frag": float("nan"), "eqd2": float(np.mean(eqd2_25[m_3d]))})
        m_2d = _apply_same_crop(m_3d.astype(np.float32), fill=0.0) > 0.5
        if np.sum(m_2d) >= 12:
            rz, ry = center_of_mass(m_2d)
            node_centers_2d.append((float(ry), float(rz), nname, info))

    disp, vmin, vmax = _window_for_display(img_2d, is_ct=True)

    fig = plt.figure(figsize=(16.0, 6.8), facecolor="white")
    pid_short = pid.replace("SPINE_METS_CT_SEG_", "Case ")
    fig.suptitle(
        f"Spine-Mets CT-SEG ({pid_short}): Simulated 25-Fraction EQD2 Field vs. Uniform PI-CMGT Node Attention",
        fontsize=12.6,
        weight="bold",
        color="#111827",
        y=0.96,
    )

    margin_lr, gap = 0.020, 0.022
    w_card = (1.0 - 2 * margin_lr - 2 * gap) / 3.0
    y_card, h_card = 0.045, 0.840
    x1_c = margin_lr
    x2_c = margin_lr + w_card + gap
    x3_c = margin_lr + 2 * (w_card + gap)
    for xc in (x1_c, x2_c, x3_c):
        _draw_card(fig, xc, y_card, w_card, h_card)

    # Headers cleanly centered inside each framed card
    fig.text(x1_c + 0.5 * w_card, y_card + h_card - 0.018, "(a) Anatomy-Derived Proxy EQD2 (25 fx)\n(Peak L1–L3; Canal Spared)", ha="center", va="top", fontsize=9.1, weight="bold", color="#111827", linespacing=1.28)
    fig.text(x2_c + 0.5 * w_card, y_card + h_card - 0.018, "(b) Spatial Attention Projection (N_i · a_v)\n(All Levels Clustered Near 1.00)", ha="center", va="top", fontsize=9.1, weight="bold", color="#111827", linespacing=1.28)
    fig.text(x3_c + 0.5 * w_card, y_card + h_card - 0.018, "(c) Level Profile: Dose vs. Attention\n(Sacrum → Cranial Levels)", ha="center", va="top", fontsize=9.1, weight="bold", color="#111827", linespacing=1.28)

    # Panel (a) axes + colorbar inside Card 1
    ax1 = fig.add_axes([x1_c + 0.012, y_card + 0.025, w_card - 0.072, h_card - 0.120])
    _style_image_axes(ax1)
    ax1.imshow(disp, cmap="gray", origin="lower", aspect="equal", vmin=vmin, vmax=vmax)
    im_eq = ax1.imshow(
        np.ma.masked_where(eqd2_2d < 2.0, eqd2_2d),
        cmap="magma",
        origin="lower",
        aspect="equal",
        vmin=0.0,
        vmax=55.0,
        alpha=0.58,
    )
    if np.any(canal_2d):
        ax1.contour(canal_2d.astype(np.float32), levels=[0.5], colors=[CYAN], linewidths=1.35)
    cax1 = fig.add_axes([x1_c + w_card - 0.052, y_card + 0.055, 0.011, h_card - 0.185])
    cb1 = fig.colorbar(im_eq, cax=cax1)
    cb1.set_label("Simulated EQD2 (Gy, a/b = 3 Gy)", fontsize=8.4)
    cb1.ax.tick_params(labelsize=8.0)

    # Panel (b) axes + colorbar inside Card 2
    ax2 = fig.add_axes([x2_c + 0.012, y_card + 0.025, w_card - 0.072, h_card - 0.120])
    _style_image_axes(ax2)
    ax2.imshow(disp, cmap="gray", origin="lower", aspect="equal", vmin=vmin, vmax=vmax)
    norm_att = TwoSlopeNorm(vmin=0.94, vcenter=1.00, vmax=1.06)
    im_at = ax2.imshow(
        np.ma.masked_invalid(attn_2d),
        cmap="coolwarm",
        norm=norm_att,
        origin="lower",
        aspect="equal",
        alpha=0.72,
    )
    if np.any(canal_2d):
        ax2.contour(canal_2d.astype(np.float32), levels=[0.5], colors=[CYAN], linewidths=1.2)
    cax2 = fig.add_axes([x2_c + w_card - 0.052, y_card + 0.055, 0.011, h_card - 0.185])
    cb2 = fig.colorbar(im_at, cax=cax2)
    cb2.set_label("Normalized Attention (N_i · a_v)", fontsize=8.4)
    cb2.ax.tick_params(labelsize=8.0)

    node_centers_2d.sort(key=lambda t: t[1])
    for ry_c, rz_c, nname, _info in node_centers_2d:
        short_n = nname.replace(" vertebra", "").replace("Sacrum", "S1")
        ax2.text(
            ry_c, rz_c, short_n,
            color="#111827", fontsize=7.2, weight="bold", ha="center", va="center",
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "#334155", "alpha": 0.80, "lw": 0.5},
        )

    # Panel (c) plot cleanly bounded inside Card 3 below header
    ax3 = fig.add_axes([x3_c + 0.048, y_card + 0.075, w_card - 0.066, h_card - 0.215], facecolor="white")
    for side in ("left", "bottom", "top", "right"):
        ax3.spines[side].set_visible(True)
        ax3.spines[side].set_color("#94a3b8" if side in ("top", "right") else "#334155")
    if node_centers_2d:
        y_pos = np.arange(len(node_centers_2d))
        lbls = [t[2].replace(" vertebra", "") for t in node_centers_2d]
        eq_vals = [float(t[3]["eqd2"]) for t in node_centers_2d]
        at_vals = [float(t[3]["norm_attn"]) for t in node_centers_2d]

        ax3_top = ax3.twiny()
        ax3.barh(y_pos, eq_vals, height=0.55, color="#cbd5e1", edgecolor="#94a3b8", label="EQD2 at 25 fx (Gy)")
        ax3_top.axvline(1.00, color="#b83227", ls="--", lw=1.2, label="Uniform Pooling (1.00)")
        ax3_top.plot(at_vals, y_pos, "o-", color=NAVY, lw=1.6, ms=5.5, label="Norm. Attention (N_i·a_v)")
        ax3.set_yticks(y_pos, lbls, fontsize=8.4)
        ax3.set_xlabel("Simulated EQD2 at 25 fx (Gy)", fontsize=8.6, color="#475569")
        ax3_top.set_xlabel("Normalized Attention (N_i · a_v)", fontsize=8.6, color=NAVY, labelpad=6)
        ax3_top.set_xlim(0.92, 1.08)
        ax3_top.tick_params(labelsize=8.0)
        ax3.tick_params(labelsize=8.0)
        ax3.set_xlim(0.0, max(58.0, max(eq_vals) * 1.15))
        ax3.set_ylim(-0.6, len(node_centers_2d) - 0.35)
        ax3.grid(axis="x", linestyle="--", alpha=0.35)
        ax3_top.spines["right"].set_visible(False)
        h1, l1 = ax3.get_legend_handles_labels()
        h2, l2 = ax3_top.get_legend_handles_labels()
        ax3.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.4)

    return _save_fig(fig, out_dir, "figure10_imaging_spine_eqd2_and_xai", mirror_dir=mirror_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 600 DPI imaging figures from ComputeHub artifacts.")
    parser.add_argument("--data-root", default=None, help="Root ComputeHub data dir (e.g. /persist/pi_cmgt_data).")
    parser.add_argument("--out-dir", default=None, help="Output folder for PNG/SVG imaging figures.")
    parser.add_argument("--mirror-repo-docs", action="store_true", help="Also copy figures into docs/figures/.")
    parser.add_argument("--skip-seg", action="store_true", help="Skip Figure 8 segmentation inference.")
    parser.add_argument("--skip-openkbp", action="store_true", help="Skip Figure 9 OpenKBP dose slice.")
    parser.add_argument("--skip-xai", action="store_true", help="Skip Figure 10 Spine-Mets EQD2+XAI slice.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", force=True)
    data_root = default_computehub_data_root(args.data_root)
    out_dir = Path(args.out_dir) if args.out_dir else (data_root / "outputs" / "imaging_figures")
    mirror_dir = (REPO_ROOT / "docs" / "figures") if args.mirror_repo_docs else None

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Generating imaging figures using data_root=%s, device=%s", data_root, device)

    generated: list[Path] = []
    if not args.skip_seg:
        try:
            generated.extend(build_figure8_segmentation_domain_gap(data_root, out_dir, device=device, mirror_dir=mirror_dir))
        except Exception as exc:
            logger.exception("Failed Figure 8 generation: %s", exc)
    if not args.skip_openkbp:
        try:
            generated.extend(build_figure9_openkbp_dose_imaging(data_root, out_dir, mirror_dir=mirror_dir))
        except Exception as exc:
            logger.exception("Failed Figure 9 generation: %s", exc)
    if not args.skip_xai:
        try:
            generated.extend(build_figure10_spine_eqd2_and_xai(data_root, out_dir, mirror_dir=mirror_dir))
        except Exception as exc:
            logger.exception("Failed Figure 10 generation: %s", exc)

    if generated:
        zip_path = out_dir.parent / "imaging_figures.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(set(generated)):
                if p.parent == out_dir:
                    zf.write(p, arcname=p.name)
        print(f"Generated {len(generated)} imaging figure files under {out_dir}")
        print(f"Download bundle saved at: {zip_path}")
    else:
        print("Warning: no imaging figures were generated (check logs above).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
