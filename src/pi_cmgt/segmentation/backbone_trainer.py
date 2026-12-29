"""5-fold MONAI 3D SwinUNETR / SegResNet segmentation trainer (10 GB VRAM-safe, BF16, pre-cropped cache)."""

from __future__ import annotations

import inspect
import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("USER", "computehub")
os.environ.setdefault("LOGNAME", "computehub")

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm

from .label_harmonization import CANONICAL_LABELS
from .metrics import compute_segmentation_metrics

logger = logging.getLogger(__name__)


def require_cuda(*, allow_cpu: bool = False) -> str:
    """Fail fast if GPU queue dropped the ComputeHub job to CPU without CUDA."""
    import torch  # type: ignore[import-not-found]

    if torch.cuda.is_available():
        return "cuda"
    if allow_cpu:
        logger.warning("CUDA unavailable; running on CPU because allow_cpu=True")
        return "cpu"
    raise RuntimeError(
        "CUDA GPU is NOT available (torch.cuda.is_available() == False). "
        "Aborting GPU training to avoid slow CPU execution; resubmit when GPU is free."
    )


def build_segmentation_model(
    arch: str = "swinunetr",
    *,
    in_channels: int = 2,
    out_channels: int = 4,
    patch_size: tuple[int, int, int] = (96, 96, 96),
) -> Any:
    """Instantiate a VRAM-efficient 3D MONAI segmentation network."""
    from monai.networks.nets import SegResNet, SwinUNETR  # type: ignore[import-not-found]

    name = arch.strip().lower()
    if name == "segresnet":
        return SegResNet(
            spatial_dims=3,
            init_filters=16,
            in_channels=in_channels,
            out_channels=out_channels,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
        )
    if name == "swinunetr":
        sig = inspect.signature(SwinUNETR.__init__)
        kwargs: dict[str, Any] = {
            "in_channels": in_channels,
            "out_channels": out_channels,
            "feature_size": 24,
            "use_checkpoint": True,
            "spatial_dims": 3,
        }
        if "img_size" in sig.parameters:
            kwargs["img_size"] = patch_size
        return SwinUNETR(**kwargs)
    raise ValueError(f"Unsupported segmentation architecture: {arch}")


def crop_to_spine_roi(
    image: np.ndarray,
    label: np.ndarray,
    *,
    margin_vox: tuple[int, int, int] = (20, 20, 16),
    min_size: tuple[int, int, int] = (64, 64, 64),
) -> tuple[np.ndarray, np.ndarray]:
    """Crop 3D volume around foreground spine mask + margin, padding up to min_size if needed."""
    img = np.asarray(image, dtype=np.float32)
    lbl = np.asarray(label, dtype=np.uint8)
    fg = lbl > 0
    if np.any(fg):
        coords = np.argwhere(fg)
        lo = np.maximum(coords.min(axis=0) - np.array(margin_vox), 0)
        hi = np.minimum(coords.max(axis=0) + np.array(margin_vox) + 1, img.shape)
        img = img[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
        lbl = lbl[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]

    pad_widths: list[tuple[int, int]] = []
    for axis in range(3):
        deficit = max(0, int(min_size[axis]) - img.shape[axis])
        before = deficit // 2
        after = deficit - before
        pad_widths.append((before, after))

    if any(b > 0 or a > 0 for b, a in pad_widths):
        img = np.pad(img, pad_widths, mode="constant", constant_values=0.0)
        lbl = np.pad(lbl, pad_widths, mode="constant", constant_values=0)

    return np.ascontiguousarray(img, dtype=np.float32), np.ascontiguousarray(lbl, dtype=np.uint8)


def prepare_segmentation_crop_cache(
    harm_df: pd.DataFrame,
    cache_dir: Path,
    *,
    min_size: tuple[int, int, int] = (64, 64, 64),
    overwrite: bool = False,
) -> pd.DataFrame:
    """Pre-crop spine ROIs once and save uncompressed .npz files for fast epoch I/O."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_rows: list[dict[str, Any]] = []

    for _, row in tqdm(
        harm_df.iterrows(),
        total=len(harm_df),
        desc="Phase2 Spine Crop Cache",
        unit="vol",
    ):
        pid = str(row["patient_id"])
        suid = str(row["series_uid"])
        ds = str(row["dataset"])
        npz_path = cache_dir / f"{pid}__{suid}.npz"

        if not npz_path.exists() or overwrite:
            img_arr = np.asarray(nib.load(str(row["image_nii_path"])).get_fdata(), dtype=np.float32)
            lbl_arr = np.asarray(nib.load(str(row["canonical_mask_path"])).get_fdata(), dtype=np.uint8)
            if img_arr.shape != lbl_arr.shape:
                logger.warning("Skipping %s: shape mismatch %s vs %s", pid, img_arr.shape, lbl_arr.shape)
                continue
            c_img, c_lbl = crop_to_spine_roi(img_arr, lbl_arr, min_size=min_size)
            tmp_npz = npz_path.with_suffix(".tmp.npz")
            np.savez(tmp_npz, image=c_img, label=c_lbl)
            tmp_npz.replace(npz_path)

        cached_rows.append(
            {
                "patient_id": pid,
                "dataset": ds,
                "series_uid": suid,
                "npz_path": str(npz_path),
            }
        )

    return pd.DataFrame(cached_rows)


def fast_multiclass_dice(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    *,
    class_ids: tuple[int, ...] = (1, 2, 3),
) -> float:
    """Compute fast macro-mean Dice across present classes (no slow EDT during epochs)."""
    pred = np.asarray(pred_mask)
    gt = np.asarray(gt_mask)
    scores: list[float] = []
    for cid in class_ids:
        p = pred == cid
        g = gt == cid
        ps = int(np.sum(p))
        gs = int(np.sum(g))
        if ps == 0 and gs == 0:
            continue
        if ps == 0 or gs == 0:
            scores.append(0.0)
        else:
            inter = int(np.sum(p & g))
            scores.append(float(2.0 * inter / (ps + gs)))
    return float(np.mean(scores)) if scores else 0.0


def _to_two_channel(img_arr: np.ndarray, *, is_ct: bool) -> np.ndarray:
    """Split normalized intensity into modality-disentangled [CT, MRI] channels."""
    arr = np.asarray(img_arr, dtype=np.float32)
    out = np.zeros((2, *arr.shape), dtype=np.float32)
    out[0 if is_ct else 1] = arr
    return out


def _pad_to_min_shape(
    img_np: np.ndarray,
    lbl_np: np.ndarray | None,
    min_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray | None, tuple[slice, slice, slice]]:
    """Pad 3D array symmetrically up to min_shape and return unpad slices."""
    pad_widths: list[tuple[int, int]] = []
    unpad_slices: list[slice] = []
    for axis in range(3):
        dim = int(img_np.shape[axis])
        deficit = max(0, int(min_shape[axis]) - dim)
        before = deficit // 2
        after = deficit - before
        pad_widths.append((before, after))
        unpad_slices.append(slice(before, before + dim))

    if any(b > 0 or a > 0 for b, a in pad_widths):
        img_out = np.pad(img_np, pad_widths, mode="constant", constant_values=0.0)
        lbl_out = (
            np.pad(lbl_np, pad_widths, mode="constant", constant_values=0)
            if lbl_np is not None
            else None
        )
    else:
        img_out = img_np
        lbl_out = lbl_np
    return img_out, lbl_out, (unpad_slices[0], unpad_slices[1], unpad_slices[2])


def clean_predicted_mask(
    pred_mask: np.ndarray,
    *,
    min_sizes: dict[int, int] | None = None,
) -> np.ndarray:
    """Remove small disconnected speckle components per anatomical class."""
    from scipy.ndimage import label as cc_label

    thresholds = min_sizes or {1: 32, 2: 16, 3: 250}
    out = np.asarray(pred_mask, dtype=np.int32).copy()
    for cid, min_vox in thresholds.items():
        cls_mask = out == cid
        if not np.any(cls_mask):
            continue
        labeled, n_comp = cc_label(cls_mask)
        if n_comp <= 0:
            continue
        counts = np.bincount(labeled.ravel())
        small_ids = np.flatnonzero(counts < min_vox)
        small_ids = small_ids[small_ids > 0]
        if small_ids.size > 0:
            remove_mask = np.isin(labeled, small_ids)
            out[remove_mask] = 0
    return out


def _load_crop_sample(npz_path: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(npz_path) as data:
        return data["image"].astype(np.float32, copy=False), data["label"].astype(np.uint8, copy=False)


def _precompute_fg_coords(label: np.ndarray) -> dict[int, np.ndarray]:
    """Index foreground coordinates per class once per volume (strided for large scans)."""
    coords_by_cls: dict[int, np.ndarray] = {}
    for cid in (1, 2, 3):
        c_pts = np.argwhere(label == cid)
        if len(c_pts) > 4096:
            c_pts = c_pts[:: max(1, len(c_pts) // 2048)]
        if len(c_pts) > 0:
            coords_by_cls[cid] = c_pts
    return coords_by_cls


def _sample_pos_neg_patch(
    image: np.ndarray,
    label: np.ndarray,
    patch_size: tuple[int, int, int],
    rng: np.random.Generator,
    *,
    is_ct: bool = False,
    fg_by_cls: dict[int, np.ndarray] | None = None,
    pos_prob: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample one class-balanced 2-channel 3D patch (2, X, Y, Z) biased toward Sacrum/Canal/Vertebra."""
    img_pad, lbl_pad, _ = _pad_to_min_shape(image, label, patch_size)
    assert lbl_pad is not None
    shape = img_pad.shape
    pz, py, px = patch_size
    max_z = max(0, shape[0] - pz)
    max_y = max(0, shape[1] - py)
    max_x = max(0, shape[2] - px)

    if fg_by_cls is None:
        fg_by_cls = _precompute_fg_coords(lbl_pad)
    else:
        # Compute coordinate shift if _pad_to_min_shape padded the volume
        pad_shift = np.array(
            [(img_pad.shape[a] - image.shape[a]) // 2 for a in range(3)],
            dtype=np.int64,
        )
        if np.any(pad_shift > 0):
            fg_by_cls = {k: v + pad_shift for k, v in fg_by_cls.items()}

    base_weights = {3: 0.38, 2: 0.27, 1: 0.35}
    avail = [c for c in (3, 2, 1) if c in fg_by_cls and len(fg_by_cls[c]) > 0]

    if avail and rng.random() < pos_prob:
        probs = np.array([base_weights[c] for c in avail], dtype=np.float64)
        probs /= probs.sum()
        chosen_cls = int(rng.choice(avail, p=probs))
        pts = fg_by_cls[chosen_cls]
        center = pts[int(rng.integers(0, len(pts)))]
        z0 = int(np.clip(center[0] - pz // 2 + int(rng.integers(-12, 13)), 0, max_z))
        y0 = int(np.clip(center[1] - py // 2 + int(rng.integers(-12, 13)), 0, max_y))
        x0 = int(np.clip(center[2] - px // 2 + int(rng.integers(-12, 13)), 0, max_x))
    else:
        z0 = int(rng.integers(0, max_z + 1)) if max_z > 0 else 0
        y0 = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
        x0 = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0

    p_img = img_pad[z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px]
    p_lbl = lbl_pad[z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px]

    # Lightweight flip & intensity augmentation
    if rng.random() < 0.5:
        p_img = p_img[::-1].copy()
        p_lbl = p_lbl[::-1].copy()
    if rng.random() < 0.3:
        p_img = p_img[:, ::-1].copy()
        p_lbl = p_lbl[:, ::-1].copy()
    if rng.random() < 0.35:
        scale = float(rng.uniform(0.9, 1.1))
        p_img = p_img * scale

    return _to_two_channel(p_img, is_ct=is_ct), p_lbl[None, ...]


def _predict_crop_volume(
    model: Any,
    img_np: np.ndarray,
    *,
    is_ct: bool,
    device: str,
    patch_size: tuple[int, int, int],
    use_amp: bool,
    overlap: float = 0.25,
    blend_mode: str = "constant",
    apply_cleanup: bool = False,
) -> np.ndarray:
    import torch
    from monai.inferers import sliding_window_inference  # type: ignore[import-not-found]

    img_pad, _, unpad_slc = _pad_to_min_shape(img_np, None, patch_size)
    two_ch = _to_two_channel(img_pad, is_ct=is_ct)
    tensor_in = torch.from_numpy(two_ch[None, ...]).to(device)
    with torch.no_grad():
        if use_amp and device == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = sliding_window_inference(
                    tensor_in,
                    roi_size=patch_size,
                    sw_batch_size=1,
                    predictor=model,
                    overlap=overlap,
                    mode=blend_mode,
                    sw_device=device,
                    device="cpu",
                )
        else:
            logits = sliding_window_inference(
                tensor_in,
                roi_size=patch_size,
                sw_batch_size=1,
                predictor=model,
                overlap=overlap,
                mode=blend_mode,
                sw_device=device,
                device="cpu",
            )
    pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.int32)
    pred = pred[unpad_slc]
    del tensor_in, logits
    if apply_cleanup:
        pred = clean_predicted_mask(pred)
    return pred


def _evaluate_records_fast_dice(
    model: Any,
    records: list[dict[str, Any]],
    *,
    device: str,
    patch_size: tuple[int, int, int],
    use_amp: bool,
) -> float:
    model.eval()
    dices: list[float] = []
    for rec in records:
        img_np, lbl_np = _load_crop_sample(rec["npz_path"])
        is_ct = str(rec.get("dataset", "")) == "spine_mets_ct_seg"
        pred = _predict_crop_volume(
            model,
            img_np,
            is_ct=is_ct,
            device=device,
            patch_size=patch_size,
            use_amp=use_amp,
            overlap=0.25,
            blend_mode="constant",
            apply_cleanup=True,
        )
        dices.append(fast_multiclass_dice(pred, lbl_np))
    return float(np.mean(dices)) if dices else 0.0


def _evaluate_records_full_metrics(
    model: Any,
    records: list[dict[str, Any]],
    *,
    device: str,
    patch_size: tuple[int, int, int],
    use_amp: bool,
) -> list[dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    for rec in records:
        img_np, lbl_np = _load_crop_sample(rec["npz_path"])
        is_ct = str(rec.get("dataset", "")) == "spine_mets_ct_seg"
        pred = _predict_crop_volume(
            model,
            img_np,
            is_ct=is_ct,
            device=device,
            patch_size=patch_size,
            use_amp=use_amp,
            overlap=0.5,
            blend_mode="gaussian",
            apply_cleanup=True,
        )
        m = compute_segmentation_metrics(pred, lbl_np.astype(np.int32))
        rows.append(
            {
                "patient_id": str(rec["patient_id"]),
                "dataset": str(rec["dataset"]),
                "mean_dsc": m["mean"]["dsc"],
                "mean_nsd": m["mean"]["nsd"],
                "mean_hd95_mm": m["mean"]["hd95_mm"],
                "vertebra_dsc": m["per_class"]["vertebral_body"]["dsc"],
                "vertebra_nsd": m["per_class"]["vertebral_body"]["nsd"],
                "vertebra_hd95_mm": m["per_class"]["vertebral_body"]["hd95_mm"],
                "canal_dsc": m["per_class"]["spinal_canal"]["dsc"],
                "canal_nsd": m["per_class"]["spinal_canal"]["nsd"],
                "canal_hd95_mm": m["per_class"]["spinal_canal"]["hd95_mm"],
                "sacrum_dsc": m["per_class"]["sacrum"]["dsc"],
                "sacrum_nsd": m["per_class"]["sacrum"]["nsd"],
                "sacrum_hd95_mm": m["per_class"]["sacrum"]["hd95_mm"],
            }
        )
    return rows


def _summarize_table2(
    per_sample_df: pd.DataFrame,
    *,
    by_dataset: bool = False,
) -> pd.DataFrame:
    """Aggregate per-patient metrics into publication-ready Table 2 (mean ± std)."""
    if per_sample_df.empty:
        return pd.DataFrame()

    summary_rows: list[dict[str, Any]] = []
    metric_cols = [
        ("Vertebral Body", "vertebra_dsc", "vertebra_nsd", "vertebra_hd95_mm"),
        ("Spinal Canal", "canal_dsc", "canal_nsd", "canal_hd95_mm"),
        ("Sacrum (S1)", "sacrum_dsc", "sacrum_nsd", "sacrum_hd95_mm"),
        ("Macro Mean", "mean_dsc", "mean_nsd", "mean_hd95_mm"),
    ]
    group_cols = ["eval_split", "dataset"] if by_dataset else ["eval_split"]
    for keys, grp in per_sample_df.groupby(group_cols):
        if by_dataset:
            split_name, ds_name = str(keys[0]), str(keys[1])
        else:
            split_name = str(keys[0]) if isinstance(keys, tuple) else str(keys)
            ds_name = None
        for struct_name, c_dsc, c_nsd, c_hd in metric_cols:
            row_dict: dict[str, Any] = {"split": split_name}
            if ds_name is not None:
                row_dict["dataset"] = ds_name
            row_dict.update(
                {
                    "structure": struct_name,
                    "n_samples": int(grp[c_dsc].notna().sum()),
                    "dsc_mean": round(float(grp[c_dsc].mean(skipna=True)), 4)
                    if grp[c_dsc].notna().any()
                    else float("nan"),
                    "dsc_std": round(float(grp[c_dsc].std(skipna=True)), 4)
                    if grp[c_dsc].notna().sum() > 1
                    else 0.0,
                    "nsd_mean": round(float(grp[c_nsd].mean(skipna=True)), 4)
                    if grp[c_nsd].notna().any()
                    else float("nan"),
                    "nsd_std": round(float(grp[c_nsd].std(skipna=True)), 4)
                    if grp[c_nsd].notna().sum() > 1
                    else 0.0,
                    "hd95_mm_mean": round(float(grp[c_hd].mean(skipna=True)), 3)
                    if grp[c_hd].notna().any()
                    else float("nan"),
                    "hd95_mm_std": round(float(grp[c_hd].std(skipna=True)), 3)
                    if grp[c_hd].notna().sum() > 1
                    else 0.0,
                }
            )
            summary_rows.append(row_dict)
    return pd.DataFrame(summary_rows)


def train_and_evaluate_segmentation(
    data_root: Path,
    *,
    arch: str = "swinunetr",
    folds: list[int] | None = None,
    max_epochs: int = 40,
    lr: float = 5e-4,
    patch_size: tuple[int, int, int] = (96, 96, 96),
    allow_cpu: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Train 5-fold 2-channel 3D segmentation backbone on pre-cropped spine ROIs and export Table 2."""
    import torch
    from monai.losses import DiceCELoss  # type: ignore[import-not-found]

    device = require_cuda(allow_cpu=allow_cpu)
    use_amp = device == "cuda"

    data_root = Path(data_root)
    prep_root = data_root / "preprocessed"
    harm_csv = prep_root / "harmonized_segmentation_manifest.csv"
    splits_json = prep_root / "splits" / "patient_splits.json"
    if not harm_csv.exists():
        raise FileNotFoundError(f"Harmonized mask manifest not found: {harm_csv}")
    if not splits_json.exists():
        raise FileNotFoundError(f"Patient splits JSON not found: {splits_json}")

    harm_df = pd.read_csv(harm_csv)
    harm_df = harm_df[
        harm_df["canonical_mask_path"].fillna("").astype(str).map(
            lambda p: bool(p) and Path(p).exists()
        )
    ].copy()
    expert_df = harm_df[harm_df["dataset"].isin(["spider", "spine_mets_ct_seg"])].copy()
    if not expert_df.empty:
        harm_df = expert_df
    if harm_df.empty:
        raise ValueError("No valid harmonized canonical masks found for segmentation training.")

    crop_cache_dir = prep_root / "seg_crop_cache"
    crop_df = prepare_segmentation_crop_cache(
        harm_df, crop_cache_dir, min_size=patch_size, overwrite=overwrite
    )
    if crop_df.empty:
        raise ValueError("Spine crop cache produced 0 valid volumes.")

    splits_data = json.loads(splits_json.read_text(encoding="utf-8"))
    target_folds = folds if folds is not None else sorted(int(k) for k in splits_data["folds"].keys())

    out_dir = data_root / "outputs" / "phase2"
    ckpt_dir = data_root / "checkpoints" / "segmentation"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    persist_runs = Path("/persist/runs") if Path("/persist").exists() else (data_root / "runs")
    tb_writer_cls = None
    try:
        from torch.utils.tensorboard import SummaryWriter  # type: ignore[import-not-found]

        tb_writer_cls = SummaryWriter
    except ImportError:
        pass

    all_eval_rows: list[dict[str, Any]] = []
    best_fold_ckpt: Path | None = None
    best_overall_dsc = -1.0
    trained_any_fold = False
    max_label_id = len(CANONICAL_LABELS) - 1
    patches_per_scan = 2
    grad_accum_steps = 2

    for fold_id in target_folds:
        fold_key = str(fold_id)
        fold_spec = splits_data["folds"][fold_key]
        train_pids = set(fold_spec["train_patients"])
        val_pids = set(fold_spec["val_patients"])

        fold_ckpt = ckpt_dir / f"seg_{arch}_fold_{fold_id}_best.pt"
        fold_eval_csv = out_dir / f"seg_{arch}_fold_{fold_id}_val.csv"

        train_records = crop_df[crop_df["patient_id"].isin(train_pids)].to_dict(orient="records")
        val_records = crop_df[crop_df["patient_id"].isin(val_pids)].to_dict(orient="records")

        if not train_records or not val_records:
            logger.warning(
                "Skipping fold %d: empty train (%d) or val (%d)",
                fold_id,
                len(train_records),
                len(val_records),
            )
            continue

        if fold_ckpt.exists() and fold_eval_csv.exists() and not overwrite:
            logger.info("Resuming: fold %d already trained & evaluated (%s)", fold_id, fold_eval_csv)
            cached_df = pd.read_csv(fold_eval_csv)
            all_eval_rows.extend(cached_df.to_dict(orient="records"))
            fold_dsc = float(cached_df["mean_dsc"].mean(skipna=True))
            if fold_dsc > best_overall_dsc:
                best_overall_dsc = fold_dsc
                best_fold_ckpt = fold_ckpt
            continue

        trained_any_fold = True
        rng = np.random.default_rng(42 + fold_id)
        torch.manual_seed(42 + fold_id)
        model = build_segmentation_model(
            arch=arch,
            in_channels=2,
            out_channels=len(CANONICAL_LABELS),
            patch_size=patch_size,
        ).to(device)
        sig_loss = inspect.signature(DiceCELoss.__init__)
        loss_kwargs: dict[str, Any] = {"to_onehot_y": True, "softmax": True}
        if "weight" in sig_loss.parameters:
            loss_kwargs["weight"] = torch.tensor(
                [0.2, 1.0, 1.3, 1.8], dtype=torch.float32, device=device
            )
        loss_fn = DiceCELoss(**loss_kwargs)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs))

        writer = (
            tb_writer_cls(log_dir=str(persist_runs / f"seg_{arch}_fold_{fold_id}"))
            if tb_writer_cls
            else None
        )
        best_val_dsc = -1.0
        eval_interval = max(1, min(10, max_epochs))

        # Balance CT (~44 scans) vs MRI (~175 scans) by repeating CT twice per training epoch
        ct_recs = [r for r in train_records if str(r.get("dataset", "")) == "spine_mets_ct_seg"]
        epoch_pool = train_records + ct_recs

        print(
            f"[Fold {fold_id}] Starting 2-ch {arch} on pre-cropped ROIs: epoch_scans={len(epoch_pool)} (unique={len(train_records)}), val={len(val_records)}, patch={patch_size}",
            flush=True,
        )
        if use_amp:
            torch.cuda.reset_peak_memory_stats()

        for epoch in range(1, max_epochs + 1):
            model.train()
            order = rng.permutation(len(epoch_pool))
            epoch_loss = 0.0
            step_cnt = 0
            optimizer.zero_grad(set_to_none=True)

            for idx_pos, rec_idx in enumerate(order, start=1):
                rec = epoch_pool[int(rec_idx)]
                img_np, lbl_np = _load_crop_sample(rec["npz_path"])
                is_ct = str(rec.get("dataset", "")) == "spine_mets_ct_seg"
                fg_by_cls = _precompute_fg_coords(lbl_np)
                for _ in range(patches_per_scan):
                    p_img, p_lbl = _sample_pos_neg_patch(
                        img_np,
                        lbl_np,
                        patch_size,
                        rng,
                        is_ct=is_ct,
                        fg_by_cls=fg_by_cls,
                    )
                    imgs = torch.from_numpy(p_img[None, ...]).to(device)
                    lbls = torch.from_numpy(p_lbl[None, ...]).to(device).long().clamp(0, max_label_id)
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            preds = model(imgs)
                            loss = loss_fn(preds, lbls) / grad_accum_steps
                    else:
                        preds = model(imgs)
                        loss = loss_fn(preds, lbls) / grad_accum_steps
                    loss.backward()
                    step_cnt += 1
                    if step_cnt % grad_accum_steps == 0:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    epoch_loss += float(loss.detach().cpu()) * grad_accum_steps
                    del imgs, lbls, preds, loss

            if step_cnt % grad_accum_steps != 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            scheduler.step()
            avg_loss = epoch_loss / max(1, step_cnt)
            vram_str = (
                f" | peak_vram={torch.cuda.max_memory_allocated() / (1024**3):.2f} GiB"
                if use_amp
                else ""
            )
            print(
                f"[Fold {fold_id}] Epoch {epoch}/{max_epochs} | train_loss={avg_loss:.4f}{vram_str}",
                flush=True,
            )
            if writer:
                writer.add_scalar("train/loss", avg_loss, epoch)

            if epoch % eval_interval == 0 or epoch == max_epochs:
                fast_dsc = _evaluate_records_fast_dice(
                    model, val_records, device=device, patch_size=patch_size, use_amp=use_amp
                )
                if writer:
                    writer.add_scalar("val/fast_dsc", fast_dsc, epoch)
                logger.info(
                    "Fold %d Epoch %d/%d | loss=%.4f | val_DSC=%.4f",
                    fold_id,
                    epoch,
                    max_epochs,
                    avg_loss,
                    fast_dsc,
                )
                if fast_dsc > best_val_dsc or best_val_dsc < 0:
                    best_val_dsc = fast_dsc
                    torch.save(model.state_dict(), fold_ckpt)

        if writer:
            writer.close()

        # Final full surface evaluation (DSC, NSD, HD95) once per fold on best checkpoint
        model.load_state_dict(torch.load(fold_ckpt, map_location=device, weights_only=True))
        best_val_rows = _evaluate_records_full_metrics(
            model, val_records, device=device, patch_size=patch_size, use_amp=use_amp
        )
        for r in best_val_rows:
            r["fold"] = fold_id
            r["eval_split"] = "cv_val"
        pd.DataFrame(best_val_rows).to_csv(fold_eval_csv, index=False)
        all_eval_rows.extend(best_val_rows)

        if best_val_dsc > best_overall_dsc:
            best_overall_dsc = best_val_dsc
            best_fold_ckpt = fold_ckpt

        del model, optimizer, scheduler
        if device == "cuda":
            torch.cuda.empty_cache()

    per_fold_csv = out_dir / "segmentation_metrics_per_fold.csv"
    t2_csv = out_dir / "table2_segmentation_summary.csv"
    t2_md = out_dir / "table2_segmentation_summary.md"

    # Resume shortcut: if all target folds & hold-out Table 2 are already persisted, skip re-evaluating hold-out
    if not trained_any_fold and not overwrite and per_fold_csv.exists() and t2_csv.exists() and t2_md.exists():
        existing_df = pd.read_csv(per_fold_csv)
        has_holdout = (
            "eval_split" in existing_df.columns
            and (existing_df["eval_split"] == "holdout_test").any()
        )
        holdout_pids = set(splits_data["holdout_patients"])
        holdout_records = crop_df[crop_df["patient_id"].isin(holdout_pids)].to_dict(orient="records")
        if has_holdout or not holdout_records:
            logger.info("Resuming: Table 2 and hold-out evaluation already complete (%s)", t2_csv)
            return {
                "arch": arch,
                "folds_evaluated": target_folds,
                "total_eval_samples": len(existing_df),
                "best_fold_ckpt": str(best_fold_ckpt) if best_fold_ckpt else None,
                "per_fold_csv": str(per_fold_csv),
                "table2_csv": str(t2_csv),
                "table2_md": str(t2_md),
            }

    # Locked Hold-out Test Evaluation using best CV fold checkpoint
    holdout_pids = set(splits_data["holdout_patients"])
    holdout_records = crop_df[crop_df["patient_id"].isin(holdout_pids)].to_dict(orient="records")
    if holdout_records and best_fold_ckpt is not None and best_fold_ckpt.exists():
        model = build_segmentation_model(
            arch=arch,
            in_channels=2,
            out_channels=len(CANONICAL_LABELS),
            patch_size=patch_size,
        ).to(device)
        model.load_state_dict(torch.load(best_fold_ckpt, map_location=device, weights_only=True))
        holdout_rows = _evaluate_records_full_metrics(
            model, holdout_records, device=device, patch_size=patch_size, use_amp=use_amp
        )
        for r in holdout_rows:
            r["fold"] = -1
            r["eval_split"] = "holdout_test"
        all_eval_rows.extend(holdout_rows)
        if device == "cuda":
            torch.cuda.empty_cache()

    per_sample_df = pd.DataFrame(all_eval_rows)
    per_sample_df.to_csv(per_fold_csv, index=False)

    table2_df = _summarize_table2(per_sample_df, by_dataset=False)
    table2_df.to_csv(t2_csv, index=False)

    ds_table2_df = _summarize_table2(per_sample_df, by_dataset=True)
    ds_t2_csv = out_dir / "table2_by_dataset_summary.csv"
    ds_t2_md = out_dir / "table2_by_dataset_summary.md"
    ds_table2_df.to_csv(ds_t2_csv, index=False)

    md_lines = [
        f"# Table 2: 3D Segmentation Performance ({arch})",
        "",
        "| Split | Structure | N | DSC (Mean ± SD) | NSD @2mm (Mean ± SD) | HD95 mm (Mean ± SD) |",
        "| :--- | :--- | ---: | :---: | :---: | :---: |",
    ]
    for _, row in table2_df.iterrows():
        md_lines.append(
            f"| {row['split']} | {row['structure']} | {int(row['n_samples'])} | "
            f"{row['dsc_mean']:.4f} ± {row['dsc_std']:.4f} | "
            f"{row['nsd_mean']:.4f} ± {row['nsd_std']:.4f} | "
            f"{row['hd95_mm_mean']:.2f} ± {row['hd95_mm_std']:.2f} |"
        )
    t2_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    if not ds_table2_df.empty:
        ds_lines = [
            f"# Table 2 Per-Dataset Breakdown ({arch})",
            "",
            "| Split | Dataset | Structure | N | DSC (Mean ± SD) | NSD @2mm (Mean ± SD) | HD95 mm (Mean ± SD) |",
            "| :--- | :--- | :--- | ---: | :---: | :---: | :---: |",
        ]
        for _, row in ds_table2_df.iterrows():
            ds_lines.append(
                f"| {row['split']} | {row['dataset']} | {row['structure']} | {int(row['n_samples'])} | "
                f"{row['dsc_mean']:.4f} ± {row['dsc_std']:.4f} | "
                f"{row['nsd_mean']:.4f} ± {row['nsd_std']:.4f} | "
                f"{row['hd95_mm_mean']:.2f} ± {row['hd95_mm_std']:.2f} |"
            )
        ds_t2_md.write_text("\n".join(ds_lines) + "\n", encoding="utf-8")

    return {
        "arch": arch,
        "folds_evaluated": target_folds,
        "total_eval_samples": len(per_sample_df),
        "best_fold_ckpt": str(best_fold_ckpt) if best_fold_ckpt else None,
        "per_fold_csv": str(per_fold_csv),
        "table2_csv": str(t2_csv),
        "table2_md": str(t2_md),
    }
