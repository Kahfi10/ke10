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
    in_channels: int = 1,
    out_channels: int = 4,
    patch_size: tuple[int, int, int] = (64, 64, 64),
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


def _load_crop_sample(npz_path: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(npz_path) as data:
        return data["image"].astype(np.float32, copy=False), data["label"].astype(np.uint8, copy=False)


def _sample_pos_neg_patch(
    image: np.ndarray,
    label: np.ndarray,
    patch_size: tuple[int, int, int],
    rng: np.random.Generator,
    *,
    pos_prob: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample one 3D patch (C=1, X, Y, Z) biased toward spine/canal/sacrum foreground."""
    shape = image.shape
    pz, py, px = patch_size
    max_z = max(0, shape[0] - pz)
    max_y = max(0, shape[1] - py)
    max_x = max(0, shape[2] - px)

    fg_coords = np.argwhere(label > 0)
    if len(fg_coords) > 0 and rng.random() < pos_prob:
        center = fg_coords[int(rng.integers(0, len(fg_coords)))]
        z0 = int(np.clip(center[0] - pz // 2 + int(rng.integers(-8, 9)), 0, max_z))
        y0 = int(np.clip(center[1] - py // 2 + int(rng.integers(-8, 9)), 0, max_y))
        x0 = int(np.clip(center[2] - px // 2 + int(rng.integers(-8, 9)), 0, max_x))
    else:
        z0 = int(rng.integers(0, max_z + 1)) if max_z > 0 else 0
        y0 = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
        x0 = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0

    p_img = image[z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px]
    p_lbl = label[z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px]

    # Lightweight random axis flip & intensity scale augmentation
    if rng.random() < 0.5:
        p_img = p_img[::-1].copy()
        p_lbl = p_lbl[::-1].copy()
    if rng.random() < 0.3:
        scale = float(rng.uniform(0.9, 1.1))
        p_img = p_img * scale

    return p_img[None, ...], p_lbl[None, ...]


def _predict_crop_volume(
    model: Any,
    img_np: np.ndarray,
    *,
    device: str,
    patch_size: tuple[int, int, int],
    use_amp: bool,
) -> np.ndarray:
    import torch
    from monai.inferers import sliding_window_inference  # type: ignore[import-not-found]

    tensor_in = torch.from_numpy(img_np[None, None, ...]).to(device)
    with torch.no_grad():
        if use_amp and device == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = sliding_window_inference(
                    tensor_in,
                    roi_size=patch_size,
                    sw_batch_size=2,
                    predictor=model,
                    overlap=0.25,
                    sw_device=device,
                    device="cpu",
                )
        else:
            logits = sliding_window_inference(
                tensor_in,
                roi_size=patch_size,
                sw_batch_size=2,
                predictor=model,
                overlap=0.25,
                sw_device=device,
                device="cpu",
            )
    pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.int32)
    del tensor_in, logits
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
        pred = _predict_crop_volume(
            model, img_np, device=device, patch_size=patch_size, use_amp=use_amp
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
        pred = _predict_crop_volume(
            model, img_np, device=device, patch_size=patch_size, use_amp=use_amp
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


def _summarize_table2(per_sample_df: pd.DataFrame) -> pd.DataFrame:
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
    for split_name, grp in per_sample_df.groupby("eval_split"):
        for struct_name, c_dsc, c_nsd, c_hd in metric_cols:
            summary_rows.append(
                {
                    "split": str(split_name),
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
    return pd.DataFrame(summary_rows)


def train_and_evaluate_segmentation(
    data_root: Path,
    *,
    arch: str = "swinunetr",
    folds: list[int] | None = None,
    max_epochs: int = 25,
    lr: float = 3e-4,
    patch_size: tuple[int, int, int] = (64, 64, 64),
    allow_cpu: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Train 5-fold 3D segmentation backbone on pre-cropped spine ROIs and export Table 2."""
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
            arch=arch, out_channels=len(CANONICAL_LABELS), patch_size=patch_size
        ).to(device)
        loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs))

        writer = (
            tb_writer_cls(log_dir=str(persist_runs / f"seg_{arch}_fold_{fold_id}"))
            if tb_writer_cls
            else None
        )
        best_val_dsc = -1.0
        eval_interval = max(1, min(5, max_epochs))

        print(
            f"[Fold {fold_id}] Starting {arch} on pre-cropped ROIs: train={len(train_records)}, val={len(val_records)}, patch={patch_size}",
            flush=True,
        )
        if use_amp:
            torch.cuda.reset_peak_memory_stats()

        for epoch in range(1, max_epochs + 1):
            model.train()
            order = rng.permutation(len(train_records))
            epoch_loss = 0.0
            step_cnt = 0
            optimizer.zero_grad(set_to_none=True)

            for idx_pos, rec_idx in enumerate(order, start=1):
                rec = train_records[int(rec_idx)]
                img_np, lbl_np = _load_crop_sample(rec["npz_path"])
                for _ in range(patches_per_scan):
                    p_img, p_lbl = _sample_pos_neg_patch(img_np, lbl_np, patch_size, rng)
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
            arch=arch, out_channels=len(CANONICAL_LABELS), patch_size=patch_size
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

    table2_df = _summarize_table2(per_sample_df)
    table2_df.to_csv(t2_csv, index=False)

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

    return {
        "arch": arch,
        "folds_evaluated": target_folds,
        "total_eval_samples": len(per_sample_df),
        "best_fold_ckpt": str(best_fold_ckpt) if best_fold_ckpt else None,
        "per_fold_csv": str(per_fold_csv),
        "table2_csv": str(t2_csv),
        "table2_md": str(t2_md),
    }
