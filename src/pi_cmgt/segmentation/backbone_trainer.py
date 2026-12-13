"""5-fold MONAI 3D SwinUNETR / SegResNet segmentation trainer (10 GB VRAM-safe, BF16)."""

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


def _build_monai_transforms(patch_size: tuple[int, int, int], *, is_train: bool) -> Any:
    from monai.transforms import (  # type: ignore[import-not-found]
        Compose,
        EnsureChannelFirstd,
        EnsureTyped,
        LoadImaged,
        Orientationd,
        RandCropByPosNegLabeld,
        RandFlipd,
        RandScaleIntensityd,
        SpatialPadd,
    )

    common = [
        LoadImaged(keys=["image", "label"], image_only=True),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        SpatialPadd(keys=["image", "label"], spatial_size=patch_size),
    ]
    if is_train:
        common.extend(
            [
                RandCropByPosNegLabeld(
                    keys=["image", "label"],
                    label_key="label",
                    spatial_size=patch_size,
                    pos=2,
                    neg=1,
                    num_samples=1,
                    image_key="image",
                    image_threshold=0,
                    allow_smaller=True,
                ),
                RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
                RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.3),
            ]
        )
    common.append(EnsureTyped(keys=["image", "label"]))
    return Compose(common)


def _evaluate_loader(
    model: Any,
    loader: Any,
    *,
    device: str,
    patch_size: tuple[int, int, int],
    use_amp: bool,
) -> list[dict[str, Any]]:
    import torch
    from monai.inferers import sliding_window_inference  # type: ignore[import-not-found]

    model.eval()
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            img = batch["image"].to(device)
            gt = batch["label"][0, 0].cpu().numpy().astype(np.int32)
            pid = str(batch["patient_id"][0])
            ds = str(batch["dataset"][0])

            if use_amp and device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = sliding_window_inference(
                        img, roi_size=patch_size, sw_batch_size=1, predictor=model, overlap=0.25
                    )
            else:
                logits = sliding_window_inference(
                    img, roi_size=patch_size, sw_batch_size=1, predictor=model, overlap=0.25
                )
            pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.int32)
            m = compute_segmentation_metrics(pred, gt)
            rows.append(
                {
                    "patient_id": pid,
                    "dataset": ds,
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
    max_epochs: int = 15,
    lr: float = 2e-4,
    patch_size: tuple[int, int, int] = (64, 64, 64),
    allow_cpu: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Train 5-fold 3D segmentation backbone with strict patient splits and export Table 2."""
    import torch
    from monai.data import DataLoader, Dataset  # type: ignore[import-not-found]
    from monai.losses import DiceCELoss  # type: ignore[import-not-found]

    device = require_cuda(allow_cpu=allow_cpu)
    use_amp = device == "cuda"
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except RuntimeError:
        pass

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
    # Train & evaluate Table 2 strictly on expert-annotated spine cohorts (SPIDER + Spine-Mets-CT-SEG)
    expert_df = harm_df[harm_df["dataset"].isin(["spider", "spine_mets_ct_seg"])].copy()
    if not expert_df.empty:
        harm_df = expert_df
    if harm_df.empty:
        raise ValueError("No valid harmonized canonical masks found for segmentation training.")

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

    def _rows_to_records(sub_df: pd.DataFrame) -> list[dict[str, Any]]:
        return [
            {
                "image": str(r["image_nii_path"]),
                "label": str(r["canonical_mask_path"]),
                "patient_id": str(r["patient_id"]),
                "dataset": str(r["dataset"]),
            }
            for _, r in sub_df.iterrows()
        ]

    train_tf = _build_monai_transforms(patch_size, is_train=True)
    eval_tf = _build_monai_transforms(patch_size, is_train=False)

    all_eval_rows: list[dict[str, Any]] = []
    best_fold_ckpt: Path | None = None
    best_overall_dsc = -1.0

    for fold_id in target_folds:
        fold_key = str(fold_id)
        fold_spec = splits_data["folds"][fold_key]
        train_pids = set(fold_spec["train_patients"])
        val_pids = set(fold_spec["val_patients"])

        fold_ckpt = ckpt_dir / f"seg_{arch}_fold_{fold_id}_best.pt"
        fold_eval_csv = out_dir / f"seg_{arch}_fold_{fold_id}_val.csv"

        train_records = _rows_to_records(harm_df[harm_df["patient_id"].isin(train_pids)])
        val_records = _rows_to_records(harm_df[harm_df["patient_id"].isin(val_pids)])

        if not train_records or not val_records:
            logger.warning("Skipping fold %d: empty train (%d) or val (%d)", fold_id, len(train_records), len(val_records))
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

        torch.manual_seed(42 + fold_id)
        model = build_segmentation_model(arch=arch, out_channels=len(CANONICAL_LABELS), patch_size=patch_size).to(device)
        loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs))

        train_ds = Dataset(data=train_records, transform=train_tf)
        val_ds = Dataset(data=val_records, transform=eval_tf)
        # num_workers=0 avoids Docker /dev/shm shared-memory exhaustion (errno 28)
        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

        writer = tb_writer_cls(log_dir=str(persist_runs / f"seg_{arch}_fold_{fold_id}")) if tb_writer_cls else None
        best_val_dsc = -1.0
        best_val_rows: list[dict[str, Any]] = []
        eval_interval = max(1, min(5, max_epochs))
        max_label_id = len(CANONICAL_LABELS) - 1

        print(
            f"[Fold {fold_id}] Starting {arch} training: train={len(train_records)} scans, val={len(val_records)} scans, patch={patch_size}",
            flush=True,
        )
        grad_accum_steps = 2
        if use_amp:
            torch.cuda.reset_peak_memory_stats()

        for epoch in range(1, max_epochs + 1):
            model.train()
            epoch_loss = 0.0
            steps = 0
            optimizer.zero_grad(set_to_none=True)
            for batch in train_loader:
                imgs = batch["image"].to(device)
                lbls = batch["label"].to(device).long().clamp(0, max_label_id)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        preds = model(imgs)
                        loss = loss_fn(preds, lbls) / grad_accum_steps
                else:
                    preds = model(imgs)
                    loss = loss_fn(preds, lbls) / grad_accum_steps
                loss.backward()
                steps += 1
                if steps % grad_accum_steps == 0 or steps == len(train_loader):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                epoch_loss += float(loss.detach().cpu()) * grad_accum_steps
                del imgs, lbls, preds, loss
                if epoch == 1 and steps % 50 == 0:
                    print(
                        f"[Fold {fold_id}] Epoch 1 progress: {steps}/{len(train_loader)} scans",
                        flush=True,
                    )
            scheduler.step()
            avg_loss = epoch_loss / max(1, steps)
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
                val_rows = _evaluate_loader(
                    model, val_loader, device=device, patch_size=patch_size, use_amp=use_amp
                )
                mean_dsc = float(np.nanmean([r["mean_dsc"] for r in val_rows]))
                if writer:
                    writer.add_scalar("val/mean_dsc", mean_dsc, epoch)
                logger.info(
                    "Fold %d Epoch %d/%d | loss=%.4f | val_DSC=%.4f",
                    fold_id,
                    epoch,
                    max_epochs,
                    avg_loss,
                    mean_dsc,
                )
                if mean_dsc > best_val_dsc or best_val_dsc < 0:
                    best_val_dsc = mean_dsc
                    best_val_rows = val_rows
                    torch.save(model.state_dict(), fold_ckpt)

        if writer:
            writer.close()

        for r in best_val_rows:
            r["fold"] = fold_id
            r["eval_split"] = "cv_val"
        pd.DataFrame(best_val_rows).to_csv(fold_eval_csv, index=False)
        all_eval_rows.extend(best_val_rows)

        if best_val_dsc > best_overall_dsc:
            best_overall_dsc = best_val_dsc
            best_fold_ckpt = fold_ckpt

        if device == "cuda":
            torch.cuda.empty_cache()

    # Locked Hold-out Test Evaluation using best CV fold checkpoint
    holdout_pids = set(splits_data["holdout_patients"])
    holdout_records = _rows_to_records(harm_df[harm_df["patient_id"].isin(holdout_pids)])
    if holdout_records and best_fold_ckpt is not None and best_fold_ckpt.exists():
        model = build_segmentation_model(arch=arch, out_channels=len(CANONICAL_LABELS), patch_size=patch_size).to(device)
        model.load_state_dict(torch.load(best_fold_ckpt, map_location=device, weights_only=True))
        holdout_ds = Dataset(data=holdout_records, transform=eval_tf)
        holdout_loader = DataLoader(holdout_ds, batch_size=1, shuffle=False, num_workers=0)
        holdout_rows = _evaluate_loader(
            model, holdout_loader, device=device, patch_size=patch_size, use_amp=use_amp
        )
        for r in holdout_rows:
            r["fold"] = -1
            r["eval_split"] = "holdout_test"
        all_eval_rows.extend(holdout_rows)
        if device == "cuda":
            torch.cuda.empty_cache()

    per_sample_df = pd.DataFrame(all_eval_rows)
    per_fold_csv = out_dir / "segmentation_metrics_per_fold.csv"
    per_sample_df.to_csv(per_fold_csv, index=False)

    table2_df = _summarize_table2(per_sample_df)
    t2_csv = out_dir / "table2_segmentation_summary.csv"
    t2_md = out_dir / "table2_segmentation_summary.md"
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
