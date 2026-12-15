"""Parallel radiomics extraction and strict in-fold ICC + correlation feature selection."""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .extractor import extract_patient_radiomics

logger = logging.getLogger(__name__)


def compute_icc_2_1(x: np.ndarray, y: np.ndarray) -> float:
    """Compute two-way random, single-measure absolute-agreement ICC(2,1)."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    n = int(len(a))
    if n < 3:
        return 0.0

    mat = np.column_stack([a, b])
    k = 2.0
    grand_mean = float(np.mean(mat))
    row_means = np.mean(mat, axis=1)
    col_means = np.mean(mat, axis=0)

    ss_total = float(np.sum((mat - grand_mean) ** 2))
    if ss_total < 1e-12:
        return 1.0 if np.allclose(a, b) else 0.0

    ss_rows = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_cols = float(n * np.sum((col_means - grand_mean) ** 2))
    ss_err = max(0.0, ss_total - ss_rows - ss_cols)

    ms_rows = ss_rows / max(n - 1.0, 1.0)
    ms_cols = ss_cols / max(k - 1.0, 1.0)
    ms_err = ss_err / max((n - 1.0) * (k - 1.0), 1.0)

    denom = ms_rows + (k - 1.0) * ms_err + (k / n) * (ms_cols - ms_err)
    if abs(denom) < 1e-12:
        return 0.0
    return float(np.clip((ms_rows - ms_err) / denom, -1.0, 1.0))


def select_stable_features_in_fold(
    train_orig_df: pd.DataFrame,
    train_pert_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    icc_threshold: float = 0.85,
    corr_threshold: float = 0.90,
    min_features: int = 8,
) -> dict[str, Any]:
    """Run spatial ICC stability filtering and redundancy pruning strictly inside training fold."""
    # Align original and perturbed rows on (patient_id, node_name)
    merged = pd.merge(
        train_orig_df[["patient_id", "node_name"] + feature_cols],
        train_pert_df[["patient_id", "node_name"] + feature_cols],
        on=["patient_id", "node_name"],
        suffixes=("_orig", "_pert"),
    )

    icc_scores: dict[str, float] = {}
    for col in feature_cols:
        if not merged.empty:
            icc_scores[col] = compute_icc_2_1(
                merged[f"{col}_orig"].to_numpy(dtype=np.float64),
                merged[f"{col}_pert"].to_numpy(dtype=np.float64),
            )
        else:
            icc_scores[col] = 1.0

    # Filter out zero-variance features in train_orig_df
    valid_feats = [
        c
        for c in feature_cols
        if float(np.nanstd(train_orig_df[c].to_numpy(dtype=np.float64))) > 1e-9
    ]
    if not valid_feats:
        valid_feats = list(feature_cols)

    stable_feats = [c for c in valid_feats if icc_scores.get(c, 0.0) >= icc_threshold]
    if len(stable_feats) < min(min_features, len(valid_feats)):
        ranked = sorted(valid_feats, key=lambda c: icc_scores.get(c, 0.0), reverse=True)
        stable_feats = ranked[: min(min_features, len(ranked))]

    # Redundancy pruning (|r| > corr_threshold), keeping higher-ICC feature first
    stable_sorted = sorted(stable_feats, key=lambda c: icc_scores.get(c, 0.0), reverse=True)
    corr_mat = (
        train_orig_df[stable_sorted].fillna(0.0).corr(method="pearson").abs()
        if len(stable_sorted) > 1
        else pd.DataFrame(index=stable_sorted, columns=stable_sorted, data=1.0)
    )

    kept: list[str] = []
    dropped_corr: list[str] = []
    for feat in stable_sorted:
        is_redundant = any(
            float(corr_mat.loc[feat, prev]) > corr_threshold for prev in kept
        )
        if is_redundant:
            dropped_corr.append(feat)
        else:
            kept.append(feat)

    return {
        "selected_features": kept,
        "icc_scores": {k: round(float(v), 4) for k, v in icc_scores.items()},
        "n_initial": len(feature_cols),
        "n_stable_icc": len(stable_feats),
        "n_selected_final": len(kept),
        "dropped_redundant": dropped_corr,
    }


def _radiomics_worker(task: dict[str, Any]) -> list[dict[str, Any]]:
    return extract_patient_radiomics(
        patient_id=task["patient_id"],
        dataset=task["dataset"],
        modality=task["modality"],
        image_nii=Path(task["image_nii_path"]),
        canonical_mask_nii=Path(task["canonical_mask_path"]),
        base_mask_nii=Path(task["base_mask_path"]) if task.get("base_mask_path") else None,
        compute_perturbed=bool(task["compute_perturbed"]),
        prefer_pyradiomics=bool(task.get("prefer_pyradiomics", True)),
    )


def run_radiomics_extraction_and_selection(
    data_root: Path,
    *,
    workers: int | None = None,
    icc_threshold: float = 0.85,
    corr_threshold: float = 0.90,
    prefer_pyradiomics: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract per-vertebra trabecular/cortical radiomics and run leak-free in-fold selection."""
    data_root = Path(data_root)
    prep_root = data_root / "preprocessed"
    harm_csv = prep_root / "harmonized_segmentation_manifest.csv"
    splits_json = prep_root / "splits" / "patient_splits.json"
    clean_csv = prep_root / "preprocessed_manifest_clean.csv"

    if not harm_csv.exists():
        raise FileNotFoundError(f"Harmonized segmentation manifest not found: {harm_csv}")
    if not splits_json.exists():
        raise FileNotFoundError(f"Patient splits JSON not found: {splits_json}")

    out_dir = data_root / "outputs" / "phase2" / "radiomics"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rad_csv = out_dir / "radiomics_raw_per_vertebra.csv"

    splits_data = json.loads(splits_json.read_text(encoding="utf-8"))
    holdout_set = set(splits_data["holdout_patients"])
    harm_df = pd.read_csv(harm_csv)
    harm_df = harm_df[
        harm_df["canonical_mask_path"].fillna("").astype(str).map(
            lambda p: bool(p) and Path(p).exists()
        )
    ].copy()

    if raw_rad_csv.exists() and not overwrite:
        logger.info("Using cached raw radiomics table: %s", raw_rad_csv)
        rad_df = pd.read_csv(raw_rad_csv)
    else:
        tasks: list[dict[str, Any]] = []
        # Compute spatial perturbation for development patients only (for in-fold ICC)
        dev_patients = sorted(set(harm_df["patient_id"].astype(str)) - holdout_set)
        pert_pids = set(dev_patients[:60])

        for _, row in harm_df.iterrows():
            pid = str(row["patient_id"])
            tasks.append(
                {
                    "patient_id": pid,
                    "dataset": str(row["dataset"]),
                    "modality": str(row["modality"]),
                    "image_nii_path": str(row["image_nii_path"]),
                    "canonical_mask_path": str(row["canonical_mask_path"]),
                    "base_mask_path": str(row.get("base_mask_path", "") or ""),
                    "compute_perturbed": pid in pert_pids,
                    "prefer_pyradiomics": prefer_pyradiomics,
                }
            )

        max_workers = workers if workers and workers > 0 else min(4, max(1, os.cpu_count() or 2))
        all_rows: list[dict[str, Any]] = []

        if tasks:
            src_dir = str(Path(__file__).resolve().parents[2])
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            py_path = os.environ.get("PYTHONPATH", "")
            if src_dir not in py_path.split(os.pathsep):
                os.environ["PYTHONPATH"] = f"{src_dir}{os.pathsep}{py_path}" if py_path else src_dir
            for thr_var in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ):
                os.environ.setdefault(thr_var, "1")

            try:
                pool_cm = ProcessPoolExecutor(
                    max_workers=max_workers,
                    mp_context=multiprocessing.get_context("spawn"),
                )
            except TypeError:
                pool_cm = ProcessPoolExecutor(max_workers=max_workers)
            with pool_cm as pool:
                futs = {pool.submit(_radiomics_worker, t): t for t in tasks}
                for done_idx, fut in enumerate(
                    tqdm(
                        as_completed(futs),
                        total=len(futs),
                        desc="Phase2 IBSI Radiomics",
                        unit="scan",
                    ),
                    start=1,
                ):
                    t = futs[fut]
                    try:
                        all_rows.extend(fut.result())
                    except Exception as exc:
                        logger.warning(
                            "Radiomics failed for %s: %s", t["patient_id"], exc
                        )
                    if done_idx % 50 == 0 or done_idx == len(futs):
                        print(f"[Radiomics] {done_idx}/{len(futs)} scans selesai", flush=True)

        rad_df = pd.DataFrame(all_rows)
        if not rad_df.empty and clean_csv.exists():
            cl_df = pd.read_csv(clean_csv)[
                ["patient_id", "label_fragility", "label_instability", "sins_radiographic"]
            ].drop_duplicates("patient_id")
            rad_df = rad_df.merge(cl_df, on="patient_id", how="left")
        rad_df.to_csv(raw_rad_csv, index=False)

    if rad_df.empty:
        raise ValueError("Radiomics extraction produced 0 feature rows.")

    meta_cols = {
        "patient_id",
        "dataset",
        "modality",
        "node_name",
        "centroid_x_mm",
        "centroid_y_mm",
        "centroid_z_mm",
        "d_canal_min_mm",
        "is_perturbed",
        "label_fragility",
        "label_instability",
        "sins_radiographic",
    }
    feature_cols = [
        c
        for c in rad_df.columns
        if c not in meta_cols and pd.api.types.is_numeric_dtype(rad_df[c])
    ]

    orig_df = rad_df[rad_df["is_perturbed"] == 0].copy()
    pert_df = rad_df[rad_df["is_perturbed"] == 1].copy()

    # In-fold stability & redundancy selection + scaler fit ONLY on train_patients
    fold_reports: dict[str, Any] = {}
    for fold_id, fold_spec in sorted(splits_data["folds"].items()):
        train_pids = set(fold_spec["train_patients"])
        val_pids = set(fold_spec["val_patients"])

        train_orig = orig_df[orig_df["patient_id"].isin(train_pids)].copy()
        train_pert = pert_df[pert_df["patient_id"].isin(train_pids)].copy()
        val_orig = orig_df[orig_df["patient_id"].isin(val_pids)].copy()
        holdout_orig = orig_df[orig_df["patient_id"].isin(holdout_set)].copy()

        if train_orig.empty:
            continue

        sel_info = select_stable_features_in_fold(
            train_orig,
            train_pert,
            feature_cols,
            icc_threshold=icc_threshold,
            corr_threshold=corr_threshold,
        )
        sel_cols = sel_info["selected_features"]

        scaler = StandardScaler()
        train_X = scaler.fit_transform(train_orig[sel_cols].fillna(0.0).to_numpy())
        train_out = train_orig.copy()
        train_out[sel_cols] = train_X
        train_out.to_csv(out_dir / f"radiomics_fold_{fold_id}_train.csv", index=False)

        if not val_orig.empty:
            val_out = val_orig.copy()
            val_out[sel_cols] = scaler.transform(val_orig[sel_cols].fillna(0.0).to_numpy())
            val_out.to_csv(out_dir / f"radiomics_fold_{fold_id}_val.csv", index=False)

        if not holdout_orig.empty:
            hold_out = holdout_orig.copy()
            hold_out[sel_cols] = scaler.transform(holdout_orig[sel_cols].fillna(0.0).to_numpy())
            hold_out.to_csv(out_dir / f"radiomics_fold_{fold_id}_holdout.csv", index=False)

        (out_dir / f"selected_features_fold_{fold_id}.json").write_text(
            json.dumps(sel_info, indent=2), encoding="utf-8"
        )
        fold_reports[fold_id] = {
            "n_initial": sel_info["n_initial"],
            "n_stable_icc": sel_info["n_stable_icc"],
            "n_selected_final": sel_info["n_selected_final"],
            "train_nodes": int(len(train_orig)),
            "val_nodes": int(len(val_orig)),
            "holdout_nodes": int(len(holdout_orig)),
        }

    stability_report = {
        "raw_radiomics_csv": str(raw_rad_csv),
        "total_vertebra_nodes": int(len(orig_df)),
        "unique_patients": int(orig_df["patient_id"].nunique()),
        "icc_threshold": icc_threshold,
        "corr_threshold": corr_threshold,
        "folds": fold_reports,
    }
    report_path = out_dir / "radiomics_stability_report.json"
    report_path.write_text(json.dumps(stability_report, indent=2), encoding="utf-8")
    return stability_report
