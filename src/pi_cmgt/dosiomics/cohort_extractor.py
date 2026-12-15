"""Parallel 3D virtual dosiomics and EQD2 feature extraction across anatomical spine cohorts."""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm

from pi_cmgt.radiomics.extractor import _mask_bbox, extract_vertebra_instances

from .virtual_dose import (
    build_anatomical_target_proxy,
    compute_dose_gradient_magnitude,
    compute_eqd2_map,
    compute_virtual_dose_field,
    extract_dose_node_features,
)

logger = logging.getLogger(__name__)

DEFAULT_FRACTIONS: tuple[int, ...] = (15, 20, 25, 30)


def extract_patient_virtual_dosiomics(
    *,
    patient_id: str,
    dataset: str,
    canonical_mask_nii: Path,
    base_mask_nii: Path | None = None,
    mu_eff: float,
    alpha_spare: float,
    sigma_canal: float,
    dose_per_fx_gy: float = 2.0,
    fractions: tuple[int, ...] = DEFAULT_FRACTIONS,
    alpha_beta: float = 3.0,
) -> list[dict[str, Any]]:
    """Extract protocol-specific virtual dose and EQD2 features per vertebra for one scan."""
    canon_nii = nib.load(str(canonical_mask_nii))
    spacing = tuple(float(abs(v)) for v in canon_nii.header.get_zooms()[:3])
    canon_arr = np.asarray(canon_nii.get_fdata(dtype=np.float32), dtype=np.int32)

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

    glo, ghi = _mask_bbox(fg_union, margin=6)
    slc_global = (slice(glo[0], ghi[0]), slice(glo[1], ghi[1]), slice(glo[2], ghi[2]))
    canon_arr = canon_arr[slc_global]
    if raw_arr is not None:
        raw_arr = raw_arr[slc_global]

    target_proxy = build_anatomical_target_proxy(
        canon_arr, dataset=dataset, spacing_mm=spacing
    )
    if not np.any(target_proxy):
        return []

    canal_mask = canon_arr == 2
    base_field = compute_virtual_dose_field(
        [(target_proxy, 1.0)],
        canal_mask=canal_mask if np.any(canal_mask) else None,
        mu_eff=mu_eff,
        alpha_spare=alpha_spare,
        sigma_canal=sigma_canal,
        spacing_mm=spacing,
    )
    base_grad = compute_dose_gradient_magnitude(base_field, spacing_mm=spacing)

    instances = extract_vertebra_instances(
        canon_arr, raw_mask=raw_arr, sidecar_json=sidecar, dataset=dataset
    )

    rows: list[dict[str, Any]] = []
    for inst in instances:
        v_mask = inst["mask"]
        if not np.any(v_mask):
            continue
        b_vals = base_field[v_mask]
        g_vals = base_grad[v_mask]
        target_frac = float(np.mean(target_proxy[v_mask]))

        row: dict[str, Any] = {
            "patient_id": patient_id,
            "dataset": dataset,
            "node_name": inst["node_name"],
            "in_target_proxy_frac": round(target_frac, 4),
        }
        for n_fx in fractions:
            presc_gy = float(n_fx) * float(dose_per_fx_gy)
            dose_vals = presc_gy * b_vals
            grad_vals = presc_gy * g_vals
            eqd2_vals = compute_eqd2_map(
                dose_vals, n_fractions=int(n_fx), alpha_beta=alpha_beta
            )
            row.update(
                extract_dose_node_features(
                    dose_vals,
                    eqd2_vals,
                    grad_vals,
                    prefix=f"fx{int(n_fx)}_",
                )
            )
        rows.append(row)

    return rows


def _dosiomics_worker(task: dict[str, Any]) -> list[dict[str, Any]]:
    return extract_patient_virtual_dosiomics(
        patient_id=task["patient_id"],
        dataset=task["dataset"],
        canonical_mask_nii=Path(task["canonical_mask_path"]),
        base_mask_nii=Path(task["base_mask_path"]) if task.get("base_mask_path") else None,
        mu_eff=float(task["mu_eff"]),
        alpha_spare=float(task["alpha_spare"]),
        sigma_canal=float(task["sigma_canal"]),
        dose_per_fx_gy=float(task["dose_per_fx_gy"]),
        fractions=tuple(int(f) for f in task["fractions"]),
        alpha_beta=float(task["alpha_beta"]),
    )


def run_cohort_virtual_dosiomics(
    data_root: Path,
    *,
    calibrated_params: dict[str, Any],
    alpha_beta: float = 3.0,
    dose_per_fx_gy: float = 2.0,
    fractions: tuple[int, ...] = DEFAULT_FRACTIONS,
    workers: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Compute calibrated virtual dosiomics & EQD2 across all anatomical spine patients."""
    data_root = Path(data_root)
    prep_root = data_root / "preprocessed"
    harm_csv = prep_root / "harmonized_segmentation_manifest.csv"
    if not harm_csv.exists():
        raise FileNotFoundError(f"Harmonized segmentation manifest not found: {harm_csv}")

    out_dir = data_root / "outputs" / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)
    dos_csv = out_dir / "virtual_dosiomics_per_vertebra.csv"
    dos_summary_json = out_dir / "virtual_dosiomics_summary.json"

    if dos_csv.exists() and dos_summary_json.exists() and not overwrite:
        logger.info("Using cached virtual dosiomics table: %s", dos_csv)
        return json.loads(dos_summary_json.read_text(encoding="utf-8"))

    harm_df = pd.read_csv(harm_csv)
    harm_df = harm_df[
        harm_df["canonical_mask_path"].fillna("").astype(str).map(
            lambda p: bool(p) and Path(p).exists()
        )
    ].copy()
    if harm_df.empty:
        raise ValueError("No valid harmonized canonical masks found for virtual dosiomics.")

    mu_eff = float(calibrated_params["mu_eff"])
    alpha_spare = float(calibrated_params["alpha_spare"])
    sigma_canal = float(calibrated_params["sigma_canal"])

    tasks: list[dict[str, Any]] = []
    for _, row in harm_df.iterrows():
        tasks.append(
            {
                "patient_id": str(row["patient_id"]),
                "dataset": str(row["dataset"]),
                "canonical_mask_path": str(row["canonical_mask_path"]),
                "base_mask_path": str(row.get("base_mask_path", "") or ""),
                "mu_eff": mu_eff,
                "alpha_spare": alpha_spare,
                "sigma_canal": sigma_canal,
                "dose_per_fx_gy": float(dose_per_fx_gy),
                "fractions": list(fractions),
                "alpha_beta": float(alpha_beta),
            }
        )

    max_workers = workers if workers and workers > 0 else min(8, max(1, os.cpu_count() or 2))
    src_dir = str(Path(__file__).resolve().parents[2])
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    py_path = os.environ.get("PYTHONPATH", "")
    if src_dir not in py_path.split(os.pathsep):
        os.environ["PYTHONPATH"] = f"{src_dir}{os.pathsep}{py_path}" if py_path else src_dir
    for thr_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(thr_var, "1")

    all_rows: list[dict[str, Any]] = []
    try:
        pool_cm = ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
    except TypeError:
        pool_cm = ProcessPoolExecutor(max_workers=max_workers)

    with pool_cm as pool:
        futs = {pool.submit(_dosiomics_worker, t): t for t in tasks}
        for fut in tqdm(
            as_completed(futs),
            total=len(futs),
            desc="Phase3 Virtual Dosiomics",
            unit="scan",
        ):
            t = futs[fut]
            try:
                all_rows.extend(fut.result())
            except Exception as exc:
                logger.warning("Virtual dosiomics failed for %s: %s", t["patient_id"], exc)

    dos_df = pd.DataFrame(all_rows)
    if dos_df.empty:
        raise ValueError("Virtual dosiomics extraction produced 0 vertebra rows.")
    # Deduplicate if multiple representative series share (patient_id, node_name)
    dos_df = dos_df.drop_duplicates(subset=["patient_id", "node_name"], keep="first").reset_index(
        drop=True
    )
    dos_df.to_csv(dos_csv, index=False)

    summary = {
        "dosiomics_csv": str(dos_csv),
        "total_vertebra_nodes": int(len(dos_df)),
        "unique_patients": int(dos_df["patient_id"].nunique()),
        "fractions": [int(f) for f in fractions],
        "alpha_beta_gy": float(alpha_beta),
        "calibrated_params": {
            "mu_eff": mu_eff,
            "alpha_spare": alpha_spare,
            "sigma_canal": sigma_canal,
        },
        "fx25_eqd2_mean_gy": round(float(dos_df["fx25_eqd2_mean_gy"].mean()), 3)
        if "fx25_eqd2_mean_gy" in dos_df.columns
        else None,
        "fx30_eqd2_mean_gy": round(float(dos_df["fx30_eqd2_mean_gy"].mean()), 3)
        if "fx30_eqd2_mean_gy" in dos_df.columns
        else None,
    }
    dos_summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
