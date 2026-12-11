"""Parallel Phase 1 preprocessing orchestrator, ground-truth parser, and split runner."""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm

from pi_cmgt.data.splitting import create_patient_level_splits

from .longitudinal_reg import group_cc_longitudinal_studies, register_deformable_pair
from .volume_ops import (
    convert_dicom_seg_to_nifti,
    convert_dicom_series_to_nifti,
    convert_rtstruct_to_nifti,
    convert_spider_case,
)

logger = logging.getLogger(__name__)


def _discover_spider_tasks(
    raw_dir: Path,
    out_dir: Path,
    target_spacing: tuple[float, float, float],
    apply_n4: bool,
    overwrite: bool,
) -> list[dict[str, Any]]:
    if not raw_dir.exists():
        return []
    mha_files = sorted(p for p in raw_dir.rglob("*.mha") if p.is_file())
    masks = {
        p.stem.replace("_mask", ""): p
        for p in mha_files
        if "mask" in p.stem.lower() or "masks" in str(p.parent).lower()
    }
    images = [
        p
        for p in mha_files
        if "mask" not in p.stem.lower() and "masks" not in str(p.parent).lower()
    ]

    tasks: list[dict[str, Any]] = []
    for img_path in images:
        stem = img_path.stem
        patient_id = stem.split("_")[0]
        mask_path = masks.get(stem)
        out_img = out_dir / "spider" / patient_id / f"{stem}_img.nii.gz"
        out_msk = out_dir / "spider" / patient_id / f"{stem}_mask.nii.gz" if mask_path else None
        tasks.append(
            {
                "kind": "spider",
                "dataset": "spider",
                "patient_id": f"SPIDER_{patient_id}",
                "series_uid": stem,
                "modality": "MR",
                "study_date": "",
                "image_path": str(img_path),
                "mask_path": str(mask_path) if mask_path else None,
                "out_image": str(out_img),
                "out_mask": str(out_msk) if out_msk else None,
                "target_spacing": target_spacing,
                "apply_n4": apply_n4,
                "overwrite": overwrite,
            }
        )
    return tasks


def _discover_dicom_tasks(
    dataset_key: str,
    raw_dir: Path,
    out_dir: Path,
    target_spacing: tuple[float, float, float],
    ct_window: tuple[float, float],
    apply_n4: bool,
    overwrite: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Discover 3D image series tasks and associated SEG/RTSTRUCT overlay tasks."""
    if not raw_dir.exists():
        return [], []

    study_date_map: dict[str, str] = {}
    meta_csv = raw_dir / "series_metadata.csv"
    if meta_csv.exists():
        try:
            mdf = pd.read_csv(meta_csv)
            if "SeriesInstanceUID" in mdf.columns and "StudyDate" in mdf.columns:
                for _, row in mdf.iterrows():
                    study_date_map[str(row["SeriesInstanceUID"])] = str(
                        row.get("StudyDate", "")
                    )
        except Exception as exc:
            logger.warning("Could not parse %s: %s", meta_csv, exc)

    # Locate series directories containing .dcm files fast via os.walk
    series_dirs_list: list[Path] = []
    for root_str, _, files in os.walk(raw_dir):
        if any(fname.lower().endswith(".dcm") for fname in files):
            series_dirs_list.append(Path(root_str))
    series_dirs = sorted(series_dirs_list)

    image_tasks: list[dict[str, Any]] = []
    overlay_candidates: list[dict[str, Any]] = []

    for sdir in series_dirs:
        dir_name = sdir.name
        parts = dir_name.split("_", 1)
        modality = parts[0].upper() if len(parts) == 2 else "MR"
        series_uid = parts[1] if len(parts) == 2 else dir_name
        # Resolve patient_id as first subfolder under raw_dir (excluding nested collection dir)
        rel_parts = sdir.relative_to(raw_dir).parts
        patient_raw = rel_parts[0] if rel_parts else "unknown"
        if patient_raw == dataset_key and len(rel_parts) > 1:
            patient_raw = rel_parts[1]
        patient_id = f"{dataset_key.upper()}_{patient_raw}"

        if modality in {"CT", "MR", "PT"}:
            if dataset_key == "spine_mets_ct_seg" and modality != "CT":
                continue
            out_img = out_dir / dataset_key / patient_raw / f"{modality}_{series_uid}.nii.gz"
            image_tasks.append(
                {
                    "kind": "dicom_series",
                    "dataset": dataset_key,
                    "patient_id": patient_id,
                    "raw_patient_id": patient_raw,
                    "series_uid": series_uid,
                    "modality": modality,
                    "study_date": study_date_map.get(series_uid, ""),
                    "series_dir": str(sdir),
                    "out_image": str(out_img),
                    "target_spacing": target_spacing,
                    "ct_window": ct_window,
                    "apply_n4": apply_n4,
                    "overwrite": overwrite,
                }
            )
        elif modality in {"SEG", "RTSTRUCT"}:
            dcm_files = sorted(sdir.glob("*.dcm"))
            if dcm_files:
                overlay_candidates.append(
                    {
                        "kind": "seg" if modality == "SEG" else "rtstruct",
                        "dataset": dataset_key,
                        "patient_id": patient_id,
                        "raw_patient_id": patient_raw,
                        "series_uid": series_uid,
                        "dcm_path": str(dcm_files[0]),
                        "out_mask": str(
                            out_dir / dataset_key / patient_raw / f"{modality}_{series_uid}_mask.nii.gz"
                        ),
                        "overwrite": overwrite,
                    }
                )

    return image_tasks, overlay_candidates


def _run_single_image_task(task: dict[str, Any]) -> dict[str, Any]:
    kind = task["kind"]
    if kind == "spider":
        res = convert_spider_case(
            image_mha=Path(task["image_path"]),
            mask_mha=Path(task["mask_path"]) if task.get("mask_path") else None,
            out_image_nii=Path(task["out_image"]),
            out_mask_nii=Path(task["out_mask"]) if task.get("out_mask") else None,
            target_spacing=tuple(task["target_spacing"]),
            apply_n4=bool(task["apply_n4"]),
            overwrite=bool(task["overwrite"]),
        )
        return {
            "patient_id": task["patient_id"],
            "dataset": task["dataset"],
            "modality": task["modality"],
            "series_uid": task["series_uid"],
            "study_date": task.get("study_date", ""),
            "image_nii_path": res["image_nii"],
            "mask_nii_path": res.get("mask_nii") or task.get("out_mask") or "",
            "status": res["status"],
        }

    if kind == "dicom_series":
        res = convert_dicom_series_to_nifti(
            series_dir=Path(task["series_dir"]),
            out_nii=Path(task["out_image"]),
            modality=task["modality"],
            target_spacing=tuple(task["target_spacing"]),
            ct_window=tuple(task["ct_window"]),
            apply_n4=bool(task["apply_n4"]),
            overwrite=bool(task["overwrite"]),
        )
        return {
            "patient_id": task["patient_id"],
            "dataset": task["dataset"],
            "modality": task["modality"],
            "series_uid": task["series_uid"],
            "study_date": task.get("study_date", ""),
            "image_nii_path": res["image_nii"],
            "mask_nii_path": "",
            "status": res["status"],
        }

    raise ValueError(f"Unsupported task kind: {kind}")


def _run_single_overlay_task(task: dict[str, Any]) -> dict[str, Any]:
    logger.info(
        "Converting %s mask %s -> %s",
        task["kind"],
        str(task.get("series_uid", ""))[-12:],
        Path(str(task["out_mask"])).name,
    )
    if task["kind"] == "seg":
        return convert_dicom_seg_to_nifti(
            seg_dcm_path=Path(task["dcm_path"]),
            ref_image_nii=Path(task["ref_image"]),
            out_mask_nii=Path(task["out_mask"]),
            overwrite=bool(task["overwrite"]),
        )
    return convert_rtstruct_to_nifti(
        rtstruct_dcm_path=Path(task["dcm_path"]),
        ref_image_nii=Path(task["ref_image"]),
        out_mask_nii=Path(task["out_mask"]),
        overwrite=bool(task["overwrite"]),
    )


def _run_single_registration_task(task: dict[str, Any]) -> dict[str, Any]:
    return register_deformable_pair(
        fixed_nii=Path(task["fixed_nii"]),
        moving_nii=Path(task["moving_nii"]),
        out_warped_nii=Path(task["warped_nii"]),
        overwrite=bool(task["overwrite"]),
    )


def _reg_process_worker(task: dict[str, Any], result_queue: Any) -> None:
    try:
        res = _run_single_registration_task(task)
        result_queue.put(("ok", str(res.get("status", "registered"))))
    except Exception as exc:
        result_queue.put(("err", str(exc)))


def _run_registrations_with_timeout(
    reg_tasks: list[dict[str, Any]],
    *,
    max_workers: int = 2,
    per_task_timeout: float = 180.0,
) -> dict[str, int]:
    """Run longitudinal registrations with pre-skip and a hard per-task wall-clock timeout."""
    pending = [
        t
        for t in reg_tasks
        if t.get("overwrite") or not Path(str(t["warped_nii"])).exists()
    ]
    skipped = len(reg_tasks) - len(pending)
    logger.info(
        "Longitudinal registrations: %d total, %d already exist, %d pending",
        len(reg_tasks),
        skipped,
        len(pending),
    )
    if not pending:
        return {"total": len(reg_tasks), "skipped": skipped, "completed": 0, "failed": 0}

    ctx = mp.get_context("spawn")
    worker_limit = max(1, min(max_workers, 2))
    completed = 0
    failed = 0

    with tqdm(total=len(pending), desc="Phase1 Longitudinal Reg", unit="reg") as pbar:
        for start in range(0, len(pending), worker_limit):
            batch = pending[start : start + worker_limit]
            procs: list[tuple[dict[str, Any], Any, Any, float]] = []
            for task in batch:
                logger.info(
                    "Registering %s -> %s",
                    task.get("patient_id"),
                    Path(str(task["moving_nii"])).name,
                )
                q = ctx.Queue(maxsize=1)
                proc = ctx.Process(target=_reg_process_worker, args=(task, q))
                proc.start()
                procs.append((task, proc, q, time.monotonic()))

            deadline = time.monotonic() + per_task_timeout
            for task, proc, q, _ in procs:
                remaining = max(0.1, deadline - time.monotonic())
                proc.join(timeout=remaining)
                if proc.is_alive():
                    logger.warning(
                        "Longitudinal reg timed out (>%.0fs) for %s (%s); terminating worker",
                        per_task_timeout,
                        task.get("patient_id"),
                        Path(str(task["moving_nii"])).name,
                    )
                    proc.terminate()
                    proc.join(timeout=5)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=2)
                    failed += 1
                else:
                    status = "err"
                    msg = f"exitcode={proc.exitcode}"
                    try:
                        status, msg = q.get(timeout=1.0)
                    except Exception:
                        pass
                    if status == "ok":
                        completed += 1
                    else:
                        logger.warning("Reg failed for %s: %s", task.get("patient_id"), msg)
                        failed += 1
                try:
                    q.close()
                except Exception:
                    pass
                pbar.update(1)

    return {
        "total": len(reg_tasks),
        "skipped": skipped,
        "completed": completed,
        "failed": failed,
    }


def _attach_valid_ref_images(
    overlay_candidates: list[dict[str, Any]],
    manifest_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Bind each SEG/RTSTRUCT to an existing converted 3D CT/MR NIfTI for that patient."""
    candidates_by_patient: dict[str, list[tuple[str, str, int]]] = {}
    for row in manifest_rows:
        mod = str(row.get("modality", "")).upper()
        if mod not in {"CT", "MR"}:
            continue
        img_path = Path(str(row.get("image_nii_path", "")))
        if not img_path.exists():
            continue
        size_b = img_path.stat().st_size
        candidates_by_patient.setdefault(str(row["patient_id"]), []).append(
            (mod, str(img_path), size_b)
        )

    valid_tasks: list[dict[str, Any]] = []
    for ov in overlay_candidates:
        avail = candidates_by_patient.get(str(ov["patient_id"]), [])
        if not avail:
            continue
        # Prefer CT for SEG, and largest-volume MR/CT for RTSTRUCT
        preferred_mod = "CT" if ov["kind"] == "seg" else "MR"
        matching = [item for item in avail if item[0] == preferred_mod] or avail
        best = max(matching, key=lambda item: item[2])
        ov_copy = dict(ov)
        ov_copy["ref_image"] = best[1]
        valid_tasks.append(ov_copy)
    return valid_tasks


def fetch_spine_mets_clinical(
    clinical_dir: Path,
    clinical_url: str,
    timeout: int = 60,
) -> Path:
    """Download the official TCIA Spine-Mets-CT-SEG clinical spreadsheet if absent."""
    clinical_dir = Path(clinical_dir)
    clinical_dir.mkdir(parents=True, exist_ok=True)
    filename = Path(clinical_url.split("?", 1)[0]).name or "Spine-Mets-CT-SEG_Clinical.xlsx"
    dest_path = clinical_dir / filename
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

    resp = requests.get(
        clinical_url,
        headers={"User-Agent": "PI-CMGT-Research-Downloader/1.0"},
        timeout=timeout,
    )
    resp.raise_for_status()
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    part_path.write_bytes(resp.content)
    part_path.replace(dest_path)
    return dest_path


def _score_official_spine_mets_row(row: pd.Series) -> tuple[int, int, int]:
    """Derive anti-circularity y_frag, y_instab, and radiographic SINS from TCIA clinical row."""
    comments = str(row.get("Comments/Fractures", "") or "")
    lytic = str(row.get("Lytic", "") or "")
    mixed = str(row.get("Mixed", "") or "")
    all_lesions = str(row.get("Vertebrae with Lesions", "") or "") + " " + comments

    has_fx = bool(
        re.search(
            r"\b(fracture|fx|collapse|collapsed|crush|burst|biconcave|wedge)\b",
            comments,
            re.I,
        )
    )
    has_lytic = bool(lytic.strip() and lytic.strip().lower() != "nan")
    has_mixed = bool(mixed.strip() and mixed.strip().lower() != "nan")
    has_post = bool(
        re.search(
            r"\b(pedicle|pars|facet|lamina|spinous|transverse|posterior|soft tissue mass)\b",
            comments,
            re.I,
        )
    )
    has_osteo = bool(re.search(r"osteoporos|replaced by tumor", comments, re.I))

    y_frag = int(has_fx or has_lytic or has_osteo)

    s_lesion = 2 if has_lytic else (1 if has_mixed else 0)
    s_collapse = (
        3
        if re.search(r"burst|crush|collapsed|completely replaced", comments, re.I)
        else (2 if has_fx else 0)
    )
    s_post = (
        2
        if (
            has_post
            and re.search(r"and|multiple|soft tissue mass|posterior portion", comments, re.I)
        )
        else (1 if has_post else 0)
    )
    if re.search(r"\b(C7|T1|T11|T12|L1|L5|S1)\b", all_lesions):
        s_loc = 3
    elif re.search(r"\b(L2|L3|L4)\b", all_lesions):
        s_loc = 2
    elif re.search(r"\b(T[2-9]|T10)\b", all_lesions):
        s_loc = 1
    else:
        s_loc = 0

    sins_rad = int(s_lesion + s_collapse + s_post + s_loc)
    y_instab = int(sins_rad >= 5 or has_fx or has_post)
    return y_frag, y_instab, sins_rad


def build_spine_mets_ground_truth(
    clinical_dir: Path,
    manifest_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse Spine-Mets-CT-SEG clinical spreadsheets for anti-circularity ground-truth labels.

    Follows Feature-Target Isolation: labels (label_fragility, label_instability) are
    derived exclusively from clinical/radiological annotations in clinical_dir rather
    than from radiomics or virtual dosiomics features.
    """
    clinical_dir = Path(clinical_dir)
    out_df = manifest_df.copy()
    if "label_fragility" not in out_df.columns:
        out_df["label_fragility"] = pd.NA
    if "label_instability" not in out_df.columns:
        out_df["label_instability"] = pd.NA
    if "sins_radiographic" not in out_df.columns:
        out_df["sins_radiographic"] = pd.NA

    if not clinical_dir.exists():
        return out_df, {"status": "pending_clinical_metadata", "files_found": 0}

    spreadsheets = sorted(
        [
            p
            for p in clinical_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls"}
        ]
    )
    if not spreadsheets:
        return out_df, {"status": "pending_clinical_metadata", "files_found": 0}

    frames: list[pd.DataFrame] = []
    for spath in spreadsheets:
        if spath.suffix.lower() == ".csv":
            frames.append(pd.read_csv(spath))
        else:
            xl = pd.ExcelFile(spath)
            sheet = "Spine-Mets-CT-SEG" if "Spine-Mets-CT-SEG" in xl.sheet_names else xl.sheet_names[0]
            frames.append(xl.parse(sheet))

    clin_df = pd.concat(frames, ignore_index=True)
    cols_lower = {str(c).strip().lower(): c for c in clin_df.columns}

    pid_col = next(
        (
            cols_lower[k]
            for k in ("case", "patient_id", "patientid", "subject_id", "case_id")
            if k in cols_lower
        ),
        None,
    )
    if pid_col is None:
        logger.warning("No patient ID column found in clinical spreadsheets under %s", clinical_dir)
        return out_df, {
            "status": "unmatched_columns",
            "files_found": len(spreadsheets),
            "columns": list(clin_df.columns),
        }

    is_official_tcia = "comments/fractures" in cols_lower and "lytic" in cols_lower
    frac_col = next(
        (
            cols_lower[k]
            for k in ("fracture", "pathologic_fracture", "vertebral_collapse", "label_fragility")
            if k in cols_lower
        ),
        None,
    )
    lesion_col = next(
        (cols_lower[k] for k in ("lesion_type", "bone_lesion", "lesion_quality") if k in cols_lower),
        None,
    )
    sins_col = next(
        (cols_lower[k] for k in ("sins", "sins_score", "sins_total", "label_instability") if k in cols_lower),
        None,
    )

    label_rows: dict[str, tuple[int | None, int | None, int | None]] = {}
    for _, row in clin_df.iterrows():
        raw_val = row[pid_col]
        if pd.isna(raw_val):
            continue
        raw_pid = str(raw_val).strip()
        if raw_pid.endswith(".0"):
            raw_pid = raw_pid[:-2]
        prefixed_pid = (
            raw_pid if raw_pid.startswith("SPINE_METS_CT_SEG_") else f"SPINE_METS_CT_SEG_{raw_pid}"
        )

        if is_official_tcia:
            y_frag, y_instab, sins_rad = _score_official_spine_mets_row(row)
            label_rows[prefixed_pid] = (y_frag, y_instab, sins_rad)
            continue

        y_frag_opt: int | None = None
        if frac_col is not None and pd.notna(row[frac_col]):
            val = str(row[frac_col]).strip().lower()
            y_frag_opt = 1 if val in {"1", "yes", "true", "fracture", "present", "collapse"} else 0
        elif lesion_col is not None and pd.notna(row[lesion_col]):
            val = str(row[lesion_col]).strip().lower()
            y_frag_opt = 1 if "lytic" in val else 0

        y_instab_opt: int | None = None
        sins_val: int | None = None
        if sins_col is not None and pd.notna(row[sins_col]):
            try:
                score = float(row[sins_col])
                sins_val = int(round(score))
                y_instab_opt = 1 if score >= 7.0 else 0
            except ValueError:
                val = str(row[sins_col]).strip().lower()
                y_instab_opt = 1 if val in {"1", "unstable", "indeterminate", "yes", "true"} else 0

        label_rows[prefixed_pid] = (y_frag_opt, y_instab_opt, sins_val)

    matched = 0
    for idx, row in out_df.iterrows():
        pid = str(row["patient_id"])
        if pid in label_rows:
            yf, yi, sr = label_rows[pid]
            if yf is not None:
                out_df.at[idx, "label_fragility"] = yf
            if yi is not None:
                out_df.at[idx, "label_instability"] = yi
            if sr is not None:
                out_df.at[idx, "sins_radiographic"] = sr
            matched += 1

    spine_rows = out_df[out_df["dataset"] == "spine_mets_ct_seg"] if "dataset" in out_df.columns else out_df
    return out_df, {
        "status": "parsed",
        "files_found": len(spreadsheets),
        "patients_in_clinical": len(label_rows),
        "manifest_rows_matched": matched,
        "y_frag_positive_rows": int((spine_rows["label_fragility"] == 1).sum()) if not spine_rows.empty else 0,
        "y_instab_positive_rows": int((spine_rows["label_instability"] == 1).sum()) if not spine_rows.empty else 0,
    }


def run_phase1_preprocessing(
    data_root: Path,
    config: dict[str, Any],
    *,
    datasets: list[str] | None = None,
    workers: int | None = None,
    apply_n4: bool = True,
    run_registration: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute Phase 1 Tugas 1.2-1.4 across selected datasets in parallel on CPU."""
    data_root = Path(data_root)
    prep_root = data_root / "preprocessed"
    prep_root.mkdir(parents=True, exist_ok=True)

    prep_cfg = config.get("preprocessing", {})
    target_spacing = tuple(float(v) for v in prep_cfg.get("target_spacing_mm", [1.0, 1.0, 1.0]))
    ct_window_raw = prep_cfg.get("ct_bone_window", [400, 1800])
    ct_window = (float(ct_window_raw[0]), float(ct_window_raw[1]))

    split_cfg = config.get("splitting", {})
    seed = int(split_cfg.get("seed", 42))
    holdout_ratio = float(split_cfg.get("holdout_ratio", 0.2))
    n_folds = int(split_cfg.get("n_folds", 5))

    datasets_cfg = config.get("datasets", {})
    selected_keys = datasets if datasets else list(datasets_cfg.keys())

    image_tasks: list[dict[str, Any]] = []
    overlay_tasks: list[dict[str, Any]] = []

    for key in selected_keys:
        if key not in datasets_cfg:
            raise KeyError(f"Dataset '{key}' not found in configuration")
        spec = datasets_cfg[key]
        raw_dir = data_root / spec.get("raw_subdir", f"raw/{key}")
        if key == "openkbp":
            continue
        logger.info("Discovering preprocessing tasks for '%s' in %s...", key, raw_dir)
        if key == "spider":
            sp_tasks = _discover_spider_tasks(
                raw_dir, prep_root, target_spacing, apply_n4, overwrite
            )
            logger.info("Found %d SPIDER volume tasks", len(sp_tasks))
            image_tasks.extend(sp_tasks)
        elif spec.get("source") == "tcia":
            imgs, ovs = _discover_dicom_tasks(
                key, raw_dir, prep_root, target_spacing, ct_window, apply_n4, overwrite
            )
            logger.info(
                "Found %d image series and %d SEG/RTSTRUCT tasks for '%s'",
                len(imgs),
                len(ovs),
                key,
            )
            image_tasks.extend(imgs)
            overlay_tasks.extend(ovs)

    max_workers = (
        workers
        if workers and workers > 0
        else min(4, max(1, os.cpu_count() or 2))
    )
    manifest_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    def _create_pool(n_workers: int):
        try:
            return ProcessPoolExecutor(max_workers=n_workers, max_tasks_per_child=12)
        except TypeError:
            return ProcessPoolExecutor(max_workers=n_workers)

    def _run_batch(batch_tasks: list[dict[str, Any]], pbar: Any) -> None:
        done_uids: set[str] = set()
        try:
            with _create_pool(max_workers) as pool:
                futs = {pool.submit(_run_single_image_task, t): t for t in batch_tasks}
                for fut in as_completed(futs):
                    task = futs[fut]
                    uid = str(task.get("series_uid"))
                    try:
                        manifest_rows.append(fut.result())
                        done_uids.add(uid)
                    except Exception as exc:
                        logger.error("Failed volume task %s: %s", uid, exc)
                        errors.append({"series_uid": uid, "error": str(exc)})
                        done_uids.add(uid)
                    pbar.update(1)
        except Exception as pool_exc:
            # Recover remaining tasks one-by-one in fresh single-worker pools if a worker crashed
            logger.warning("Worker pool interrupted (%s); recovering remaining tasks individually", pool_exc)
            for task in batch_tasks:
                uid = str(task.get("series_uid"))
                if uid in done_uids:
                    continue
                try:
                    with _create_pool(1) as solo_pool:
                        manifest_rows.append(solo_pool.submit(_run_single_image_task, task).result())
                except Exception as exc:
                    logger.error("Failed volume task %s during recovery: %s", uid, exc)
                    errors.append({"series_uid": uid, "error": str(exc)})
                pbar.update(1)

    if image_tasks:
        batch_size = 24
        with tqdm(total=len(image_tasks), desc="Phase1 Volume Prep", unit="vol") as pbar:
            for start in range(0, len(image_tasks), batch_size):
                _run_batch(image_tasks[start : start + batch_size], pbar)

    overlay_tasks = _attach_valid_ref_images(overlay_tasks, manifest_rows)
    overlay_converted = 0
    if overlay_tasks:
        with _create_pool(max_workers) as pool:
            futs = {pool.submit(_run_single_overlay_task, t): t for t in overlay_tasks}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Phase1 Masks/RTSTRUCT", unit="mask"):
                task = futs[fut]
                try:
                    fut.result()
                    overlay_converted += 1
                except Exception as exc:
                    logger.error("Failed overlay task %s: %s", task.get("series_uid"), exc)
                    errors.append({"series_uid": str(task.get("series_uid")), "error": str(exc)})

    manifest_df = pd.DataFrame(manifest_rows)
    if not manifest_df.empty:
        # Attach SEG/RTSTRUCT mask paths per patient when created
        mask_map = {
            ov["patient_id"]: ov["out_mask"]
            for ov in overlay_tasks
            if Path(ov["out_mask"]).exists()
        }
        for idx, row in manifest_df.iterrows():
            if not str(row.get("mask_nii_path", "")).strip() and row["patient_id"] in mask_map:
                manifest_df.at[idx, "mask_nii_path"] = mask_map[row["patient_id"]]

        # Order longitudinal CC-Tumor-Heterogeneity series and register 1 representative MR per study date
        cc_mask = manifest_df["dataset"] == "cc_tumor_heterogeneity"
        if cc_mask.any():
            cc_ordered = group_cc_longitudinal_studies(manifest_df[cc_mask])
            manifest_df.loc[cc_mask, "timepoint_index"] = cc_ordered["timepoint_index"].values
            manifest_df.loc[cc_mask, "timepoint_label"] = cc_ordered["timepoint_label"].values

            if run_registration:
                reg_tasks: list[dict[str, Any]] = []
                mr_only = cc_ordered[cc_ordered["modality"].str.upper() == "MR"].copy()
                for pid, grp in mr_only.groupby("patient_id"):
                    # Keep only files >= 256 KB to exclude tiny localizers/scouts, pick largest per timepoint
                    grp["file_bytes"] = grp["image_nii_path"].map(
                        lambda p: Path(str(p)).stat().st_size if Path(str(p)).exists() else 0
                    )
                    grp = grp[grp["file_bytes"] >= 262144]
                    if grp.empty:
                        continue
                    rep_per_tp = (
                        grp.sort_values("file_bytes", ascending=False)
                        .drop_duplicates(subset=["timepoint_index"], keep="first")
                        .sort_values("timepoint_index")
                    )
                    base_rows = rep_per_tp[rep_per_tp["timepoint_index"] == rep_per_tp["timepoint_index"].min()]
                    if base_rows.empty:
                        continue
                    fixed_path = Path(str(base_rows.iloc[0]["image_nii_path"]))
                    for _, frow in rep_per_tp.iloc[1:].iterrows():
                        moving_path = Path(str(frow["image_nii_path"]))
                        warped_path = moving_path.with_name(
                            moving_path.name.replace(".nii.gz", "_reg_to_T0.nii.gz")
                        )
                        reg_tasks.append(
                            {
                                "patient_id": str(pid),
                                "fixed_nii": str(fixed_path),
                                "moving_nii": str(moving_path),
                                "warped_nii": str(warped_path),
                                "overwrite": overwrite,
                            }
                        )

                if reg_tasks:
                    reg_stats = _run_registrations_with_timeout(
                        reg_tasks, max_workers=min(2, max_workers), per_task_timeout=180.0
                    )
                    logger.info("Longitudinal registration summary: %s", reg_stats)

    # Parse clinical ground-truth (Feature-Target Isolation)
    spine_cfg = datasets_cfg.get("spine_mets_ct_seg", {})
    spine_clin_dir = data_root / spine_cfg.get("raw_subdir", "raw/spine_mets_ct_seg") / "clinical"
    if spine_cfg.get("clinical_url"):
        try:
            fetch_spine_mets_clinical(spine_clin_dir, str(spine_cfg["clinical_url"]))
        except Exception as exc:
            logger.warning("Could not fetch Spine-Mets-CT-SEG clinical Excel: %s", exc)
    manifest_df, gt_info = build_spine_mets_ground_truth(spine_clin_dir, manifest_df)

    manifest_csv = prep_root / "preprocessed_manifest.csv"
    manifest_df.to_csv(manifest_csv, index=False)

    splits_summary: dict[str, Any] = {}
    if not manifest_df.empty and manifest_df["patient_id"].nunique() >= n_folds + 1:
        strat_col = "label_fragility" if manifest_df["label_fragility"].notna().sum() >= 10 else "dataset"
        split_df, splits_dict = create_patient_level_splits(
            manifest_df,
            patient_col="patient_id",
            stratify_col=strat_col,
            holdout_ratio=holdout_ratio,
            n_folds=n_folds,
            seed=seed,
        )
        splits_dir = prep_root / "splits"
        splits_dir.mkdir(parents=True, exist_ok=True)
        split_df.to_csv(splits_dir / "patient_splits.csv", index=False)
        (splits_dir / "patient_splits.json").write_text(
            json.dumps(splits_dict, indent=2), encoding="utf-8"
        )
        splits_summary = {
            "total_patients": len(splits_dict["all_patients"]),
            "holdout_patients": len(splits_dict["holdout_patients"]),
            "n_folds": n_folds,
            "stratify_col": strat_col,
        }

    summary = {
        "data_root": str(data_root),
        "preprocessed_root": str(prep_root),
        "workers": max_workers,
        "volumes_processed": len(manifest_rows),
        "overlays_converted": overlay_converted,
        "errors_count": len(errors),
        "errors": errors[:20],
        "manifest_csv": str(manifest_csv),
        "ground_truth": gt_info,
        "splits": splits_summary,
    }
    (prep_root / "phase1_preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _read_nifti_shape_fast(nii_path: Path) -> tuple[int, int, int] | None:
    try:
        import nibabel as nib  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        shape = nib.load(str(nii_path)).shape
        if len(shape) >= 3:
            return (int(shape[0]), int(shape[1]), int(shape[2]))
    except Exception:
        return None
    return None


def inspect_and_clean_preprocessed_manifest(
    data_root: Path,
    config: dict[str, Any],
    *,
    min_slices: int = 12,
    min_bytes: int = 262144,
    fetch_clinical: bool = True,
) -> dict[str, Any]:
    """Inspect preprocessed NIfTIs, filter out thin scout/localizer series, attach clinical labels, and refresh splits."""
    data_root = Path(data_root)
    prep_root = data_root / "preprocessed"
    manifest_csv = prep_root / "preprocessed_manifest.csv"
    if not manifest_csv.exists():
        raise FileNotFoundError(f"Preprocessed manifest not found: {manifest_csv}")

    df = pd.read_csv(manifest_csv)
    datasets_cfg = config.get("datasets", {})
    spine_cfg = datasets_cfg.get("spine_mets_ct_seg", {})
    spine_clin_dir = data_root / spine_cfg.get("raw_subdir", "raw/spine_mets_ct_seg") / "clinical"

    if fetch_clinical and spine_cfg.get("clinical_url"):
        fetch_spine_mets_clinical(spine_clin_dir, str(spine_cfg["clinical_url"]))

    df, gt_info = build_spine_mets_ground_truth(spine_clin_dir, df)

    shapes: list[str] = []
    min_dims: list[int] = []
    file_sizes: list[int] = []
    valid_flags: list[bool] = []

    for _, row in df.iterrows():
        img_p = Path(str(row.get("image_nii_path", "")))
        exists = img_p.exists() and img_p.is_file()
        sz = int(img_p.stat().st_size) if exists else 0
        shape = _read_nifti_shape_fast(img_p) if exists else None
        min_dim = min(shape) if shape else 0
        # Keep volumes with sufficient size; if shape was read, enforce min_slices along shortest axis
        is_valid = bool(exists and sz >= min_bytes and (shape is None or min_dim >= min_slices))
        shapes.append("x".join(str(x) for x in shape) if shape else "")
        min_dims.append(min_dim)
        file_sizes.append(sz)
        valid_flags.append(is_valid)

    df["nifti_shape"] = shapes
    df["min_dim_vox"] = min_dims
    df["file_bytes"] = file_sizes
    df["is_valid_3d"] = valid_flags

    df.to_csv(manifest_csv, index=False)
    clean_df = df[df["is_valid_3d"]].copy().reset_index(drop=True)
    clean_csv = prep_root / "preprocessed_manifest_clean.csv"
    clean_df.to_csv(clean_csv, index=False)

    split_cfg = config.get("splitting", {})
    seed = int(split_cfg.get("seed", 42))
    holdout_ratio = float(split_cfg.get("holdout_ratio", 0.2))
    n_folds = int(split_cfg.get("n_folds", 5))

    splits_summary: dict[str, Any] = {}
    if not clean_df.empty and clean_df["patient_id"].nunique() >= n_folds + 1:
        split_df, splits_dict = create_patient_level_splits(
            clean_df,
            patient_col="patient_id",
            stratify_col="dataset",
            holdout_ratio=holdout_ratio,
            n_folds=n_folds,
            seed=seed,
        )
        splits_dir = prep_root / "splits"
        splits_dir.mkdir(parents=True, exist_ok=True)
        split_df.to_csv(splits_dir / "patient_splits.csv", index=False)
        (splits_dir / "patient_splits.json").write_text(
            json.dumps(splits_dict, indent=2), encoding="utf-8"
        )
        splits_summary = {
            "total_patients": len(splits_dict["all_patients"]),
            "holdout_patients": len(splits_dict["holdout_patients"]),
            "n_folds": n_folds,
        }

    per_dataset = {}
    for ds_name, grp in df.groupby("dataset"):
        per_dataset[str(ds_name)] = {
            "total_series": int(len(grp)),
            "valid_3d_series": int(grp["is_valid_3d"].sum()),
            "filtered_out_localizers": int((~grp["is_valid_3d"]).sum()),
            "unique_patients_valid": int(grp.loc[grp["is_valid_3d"], "patient_id"].nunique()),
            "with_mask": int((grp["mask_nii_path"].fillna("").astype(str).str.len() > 0).sum()),
        }

    report = {
        "manifest_csv": str(manifest_csv),
        "clean_manifest_csv": str(clean_csv),
        "total_rows": int(len(df)),
        "valid_3d_rows": int(len(clean_df)),
        "filtered_out_rows": int(len(df) - len(clean_df)),
        "per_dataset": per_dataset,
        "ground_truth": gt_info,
        "splits": splits_summary,
    }
    (prep_root / "phase1_inspection_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def _scan_preprocessed_images(
    data_root: Path,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Rebuild manifest rows from already-converted NIfTI volumes in preprocessed/."""
    prep_root = data_root / "preprocessed"
    datasets_cfg = config.get("datasets", {})
    rows: list[dict[str, Any]] = []

    for ds_key in ("spider", "spine_mets_ct_seg", "cc_tumor_heterogeneity", "tcga_cesc"):
        ds_prep = prep_root / ds_key
        if not ds_prep.exists():
            continue

        study_date_map: dict[str, str] = {}
        raw_subdir = datasets_cfg.get(ds_key, {}).get("raw_subdir", f"raw/{ds_key}")
        meta_csv = data_root / raw_subdir / "series_metadata.csv"
        if meta_csv.exists():
            try:
                mdf = pd.read_csv(meta_csv)
                if "SeriesInstanceUID" in mdf.columns and "StudyDate" in mdf.columns:
                    for _, mrow in mdf.iterrows():
                        study_date_map[str(mrow["SeriesInstanceUID"])] = str(
                            mrow.get("StudyDate", "")
                        )
            except Exception as exc:
                logger.warning("Could not parse %s: %s", meta_csv, exc)

        for nii_path in sorted(ds_prep.rglob("*.nii.gz")):
            name = nii_path.name
            if (
                name.endswith("_mask.nii.gz")
                or name.endswith("_reg_to_T0.nii.gz")
                or name.startswith("SEG_")
                or name.startswith("RTSTRUCT_")
            ):
                continue

            rel_parts = nii_path.relative_to(ds_prep).parts
            patient_raw = rel_parts[0] if len(rel_parts) >= 2 else "unknown"
            stem = name[: -len(".nii.gz")]

            if ds_key == "spider":
                if not name.endswith("_img.nii.gz"):
                    continue
                base_stem = stem[: -len("_img")]
                mask_candidate = nii_path.with_name(f"{base_stem}_mask.nii.gz")
                rows.append(
                    {
                        "patient_id": f"SPIDER_{patient_raw}",
                        "dataset": "spider",
                        "modality": "MR",
                        "series_uid": base_stem,
                        "study_date": "",
                        "image_nii_path": str(nii_path),
                        "mask_nii_path": str(mask_candidate) if mask_candidate.exists() else "",
                        "status": "converted",
                    }
                )
            else:
                parts = stem.split("_", 1)
                modality = parts[0].upper() if len(parts) == 2 else "MR"
                if modality == "PT":
                    continue
                series_uid = parts[1] if len(parts) == 2 else stem
                rows.append(
                    {
                        "patient_id": f"{ds_key.upper()}_{patient_raw}",
                        "dataset": ds_key,
                        "modality": modality,
                        "series_uid": series_uid,
                        "study_date": study_date_map.get(series_uid, ""),
                        "image_nii_path": str(nii_path),
                        "mask_nii_path": "",
                        "status": "converted",
                    }
                )
    return rows


def finalize_phase1_from_preprocessed(
    data_root: Path,
    config: dict[str, Any],
    *,
    workers: int = 4,
    run_registration: bool = True,
    overwrite_masks: bool = False,
    min_slices: int = 12,
    min_bytes: int = 262144,
) -> dict[str, Any]:
    """Finalize SEG/RTSTRUCT masks, longitudinal registration, clinical labels, and splits from preprocessed/."""
    data_root = Path(data_root)
    prep_root = data_root / "preprocessed"
    prep_root.mkdir(parents=True, exist_ok=True)
    datasets_cfg = config.get("datasets", {})

    manifest_rows = _scan_preprocessed_images(data_root, config)
    logger.info("Discovered %d preprocessed 3D NIfTI volumes", len(manifest_rows))

    # Discover remaining SEG / RTSTRUCT files in raw/ and bind them to valid preprocessed NIfTIs
    overlay_candidates: list[dict[str, Any]] = []
    for ds_key in ("spine_mets_ct_seg", "cc_tumor_heterogeneity"):
        raw_dir = data_root / datasets_cfg.get(ds_key, {}).get("raw_subdir", f"raw/{ds_key}")
        if not raw_dir.exists():
            continue
        for root_str, _, files in os.walk(raw_dir):
            sdir = Path(root_str)
            dir_name = sdir.name
            if not (dir_name.startswith("SEG_") or dir_name.startswith("RTSTRUCT_")):
                continue
            dcm_files = sorted(sdir.glob("*.dcm"))
            if not dcm_files:
                continue
            parts = dir_name.split("_", 1)
            modality = parts[0].upper()
            series_uid = parts[1] if len(parts) == 2 else dir_name
            rel_parts = sdir.relative_to(raw_dir).parts
            patient_raw = rel_parts[0] if rel_parts else "unknown"
            if patient_raw == ds_key and len(rel_parts) > 1:
                patient_raw = rel_parts[1]
            overlay_candidates.append(
                {
                    "kind": "seg" if modality == "SEG" else "rtstruct",
                    "dataset": ds_key,
                    "patient_id": f"{ds_key.upper()}_{patient_raw}",
                    "raw_patient_id": patient_raw,
                    "series_uid": series_uid,
                    "dcm_path": str(dcm_files[0]),
                    "out_mask": str(
                        prep_root / ds_key / patient_raw / f"{modality}_{series_uid}_mask.nii.gz"
                    ),
                    "overwrite": overwrite_masks,
                }
            )

    overlay_tasks = _attach_valid_ref_images(overlay_candidates, manifest_rows)
    # Filter out masks already created on disk before spawning workers
    pending_overlays = [
        t
        for t in overlay_tasks
        if t.get("overwrite") or not Path(str(t["out_mask"])).exists()
    ]
    logger.info(
        "Overlay masks: %d total, %d already exist, %d pending",
        len(overlay_tasks),
        len(overlay_tasks) - len(pending_overlays),
        len(pending_overlays),
    )

    def _create_pool(n_workers: int):
        try:
            return ProcessPoolExecutor(max_workers=n_workers, max_tasks_per_child=6)
        except TypeError:
            return ProcessPoolExecutor(max_workers=n_workers)

    overlay_converted = 0
    if pending_overlays:
        mask_workers = min(2, max(1, workers))
        batch_size = 10
        with tqdm(total=len(pending_overlays), desc="Phase1 Finalize Masks", unit="mask") as pbar:
            for start in range(0, len(pending_overlays), batch_size):
                chunk = pending_overlays[start : start + batch_size]
                done_uids: set[str] = set()
                try:
                    with _create_pool(mask_workers) as pool:
                        futs = {pool.submit(_run_single_overlay_task, t): t for t in chunk}
                        for fut in as_completed(futs):
                            task = futs[fut]
                            uid = str(task.get("series_uid"))
                            try:
                                fut.result()
                                overlay_converted += 1
                            except Exception as exc:
                                logger.warning("Overlay %s skipped/failed: %s", uid, exc)
                            done_uids.add(uid)
                            pbar.update(1)
                except Exception as pool_exc:
                    logger.warning(
                        "Mask pool interrupted (%s); recovering remaining masks sequentially",
                        pool_exc,
                    )
                    for task in chunk:
                        uid = str(task.get("series_uid"))
                        if uid in done_uids:
                            continue
                        try:
                            with _create_pool(1) as solo:
                                solo.submit(_run_single_overlay_task, task).result()
                            overlay_converted += 1
                        except Exception as exc:
                            logger.warning("Overlay %s failed on recovery: %s", uid, exc)
                        pbar.update(1)

    manifest_df = pd.DataFrame(manifest_rows)
    if not manifest_df.empty:
        # Attach any SEG / RTSTRUCT mask files existing in preprocessed/ per patient
        existing_masks_by_patient: dict[str, str] = {}
        for ds_key in ("spine_mets_ct_seg", "cc_tumor_heterogeneity"):
            ds_prep = prep_root / ds_key
            if not ds_prep.exists():
                continue
            for mpath in sorted(ds_prep.rglob("*_mask.nii.gz")):
                rel_parts = mpath.relative_to(ds_prep).parts
                pat_raw = rel_parts[0] if len(rel_parts) >= 2 else "unknown"
                pid = f"{ds_key.upper()}_{pat_raw}"
                existing_masks_by_patient.setdefault(pid, str(mpath))

        for idx, row in manifest_df.iterrows():
            if not str(row.get("mask_nii_path", "")).strip():
                pid = str(row["patient_id"])
                if pid in existing_masks_by_patient:
                    manifest_df.at[idx, "mask_nii_path"] = existing_masks_by_patient[pid]

        # Longitudinal ordering & parallel deformable registration for CC-Tumor-Heterogeneity
        cc_mask = manifest_df["dataset"] == "cc_tumor_heterogeneity"
        if cc_mask.any():
            cc_ordered = group_cc_longitudinal_studies(manifest_df[cc_mask])
            manifest_df.loc[cc_mask, "timepoint_index"] = cc_ordered["timepoint_index"].values
            manifest_df.loc[cc_mask, "timepoint_label"] = cc_ordered["timepoint_label"].values

            if run_registration:
                reg_tasks: list[dict[str, Any]] = []
                mr_only = cc_ordered[cc_ordered["modality"].str.upper() == "MR"].copy()
                for pid, grp in mr_only.groupby("patient_id"):
                    grp["file_bytes"] = grp["image_nii_path"].map(
                        lambda p: Path(str(p)).stat().st_size if Path(str(p)).exists() else 0
                    )
                    grp = grp[grp["file_bytes"] >= 262144]
                    if grp.empty:
                        continue
                    rep_per_tp = (
                        grp.sort_values("file_bytes", ascending=False)
                        .drop_duplicates(subset=["timepoint_index"], keep="first")
                        .sort_values("timepoint_index")
                    )
                    base_rows = rep_per_tp[
                        rep_per_tp["timepoint_index"] == rep_per_tp["timepoint_index"].min()
                    ]
                    if base_rows.empty:
                        continue
                    fixed_path = Path(str(base_rows.iloc[0]["image_nii_path"]))
                    for _, frow in rep_per_tp.iloc[1:].iterrows():
                        moving_path = Path(str(frow["image_nii_path"]))
                        warped_path = moving_path.with_name(
                            moving_path.name.replace(".nii.gz", "_reg_to_T0.nii.gz")
                        )
                        reg_tasks.append(
                            {
                                "patient_id": str(pid),
                                "fixed_nii": str(fixed_path),
                                "moving_nii": str(moving_path),
                                "warped_nii": str(warped_path),
                                "overwrite": False,
                            }
                        )

                if reg_tasks:
                    reg_stats = _run_registrations_with_timeout(
                        reg_tasks, max_workers=min(2, max(1, workers)), per_task_timeout=180.0
                    )
                    logger.info("Longitudinal registration summary: %s", reg_stats)

    manifest_csv = prep_root / "preprocessed_manifest.csv"
    manifest_df.to_csv(manifest_csv, index=False)

    report = inspect_and_clean_preprocessed_manifest(
        data_root=data_root,
        config=config,
        min_slices=min_slices,
        min_bytes=min_bytes,
        fetch_clinical=True,
    )
    report["overlays_processed"] = overlay_converted
    return report

