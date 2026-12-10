"""Automated TCIA NBIA REST API v1 downloader with parallel resumable series retrieval."""

from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm

from pi_cmgt.config import safe_extract_zip

logger = logging.getLogger(__name__)

NBIA_BASE_URL = "https://services.cancerimagingarchive.net/nbia-api/services/v1"


def _sanitize_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned or "unknown"


def _tcia_get(
    endpoint: str,
    params: dict[str, Any],
    *,
    stream: bool = False,
    timeout: int = 60,
    max_retries: int = 3,
    backoff_base: float = 1.5,
) -> requests.Response:
    url = f"{NBIA_BASE_URL}/{endpoint}"
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = requests.get(url, params=params, stream=stream, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                sleep_s = backoff_base ** (attempt + 1)
                logger.warning(
                    "TCIA request failed (%s/%s) for %s: %s; retrying in %.1fs",
                    attempt + 1,
                    max_retries,
                    endpoint,
                    exc,
                    sleep_s,
                )
                time.sleep(sleep_s)
    raise RuntimeError(f"TCIA API failed after {max_retries} attempts: {url}") from last_exc


def query_tcia_series(
    collection: str,
    modalities: list[str] | None = None,
    timeout: int = 60,
) -> list[dict[str, Any]]:
    """Query TCIA series metadata for a collection, optionally filtering by modality."""
    response = _tcia_get(
        "getSeries",
        {"Collection": collection, "format": "json"},
        stream=False,
        timeout=timeout,
    )
    series_list = response.json()
    if not isinstance(series_list, list):
        raise ValueError(f"Unexpected TCIA getSeries response for {collection}")

    if modalities:
        allowed = {m.strip().upper() for m in modalities if m.strip()}
        series_list = [
            s for s in series_list if str(s.get("Modality", "")).upper() in allowed
        ]
    return series_list


def _ensure_clinical_readme(output_dir: Path, collection: str) -> Path:
    clinical_dir = output_dir / "clinical"
    clinical_dir.mkdir(parents=True, exist_ok=True)
    readme_path = clinical_dir / "README_CLINICAL.txt"
    if not readme_path.exists():
        readme_path.write_text(
            f"Clinical & radiological metadata spreadsheets for TCIA collection '{collection}'\n"
            "should be placed in this directory (e.g., CSV/XLSX files from the TCIA portal\n"
            "collection page or NCI Imaging Data Commons companion tables).\n",
            encoding="utf-8",
        )
    return readme_path


def _download_one_series(
    item: dict[str, Any],
    output_dir: Path,
    extract_zips: bool,
    timeout: int,
) -> str:
    """Download and optionally extract one TCIA series; return 'downloaded' or 'skipped'."""
    series_uid = str(item.get("SeriesInstanceUID", "")).strip()
    patient_id = _sanitize_component(str(item.get("PatientID", "unknown_patient")))
    modality = _sanitize_component(str(item.get("Modality", "UNK")))
    if not series_uid:
        return "skipped"

    series_dir = output_dir / patient_id / f"{modality}_{_sanitize_component(series_uid)}"
    existing_dicoms = list(series_dir.glob("*.dcm")) if series_dir.exists() else []
    if existing_dicoms:
        return "skipped"

    series_dir.mkdir(parents=True, exist_ok=True)
    zip_path = series_dir / f"{_sanitize_component(series_uid)}.zip"
    part_path = zip_path.with_suffix(".zip.part")

    response = _tcia_get(
        "getImage",
        {"SeriesInstanceUID": series_uid},
        stream=True,
        timeout=timeout,
    )
    downloaded_bytes = 0
    next_log_bytes = 25 * 1024 * 1024
    start_t = time.monotonic()
    with part_path.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1048576):
            if chunk:
                handle.write(chunk)
                downloaded_bytes += len(chunk)
                if downloaded_bytes >= next_log_bytes:
                    elapsed = max(time.monotonic() - start_t, 0.001)
                    mb = downloaded_bytes / (1024 * 1024)
                    speed = mb / elapsed
                    logger.info(
                        "Series %s (%s): %.1f MB downloaded (%.2f MB/s)",
                        series_uid[-12:],
                        modality,
                        mb,
                        speed,
                    )
                    next_log_bytes += 25 * 1024 * 1024
    part_path.replace(zip_path)

    if extract_zips:
        safe_extract_zip(zip_path, series_dir)
        zip_path.unlink(missing_ok=True)

    return "downloaded"


def download_tcia_collection(
    collection: str,
    output_dir: Path,
    dry_run: bool = False,
    modalities: list[str] | None = None,
    max_series: int | None = None,
    extract_zips: bool = True,
    timeout: int = 120,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Query metadata and download DICOM series from a TCIA collection in parallel."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _ensure_clinical_readme(output_dir, collection)

    series_list = query_tcia_series(
        collection=collection, modalities=modalities, timeout=timeout
    )
    if max_series is not None and max_series >= 0:
        series_list = series_list[:max_series]

    meta_json_path = output_dir / "series_metadata.json"
    meta_json_path.write_text(json.dumps(series_list, indent=2), encoding="utf-8")

    meta_df = pd.DataFrame(series_list)
    meta_csv_path = output_dir / "series_metadata.csv"
    if meta_df.empty:
        pd.DataFrame(
            columns=["PatientID", "StudyInstanceUID", "SeriesInstanceUID", "Modality"]
        ).to_csv(meta_csv_path, index=False)
    else:
        meta_df.to_csv(meta_csv_path, index=False)

    unique_patients = (
        int(meta_df["PatientID"].nunique())
        if not meta_df.empty and "PatientID" in meta_df.columns
        else 0
    )
    modality_counts = (
        {str(k): int(v) for k, v in meta_df["Modality"].value_counts().items()}
        if not meta_df.empty and "Modality" in meta_df.columns
        else {}
    )

    if dry_run:
        return {
            "status": "dry_run",
            "collection": collection,
            "series_count": len(series_list),
            "unique_patients": unique_patients,
            "modality_counts": modality_counts,
            "metadata_csv": str(meta_csv_path),
            "downloaded_series": 0,
            "skipped_series": 0,
        }

    downloaded_series = 0
    skipped_series = 0
    worker_count = max(1, min(max_workers, len(series_list) or 1))

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [
            pool.submit(_download_one_series, item, output_dir, extract_zips, timeout)
            for item in series_list
        ]
        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"TCIA:{collection} ({worker_count}x)",
            unit="series",
        ):
            status = fut.result()
            if status == "downloaded":
                downloaded_series += 1
            else:
                skipped_series += 1

    return {
        "status": "completed",
        "collection": collection,
        "series_count": len(series_list),
        "unique_patients": unique_patients,
        "modality_counts": modality_counts,
        "metadata_csv": str(meta_csv_path),
        "downloaded_series": downloaded_series,
        "skipped_series": skipped_series,
    }
