"""Integrity auditing for SPIDER, TCIA collections, and OpenKBP."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any


def _directory_size_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def _find_zero_byte_files(root: Path) -> list[str]:
    if not root.exists():
        return []
    return [
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p.stat().st_size == 0
    ]


def _inspect_sample_mha_header(mha_path: Path) -> dict[str, Any] | None:
    try:
        import SimpleITK as sitk  # type: ignore[import-not-found]
    except ImportError:
        return None
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(mha_path))
    reader.ReadImageInformation()
    return {
        "file": mha_path.name,
        "size": list(reader.GetSize()),
        "spacing_mm": [round(float(v), 4) for v in reader.GetSpacing()],
    }


def audit_spider(raw_dir: Path, inspect_headers: bool = False) -> dict[str, Any]:
    """Audit SPIDER .mha images, segmentation masks, CSV metadata, and zero-byte files."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return {
            "dataset": "spider",
            "status": "missing",
            "path": str(raw_dir),
            "size_mb": 0.0,
            "image_count": 0,
            "mask_count": 0,
            "paired_count": 0,
            "csv_count": 0,
            "zero_byte_files": [],
        }

    mha_files = [p for p in raw_dir.rglob("*.mha") if p.is_file()]
    masks = [p for p in mha_files if "mask" in p.stem.lower() or "masks" in str(p.parent).lower()]
    images = [p for p in mha_files if p not in masks]
    csv_files = [p for p in raw_dir.rglob("*.csv") if p.is_file()]
    zero_byte = _find_zero_byte_files(raw_dir)

    image_ids = {p.stem for p in images}
    mask_ids = {p.stem.replace("_mask", "") for p in masks}
    paired_count = len(image_ids & mask_ids)

    if len(images) == 0 and len(masks) == 0:
        status = "incomplete"
    elif zero_byte or (len(images) > 0 and len(masks) == 0):
        status = "incomplete"
    else:
        status = "present"

    result: dict[str, Any] = {
        "dataset": "spider",
        "status": status,
        "path": str(raw_dir),
        "size_mb": round(_directory_size_bytes(raw_dir) / (1024 * 1024), 3),
        "image_count": len(images),
        "mask_count": len(masks),
        "paired_count": paired_count,
        "csv_count": len(csv_files),
        "zero_byte_files": zero_byte,
    }
    if inspect_headers and images:
        sample_info = _inspect_sample_mha_header(images[0])
        if sample_info is not None:
            result["sample_header"] = sample_info
    return result


def audit_tcia_collection(raw_dir: Path, dataset_key: str) -> dict[str, Any]:
    """Audit a downloaded TCIA collection directory."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return {
            "dataset": dataset_key,
            "status": "missing",
            "path": str(raw_dir),
            "size_mb": 0.0,
            "patient_dirs": 0,
            "series_dirs": 0,
            "dicom_count": 0,
            "has_series_metadata_csv": False,
            "clinical_files": 0,
            "zero_byte_files": [],
        }

    patient_dirs = [
        p
        for p in raw_dir.iterdir()
        if p.is_dir() and p.name != "clinical" and not p.name.startswith("_")
    ]
    series_dirs = [s for p in patient_dirs for s in p.iterdir() if s.is_dir()]
    dicom_files = [p for p in raw_dir.rglob("*.dcm") if p.is_file()]
    has_meta_csv = (raw_dir / "series_metadata.csv").exists()
    clinical_dir = raw_dir / "clinical"
    clinical_files = (
        [
            p
            for p in clinical_dir.rglob("*")
            if p.is_file() and p.name != "README_CLINICAL.txt"
        ]
        if clinical_dir.exists()
        else []
    )
    zero_byte = _find_zero_byte_files(raw_dir)

    if len(dicom_files) == 0 or zero_byte:
        status = "incomplete"
    else:
        status = "present"

    return {
        "dataset": dataset_key,
        "status": status,
        "path": str(raw_dir),
        "size_mb": round(_directory_size_bytes(raw_dir) / (1024 * 1024), 3),
        "patient_dirs": len(patient_dirs),
        "series_dirs": len(series_dirs),
        "dicom_count": len(dicom_files),
        "has_series_metadata_csv": has_meta_csv,
        "clinical_files": len(clinical_files),
        "zero_byte_files": zero_byte,
    }


def audit_openkbp(raw_dir: Path) -> dict[str, Any]:
    """Audit OpenKBP provided-data splits and patient dose/ct files."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return {
            "dataset": "openkbp",
            "status": "missing",
            "path": str(raw_dir),
            "size_mb": 0.0,
            "split_patients": {"train-pats": 0, "validation-pats": 0, "test-pats": 0},
            "total_patients": 0,
            "patients_with_dose_and_ct": 0,
            "zero_byte_files": [],
        }

    provided_dir = raw_dir / "provided-data"
    split_counts: dict[str, int] = {}
    complete_patients = 0
    for split_name in ("train-pats", "validation-pats", "test-pats"):
        split_dir = provided_dir / split_name
        if not split_dir.exists():
            split_counts[split_name] = 0
            continue
        pat_dirs = [p for p in split_dir.iterdir() if p.is_dir()]
        split_counts[split_name] = len(pat_dirs)
        for pdir in pat_dirs:
            if (pdir / "dose.csv").exists() and (pdir / "ct.csv").exists():
                complete_patients += 1

    total_patients = sum(split_counts.values())
    zero_byte = _find_zero_byte_files(raw_dir)
    if total_patients == 0 or complete_patients < total_patients or zero_byte:
        status = "incomplete"
    else:
        status = "present"

    return {
        "dataset": "openkbp",
        "status": status,
        "path": str(raw_dir),
        "size_mb": round(_directory_size_bytes(raw_dir) / (1024 * 1024), 3),
        "split_patients": split_counts,
        "total_patients": total_patients,
        "patients_with_dose_and_ct": complete_patients,
        "zero_byte_files": zero_byte,
    }


def audit_all_datasets(
    data_root: Path,
    config: dict[str, Any],
    inspect_headers: bool = False,
) -> dict[str, Any]:
    """Audit all five configured datasets under data_root."""
    data_root = Path(data_root)
    datasets_cfg = config.get("datasets", {})
    results: dict[str, dict[str, Any]] = {}

    for key, spec in datasets_cfg.items():
        raw_dir = data_root / spec.get("raw_subdir", f"raw/{key}")
        source = spec.get("source")
        if key == "spider" or source == "zenodo":
            results[key] = audit_spider(raw_dir, inspect_headers=inspect_headers)
        elif source == "tcia":
            results[key] = audit_tcia_collection(raw_dir, dataset_key=key)
        elif key == "openkbp" or source == "github":
            results[key] = audit_openkbp(raw_dir)
        else:
            results[key] = {
                "dataset": key,
                "status": "present" if raw_dir.exists() else "missing",
                "path": str(raw_dir),
                "size_mb": round(_directory_size_bytes(raw_dir) / (1024 * 1024), 3),
                "zero_byte_files": _find_zero_byte_files(raw_dir),
            }

    total_mb = sum(float(r.get("size_mb", 0.0)) for r in results.values())
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "data_root": str(data_root),
        "total_size_mb": round(total_mb, 3),
        "total_size_gb": round(total_mb / 1024.0, 4),
        "datasets": results,
    }


def _summarize_counts(item: dict[str, Any]) -> str:
    key = item.get("dataset", "")
    if key == "spider":
        return f"img={item.get('image_count', 0)}, mask={item.get('mask_count', 0)}, paired={item.get('paired_count', 0)}"
    if key == "openkbp":
        return f"patients={item.get('total_patients', 0)}, complete={item.get('patients_with_dose_and_ct', 0)}"
    if "dicom_count" in item:
        return f"patients={item.get('patient_dirs', 0)}, series={item.get('series_dirs', 0)}, dcm={item.get('dicom_count', 0)}"
    return "-"


def write_audit_reports(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Write JSON and Markdown audit reports into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "data_audit_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# PI-CMGT Dataset Integrity Audit Summary",
        "",
        f"- **Timestamp (UTC):** {report.get('timestamp_utc', '')}",
        f"- **Data Root:** `{report.get('data_root', '')}`",
        f"- **Total Size:** {report.get('total_size_mb', 0.0):.2f} MB ({report.get('total_size_gb', 0.0):.4f} GB)",
        "",
        "| Dataset | Status | Size (MB) | Key Counts | Zero-Byte Files |",
        "| :--- | :---: | ---: | :--- | ---: |",
    ]
    for key, item in report.get("datasets", {}).items():
        lines.append(
            f"| `{key}` | {item.get('status', 'unknown')} | "
            f"{float(item.get('size_mb', 0.0)):.2f} | "
            f"{_summarize_counts(item)} | "
            f"{len(item.get('zero_byte_files', []))} |"
        )
    lines.append("")

    md_path = out_dir / "data_audit_summary.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
