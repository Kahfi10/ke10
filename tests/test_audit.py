"""Unit tests for dataset integrity auditing and report generation."""

from __future__ import annotations

import json
from pathlib import Path

from pi_cmgt.config import load_dataset_config
from pi_cmgt.data.audit import audit_all_datasets, write_audit_reports


def _write_file(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def test_audit_all_datasets_with_synthetic_tree(tmp_path: Path) -> None:
    cfg = load_dataset_config()
    data_root = tmp_path / "data"

    # 1. SPIDER: 2 images, 2 masks, 1 CSV
    _write_file(data_root / "raw/spider/images/001_t2.mha", b"img1")
    _write_file(data_root / "raw/spider/images/002_t2.mha", b"img2")
    _write_file(data_root / "raw/spider/masks/001_t2_mask.mha", b"msk1")
    _write_file(data_root / "raw/spider/masks/002_t2_mask.mha", b"msk2")
    _write_file(data_root / "raw/spider/radiological_gradings.csv", b"id,grade\n1,2\n")

    # 2. Spine-Mets-CT-SEG: complete TCIA folder
    _write_file(data_root / "raw/spine_mets_ct_seg/PAT1/CT_1.2/001.dcm", b"dcm")
    _write_file(data_root / "raw/spine_mets_ct_seg/series_metadata.csv", b"PatientID\nPAT1\n")
    _write_file(data_root / "raw/spine_mets_ct_seg/clinical/clinical.csv", b"PatientID,SINS\nPAT1,8\n")

    # 3. CC-Tumor-Heterogeneity: contains a 0-byte file -> incomplete
    _write_file(data_root / "raw/cc_tumor_heterogeneity/CC01/MR_1.1/001.dcm", b"")

    # 4. TCGA-CESC: intentionally missing

    # 5. OpenKBP: 3 complete patients
    for split, pat in (("train-pats", "pt_1"), ("validation-pats", "pt_2"), ("test-pats", "pt_3")):
        _write_file(data_root / f"raw/openkbp/provided-data/{split}/{pat}/dose.csv", b"1,2\n")
        _write_file(data_root / f"raw/openkbp/provided-data/{split}/{pat}/ct.csv", b"1,2\n")

    report = audit_all_datasets(data_root=data_root, config=cfg)
    ds = report["datasets"]

    assert ds["spider"]["status"] == "present"
    assert ds["spider"]["paired_count"] == 2
    assert ds["spine_mets_ct_seg"]["status"] == "present"
    assert ds["spine_mets_ct_seg"]["clinical_files"] == 1
    assert ds["cc_tumor_heterogeneity"]["status"] == "incomplete"
    assert len(ds["cc_tumor_heterogeneity"]["zero_byte_files"]) == 1
    assert ds["tcga_cesc"]["status"] == "missing"
    assert ds["openkbp"]["status"] == "present"
    assert ds["openkbp"]["total_patients"] == 3

    json_path, md_path = write_audit_reports(report, tmp_path / "audit_out")
    assert json_path.exists()
    assert md_path.exists()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert "tcga_cesc" in parsed["datasets"]
    md_text = md_path.read_text(encoding="utf-8")
    assert "PI-CMGT Dataset Integrity Audit Summary" in md_text
