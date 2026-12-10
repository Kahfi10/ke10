"""Unit tests for Phase 1 preprocessing, ground-truth parsing, and entrypoints."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from pi_cmgt.config import load_dataset_config
from pi_cmgt.data.splitting import verify_zero_leakage
from pi_cmgt.preprocessing.longitudinal_reg import group_cc_longitudinal_studies
from pi_cmgt.preprocessing.pipeline import (
    build_spine_mets_ground_truth,
    run_phase1_preprocessing,
)
from pi_cmgt.preprocessing.volume_ops import normalize_ct_window, normalize_mri_zscore


def test_normalize_ct_window_bone_range() -> None:
    vol = np.array([-1000.0, -500.0, 400.0, 1300.0, 2500.0], dtype=np.float32)
    out = normalize_ct_window(vol, window_center=400.0, window_width=1800.0)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-6)


def test_normalize_mri_zscore_foreground_and_constant() -> None:
    rng = np.random.default_rng(42)
    vol = np.zeros((16, 16, 16), dtype=np.float32)
    vol[4:12, 4:12, 4:12] = rng.normal(loc=500.0, scale=120.0, size=(8, 8, 8)).clip(10.0)
    mask = vol > 0
    out = normalize_mri_zscore(vol, mask=mask)
    assert out.dtype == np.float32
    assert abs(float(out[mask].mean())) < 1e-4
    assert abs(float(out[mask].std()) - 1.0) < 1e-2

    const_vol = np.ones((4, 4, 4), dtype=np.float32) * 5.0
    const_out = normalize_mri_zscore(const_vol)
    assert np.all(const_out == 0.0)


def test_group_cc_longitudinal_studies_orders_timepoints() -> None:
    df = pd.DataFrame(
        [
            {"patient_id": "CC_01", "study_date": "20200301", "series_uid": "s2"},
            {"patient_id": "CC_01", "study_date": "20200115", "series_uid": "s1"},
            {"patient_id": "CC_01", "study_date": "20200420", "series_uid": "s3"},
            {"patient_id": "CC_02", "study_date": "20200201", "series_uid": "s4"},
        ]
    )
    ordered = group_cc_longitudinal_studies(df)
    cc1 = ordered[ordered["patient_id"] == "CC_01"]
    assert cc1["series_uid"].tolist() == ["s1", "s2", "s3"]
    assert cc1["timepoint_label"].tolist() == ["T0_baseline", "T1_followup", "T2_followup"]


def test_build_spine_mets_ground_truth_parses_clinical_csv(tmp_path: Path) -> None:
    manifest = pd.DataFrame(
        [
            {"patient_id": "SPINE_METS_CT_SEG_10250", "dataset": "spine_mets_ct_seg"},
            {"patient_id": "SPINE_METS_CT_SEG_10352", "dataset": "spine_mets_ct_seg"},
            {"patient_id": "SPIDER_001", "dataset": "spider"},
        ]
    )

    # Missing clinical directory should return pending status gracefully
    df_pending, info_pending = build_spine_mets_ground_truth(tmp_path / "no_clin", manifest)
    assert info_pending["status"] == "pending_clinical_metadata"
    assert df_pending["label_fragility"].isna().all()

    clin_dir = tmp_path / "clinical"
    clin_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {"patient_id": "10250", "fracture": "Yes", "sins_score": 11},
            {"patient_id": "10352", "fracture": "No", "sins_score": 4},
        ]
    ).to_csv(clin_dir / "spine_clinical.csv", index=False)

    df_parsed, info_parsed = build_spine_mets_ground_truth(clin_dir, manifest)
    assert info_parsed["status"] == "parsed"
    assert info_parsed["manifest_rows_matched"] == 2
    assert df_parsed.loc[df_parsed["patient_id"] == "SPINE_METS_CT_SEG_10250", "label_fragility"].iloc[0] == 1
    assert df_parsed.loc[df_parsed["patient_id"] == "SPINE_METS_CT_SEG_10250", "label_instability"].iloc[0] == 1
    assert df_parsed.loc[df_parsed["patient_id"] == "SPINE_METS_CT_SEG_10352", "label_fragility"].iloc[0] == 0
    assert df_parsed.loc[df_parsed["patient_id"] == "SPINE_METS_CT_SEG_10352", "label_instability"].iloc[0] == 0


def test_run_phase1_preprocessing_pipeline_and_entrypoint(tmp_path: Path) -> None:
    cfg = load_dataset_config()
    data_root = tmp_path / "data"

    # Build 12 synthetic SPIDER image/mask pairs so 5-fold CV + holdout runs cleanly
    for i in range(1, 13):
        img_p = data_root / f"raw/spider/images/{i:03d}_t2.mha"
        msk_p = data_root / f"raw/spider/masks/{i:03d}_t2.mha"
        img_p.parent.mkdir(parents=True, exist_ok=True)
        msk_p.parent.mkdir(parents=True, exist_ok=True)
        img_p.write_bytes(b"mha-img")
        msk_p.write_bytes(b"mha-msk")

    def fake_spider_convert(**kwargs):
        out_img = Path(kwargs["out_image_nii"])
        out_msk = Path(kwargs["out_mask_nii"])
        out_img.parent.mkdir(parents=True, exist_ok=True)
        out_img.write_bytes(b"nii-img")
        out_msk.write_bytes(b"nii-msk")
        return {
            "status": "converted",
            "image_nii": str(out_img),
            "mask_nii": str(out_msk),
        }

    # Patch ProcessPoolExecutor to run synchronously via a lightweight in-process pool
    class _SyncExecutor:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, *args, **kwargs):
            from concurrent.futures import Future

            fut: Future = Future()
            try:
                fut.set_result(fn(*args, **kwargs))
            except Exception as err:
                fut.set_exception(err)
            return fut

    with patch("pi_cmgt.preprocessing.pipeline.ProcessPoolExecutor", _SyncExecutor), patch(
        "pi_cmgt.preprocessing.pipeline.convert_spider_case", side_effect=fake_spider_convert
    ):
        summary = run_phase1_preprocessing(
            data_root=data_root,
            config=cfg,
            datasets=["spider"],
            workers=1,
            run_registration=False,
        )

    assert summary["volumes_processed"] == 12
    assert summary["errors_count"] == 0
    manifest_csv = Path(summary["manifest_csv"])
    assert manifest_csv.exists()
    splits_json = data_root / "preprocessed/splits/patient_splits.json"
    assert splits_json.exists()
    verify_zero_leakage(json.loads(splits_json.read_text(encoding="utf-8")))

    # Verify entrypoint delegation without importing torch
    job_mod = importlib.import_module("job_phase1_preprocess")
    cli_mod = importlib.import_module("scripts.run_phase1_preprocess")
    assert "torch" not in importlib.sys.modules

    with patch.object(job_mod, "ensure_medical_packages"), patch.object(
        cli_mod, "main", return_value=0
    ) as mock_cli:
        assert job_mod.run() == 0
    mock_cli.assert_called_once_with(["--dataset", "all", "--workers", "16"])
