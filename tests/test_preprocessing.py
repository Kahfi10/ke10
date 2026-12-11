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
    before_mods = set(importlib.sys.modules.keys())
    job_mod = importlib.import_module("job_phase1_preprocess")
    cli_mod = importlib.import_module("scripts.run_phase1_preprocess")
    inspect_cli_mod = importlib.import_module("scripts.inspect_phase1_and_clinical")
    newly_imported = set(importlib.sys.modules.keys()) - before_mods
    assert "torch" not in newly_imported

    with patch.object(job_mod, "ensure_medical_packages"), patch.object(
        cli_mod, "main", return_value=0
    ) as mock_cli, patch.object(inspect_cli_mod, "main", return_value=0) as mock_inspect:
        assert job_mod.run() == 0
    mock_cli.assert_called_once_with(["--dataset", "all", "--workers", "4"])
    mock_inspect.assert_called_once_with([])


def test_official_tcia_clinical_scoring_and_manifest_inspection(tmp_path: Path) -> None:
    import nibabel as nib

    from pi_cmgt.preprocessing.pipeline import inspect_and_clean_preprocessed_manifest

    cfg = load_dataset_config()
    data_root = tmp_path / "data"
    prep_root = data_root / "preprocessed"
    clin_dir = data_root / "raw/spine_mets_ct_seg/clinical"
    prep_root.mkdir(parents=True, exist_ok=True)
    clin_dir.mkdir(parents=True, exist_ok=True)

    # Create official TCIA-style clinical CSV
    pd.DataFrame(
        [
            {
                "Case": 10250,
                "Vertebrae with Lesions": "Mixed lesion: T2",
                "Blastic": None,
                "Lytic": None,
                "Mixed": "T2",
                "Comments/Fractures": "Soft tissue mass at T2",
            },
            {
                "Case": 10352,
                "Vertebrae with Lesions": "No lesions observed",
                "Blastic": None,
                "Lytic": None,
                "Mixed": None,
                "Comments/Fractures": None,
            },
            {
                "Case": 13055,
                "Vertebrae with Lesions": "Lytic: L3",
                "Blastic": None,
                "Lytic": "L3",
                "Mixed": None,
                "Comments/Fractures": "Compression fracture at L3. L3 burst fx.",
            },
        ]
    ).to_csv(clin_dir / "official_clinical.csv", index=False)

    # Build 12 valid 3D NIfTI volumes + 1 thin localizer NIfTI (only 3 slices)
    rows = []
    valid_arr = np.zeros((32, 32, 20), dtype=np.float32)
    thin_arr = np.zeros((32, 32, 3), dtype=np.float32)

    specs = [
        ("SPINE_METS_CT_SEG_10250", "spine_mets_ct_seg", valid_arr),
        ("SPINE_METS_CT_SEG_10352", "spine_mets_ct_seg", valid_arr),
        ("SPINE_METS_CT_SEG_13055", "spine_mets_ct_seg", valid_arr),
    ] + [(f"SPIDER_{i:03d}", "spider", valid_arr) for i in range(1, 10)]

    for pid, ds, arr in specs:
        nii_p = prep_root / ds / f"{pid}.nii.gz"
        nii_p.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(arr, np.eye(4)), str(nii_p))
        rows.append(
            {
                "patient_id": pid,
                "dataset": ds,
                "modality": "CT" if ds == "spine_mets_ct_seg" else "MR",
                "series_uid": f"{pid}_s1",
                "study_date": "",
                "image_nii_path": str(nii_p),
                "mask_nii_path": "",
                "status": "converted",
            }
        )

    # Add a thin localizer for SPIDER_001
    loc_p = prep_root / "spider" / "SPIDER_001_scout.nii.gz"
    nib.save(nib.Nifti1Image(thin_arr, np.eye(4)), str(loc_p))
    rows.append(
        {
            "patient_id": "SPIDER_001",
            "dataset": "spider",
            "modality": "MR",
            "series_uid": "SPIDER_001_scout",
            "study_date": "",
            "image_nii_path": str(loc_p),
            "mask_nii_path": "",
            "status": "converted",
        }
    )

    pd.DataFrame(rows).to_csv(prep_root / "preprocessed_manifest.csv", index=False)

    report = inspect_and_clean_preprocessed_manifest(
        data_root=data_root,
        config=cfg,
        min_slices=12,
        min_bytes=100,
        fetch_clinical=False,
    )
    assert report["valid_3d_rows"] == 12
    assert report["filtered_out_rows"] == 1

    clean_df = pd.read_csv(report["clean_manifest_csv"])
    r_13055 = clean_df[clean_df["patient_id"] == "SPINE_METS_CT_SEG_13055"].iloc[0]
    r_10352 = clean_df[clean_df["patient_id"] == "SPINE_METS_CT_SEG_10352"].iloc[0]
    assert int(r_13055["label_fragility"]) == 1
    assert int(r_13055["label_instability"]) == 1
    assert int(r_10352["label_fragility"]) == 0
    assert int(r_10352["label_instability"]) == 0
    verify_zero_leakage(
        json.loads((prep_root / "splits/patient_splits.json").read_text(encoding="utf-8"))
    )


def test_finalize_phase1_from_preprocessed_rebuilds_all_four_datasets(tmp_path: Path) -> None:
    import nibabel as nib

    from pi_cmgt.preprocessing.pipeline import finalize_phase1_from_preprocessed

    cfg = load_dataset_config()
    data_root = tmp_path / "data"
    prep_root = data_root / "preprocessed"
    clin_dir = data_root / "raw/spine_mets_ct_seg/clinical"
    clin_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"Case": 10250, "Lytic": "L1", "Comments/Fractures": "Compression fracture at L1"}]
    ).to_csv(clin_dir / "clin.csv", index=False)

    valid_arr = np.zeros((32, 32, 20), dtype=np.float32)
    # 5 SPIDER + 2 Spine-Mets + 3 CC + 4 TCGA = 14 unique patients (even with raw/ deleted)
    for i in range(1, 6):
        p = prep_root / f"spider/{i:03d}/{i:03d}_t2_img.nii.gz"
        m = prep_root / f"spider/{i:03d}/{i:03d}_t2_mask.nii.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(valid_arr, np.eye(4)), str(p))
        nib.save(nib.Nifti1Image(valid_arr, np.eye(4)), str(m))

    for pid in ("10250", "10352"):
        p = prep_root / f"spine_mets_ct_seg/{pid}/CT_s1.nii.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(valid_arr, np.eye(4)), str(p))

    for pid in ("CC01", "CC02", "CC03"):
        p = prep_root / f"cc_tumor_heterogeneity/{pid}/MR_s1.nii.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(valid_arr, np.eye(4)), str(p))

    for pid in ("TCGA01", "TCGA02", "TCGA03", "TCGA04"):
        p = prep_root / f"tcga_cesc/{pid}/MR_s1.nii.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(valid_arr, np.eye(4)), str(p))

    with patch("pi_cmgt.preprocessing.pipeline.fetch_spine_mets_clinical"):
        report = finalize_phase1_from_preprocessed(
            data_root=data_root,
            config=cfg,
            workers=1,
            run_registration=False,
            min_bytes=100,
        )

    assert set(report["per_dataset"].keys()) == {
        "spider",
        "spine_mets_ct_seg",
        "cc_tumor_heterogeneity",
        "tcga_cesc",
    }
    assert report["splits"]["total_patients"] == 14
    verify_zero_leakage(
        json.loads((prep_root / "splits/patient_splits.json").read_text(encoding="utf-8"))
    )


def test_run_registrations_with_timeout_skips_and_handles_timeout(tmp_path: Path) -> None:
    import time
    from pi_cmgt.preprocessing import pipeline as pl

    existing = tmp_path / "already.nii.gz"
    existing.write_bytes(b"done")
    slow_out = tmp_path / "slow.nii.gz"

    tasks = [
        {
            "patient_id": "P1",
            "fixed_nii": str(tmp_path / "f.nii.gz"),
            "moving_nii": str(tmp_path / "m1.nii.gz"),
            "warped_nii": str(existing),
            "overwrite": False,
        },
        {
            "patient_id": "P2",
            "fixed_nii": str(tmp_path / "f.nii.gz"),
            "moving_nii": str(tmp_path / "m2.nii.gz"),
            "warped_nii": str(slow_out),
            "overwrite": False,
        },
    ]

    # Verify timeout guard catches hung registration worker cleanly without hanging
    class _FakeSlowProc:
        def __init__(self, target=None, args=()):
            self.exitcode = None
            self._alive = True

        def start(self):
            pass

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return self._alive

        def terminate(self):
            self._alive = False

        def kill(self):
            self._alive = False

    class _FakeCtx:
        def Queue(self, maxsize=1):
            class _Q:
                def empty(self):
                    return True

                def get(self, timeout=None):
                    raise TimeoutError

                def close(self):
                    pass

            return _Q()

        def Process(self, target=None, args=()):
            return _FakeSlowProc(target=target, args=args)

    with patch.object(pl.mp, "get_context", return_value=_FakeCtx()):
        stats = pl._run_registrations_with_timeout(
            tasks, max_workers=1, per_task_timeout=0.1
        )
    assert stats == {"total": 2, "skipped": 1, "completed": 0, "failed": 1}
