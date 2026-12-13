"""Offline unit tests for Phase 2: harmonization, metrics, TotalSegmentator, radiomics, and CLI."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd

from pi_cmgt.config import load_dataset_config
from pi_cmgt.data.splitting import create_patient_level_splits
from pi_cmgt.radiomics.extractor import (
    erode_trabecular_core,
    extract_patient_radiomics,
)
from pi_cmgt.radiomics.feature_selection import (
    compute_icc_2_1,
    run_radiomics_extraction_and_selection,
    select_stable_features_in_fold,
)
from pi_cmgt.segmentation.label_harmonization import (
    harmonize_spider_mask,
    harmonize_spine_mets_seg_mask,
    merge_sacrum_and_canal,
)
from pi_cmgt.segmentation.metrics import compute_segmentation_metrics
from pi_cmgt.segmentation.totalseg_runner import (
    dewindow_ct_to_hu,
    run_totalsegmentator_completion,
    select_representative_volumes,
)


def test_label_harmonization_and_merge(tmp_path: Path) -> None:
    spider_raw = np.array([[[0, 1, 2, 100, 201, 202]]], dtype=np.int32)
    canon = harmonize_spider_mask(spider_raw)
    assert canon.tolist() == [[[0, 1, 1, 2, 0, 0]]]

    sidecar = tmp_path / "seg.json"
    sidecar.write_text(
        json.dumps({"segments": {"1": "L4", "2": "sacrum", "3": "spinal_cord"}}),
        encoding="utf-8",
    )
    ct_raw = np.array([[[0, 1, 2, 3]]], dtype=np.int32)
    ct_canon = harmonize_spine_mets_seg_mask(ct_raw, sidecar)
    assert ct_canon.tolist() == [[[0, 1, 3, 2]]]

    # Merge sacrum=3 from TotalSegmentator ONLY into background voxels
    ts = np.array([[[3, 3, 2, 0, 3, 1]]], dtype=np.int32)
    merged = merge_sacrum_and_canal(canon, ts)
    assert merged.tolist() == [[[3, 1, 1, 2, 3, 0]]]


def test_segmentation_metrics_exact_and_shifted() -> None:
    gt = np.zeros((24, 24, 24), dtype=np.int32)
    gt[6:14, 6:14, 6:14] = 1
    gt[15:19, 10:14, 6:14] = 2

    perfect = compute_segmentation_metrics(gt, gt, class_ids=(1, 2, 3))
    assert perfect["per_class"]["vertebral_body"]["dsc"] == 1.0
    assert perfect["per_class"]["vertebral_body"]["nsd"] == 1.0
    assert perfect["per_class"]["vertebral_body"]["hd95_mm"] == 0.0
    assert np.isnan(perfect["per_class"]["sacrum"]["dsc"])

    pred_shifted = np.roll(gt, shift=1, axis=0)
    shifted_m = compute_segmentation_metrics(pred_shifted, gt, class_ids=(1, 2))
    assert 0.5 < shifted_m["mean"]["dsc"] < 1.0
    assert shifted_m["mean"]["nsd"] > 0.8
    assert shifted_m["mean"]["hd95_mm"] >= 1.0


def test_dewindow_ct_and_representative_selection_and_totalseg(tmp_path: Path) -> None:
    norm = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    hu = dewindow_ct_to_hu(norm, window_center=400.0, window_width=1800.0)
    np.testing.assert_allclose(hu, [-500.0, 400.0, 1300.0], atol=1e-4)

    img_p = tmp_path / "scan.nii.gz"
    arr = np.full((16, 16, 16), 0.5, dtype=np.float32)
    nib.save(nib.Nifti1Image(arr, np.eye(4)), str(img_p))

    msk_p = tmp_path / "spider_mask.nii.gz"
    msk_arr = np.zeros((16, 16, 16), dtype=np.uint8)
    msk_arr[4:10, 4:10, 4:10] = 1
    msk_arr[11:14, 6:9, 4:10] = 100
    nib.save(nib.Nifti1Image(msk_arr, np.eye(4)), str(msk_p))

    prep_root = tmp_path / "data" / "preprocessed"
    prep_root.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.DataFrame(
        [
            {
                "patient_id": "SPIDER_1",
                "dataset": "spider",
                "modality": "MR",
                "series_uid": "1_t1",
                "image_nii_path": str(img_p),
                "mask_nii_path": str(msk_p),
                "file_bytes": 100,
            },
            {
                "patient_id": "SPIDER_1",
                "dataset": "spider",
                "modality": "MR",
                "series_uid": "1_t2",
                "image_nii_path": str(img_p),
                "mask_nii_path": str(msk_p),
                "file_bytes": 200,
            },
            {
                "patient_id": "CC_1",
                "dataset": "cc_tumor_heterogeneity",
                "modality": "MR",
                "series_uid": "cc_t0",
                "timepoint_index": 0,
                "image_nii_path": str(img_p),
                "mask_nii_path": "",
                "file_bytes": 500,
            },
            {
                "patient_id": "CC_1",
                "dataset": "cc_tumor_heterogeneity",
                "modality": "MR",
                "series_uid": "cc_t0_small",
                "timepoint_index": 0,
                "image_nii_path": str(img_p),
                "mask_nii_path": "",
                "file_bytes": 100,
            },
            {
                "patient_id": "SM_1",
                "dataset": "spine_mets_ct_seg",
                "modality": "CT",
                "series_uid": "sm_ct",
                "image_nii_path": str(img_p),
                "mask_nii_path": "",
                "file_bytes": 900,
            },
        ]
    )
    rep = select_representative_volumes(manifest_df)
    assert set(rep["series_uid"]) == {"1_t2", "cc_t0", "sm_ct"}

    clean_csv = prep_root / "preprocessed_manifest_clean.csv"
    manifest_df.to_csv(clean_csv, index=False)

    def fake_ts_api(inp, out_dir, *, task, roi_subset, fast, device="gpu"):
        out_dir = Path(out_dir)
        sac = np.zeros((16, 16, 16), dtype=np.uint8)
        sac[2:5, 4:8, 12:15] = 1
        nib.save(nib.Nifti1Image(sac, np.eye(4)), str(out_dir / "sacrum.nii.gz"))

    cfg = load_dataset_config()
    with patch("pi_cmgt.segmentation.totalseg_runner._run_totalseg_api", side_effect=fake_ts_api):
        res = run_totalsegmentator_completion(
            tmp_path / "data", config=cfg, clean_manifest_csv=clean_csv, device="cpu"
        )
    assert res["completed"] == 3
    assert res["failed"] == 0
    harm_df = pd.read_csv(res["harmonized_manifest_csv"])
    sp_row = harm_df[harm_df["dataset"] == "spider"].iloc[0]
    merged_arr = nib.load(sp_row["canonical_mask_path"]).get_fdata()
    assert 1 in np.unique(merged_arr)
    assert 2 in np.unique(merged_arr)
    assert 3 in np.unique(merged_arr)


def test_trabecular_radiomics_icc_and_in_fold_selection(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    data_root = tmp_path / "data"
    prep_root = data_root / "preprocessed"
    (prep_root / "splits").mkdir(parents=True, exist_ok=True)

    # Create 12 synthetic patients with vertebrae + canal
    harm_rows = []
    manifest_rows = []
    for i in range(1, 13):
        pid = f"PAT_{i:02d}"
        vol = rng.normal(loc=0.5, scale=0.15, size=(28, 28, 28)).astype(np.float32)
        mask = np.zeros((28, 28, 28), dtype=np.uint8)
        mask[6:18, 6:18, 4:12] = 1  # vertebra L5
        mask[6:18, 6:18, 15:23] = 1  # vertebra L4
        mask[20:24, 10:14, 3:24] = 2  # spinal canal

        img_p = prep_root / f"spine_mets_ct_seg/{pid}/CT.nii.gz"
        msk_p = prep_root / f"harmonized_masks/spine_mets_ct_seg/{pid}_canon.nii.gz"
        img_p.parent.mkdir(parents=True, exist_ok=True)
        msk_p.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(vol, np.eye(4)), str(img_p))
        nib.save(nib.Nifti1Image(mask, np.eye(4)), str(msk_p))

        harm_rows.append(
            {
                "patient_id": pid,
                "dataset": "spine_mets_ct_seg",
                "modality": "CT",
                "series_uid": f"{pid}_s1",
                "image_nii_path": str(img_p),
                "base_mask_path": "",
                "canonical_mask_path": str(msk_p),
                "status": "completed",
            }
        )
        manifest_rows.append(
            {
                "patient_id": pid,
                "dataset": "spine_mets_ct_seg",
                "label_fragility": i % 2,
                "label_instability": (i + 1) % 2,
                "sins_radiographic": 3 + (i % 5),
            }
        )

    # Verify single-patient trabecular erosion + pure-NumPy IBSI radiomics extraction
    trab, cort = erode_trabecular_core(nib.load(harm_rows[0]["canonical_mask_path"]).get_fdata() == 1, erosion_voxels=2)
    assert int(np.sum(trab)) > 0 and int(np.sum(cort)) > 0

    one_rows = extract_patient_radiomics(
        patient_id="PAT_01",
        dataset="spine_mets_ct_seg",
        modality="CT",
        image_nii=Path(harm_rows[0]["image_nii_path"]),
        canonical_mask_nii=Path(harm_rows[0]["canonical_mask_path"]),
        compute_perturbed=True,
        prefer_pyradiomics=False,
    )
    assert len(one_rows) == 4  # 2 vertebrae x (orig + perturbed)
    assert any(k.startswith("trab_glcm_") for k in one_rows[0])
    assert one_rows[0]["d_canal_min_mm"] > 0

    # Test ICC(2,1) & in-fold selection directly
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert compute_icc_2_1(a, a + 0.01) > 0.99
    assert compute_icc_2_1(a, -a) < 0.0

    # Build patient splits and run full radiomics + in-fold selection
    pd.DataFrame(harm_rows).to_csv(prep_root / "harmonized_segmentation_manifest.csv", index=False)
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(prep_root / "preprocessed_manifest_clean.csv", index=False)
    _, splits_dict = create_patient_level_splits(
        manifest_df, patient_col="patient_id", stratify_col="label_fragility", holdout_ratio=0.2, n_folds=5, seed=42
    )
    (prep_root / "splits" / "patient_splits.json").write_text(json.dumps(splits_dict), encoding="utf-8")

    # Patch ProcessPoolExecutor to run cleanly in-process during unit test
    class _SyncPool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def submit(self, fn, *args, **kwargs):
            from concurrent.futures import Future

            f: Future = Future()
            f.set_result(fn(*args, **kwargs))
            return f

    with patch("pi_cmgt.radiomics.feature_selection.ProcessPoolExecutor", _SyncPool):
        report = run_radiomics_extraction_and_selection(
            data_root=data_root, workers=1, prefer_pyradiomics=False
        )

    assert report["unique_patients"] == 12
    assert len(report["folds"]) == 5
    fold0_train = pd.read_csv(data_root / "outputs/phase2/radiomics/radiomics_fold_0_train.csv")
    assert not fold0_train.empty


def test_phase2_cli_and_entrypoint_delegation(tmp_path: Path) -> None:
    job_mod = importlib.import_module("job_phase2")
    cli_mod = importlib.import_module("scripts.run_phase2")

    with patch.object(job_mod, "ensure_phase2_packages"), patch.object(
        cli_mod, "main", return_value=0
    ) as mock_cli:
        assert job_mod.run() == 0
    mock_cli.assert_called_once_with(
        [
            "--stage",
            "all",
            "--arch",
            "swinunetr",
            "--epochs",
            "25",
            "--fast-totalseg",
            "--workers",
            "4",
        ]
    )

    with patch.object(cli_mod, "require_cuda", return_value="cuda"), patch.object(
        cli_mod, "run_totalsegmentator_completion", return_value={"completed": 10}
    ), patch.object(
        cli_mod, "train_and_evaluate_segmentation", return_value={"arch": "swinunetr"}
    ), patch.object(
        cli_mod, "run_radiomics_extraction_and_selection", return_value={"unique_patients": 10}
    ):
        rc = cli_mod.main(["--stage", "all", "--data-root", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "outputs/phase2/phase2_summary.json").exists()


def test_backbone_crop_cache_and_vram_safeguards(tmp_path: Path) -> None:
    from pi_cmgt.segmentation.backbone_trainer import (
        crop_to_spine_roi,
        fast_multiclass_dice,
        prepare_segmentation_crop_cache,
    )

    # Create a large sparse volume with small spine foreground in the center
    img = np.zeros((160, 160, 140), dtype=np.float32)
    lbl = np.zeros((160, 160, 140), dtype=np.uint8)
    img[70:90, 70:90, 60:90] = 0.8
    lbl[70:90, 70:90, 60:90] = 1

    c_img, c_lbl = crop_to_spine_roi(img, lbl, margin_vox=(10, 10, 10), min_size=(64, 64, 64))
    assert c_img.shape == c_lbl.shape
    assert all(d >= 64 for d in c_img.shape)
    assert c_img.shape[0] < img.shape[0]
    assert int(np.sum(c_lbl == 1)) == int(np.sum(lbl == 1))
    assert fast_multiclass_dice(c_lbl, c_lbl) == 1.0

    # Verify npz crop cache creation
    img_p = tmp_path / "vol.nii.gz"
    lbl_p = tmp_path / "msk.nii.gz"
    nib.save(nib.Nifti1Image(img, np.eye(4)), str(img_p))
    nib.save(nib.Nifti1Image(lbl, np.eye(4)), str(lbl_p))
    harm_df = pd.DataFrame(
        [{"patient_id": "P1", "dataset": "spider", "series_uid": "s1", "image_nii_path": str(img_p), "canonical_mask_path": str(lbl_p)}]
    )
    cache_df = prepare_segmentation_crop_cache(harm_df, tmp_path / "cache")
    assert len(cache_df) == 1
    assert Path(cache_df.iloc[0]["npz_path"]).exists()

    trainer_src = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "pi_cmgt"
        / "segmentation"
        / "backbone_trainer.py"
    ).read_text(encoding="utf-8")
    assert 'device="cpu"' in trainer_src
    assert "DataLoader" not in trainer_src
    assert "expandable_segments" not in (
        Path(__file__).resolve().parents[1] / "job_phase2.py"
    ).read_text(encoding="utf-8").split('os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF"')[1].splitlines()[0]
