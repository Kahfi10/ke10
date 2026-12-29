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
        job_mod, "ensure_phase2_v2_clean_geometry"
    ), patch.object(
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
            "40",
            "--fast-totalseg",
            "--workers",
            "8",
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


def test_vectorized_glrlm_and_bbox_crop_equivalence(tmp_path: Path) -> None:
    from scipy.ndimage import binary_erosion, distance_transform_edt

    from pi_cmgt.radiomics.extractor import _extract_numpy_ibsi_features, _quantize_roi_values
    from pi_cmgt.segmentation.metrics import compute_binary_surface_metrics

    rng = np.random.default_rng(123)
    vol = rng.normal(0.5, 0.25, size=(120, 120, 110)).astype(np.float32)
    mask = np.zeros_like(vol, dtype=bool)
    mask[50:66, 48:64, 42:62] = True
    # Leave a hole inside ROI to test non-contiguous runs along every axis
    mask[56:60, 54:58, 50:54] = False

    feats = _extract_numpy_ibsi_features(vol, mask, spacing_mm=(1.0, 1.0, 1.0), n_bins=32)

    # Naive reference GLRLM on cropped ROI
    sub_v = vol[50:66, 48:64, 42:62]
    sub_m = mask[50:66, 48:64, 42:62]
    q_vol = np.full(sub_v.shape, -1, dtype=np.int32)
    q_vol[sub_m] = _quantize_roi_values(sub_v[sub_m].astype(np.float64), n_bins=32)
    max_run = max(sub_v.shape)
    ref_glrlm = np.zeros((32, max_run), dtype=np.float64)
    for axis in (0, 1, 2):
        flat = np.moveaxis(q_vol, axis, -1).reshape(-1, sub_v.shape[axis])
        for line in flat:
            cur, rlen = -1, 0
            for val in line:
                if val < 0:
                    if cur >= 0 and rlen > 0:
                        ref_glrlm[cur, rlen - 1] += 1.0
                    cur, rlen = -1, 0
                elif val == cur:
                    rlen += 1
                else:
                    if cur >= 0 and rlen > 0:
                        ref_glrlm[cur, rlen - 1] += 1.0
                    cur, rlen = int(val), 1
            if cur >= 0 and rlen > 0:
                ref_glrlm[cur, rlen - 1] += 1.0
    nr = float(ref_glrlm.sum())
    rl_idx = np.arange(1, max_run + 1, dtype=np.float64)[None, :]
    assert abs(feats["glrlm_ShortRunEmphasis"] - float(np.sum(ref_glrlm / (rl_idx**2)) / nr)) < 1e-12
    assert abs(feats["glrlm_LongRunEmphasis"] - float(np.sum(ref_glrlm * (rl_idx**2)) / nr)) < 1e-12
    assert abs(feats["glrlm_GrayLevelNonUniformity"] - float(np.sum(ref_glrlm.sum(axis=1) ** 2) / nr)) < 1e-10
    assert abs(feats["glrlm_RunLengthNonUniformity"] - float(np.sum(ref_glrlm.sum(axis=0) ** 2) / nr)) < 1e-10

    # Verify global centroids + d_canal preserve offset inside large padded volume
    canon = np.zeros(vol.shape, dtype=np.int32)
    canon[50:66, 48:64, 42:62] = 1
    canon[68:76, 50:60, 44:60] = 2  # spinal canal 2 voxels away in X/Z -> min distance ~2.0 mm
    img_p = tmp_path / "padded_vol.nii.gz"
    msk_p = tmp_path / "padded_msk.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(img_p))
    nib.save(nib.Nifti1Image(canon, np.eye(4)), str(msk_p))
    rows = extract_patient_radiomics(
        patient_id="OFF1",
        dataset="tcga_cesc",
        modality="MR",
        image_nii=img_p,
        canonical_mask_nii=msk_p,
        compute_perturbed=True,
        prefer_pyradiomics=False,
    )
    assert len(rows) == 2
    assert abs(rows[0]["centroid_x_mm"] - 57.5) < 0.2
    assert abs(rows[0]["centroid_y_mm"] - 55.5) < 0.2
    assert abs(rows[0]["centroid_z_mm"] - 51.5) < 0.2
    assert rows[0]["d_canal_min_mm"] > 0.0

    # Verify surface metrics bbox matches uncropped EDT exactly
    pred = mask
    gt = np.zeros_like(mask)
    gt[51:67, 49:65, 43:61] = True
    fast_m = compute_binary_surface_metrics(pred, gt)
    ps = pred ^ binary_erosion(pred, border_value=0)
    gs = gt ^ binary_erosion(gt, border_value=0)
    dists = np.concatenate([distance_transform_edt(~gs)[ps], distance_transform_edt(~ps)[gs]])
    assert abs(fast_m["nsd"] - float(np.mean(dists <= 2.0))) < 1e-12
    assert abs(fast_m["hd95_mm"] - float(np.percentile(dists, 95))) < 1e-12


def test_radiomics_spawn_pool_safety(tmp_path: Path) -> None:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from pi_cmgt.radiomics.feature_selection import _radiomics_worker

    fs_src = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "pi_cmgt"
        / "radiomics"
        / "feature_selection.py"
    ).read_text(encoding="utf-8")
    assert 'get_context("spawn")' in fs_src
    assert "max_tasks_per_child" not in fs_src

    rng = np.random.default_rng(7)
    vol = rng.normal(0.0, 1.0, size=(32, 32, 32)).astype(np.float32)
    canon = np.zeros((32, 32, 32), dtype=np.int32)
    canon[10:20, 10:20, 10:20] = 1
    canon[22:26, 12:18, 10:20] = 2
    img_p = tmp_path / "spawn_v.nii.gz"
    msk_p = tmp_path / "spawn_m.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(img_p))
    nib.save(nib.Nifti1Image(canon, np.eye(4)), str(msk_p))

    task = {
        "patient_id": "SPW1",
        "dataset": "tcga_cesc",
        "modality": "MR",
        "image_nii_path": str(img_p),
        "canonical_mask_path": str(msk_p),
        "base_mask_path": "",
        "compute_perturbed": False,
        "prefer_pyradiomics": False,
    }
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        res = pool.submit(_radiomics_worker, task).result(timeout=30)
    assert len(res) == 1
    assert res[0]["patient_id"] == "SPW1"


def test_v2_two_channel_padding_cleanup_and_dicom_seg_geometry(tmp_path: Path) -> None:
    import sys
    import types
    from pi_cmgt.preprocessing.volume_ops import convert_dicom_seg_to_nifti
    from pi_cmgt.segmentation.backbone_trainer import (
        _pad_to_min_shape,
        _precompute_fg_coords,
        _sample_pos_neg_patch,
        _to_two_channel,
        clean_predicted_mask,
    )
    from pi_cmgt.segmentation.totalseg_runner import repair_spine_mets_masks

    # 1. Disentangled 2-channel [CT, MRI] encoding + dynamic pad/unpad for small crops
    small_img = np.ones((48, 60, 70), dtype=np.float32) * 0.7
    small_lbl = np.zeros((48, 60, 70), dtype=np.uint8)
    small_lbl[15:30, 20:40, 25:45] = 3
    two_ct = _to_two_channel(small_img, is_ct=True)
    two_mr = _to_two_channel(small_img, is_ct=False)
    assert two_ct.shape == (2, 48, 60, 70)
    assert float(two_ct[0].sum()) > 0 and float(two_ct[1].sum()) == 0.0
    assert float(two_mr[1].sum()) > 0 and float(two_mr[0].sum()) == 0.0

    pad_img, pad_lbl, slc = _pad_to_min_shape(small_img, small_lbl, (96, 96, 96))
    assert pad_img.shape == (96, 96, 96)
    assert pad_lbl is not None and pad_lbl[slc].shape == small_lbl.shape
    assert np.array_equal(pad_lbl[slc], small_lbl)

    rng = np.random.default_rng(11)
    fg_coords = _precompute_fg_coords(small_lbl)
    p_img, p_lbl = _sample_pos_neg_patch(
        small_img, small_lbl, (96, 96, 96), rng, is_ct=True, fg_by_cls=fg_coords
    )
    assert p_img.shape == (2, 96, 96, 96)
    assert p_lbl.shape == (1, 96, 96, 96)

    # 2. Speck cleanup strips tiny false sacrum islands while keeping real sacrum
    noisy_pred = np.zeros((50, 50, 50), dtype=np.int32)
    noisy_pred[2:4, 2:4, 2:4] = 3  # 8-voxel dust -> removed
    noisy_pred[20:30, 20:30, 20:30] = 3  # 1000-voxel true sacrum -> preserved
    cleaned = clean_predicted_mask(noisy_pred)
    assert int(np.sum(cleaned[:10, :10, :10] == 3)) == 0
    assert int(np.sum(cleaned[20:30, 20:30, 20:30] == 3)) == 1000

    # 3. Physical DICOM-SEG LPS->RAS conversion preserves ImageOrientationPatient & PixelSpacing
    seg_arr = np.zeros((4, 8, 8), dtype=np.uint8)
    seg_arr[1, 2:5, 2:5] = 1
    seg_arr[2, 2:5, 2:5] = 1
    seg_arr[3, 1:3, 1:3] = 1

    class _Obj:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    frames = []
    for k, seg_id, z_mm in ((0, 1, 100.0), (1, 1, 98.0), (2, 1, 96.0), (3, 2, 96.0)):
        frames.append(
            _Obj(
                SegmentIdentificationSequence=[_Obj(ReferencedSegmentNumber=seg_id)],
                PlanePositionSequence=[_Obj(ImagePositionPatient=[-180.0, -50.0, z_mm])],
            )
        )
    fake_ds = _Obj(
        SegmentSequence=[
            _Obj(SegmentNumber=1, SegmentLabel="L4"),
            _Obj(SegmentNumber=2, SegmentLabel="Lesion_L4"),
        ],
        pixel_array=seg_arr,
        PerFrameFunctionalGroupsSequence=frames,
        SharedFunctionalGroupsSequence=[
            _Obj(
                PlaneOrientationSequence=[_Obj(ImageOrientationPatient=[1, 0, 0, 0, -1, 0])],
                PixelMeasuresSequence=[_Obj(PixelSpacing=[0.75, 0.75], SpacingBetweenSlices=2.0)],
            )
        ],
    )
    recorded: dict[str, object] = {}

    class _FakeSitkImg:
        def __init__(self, arr=None):
            self.arr = arr
            self.origin = None
            self.spacing = None
            self.direction = None

        def SetOrigin(self, o):
            self.origin = o

        def SetSpacing(self, s):
            self.spacing = s

        def SetDirection(self, d):
            self.direction = d

    fake_sitk = types.SimpleNamespace(
        Transform=lambda: "ID",
        sitkNearestNeighbor="NN",
        sitkUInt16="U16",
        ReadImage=lambda path: _FakeSitkImg(),
        GetImageFromArray=lambda arr: _FakeSitkImg(arr),
        Resample=lambda src, ref, *args: recorded.setdefault("resampled", src) or src,
        WriteImage=lambda img, path, **kw: recorded.setdefault("written", path),
    )
    fake_pydicom = types.SimpleNamespace(dcmread=lambda p: fake_ds)
    with patch.dict(sys.modules, {"pydicom": fake_pydicom}), patch(
        "pi_cmgt.preprocessing.volume_ops._require_sitk", return_value=fake_sitk
    ):
        res = convert_dicom_seg_to_nifti(
            tmp_path / "seg.dcm", tmp_path / "ref.nii.gz", tmp_path / "out_mask.nii.gz", overwrite=True
        )
    assert res["native_spacing"] == [0.75, 0.75, 2.0]
    src_img = recorded["resampled"]
    assert src_img.spacing == (0.75, 0.75, 2.0)
    # Direction columns = [row_cos(1,0,0), col_cos(0,-1,0), slice_norm(0,0,-1)]
    assert src_img.direction == (1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0)
    assert src_img.origin == (-180.0, -50.0, 100.0)

    # 4. repair_spine_mets_masks updates vertebra (1) while keeping TotalSegmentator (2, 3)
    dr = tmp_path / "data"
    prep = dr / "preprocessed"
    (prep / "spine_mets_ct_seg").mkdir(parents=True)
    (prep / "harmonized_masks" / "spine_mets_ct_seg").mkdir(parents=True)
    (prep / "seg_crop_cache").mkdir(parents=True)

    ct_p = prep / "spine_mets_ct_seg" / "ct.nii.gz"
    ct_vol = np.zeros((20, 20, 20), dtype=np.float32)
    ct_vol[8:14, 8:14, 8:14] = 0.60
    nib.save(nib.Nifti1Image(ct_vol, np.eye(4)), str(ct_p))

    base_p = prep / "spine_mets_ct_seg" / "seg.nii.gz"
    old_base = np.zeros((20, 20, 20), dtype=np.uint8)
    old_base[1:5, 1:5, 1:5] = 1
    nib.save(nib.Nifti1Image(old_base, np.eye(4)), str(base_p))
    (prep / "spine_mets_ct_seg" / "seg.json").write_text(
        json.dumps({"source_seg": str(tmp_path / "fake.dcm"), "segments": {"1": "L4"}})
    )
    (tmp_path / "fake.dcm").write_bytes(b"DCM")

    harm_p = prep / "harmonized_masks" / "spine_mets_ct_seg" / "SPINE_METS_CT_SEG_1__s1__canonical_mask.nii.gz"
    old_harm = np.zeros((20, 20, 20), dtype=np.uint8)
    old_harm[1:5, 1:5, 1:5] = 1  # corrupted old vertebra
    old_harm[15:18, 10:14, 8:14] = 2  # valid TotalSegmentator canal
    old_harm[8:12, 8:12, 15:19] = 3  # valid TotalSegmentator sacrum
    nib.save(nib.Nifti1Image(old_harm, np.eye(4)), str(harm_p))

    stale_npz = prep / "seg_crop_cache" / "SPINE_METS_CT_SEG_1__s1.npz"
    np.savez(stale_npz, image=ct_vol, label=old_harm)

    pd.DataFrame(
        [
            {
                "patient_id": "SPINE_METS_CT_SEG_1",
                "dataset": "spine_mets_ct_seg",
                "series_uid": "s1",
                "image_nii_path": str(ct_p),
                "mask_nii_path": str(base_p),
            }
        ]
    ).to_csv(prep / "preprocessed_manifest_clean.csv", index=False)

    def _fake_convert(seg_dcm_path, ref_image_nii, out_mask_nii, overwrite=False):
        new_base = np.zeros((20, 20, 20), dtype=np.uint8)
        new_base[8:14, 8:14, 8:14] = 1
        nib.save(nib.Nifti1Image(new_base, np.eye(4)), str(out_mask_nii))
        return {"status": "converted"}

    with patch("pi_cmgt.preprocessing.volume_ops.convert_dicom_seg_to_nifti", side_effect=_fake_convert):
        rep_out = repair_spine_mets_masks(dr)

    assert rep_out["repaired"] == 1
    assert rep_out["old_mean_ct"] == 0.0
    assert rep_out["new_mean_ct"] == 0.6
    assert not stale_npz.exists()
    repaired_harm = np.asarray(nib.load(str(harm_p)).get_fdata(), dtype=np.int32)
    assert int(np.sum(repaired_harm[1:5, 1:5, 1:5] == 1)) == 0
    assert int(np.sum(repaired_harm[8:14, 8:14, 8:14] == 1)) > 0
    assert int(np.sum(repaired_harm == 2)) > 0
    assert int(np.sum(repaired_harm == 3)) > 0
