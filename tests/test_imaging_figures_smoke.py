"""CPU smoke tests verifying all 3 600-DPI imaging figure renderers end-to-end on synthetic volumes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

import scripts.make_imaging_figures as mif


def _make_synthetic_openkbp_patient(pat_dir: Path, shape: tuple[int, int, int] = (48, 48, 32)) -> None:
    pat_dir.mkdir(parents=True, exist_ok=True)
    (pat_dir / "voxel_dimensions.csv").write_text("2.5\n2.5\n2.5\n", encoding="utf-8")
    zz, yy, xx = np.meshgrid(np.arange(shape[2]), np.arange(shape[1]), np.arange(shape[0]), indexing="ij")
    # Put coordinates in (X, Y, Z)
    xg, yg, zg = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
    body = ((xg - 24) / 16.0) ** 2 + ((yg - 24) / 16.0) ** 2 <= 1.0
    ptv = ((xg - 18) ** 2 + (yg - 24) ** 2 <= 25) & (zg >= 10) & (zg <= 22)
    cord = ((xg - 32) ** 2 + (yg - 24) ** 2 <= 6) & (zg >= 6) & (zg <= 26)
    ct = np.where(body, 50.0, -1000.0).astype(np.float32)

    d_ptv = np.sqrt((xg - 18) ** 2 + (yg - 24) ** 2 + 0.5 * (zg - 16) ** 2) * 2.5
    dose = np.where(body, 70.0 * np.exp(-0.035 * np.maximum(0.0, d_ptv - 10.0)), 0.0).astype(np.float32)

    def _save_dense(fname: str, arr: np.ndarray, is_mask: bool) -> None:
        flat = arr.ravel()
        nz = np.flatnonzero(flat != 0)
        if is_mask:
            pd.DataFrame({"data": np.ones(len(nz))}, index=nz).to_csv(pat_dir / fname)
        else:
            pd.DataFrame({"data": flat[nz]}, index=nz).to_csv(pat_dir / fname)

    # Note: make_imaging_figures uses OPENKBP_SHAPE=(128,128,128) for sparse decode, so compute linear idx on (128,128,128)
    for fname, arr, is_m in [
        ("possible_dose_mask.csv", body, True),
        ("PTV70.csv", ptv, True),
        ("SpinalCord.csv", cord, True),
        ("ct.csv", ct, False),
        ("dose.csv", dose, False),
    ]:
        full = np.zeros((128, 128, 128), dtype=np.float32)
        full[40 : 40 + shape[0], 40 : 40 + shape[1], 48 : 48 + shape[2]] = arr
        flat = full.ravel()
        nz = np.flatnonzero(flat != 0)
        pd.DataFrame({"data": np.ones(len(nz)) if is_m else flat[nz]}, index=nz).to_csv(pat_dir / fname)


def test_imaging_figures_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_root = tmp_path / "pi_cmgt_data"
    prep_dir = data_root / "preprocessed"
    crop_dir = prep_dir / "seg_crop_cache"
    ckpt_seg = data_root / "checkpoints" / "segmentation"
    out_p2 = data_root / "outputs" / "phase2"
    out_p3 = data_root / "outputs" / "phase3"
    out_p4 = data_root / "outputs" / "phase4"
    for d in (crop_dir, ckpt_seg, out_p2, out_p3, out_p4):
        d.mkdir(parents=True, exist_ok=True)

    # Synthetic spine NIfTI & crops
    vol = np.random.default_rng(7).normal(0.3, 0.05, size=(64, 64, 64)).astype(np.float32)
    mask = np.zeros((64, 64, 64), dtype=np.uint8)
    mask[26:38, 28:40, 12:52] = 1
    mask[28:36, 18:24, 12:52] = 2
    mask[26:38, 26:40, 6:12] = 3

    manifest_rows = []
    seg_rows = []
    for pid, ds, sp, fd in [
        ("SPIDER_118", "spider", "holdout_test", -1),
        ("SPINE_METS_CT_SEG_14636", "spine_mets_ct_seg", "holdout_test", -1),
        ("SPINE_METS_CT_SEG_14293", "spine_mets_ct_seg", "cv_val", 2),
        ("SPINE_METS_CT_SEG_14445", "spine_mets_ct_seg", "cv_val", 2),
    ]:
        img_p = prep_dir / f"{pid}_img.nii.gz"
        msk_p = prep_dir / f"{pid}_canon.nii.gz"
        nib.save(nib.Nifti1Image(vol, np.eye(4)), str(img_p))
        nib.save(nib.Nifti1Image(mask, np.eye(4)), str(msk_p))
        np.savez(crop_dir / f"{pid}__S1.npz", image=vol, label=mask)
        manifest_rows.append(
            {"patient_id": pid, "dataset": ds, "image_nii_path": str(img_p), "canonical_mask_path": str(msk_p), "base_mask_path": ""}
        )
        seg_rows.append(
            {
                "patient_id": pid, "dataset": ds, "eval_split": sp, "fold": fd,
                "mean_dsc": 0.85, "vertebra_dsc": 0.86, "canal_dsc": 0.88, "sacrum_dsc": 0.78,
                "vertebra_hd95_mm": 10.0, "sacrum_hd95_mm": 25.0,
            }
        )

    pd.DataFrame(manifest_rows).to_csv(prep_dir / "harmonized_segmentation_manifest.csv", index=False)
    pd.DataFrame(seg_rows).to_csv(out_p2 / "segmentation_metrics_per_fold.csv", index=False)

    # Save synthetic checkpoint / mock MONAI predictor when MONAI+einops aren't both present locally
    if importlib.util.find_spec("monai") is not None and importlib.util.find_spec("einops") is not None:
        import torch
        from pi_cmgt.segmentation.backbone_trainer import build_segmentation_model

        seg_net = build_segmentation_model(arch="swinunetr", in_channels=2, out_channels=4, patch_size=(64, 64, 64))
        torch.save(seg_net.state_dict(), ckpt_seg / "seg_swinunetr_fold_3_best.pt")
        torch.save(seg_net.state_dict(), ckpt_seg / "seg_swinunetr_fold_2_best.pt")
    else:
        class _DummyPred:
            pass

        monkeypatch.setattr(mif, "_load_seg_model_for_fold", lambda root, fid, device="cpu": (_DummyPred(), (64, 64, 64)))
        monkeypatch.setattr(mif, "_predict_crop_volume", lambda model, img, **kw: mask.copy())

    # OpenKBP synthetic test patient
    _make_synthetic_openkbp_patient(data_root / "raw" / "openkbp" / "provided-data" / "test-pats" / "pt_339")
    (out_p3 / "calibrated_dose_params.json").write_text(
        json.dumps({"calibrated_params": {"mu_eff": 0.037448, "alpha_spare": 0.147162, "sigma_canal": 3.54}}),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"patient_id": "pt_339", "openkbp_split": "test-pats", "method": "Uncalibrated Baseline", "mae_gy": 8.6, "cord_dmax_err_gy": 5.8, "gamma_3pct_3mm": 0.17},
            {"patient_id": "pt_339", "openkbp_split": "test-pats", "method": "Calibrated Virtual Dose-Field", "mae_gy": 7.0, "cord_dmax_err_gy": 0.8, "gamma_3pct_3mm": 0.15},
        ]
    ).to_csv(out_p3 / "openkbp_patient_metrics.csv", index=False)

    # XAI table
    pd.DataFrame(
        [
            {"dataset": "spine_mets_ct_seg", "patient_id": "SPINE_METS_CT_SEG_14445", "node_name": "V_1", "node_attention": 0.5, "node_risk_frag": 0.57, "eqd2_fx25_gy": 25.0},
            {"dataset": "spine_mets_ct_seg", "patient_id": "SPINE_METS_CT_SEG_14445", "node_name": "Sacrum", "node_attention": 0.5, "node_risk_frag": 0.57, "eqd2_fx25_gy": 2.0},
        ]
    ).to_csv(out_p4 / "xai_node_attention.csv", index=False)

    out_figs = tmp_path / "figs_out"
    rc = mif.main(["--data-root", str(data_root), "--out-dir", str(out_figs)])
    assert rc == 0
    for name in ("figure8_imaging_seg_domain_gap", "figure9_imaging_openkbp_dose", "figure10_imaging_spine_eqd2_and_xai"):
        png = out_figs / f"{name}.png"
        svg = out_figs / f"{name}.svg"
        assert png.exists() and png.stat().st_size > 10_000
        assert svg.exists() and svg.stat().st_size > 10_000
    assert (out_figs.parent / "imaging_figures.zip").exists()
