"""Offline unit & integration tests for Phase 3: OpenKBP calibration, Virtual Dosiomics, and Spine Graphs."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
import torch

from pi_cmgt.dosiomics.cohort_extractor import run_cohort_virtual_dosiomics
from pi_cmgt.dosiomics.openkbp_calibrator import (
    calibrate_and_validate_openkbp,
    compute_3d_gamma_passing_rate,
)
from pi_cmgt.dosiomics.virtual_dose import (
    build_anatomical_target_proxy,
    compute_eqd2_map,
    compute_virtual_dose_field,
)
from pi_cmgt.graph.spine_graph import (
    DOSE_FEATURE_SUFFIXES,
    build_fold_spine_graphs,
    compute_mechanical_edge_weight,
)


def _write_sparse_openkbp_csv(path: Path, arr: np.ndarray, *, is_mask: bool) -> None:
    flat = arr.ravel()
    nz = np.flatnonzero(flat > 0) if is_mask else np.flatnonzero(flat > 1e-6)
    if is_mask:
        pd.DataFrame({"0": nz}).to_csv(path)
    else:
        pd.DataFrame({"data": flat[nz]}, index=nz).to_csv(path)


def test_virtual_dose_eqd2_and_target_proxy() -> None:
    shape = (24, 24, 30)
    ptv = np.zeros(shape, dtype=bool)
    ptv[8:16, 8:16, 10:20] = True
    canal = np.zeros(shape, dtype=bool)
    canal[18:21, 10:14, 5:25] = True

    dose = compute_virtual_dose_field(
        [(ptv, 50.0)],
        canal_mask=canal,
        mu_eff=0.04,
        alpha_spare=0.5,
        sigma_canal=3.0,
        spacing_mm=(1.0, 1.0, 1.0),
    )
    # Inside target far from canal (8 mm = 2.67 sigma) -> > 48 Gy; inside canal -> spared by > 50%
    assert float(dose[10, 10, 15]) > 48.0
    assert float(dose[19, 12, 15]) < float(dose[10, 10, 15]) * 0.55

    # EQD2 identity check at 2.0 Gy per fraction (25 fx * 2 Gy = 50 Gy)
    eqd2_2gy = compute_eqd2_map(np.array([50.0], dtype=np.float32), n_fractions=25, alpha_beta=3.0)
    assert abs(float(eqd2_2gy[0]) - 50.0) < 1e-4

    # Monotonic escalation at 2.0 Gy/fx -> 15 < 20 < 25 < 30 fx
    eqd_vals = [
        float(compute_eqd2_map(np.array([2.0 * fx], dtype=np.float32), n_fractions=fx, alpha_beta=3.0)[0])
        for fx in (15, 20, 25, 30)
    ]
    assert eqd_vals == sorted(eqd_vals) and eqd_vals[0] < eqd_vals[-1]

    canon = np.zeros((20, 20, 40), dtype=np.int32)
    canon[6:12, 6:12, 5:30] = 1
    canon[6:12, 6:12, 30:38] = 3
    spine_tgt = build_anatomical_target_proxy(canon, dataset="spine_mets_ct_seg")
    pelvis_tgt = build_anatomical_target_proxy(canon, dataset="tcga_cesc")
    assert np.any(spine_tgt)
    assert np.any(pelvis_tgt)
    assert int(np.sum(pelvis_tgt[:, :, 30:38])) > 0


def test_openkbp_calibration_dvh_and_3d_gamma(tmp_path: Path) -> None:
    shape = (128, 128, 128)
    kbp_root = tmp_path / "data" / "raw" / "openkbp" / "provided-data"

    ptv = np.zeros(shape, dtype=bool)
    ptv[54:74, 54:74, 54:74] = True
    cord = np.zeros(shape, dtype=bool)
    cord[78:84, 60:66, 40:88] = True
    possible = np.zeros(shape, dtype=bool)
    possible[36:94, 36:94, 36:94] = True

    true_dose = compute_virtual_dose_field(
        [(ptv, 70.0)],
        canal_mask=cord,
        mu_eff=0.06,
        alpha_spare=0.65,
        sigma_canal=8.0,
        spacing_mm=(2.0, 2.0, 2.0),
    )

    assert compute_3d_gamma_passing_rate(true_dose, true_dose, mask=possible, spacing_mm=(2.0, 2.0, 2.0)) == 1.0
    shifted = true_dose * 0.6
    assert compute_3d_gamma_passing_rate(true_dose, shifted, mask=possible, spacing_mm=(2.0, 2.0, 2.0)) < 0.9

    for split_name, pat_names in (
        ("train-pats", ["pt_1", "pt_2", "pt_3"]),
        ("validation-pats", ["pt_4"]),
        ("test-pats", ["pt_5"]),
    ):
        for pname in pat_names:
            pdir = kbp_root / split_name / pname
            pdir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([2.0, 2.0, 2.0]).to_csv(pdir / "voxel_dimensions.csv", index=False)
            _write_sparse_openkbp_csv(pdir / "PTV70.csv", ptv, is_mask=True)
            _write_sparse_openkbp_csv(pdir / "SpinalCord.csv", cord, is_mask=True)
            _write_sparse_openkbp_csv(pdir / "possible_dose_mask.csv", possible, is_mask=True)
            _write_sparse_openkbp_csv(pdir / "dose.csv", true_dose * possible, is_mask=False)

    res = calibrate_and_validate_openkbp(tmp_path / "data", max_calib_patients=3, overwrite=True)
    assert Path(res["table3_csv"]).exists()
    assert Path(res["table3_md"]).exists()
    cal_row = [r for r in res["table3_rows"] if "Calibrated" in r["method"]][0]
    base_row = [r for r in res["table3_rows"] if "Baseline" in r["method"]][0]
    assert cal_row["mae_gy_mean"] < base_row["mae_gy_mean"]
    assert cal_row["mae_gy_mean"] < 1.5
    assert cal_row["gamma_pass_pct_mean"] > 95.0


def test_cohort_dosiomics_and_spine_graph_construction_and_cli(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    prep = data_root / "preprocessed"
    harm_dir = prep / "harmonized_masks"
    rad_dir = data_root / "outputs" / "phase2" / "radiomics"
    p2_dir = data_root / "outputs" / "phase2"
    (prep / "splits").mkdir(parents=True)
    rad_dir.mkdir(parents=True)

    # Create cosmetic ('cv_val',) Table 2 file to test cleanup
    (p2_dir / "table2_segmentation_summary.md").write_text("| ('cv_val',) | Vertebral Body |\n")

    patients = [
        ("SPINE_METS_CT_SEG_1", "spine_mets_ct_seg", "CT", 1.0, 1.0, 8),
        ("SPINE_METS_CT_SEG_2", "spine_mets_ct_seg", "CT", 0.0, 0.0, 6),
        ("SPINE_METS_CT_SEG_3", "spine_mets_ct_seg", "CT", 1.0, 0.0, 7),
        ("SPIDER_10", "spider", "MR", np.nan, np.nan, 0),
        ("SPIDER_11", "spider", "MR", np.nan, np.nan, 0),
        ("TCGA_20", "tcga_cesc", "MR", np.nan, np.nan, 0),
    ]

    harm_rows = []
    rad_rows = []
    splits_json = {
        "holdout_patients": ["SPINE_METS_CT_SEG_3"],
        "folds": {
            "0": {
                "train_patients": ["SPINE_METS_CT_SEG_1", "SPIDER_10", "SPIDER_11", "TCGA_20"],
                "val_patients": ["SPINE_METS_CT_SEG_2"],
            }
        },
    }
    (prep / "splits" / "patient_splits.json").write_text(json.dumps(splits_json))

    for pid, ds, mod, yf, yi, sins in patients:
        mask_arr = np.zeros((24, 24, 48), dtype=np.int32)
        mask_arr[6:14, 6:14, 6:16] = 1
        mask_arr[6:14, 6:14, 20:30] = 1
        mask_arr[6:14, 6:14, 34:44] = 3
        mask_arr[16:19, 8:12, 6:44] = 2

        ds_mask_dir = harm_dir / ds
        ds_mask_dir.mkdir(parents=True, exist_ok=True)
        m_path = ds_mask_dir / f"{pid}__s1__canonical_mask.nii.gz"
        nib.save(nib.Nifti1Image(mask_arr, np.eye(4)), str(m_path))
        harm_rows.append(
            {
                "patient_id": pid,
                "dataset": ds,
                "modality": mod,
                "canonical_mask_path": str(m_path),
                "base_mask_path": "",
            }
        )
        for idx_node, (nname, cz) in enumerate([("V_1", 10.5), ("V_2", 24.5), ("Sacrum", 38.5)]):
            rad_rows.append(
                {
                    "patient_id": pid,
                    "dataset": ds,
                    "modality": mod,
                    "node_name": nname,
                    "centroid_x_mm": 10.0,
                    "centroid_y_mm": 10.0,
                    "centroid_z_mm": cz,
                    "d_canal_min_mm": 3.0 + idx_node,
                    "is_perturbed": 0,
                    "label_fragility": yf,
                    "label_instability": yi,
                    "sins_radiographic": sins if pd.notna(yf) else np.nan,
                    "trab_firstorder_Mean": 0.5 + 0.1 * idx_node,
                    "cort_firstorder_Entropy": 2.1 - 0.1 * idx_node,
                }
            )

    pd.DataFrame(harm_rows).to_csv(prep / "harmonized_segmentation_manifest.csv", index=False)
    rad_df = pd.DataFrame(rad_rows)
    sel_feats = ["trab_firstorder_Mean", "cort_firstorder_Entropy"]
    (rad_dir / "selected_features_fold_0.json").write_text(
        json.dumps({"selected_features": sel_feats})
    )
    rad_df[rad_df["patient_id"].isin(splits_json["folds"]["0"]["train_patients"])].to_csv(
        rad_dir / "radiomics_fold_0_train.csv", index=False
    )
    rad_df[rad_df["patient_id"].isin(splits_json["folds"]["0"]["val_patients"])].to_csv(
        rad_dir / "radiomics_fold_0_val.csv", index=False
    )
    rad_df[rad_df["patient_id"].isin(splits_json["holdout_patients"])].to_csv(
        rad_dir / "radiomics_fold_0_holdout.csv", index=False
    )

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

    with patch("pi_cmgt.dosiomics.cohort_extractor.ProcessPoolExecutor", _SyncPool):
        dos_sum = run_cohort_virtual_dosiomics(
            data_root,
            calibrated_params={"mu_eff": 0.04, "alpha_spare": 0.5, "sigma_canal": 8.0},
            workers=1,
            overwrite=True,
        )
    assert dos_sum["unique_patients"] == 6
    assert dos_sum["total_vertebra_nodes"] == 18

    g_sum = build_fold_spine_graphs(data_root, folds=[0], overwrite=True)
    assert g_sum["folds"]["0"]["train_graphs"] == 4
    assert g_sum["folds"]["0"]["labeled_train"] == 1
    assert g_sum["folds"]["0"]["labeled_holdout"] == 1

    bundle = torch.load(Path(g_sum["folds"]["0"]["graph_pt"]), weights_only=False)
    assert bundle["feature_dims"]["total"] == len(sel_feats) + len(DOSE_FEATURE_SUFFIXES) + 5
    tr_graphs = bundle["train"]
    sm_graph = [g for g in tr_graphs if g["patient_id"] == "SPINE_METS_CT_SEG_1"][0]
    sp_graph = [g for g in tr_graphs if g["patient_id"] == "SPIDER_10"][0]

    assert sm_graph["has_clinical_label"] is True
    assert float(sm_graph["y_frag"]) == 1.0
    assert sp_graph["has_clinical_label"] is False
    assert float(sp_graph["y_frag"]) == -1.0
    assert sm_graph["x"].shape == (3, bundle["feature_dims"]["total"])
    assert sm_graph["edge_weight"].shape[0] == sm_graph["edge_index"].shape[1]
    assert int(sm_graph["node_visibility_mask"].sum()) == 3
    # Verify counterfactual EQD2 monotonically increases across 15 -> 20 -> 25 -> 30 fx
    eqd_means = sm_graph["eqd2_mean_by_fx"]
    assert torch.all(eqd_means[0] < eqd_means[1])
    assert torch.all(eqd_means[1] < eqd_means[2])
    assert torch.all(eqd_means[2] < eqd_means[3])

    # Mechanical edge weight bounds
    w_near = compute_mechanical_edge_weight(10.0, 3.0, 4.0)
    w_far = compute_mechanical_edge_weight(60.0, 20.0, 20.0)
    assert 0.0 < w_far < w_near <= 1.0

    # Test CLI & job_phase3 entrypoint delegation + Table 2 label cleanup
    job_mod = importlib.import_module("job_phase3")
    cli_mod = importlib.import_module("scripts.run_phase3")
    job_mod.tidy_phase2_table2_split_labels(data_root)
    assert "('cv_val',)" not in (p2_dir / "table2_segmentation_summary.md").read_text()

    with patch.object(job_mod, "ensure_phase3_packages"), patch.object(
        job_mod, "tidy_phase2_table2_split_labels"
    ), patch.object(cli_mod, "main", return_value=0) as mock_cli:
        assert job_mod.run() == 0
    mock_cli.assert_called_once_with(["--stage", "all", "--workers", "8"])
