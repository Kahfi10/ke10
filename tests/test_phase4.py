"""Offline unit & integration tests for Phase 4: PI-CMGT, 6 baselines, Table 4, DeLong, XAI & counterfactuals."""

from __future__ import annotations

import importlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from pi_cmgt.evaluation.metrics_and_tests import (
    compute_classification_metrics,
    delong_roc_test,
    mcnemar_paired_test,
)
from pi_cmgt.graph.spine_graph import compute_mechanical_edge_weight
from pi_cmgt.models.pi_cmgt import (
    PICMGTNet,
    collate_spine_graphs,
    compute_axial_continuity_loss,
    compute_mmd_loss,
    compute_monotonicity_loss,
)
from pi_cmgt.models.trainer import (
    ABLATION_SPECS,
    FEATURE_FUSION_NAMES,
    MODEL_ORDER,
    run_phase4_benchmark_and_training,
)


def _make_synthetic_graph(
    pid: str,
    *,
    is_ct: bool,
    has_label: bool,
    y_frag: int,
    y_instab: int,
    n_nodes: int,
    d_rad: int,
    d_dose: int,
    d_morph: int,
    rng: np.random.Generator,
) -> dict:
    signal = 1.1 if y_frag == 1 else -1.1
    inst_sig = 0.9 if y_instab == 1 else -0.9
    x_rad = torch.from_numpy(
        (rng.normal(0.0, 0.5, size=(n_nodes, d_rad)) + (signal if has_label else 0.0)).astype(
            np.float32
        )
    )
    dose_base = rng.normal(0.0, 0.3, size=(n_nodes, d_dose)) + (0.4 * inst_sig if has_label else 0.0)
    dose_scenarios = {
        "15": torch.from_numpy((dose_base - 0.8).astype(np.float32)),
        "20": torch.from_numpy((dose_base - 0.3).astype(np.float32)),
        "25": torch.from_numpy(dose_base.astype(np.float32)),
        "30": torch.from_numpy((dose_base + 0.6).astype(np.float32)),
    }
    x_dose = dose_scenarios["25"]
    z_coords = np.linspace(0.0, float(n_nodes - 1) * 25.0, n_nodes, dtype=np.float32)
    x_morph = torch.from_numpy(
        np.column_stack(
            [
                np.linspace(0.0, 1.0, n_nodes, dtype=np.float32),
                np.array([0.0] * (n_nodes - 1) + [1.0], dtype=np.float32),
                np.full(n_nodes, 0.25 if (has_label and y_instab == 1) else 0.75, dtype=np.float32),
                np.full(n_nodes, 1.0 if is_ct else 0.0, dtype=np.float32),
                np.full(n_nodes, n_nodes / 20.0, dtype=np.float32),
            ]
        )
    )
    x_full = torch.cat([x_rad, x_dose, x_morph], dim=1)

    src, dst, ew, ea = [], [], [], []
    for u in range(n_nodes):
        for v in range(n_nodes):
            if abs(u - v) <= 2:
                dz = abs(float(z_coords[u] - z_coords[v]))
                w = compute_mechanical_edge_weight(dz, 5.0, 5.0)
                src.append(u)
                dst.append(v)
                ew.append(w)
                ea.append([w, dz / 50.0, float(abs(u - v)), 0.25])

    eqd2_by_fx = torch.stack(
        [
            torch.full((n_nodes,), 12.0, dtype=torch.float32),
            torch.full((n_nodes,), 16.0, dtype=torch.float32),
            torch.full((n_nodes,), 20.0, dtype=torch.float32),
            torch.full((n_nodes,), 25.0, dtype=torch.float32),
        ],
        dim=0,
    )

    return {
        "patient_id": pid,
        "dataset": "spine_mets_ct_seg" if is_ct else "spider",
        "domain_id": 0 if is_ct else 1,
        "is_ct": 1 if is_ct else 0,
        "has_clinical_label": has_label,
        "y_frag": torch.tensor(float(y_frag) if has_label else -1.0, dtype=torch.float32),
        "y_instab": torch.tensor(float(y_instab) if has_label else -1.0, dtype=torch.float32),
        "x": x_full,
        "x_rad": x_rad,
        "x_dose": x_dose,
        "x_morph": x_morph,
        "dose_scenarios": dose_scenarios,
        "eqd2_mean_by_fx": eqd2_by_fx,
        "edge_index": torch.tensor([src, dst], dtype=torch.long),
        "edge_weight": torch.tensor(ew, dtype=torch.float32),
        "edge_attr": torch.tensor(ea, dtype=torch.float32),
        "node_visibility_mask": torch.ones(n_nodes, dtype=torch.float32),
        "node_names": [f"V_{k+1}" for k in range(n_nodes)],
        "z_coords_mm": torch.from_numpy(z_coords),
    }


def test_classification_metrics_delong_and_mcnemar() -> None:
    yt = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    strong = np.array([0.95, 0.9, 0.85, 0.82, 0.78, 0.75, 0.65, 0.6, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.08, 0.05])
    weak = np.array([0.55, 0.45, 0.60, 0.40, 0.52, 0.48, 0.51, 0.49, 0.58, 0.42, 0.53, 0.47, 0.50, 0.62, 0.38, 0.54])

    m_s = compute_classification_metrics(yt, strong)
    assert m_s["auroc"] == 1.0
    assert m_s["auprc"] == 1.0
    assert m_s["brier"] < 0.06

    dl_same = delong_roc_test(yt, strong, strong)
    assert dl_same["p_value"] == 1.0

    dl_diff = delong_roc_test(yt, strong, weak)
    assert dl_diff["auc_a"] == 1.0
    assert dl_diff["p_value"] < 0.01

    mc = mcnemar_paired_test(yt, strong, weak)
    assert mc["b_a_right"] > mc["c_b_right"]
    assert mc["p_value"] < 0.05


def test_pi_cmgt_architecture_losses_and_fov_masking() -> None:
    rng = np.random.default_rng(7)
    g1 = _make_synthetic_graph(
        "P1", is_ct=True, has_label=True, y_frag=1, y_instab=0, n_nodes=5, d_rad=8, d_dose=12, d_morph=5, rng=rng
    )
    g2 = _make_synthetic_graph(
        "P2", is_ct=False, has_label=False, y_frag=0, y_instab=0, n_nodes=7, d_rad=8, d_dose=12, d_morph=5, rng=rng
    )
    g1["x_clin"] = torch.tensor([0.5, 1.0, -0.2], dtype=torch.float32)
    g1["has_clin_meta"] = True
    # Mask one out-of-FOV node to test sub-graph masking stability
    g2["node_visibility_mask"][-1] = 0.0

    batch = collate_spine_graphs([g1, g2], device="cpu")
    model = PICMGTNet(
        d_rad=8, d_dose=12, d_morph=5, d_clin=3, d_swin=32, d_model=16, n_heads=2, n_gat_layers=1
    )
    z_swin = torch.randn((2, 32), dtype=torch.float32)
    out = model.forward_batch(batch, z_swin=z_swin, grl_lambda=0.5)

    assert out["frag_logit"].shape == (2,)
    assert out["instab_logit"].shape == (2,)
    assert out["domain_logits"].shape == (2, 2)
    assert out["node_attention"].shape == (12,)
    # Masked out-of-FOV node gets near-zero attention
    assert float(out["node_attention"][-1].detach()) < 1e-4

    l_mmd = compute_mmd_loss(out["z_patient"], out["z_patient"] + 0.5)
    l_ax = compute_axial_continuity_loss(
        out["node_risk_logits"], batch["edge_index"], batch["edge_weight"]
    )
    l_mono = compute_monotonicity_loss(
        torch.tensor([1.0, -1.0]), torch.tensor([-1.0, 1.0]), margin=0.01
    )
    assert float(l_mmd.detach()) >= 0.0
    assert float(l_ax.detach()) >= 0.0
    assert float(l_mono.detach()) > 0.0
    (out["frag_logit"].sum() + out["domain_logits"].sum() + l_ax).backward()


def test_pi_cmgt_clinical_anchor_gate_starts_closed() -> None:
    """Residual gates start near zero so the clinical anchor dominates at initialization."""
    model = PICMGTNet(
        d_rad=8, d_dose=12, d_morph=5, d_clin=3, d_swin=32, d_model=16, n_heads=2, n_gat_layers=1
    )
    res_gate = torch.sigmoid(model.res_gate_raw).detach()
    dose_gate = torch.sigmoid(model.dose_gate_raw).detach()
    assert float(res_gate.max()) < 0.05
    assert float(dose_gate.min()) > 0.2
    assert all(p.requires_grad for p in model.clin_anat_head.parameters())


def test_pi_cmgt_clinical_anchor_is_frozen_after_fit() -> None:
    """In-fold LR anchor: fitted weights frozen, buffers stored for inference."""
    from pi_cmgt.models.trainer import _fit_clinical_anchor

    rng = np.random.default_rng(3)
    tr_lbl = []
    for i in range(16):
        g = _make_synthetic_graph(
            f"A{i}", is_ct=True, has_label=True, y_frag=i % 2, y_instab=(i // 2) % 2,
            n_nodes=3, d_rad=8, d_dose=12, d_morph=5, rng=rng,
        )
        g["x_clin"] = torch.from_numpy(rng.normal(0.0, 1.0, size=3).astype(np.float32))
        g["has_clin_meta"] = True
        tr_lbl.append(g)
    model = PICMGTNet(d_rad=8, d_dose=12, d_morph=5, d_clin=3, d_swin=32, d_model=16, n_heads=2, n_gat_layers=1)
    assert _fit_clinical_anchor(model, tr_lbl, seed=42) is True
    assert all(not p.requires_grad for p in model.clin_anat_head.parameters())
    assert float(model.clin_scale.min()) > 0.0


def test_phase4_end_to_end_7_models_table4_counterfactual_and_cli(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    graph_dir = data_root / "outputs" / "phase3" / "graphs"
    crop_dir = data_root / "preprocessed" / "seg_crop_cache"
    ckpt_seg_dir = data_root / "checkpoints" / "segmentation"
    graph_dir.mkdir(parents=True)
    crop_dir.mkdir(parents=True)
    ckpt_seg_dir.mkdir(parents=True)

    rng = np.random.default_rng(42)
    d_rad, d_dose, d_morph = 8, 12, 5

    # Build 20 CT labeled + 10 MRI unlabeled dev patients + 6 CT holdout patients + 4 MRI holdout
    ct_dev = []
    for i in range(20):
        yf = 1 if i % 2 == 0 else 0
        yi = 1 if (i // 2) % 2 == 0 else 0
        pid = f"SM_{i}"
        ct_dev.append(
            _make_synthetic_graph(
                pid, is_ct=True, has_label=True, y_frag=yf, y_instab=yi,
                n_nodes=4 + (i % 3), d_rad=d_rad, d_dose=d_dose, d_morph=d_morph, rng=rng
            )
        )
        vol = rng.normal(0.5 if yf else 0.2, 0.1, size=(24, 24, 24)).astype(np.float32)
        np.savez(crop_dir / f"{pid}__s1.npz", image=vol, label=np.ones_like(vol, dtype=np.uint8))

    mr_dev = [
        _make_synthetic_graph(
            f"SP_{i}", is_ct=False, has_label=False, y_frag=0, y_instab=0,
            n_nodes=5, d_rad=d_rad, d_dose=d_dose, d_morph=d_morph, rng=rng
        )
        for i in range(10)
    ]

    ho_graphs = []
    for i in range(6):
        yf = 1 if i < 3 else 0
        yi = 1 if i % 2 == 0 else 0
        pid = f"SM_HO_{i}"
        ho_graphs.append(
            _make_synthetic_graph(
                pid, is_ct=True, has_label=True, y_frag=yf, y_instab=yi,
                n_nodes=5, d_rad=d_rad, d_dose=d_dose, d_morph=d_morph, rng=rng
            )
        )
        vol = rng.normal(0.5 if yf else 0.2, 0.1, size=(24, 24, 24)).astype(np.float32)
        np.savez(crop_dir / f"{pid}__s1.npz", image=vol, label=np.ones_like(vol, dtype=np.uint8))
    ho_graphs.append(
        _make_synthetic_graph(
            "SP_HO_0", is_ct=False, has_label=False, y_frag=0, y_instab=0,
            n_nodes=5, d_rad=d_rad, d_dose=d_dose, d_morph=d_morph, rng=rng
        )
    )

    # 2 CV folds cleanly partitioning dev patients
    for fid, (va_slice, tr_slice) in ((0, (slice(0, 10), slice(10, 20))), (1, (slice(10, 20), slice(0, 10)))):
        bundle = {
            "fold_id": fid,
            "train": ct_dev[tr_slice] + mr_dev[tr_slice if fid == 0 else slice(0, 5)],
            "val": ct_dev[va_slice] + mr_dev[slice(0, 5) if fid == 0 else slice(5, 10)],
            "holdout": ho_graphs,
            "feature_dims": {
                "rad": d_rad,
                "dose": d_dose,
                "morph": d_morph,
                "total": d_rad + d_dose + d_morph,
            },
        }
        torch.save(bundle, graph_dir / f"fold_{fid}_graphs.pt")

    summary = run_phase4_benchmark_and_training(
        data_root,
        folds=[0, 1],
        pi_epochs=6,
        vision_epochs=2,
        repeated_cv_splits=2,
        repeated_cv_repeats=2,
        repeated_cv_pi_epochs=4,
        repeated_cv_vision_epochs=2,
        skip_3d_baselines=False,
        allow_cpu=True,
        overwrite=True,
    )

    t4_df = pd.read_csv(summary["table4_csv"])
    assert len(t4_df) == 2 * len(MODEL_ORDER)  # cv_oof + holdout_test for all 7 models
    assert set(t4_df["model"]) == set(MODEL_ORDER)
    assert Path(summary["table4_md"]).exists()
    assert Path(summary["predictions_csv"]).exists()
    assert Path(summary["xai_node_csv"]).exists()
    assert Path(summary["xai_edge_csv"]).exists()
    assert Path(summary["counterfactual"]["counterfactual_csv"]).exists()
    assert "perfold_frag_auroc" in t4_df.columns
    assert "perfold_instab_auroc" in t4_df.columns
    assert summary["counterfactual"]["monotonicity_frag_pct"] == 100.0
    assert summary["counterfactual"]["monotonicity_instab_pct"] == 100.0
    assert Path(summary["repeated_cv"]["repeated_cv_csv"]).exists()
    assert Path(summary["repeated_cv"]["repeated_cv_md"]).exists()
    rcv_df = pd.read_csv(summary["repeated_cv"]["repeated_cv_csv"])
    assert len(rcv_df) == len(MODEL_ORDER) + len(ABLATION_SPECS) + len(FEATURE_FUSION_NAMES)
    assert int(rcv_df["n_patients"].iloc[0]) == 26
    assert set(spec["name"] for spec in ABLATION_SPECS).issubset(set(rcv_df["model"]))
    assert set(FEATURE_FUSION_NAMES).issubset(set(rcv_df["model"]))

    # Verify CLI & job_phase4 entrypoint delegation
    job_mod = importlib.import_module("job_phase4")
    cli_mod = importlib.import_module("scripts.run_phase4")
    with patch.object(job_mod, "ensure_phase4_packages"), patch.object(
        job_mod, "ensure_phase4_v4_clean_graphs", return_value=False
    ), patch.object(
        job_mod, "ensure_phase4_v5_clean_outputs", return_value=False
    ), patch.object(
        job_mod, "ensure_phase4_v6_clean_outputs", return_value=False
    ), patch.object(
        job_mod, "ensure_phase4_v7_clean_outputs", return_value=False
    ), patch.object(cli_mod, "main", return_value=0) as mock_cli:
        assert job_mod.run() == 0
    mock_cli.assert_called_once_with([])


def test_job_phase4_v4_migration_helper(tmp_path: Path) -> None:
    job_mod = importlib.import_module("job_phase4")
    graph_dir = tmp_path / "outputs" / "phase3" / "graphs"
    out_dir = tmp_path / "outputs" / "phase4"
    ckpt_dir = tmp_path / "checkpoints" / "pi_cmgt"
    graph_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    ckpt_dir.mkdir(parents=True)

    (graph_dir / "fold_0_graphs.pt").write_bytes(b"old")
    (out_dir / "table4_model_comparison.csv").write_text("stale", encoding="utf-8")
    (ckpt_dir / "pi_cmgt_fold_0_best.pt").write_bytes(b"stale")

    with patch("pi_cmgt.graph.spine_graph.build_fold_spine_graphs") as mock_build:
        assert job_mod.ensure_phase4_v4_clean_graphs(tmp_path) is True
    mock_build.assert_called_once_with(tmp_path, overwrite=True)
    assert not out_dir.exists()
    assert not ckpt_dir.exists()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".phase4_v4_ready").write_text("v4\n", encoding="utf-8")
    with patch("pi_cmgt.graph.spine_graph.build_fold_spine_graphs") as mock_build:
        assert job_mod.ensure_phase4_v4_clean_graphs(tmp_path) is False
    mock_build.assert_not_called()


def test_job_phase4_v5_migration_helper(tmp_path: Path) -> None:
    job_mod = importlib.import_module("job_phase4")
    out_dir = tmp_path / "outputs" / "phase4"
    ckpt_dir = tmp_path / "checkpoints" / "pi_cmgt"
    out_dir.mkdir(parents=True)
    ckpt_dir.mkdir(parents=True)
    (out_dir / "table4_model_comparison.csv").write_text("stale", encoding="utf-8")
    (ckpt_dir / "pi_cmgt_fold_0_best.pt").write_bytes(b"stale")

    assert job_mod.ensure_phase4_v5_clean_outputs(tmp_path) is True
    assert not out_dir.exists()
    assert not ckpt_dir.exists()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".phase4_v5_ready").write_text("v5\n", encoding="utf-8")
    assert job_mod.ensure_phase4_v5_clean_outputs(tmp_path) is False


def test_job_phase4_v6_migration_helper(tmp_path: Path) -> None:
    job_mod = importlib.import_module("job_phase4")
    out_dir = tmp_path / "outputs" / "phase4"
    ckpt_dir = tmp_path / "checkpoints" / "pi_cmgt"
    out_dir.mkdir(parents=True)
    ckpt_dir.mkdir(parents=True)
    (out_dir / "table4_model_comparison.csv").write_text("stale", encoding="utf-8")
    (ckpt_dir / "pi_cmgt_fold_0_best.pt").write_bytes(b"stale")

    assert job_mod.ensure_phase4_v6_clean_outputs(tmp_path) is True
    assert not out_dir.exists()
    assert not ckpt_dir.exists()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".phase4_v6_ready").write_text("v6\n", encoding="utf-8")
    assert job_mod.ensure_phase4_v6_clean_outputs(tmp_path) is False


def test_job_phase4_v7_migration_helper(tmp_path: Path) -> None:
    job_mod = importlib.import_module("job_phase4")
    out_dir = tmp_path / "outputs" / "phase4"
    ckpt_dir = tmp_path / "checkpoints" / "pi_cmgt"
    out_dir.mkdir(parents=True)
    ckpt_dir.mkdir(parents=True)
    (out_dir / "table4_model_comparison.csv").write_text("stale", encoding="utf-8")
    (ckpt_dir / "pi_cmgt_fold_0_best.pt").write_bytes(b"stale")

    assert job_mod.ensure_phase4_v7_clean_outputs(tmp_path) is True
    assert not out_dir.exists()
    assert not ckpt_dir.exists()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".phase4_v7_ready").write_text("v7\n", encoding="utf-8")
    assert job_mod.ensure_phase4_v7_clean_outputs(tmp_path) is False
