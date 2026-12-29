"""Phase 4 end-to-end training & evaluation of PI-CMGT, 6 SOTA/ablation baselines, Table 4, XAI, and counterfactuals."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

from pi_cmgt.evaluation.metrics_and_tests import (
    compute_classification_metrics,
    delong_roc_test,
    mcnemar_paired_test,
)
from pi_cmgt.segmentation.backbone_trainer import require_cuda

from .baselines import (
    get_patient_ct_tensor,
    load_fold_swin_backbone,
    run_feature_fusion_fold,
    run_tabular_baseline_fold,
    train_3d_vision_baseline_fold,
    train_standard_gcn_fold,
)
from .pi_cmgt import (
    PICMGTNet,
    collate_spine_graphs,
    compute_axial_continuity_loss,
    compute_focal_bce_loss,
    compute_mmd_loss,
)

logger = logging.getLogger(__name__)

MODEL_ORDER: tuple[str, ...] = (
    "Clinical Baseline (LogReg)",
    "SOTA 3D CNN (ResNet-3D)",
    "SOTA 3D Vision (Swin-Encoder)",
    "Tabular ML (Radiomics Only)",
    "Ablation: Radiomics + EQD2 (No Graph)",
    "Standard GNN (GCN)",
    "Proposed Full PI-CMGT",
)


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def _fit_clinical_anchor(model: PICMGTNet, tr_lbl: list[dict[str, Any]], *, seed: int) -> bool:
    """Initialize & freeze clin_anat_head from an in-fold class-balanced LR on [x_clin, anat].

    The anchor mirrors the Clinical Baseline (LogReg) feature vector so the residual
    branches start from a strong, calibrated logit instead of a random projection.
    Returns True when the anchor was fitted and frozen.
    """
    from sklearn.linear_model import LogisticRegression

    rows: list[np.ndarray] = []
    yf: list[int] = []
    yi: list[int] = []
    for g in tr_lbl:
        if not (bool(g.get("has_clin_meta", False)) and "x_clin" in g):
            continue
        xc = g["x_clin"].detach().cpu().numpy().astype(np.float64).reshape(-1)
        xm = g["x_morph"].detach().cpu().numpy().astype(np.float64)
        anat = np.mean(xm[:, :2], axis=0) if xm.shape[1] >= 2 else np.zeros(2, dtype=np.float64)
        rows.append(np.nan_to_num(np.concatenate([xc, anat]), nan=0.0, posinf=0.0, neginf=0.0))
        yf.append(int(round(float(g["y_frag"]))))
        yi.append(int(round(float(g["y_instab"]))))
    if len(rows) < 4:
        return False
    X = np.vstack(rows)
    y_f = np.asarray(yf, dtype=np.int32)
    y_i = np.asarray(yi, dtype=np.int32)
    if len(np.unique(y_f)) < 2 or len(np.unique(y_i)) < 2:
        return False

    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    Xs = (X - mean) / scale
    lr_f = LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced", random_state=seed)
    lr_i = LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced", random_state=seed + 1)
    lr_f.fit(Xs, y_f)
    lr_i.fit(Xs, y_i)

    w = np.stack([lr_f.coef_[0], lr_i.coef_[0]], axis=0).astype(np.float32)
    b = np.array([lr_f.intercept_[0], lr_i.intercept_[0]], dtype=np.float32)
    with torch.no_grad():
        out_dim, in_dim = model.clin_anat_head.weight.shape
        if in_dim != X.shape[1]:
            return False
        model.clin_anat_head.weight.copy_(torch.from_numpy(w))
        model.clin_anat_head.bias.copy_(torch.from_numpy(b))
        model.clin_mean.copy_(torch.from_numpy(mean.astype(np.float32)))
        model.clin_scale.copy_(torch.from_numpy(scale.astype(np.float32)))
    for p in model.clin_anat_head.parameters():
        p.requires_grad = False
    return True


def train_pi_cmgt_fold(
    train_graphs: list[dict[str, Any]],
    val_graphs: list[dict[str, Any]],
    holdout_graphs: list[dict[str, Any]],
    *,
    feature_dims: dict[str, int],
    ckpt_path: Path | None = None,
    data_root: Path | None = None,
    vision_fold_id: int = 0,
    crop_cache: dict[tuple[str, tuple[int, int, int]], torch.Tensor] | None = None,
    device: str | torch.device = "cpu",
    epochs: int = 20,
    lr: float = 1e-3,
    lambda_instab: float = 1.0,
    lambda_da: float = 0.03,
    lambda_phys: float = 0.20,
    seed: int = 42,
    use_graph: bool = True,
    use_swin: bool = True,
    use_dose: bool = True,
    use_clinical_anchor: bool = True,
) -> dict[str, Any]:
    """Train Proposed Full PI-CMGT v4 (Clinical + 3D SwinUNETR + Trabecular Graph + Monotonic EQD2)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tr_lbl = [g for g in train_graphs if g["has_clinical_label"]]
    tr_unlbl = [g for g in train_graphs if not g["has_clinical_label"]]
    va_lbl = [g for g in val_graphs if g["has_clinical_label"]]
    ho_lbl = [g for g in holdout_graphs if g["has_clinical_label"]]

    use_amp = str(device) == "cuda" or (isinstance(device, torch.device) and device.type == "cuda")
    # 3D encoder stays fully frozen for PI-CMGT: only the 768-d projection head adapts
    # on small folds (~35 labeled patients), preventing Swin overfitting.
    swin_backbone = (
        load_fold_swin_backbone(
            data_root, vision_fold_id, device=device, target_shape=(96, 96, 96), freeze_all=True
        )
        if data_root is not None and use_swin
        else None
    )
    d_swin = int(swin_backbone.feat_dim) if swin_backbone is not None else 256

    ct_vols_by_pid: dict[str, torch.Tensor] = {}
    if swin_backbone is not None and data_root is not None:
        for g in tr_lbl + va_lbl + ho_lbl:
            pid = str(g["patient_id"])
            if pid not in ct_vols_by_pid:
                ct_vols_by_pid[pid] = get_patient_ct_tensor(
                    data_root, pid, target_shape=(96, 96, 96), crop_cache=crop_cache
                )

    def _get_ct(pid_str: str) -> torch.Tensor:
        if pid_str in ct_vols_by_pid:
            return ct_vols_by_pid[pid_str]
        ten = get_patient_ct_tensor(
            data_root, pid_str, target_shape=(96, 96, 96), crop_cache=crop_cache
        )
        ct_vols_by_pid[pid_str] = ten
        return ten

    def _batch_z_swin(graphs_in: list[dict[str, Any]], *, augment: bool) -> torch.Tensor | None:
        if swin_backbone is None or not graphs_in:
            return None
        ct_indices = [idx for idx, g in enumerate(graphs_in) if int(g.get("is_ct", 0)) == 1]
        out_z = torch.zeros((len(graphs_in), d_swin), device=device, dtype=torch.float32)
        if not ct_indices:
            return out_z
        ct_tensors = torch.stack(
            [_get_ct(str(graphs_in[i]["patient_id"])) for i in ct_indices], dim=0
        )
        chunks: list[torch.Tensor] = []
        for st in range(0, len(ct_tensors), 2):
            bx = ct_tensors[st : st + 2].to(device)
            if augment and rng.random() < 0.5:
                bx = torch.flip(bx, dims=[2])
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    feats = swin_backbone.extract_features(bx)
            else:
                feats = swin_backbone.extract_features(bx)
            chunks.append(feats.float())
        out_z[torch.tensor(ct_indices, dtype=torch.long, device=device)] = torch.cat(chunks, dim=0)
        return out_z

    model = PICMGTNet(
        d_rad=int(feature_dims["rad"]),
        d_dose=int(feature_dims["dose"]),
        d_morph=int(feature_dims["morph"]),
        d_clin=int(feature_dims.get("clin", 3)),
        d_swin=d_swin,
        d_model=16,
        n_heads=2,
        n_gat_layers=1,
        dropout=0.45,
        use_graph=use_graph,
        use_swin=use_swin,
        use_dose=use_dose,
    ).to(device)

    anchor_fitted = False
    if use_clinical_anchor:
        anchor_fitted = _fit_clinical_anchor(model, tr_lbl, seed=seed)

    clin_params = [p for p in model.clin_anat_head.parameters() if p.requires_grad]
    swin_head_params = [p for p in model.swin_head.parameters() if p.requires_grad]
    skip_ids = {id(p) for p in list(model.clin_anat_head.parameters()) + list(model.swin_head.parameters())}
    graph_params = [p for p in model.parameters() if id(p) not in skip_ids and p.requires_grad]
    param_groups: list[dict[str, Any]] = [
        {"params": graph_params, "lr": lr, "weight_decay": 3e-2},
        {"params": swin_head_params, "lr": 3e-4, "weight_decay": 1e-2},
    ]
    if clin_params:
        param_groups.insert(0, {"params": clin_params, "lr": 5e-3, "weight_decay": 5e-3})
    # Backbone is fully frozen for PI-CMGT, so no swin parameter group is added.
    # (Swin-Encoder baseline still fine-tunes Stage-4 through its own trainer.)
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    va_batch = collate_spine_graphs(va_lbl, device=device)
    ho_batch = collate_spine_graphs(ho_lbl, device=device) if ho_lbl else None
    y_vf_np = np.array([int(round(float(g["y_frag"]))) for g in va_lbl], dtype=np.int32)
    y_vi_np = np.array([int(round(float(g["y_instab"]))) for g in va_lbl], dtype=np.int32)

    # Leak-free model selection: validation fold is never used to pick a checkpoint.
    # We average weights over the final tail epochs (SWA) instead.
    swa_k = max(1, epochs // 4)
    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0
    history_rows: list[dict[str, Any]] = []

    lbl_batch_sz = max(4, min(8, len(tr_lbl)))
    unlbl_per_batch = min(len(tr_unlbl), lbl_batch_sz)

    for epoch in range(1, epochs + 1):
        model.train()
        if swin_backbone is not None:
            swin_backbone.train()
        grl_lambda = min(1.0, float(epoch) / 15.0)
        lbl_perm = rng.permutation(len(tr_lbl))
        unlbl_perm = rng.permutation(len(tr_unlbl)) if tr_unlbl else np.empty(0, dtype=np.int64)

        ep_losses: list[float] = []
        u_ptr = 0
        for s in range(0, len(lbl_perm), lbl_batch_sz):
            b_lbl = [tr_lbl[int(i)] for i in lbl_perm[s : s + lbl_batch_sz]]
            b_graphs = list(b_lbl)
            if unlbl_per_batch > 0 and len(unlbl_perm) > 0:
                chosen_u: list[dict[str, Any]] = []
                for _ in range(unlbl_per_batch):
                    chosen_u.append(tr_unlbl[int(unlbl_perm[u_ptr % len(unlbl_perm)])])
                    u_ptr += 1
                b_graphs.extend(chosen_u)

            batch = collate_spine_graphs(b_graphs, device=device)
            opt.zero_grad(set_to_none=True)

            z_swin_b = _batch_z_swin(b_graphs, augment=True)
            out = model.forward_batch(batch, z_swin=z_swin_b, grl_lambda=grl_lambda)

            # Task losses strictly on labeled CT patients
            lbl_mask = batch["has_label"]
            l_frag = compute_focal_bce_loss(out["frag_logit"][lbl_mask], batch["y_frag"][lbl_mask])
            l_instab = compute_focal_bce_loss(
                out["instab_logit"][lbl_mask], batch["y_instab"][lbl_mask]
            )

            # Domain Adaptation loss (MMD + Adversarial GRL between CT and MRI patient latents)
            is_ct_g = batch["is_ct_graph"]
            z_ct = out["z_patient"][is_ct_g == 1]
            z_mr = out["z_patient"][is_ct_g == 0]
            l_mmd = compute_mmd_loss(z_ct, z_mr)
            if z_ct.size(0) > 0 and z_mr.size(0) > 0:
                l_adv = F.cross_entropy(out["domain_logits"], is_ct_g)
            else:
                l_adv = l_mmd * 0.0
            l_da = l_mmd + 0.5 * l_adv

            # Axial load continuity penalty across mechanically connected vertebra nodes
            # (EQD2 monotonicity is guaranteed 100% by architecture via positive softplus slope)
            l_axial = compute_axial_continuity_loss(
                out["node_risk_logits"], batch["edge_index"], batch["edge_weight"]
            )

            total_loss = (
                l_frag
                + float(lambda_instab) * l_instab
                + float(lambda_da) * l_da
                + float(lambda_phys) * l_axial
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if swin_backbone is not None:
                torch.nn.utils.clip_grad_norm_(swin_backbone.parameters(), max_norm=1.0)
            opt.step()
            ep_losses.append(float(total_loss.detach().cpu()))

        sched.step()

        # Validation is logged for diagnostics only; never used for selection.
        model.eval()
        if swin_backbone is not None:
            swin_backbone.eval()
        with torch.no_grad():
            z_swin_va = _batch_z_swin(va_lbl, augment=False)
            v_out = model.forward_batch(va_batch, z_swin=z_swin_va, grl_lambda=0.0)
            v_loss = float(
                compute_focal_bce_loss(v_out["frag_logit"], va_batch["y_frag"])
                + compute_focal_bce_loss(v_out["instab_logit"], va_batch["y_instab"])
            )
            pf = torch.sigmoid(v_out["frag_logit"]).cpu().numpy()
            pi = torch.sigmoid(v_out["instab_logit"]).cpu().numpy()
            auc_f = _safe_auc(y_vf_np, pf)
            auc_i = _safe_auc(y_vi_np, pi)

        if epoch > epochs - swa_k:
            cur = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = cur
            else:
                for k in swa_state:
                    swa_state[k] += cur[k]
            swa_count += 1

        if epoch % 10 == 0 or epoch == epochs:
            history_rows.append(
                {
                    "epoch": epoch,
                    "train_loss": round(float(np.mean(ep_losses)), 4),
                    "val_loss": round(v_loss, 4),
                    "val_auc_frag": round(auc_f, 4),
                    "val_auc_instab": round(auc_i, 4),
                }
            )

    # Finalize SWA-averaged weights (rolled back into the model) and an empty
    # frozen-backbone state so checkpoints reconstruct identically at inference.
    if swa_state is not None and swa_count > 0:
        best_state = {k: (v / swa_count).to(dtype=torch.float32) for k, v in swa_state.items()}
    else:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_swin_state: dict[str, torch.Tensor] = {}

    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": best_state,
                "swin_trainable_state": best_swin_state,
                "use_swin": swin_backbone is not None,
                "vision_fold_id": int(vision_fold_id),
                "feature_dims": feature_dims,
                "d_clin": int(feature_dims.get("clin", 3)),
                "d_swin": d_swin,
                "d_model": 16,
                "n_heads": 2,
                "n_gat_layers": 1,
                "dropout": 0.45,
                "use_graph": bool(use_graph),
                "use_swin": bool(use_swin),
                "use_dose": bool(use_dose),
                "anchor_fitted": bool(anchor_fitted),
            },
            ckpt_path,
        )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    if swin_backbone is not None and best_swin_state:
        swin_backbone.load_state_dict(
            {k: v.to(device) for k, v in best_swin_state.items()}, strict=False
        )
    if swin_backbone is not None:
        swin_backbone.eval()

    with torch.no_grad():
        z_swin_va = _batch_z_swin(va_lbl, augment=False)
        vo = model.forward_batch(va_batch, z_swin=z_swin_va, grl_lambda=0.0)
        vf = torch.sigmoid(vo["frag_logit"]).cpu().numpy()
        vi = torch.sigmoid(vo["instab_logit"]).cpu().numpy()
        if ho_batch is not None:
            z_swin_ho = _batch_z_swin(ho_lbl, augment=False)
            ho = model.forward_batch(ho_batch, z_swin=z_swin_ho, grl_lambda=0.0)
            hf = torch.sigmoid(ho["frag_logit"]).cpu().numpy()
            hi = torch.sigmoid(ho["instab_logit"]).cpu().numpy()
        else:
            hf = np.empty(0, dtype=np.float32)
            hi = np.empty(0, dtype=np.float32)

    del swin_backbone
    if use_amp:
        torch.cuda.empty_cache()

    return {
        "val_frag": vf,
        "val_instab": vi,
        "ho_frag": hf,
        "ho_instab": hi,
        "history": history_rows,
    }


def _export_xai_attention_and_counterfactuals(
    data_root: Path,
    fold_bundles: dict[int, dict[str, Any]],
    ckpt_dir: Path,
    *,
    crop_cache: dict[tuple[str, tuple[int, int, int]], torch.Tensor] | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Run 15->20->25->30 fx counterfactual simulation and export XAI node/edge attention."""
    out_dir = data_root / "outputs" / "phase4"
    out_dir.mkdir(parents=True, exist_ok=True)

    fractions = (15, 20, 25, 30)
    cf_rows: list[dict[str, Any]] = []
    node_xai_rows: list[dict[str, Any]] = []
    edge_xai_rows: list[dict[str, Any]] = []

    # Collect OOF validation predictions across folds + Holdout fold 0..4 ensemble
    ho_patient_scores: dict[tuple[str, int], list[tuple[float, float]]] = {}
    ho_patient_meta: dict[str, dict[str, Any]] = {}
    use_amp = str(device) == "cuda" or (isinstance(device, torch.device) and device.type == "cuda")

    for fold_id, bundle in sorted(fold_bundles.items()):
        ckpt_p = ckpt_dir / f"pi_cmgt_fold_{fold_id}_best.pt"
        if not ckpt_p.exists():
            continue
        ckpt_payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        fdims = ckpt_payload["feature_dims"]
        d_swin = int(ckpt_payload.get("d_swin", 256))
        model = PICMGTNet(
            d_rad=int(fdims["rad"]),
            d_dose=int(fdims["dose"]),
            d_morph=int(fdims["morph"]),
            d_clin=int(ckpt_payload.get("d_clin", 3)),
            d_swin=d_swin,
            d_model=int(ckpt_payload.get("d_model", 16)),
            n_heads=int(ckpt_payload.get("n_heads", 2)),
            n_gat_layers=int(ckpt_payload.get("n_gat_layers", 1)),
            dropout=float(ckpt_payload.get("dropout", 0.45)),
            use_graph=bool(ckpt_payload.get("use_graph", True)),
            use_swin=bool(ckpt_payload.get("use_swin", True)),
            use_dose=bool(ckpt_payload.get("use_dose", True)),
        ).to(device)
        model.load_state_dict({k: v.to(device) for k, v in ckpt_payload["state_dict"].items()})
        model.eval()

        swin_state = ckpt_payload.get("swin_trainable_state", {})
        swin_bb = None
        if swin_state or ckpt_payload.get("use_swin", False):
            swin_bb = load_fold_swin_backbone(
                data_root,
                int(ckpt_payload.get("vision_fold_id", fold_id)),
                device=device,
                target_shape=(96, 96, 96),
                freeze_all=True,
            )
            if swin_state:
                swin_bb.load_state_dict({k: v.to(device) for k, v in swin_state.items()}, strict=False)
            swin_bb.eval()

        def _eval_z_swin(graphs_in: list[dict[str, Any]]) -> torch.Tensor | None:
            if swin_bb is None or not graphs_in:
                return None
            ct_idx = [i for i, g in enumerate(graphs_in) if int(g.get("is_ct", 0)) == 1]
            out_z = torch.zeros((len(graphs_in), d_swin), device=device, dtype=torch.float32)
            if not ct_idx:
                return out_z
            ct_vols = torch.stack(
                [
                    get_patient_ct_tensor(
                        data_root, str(graphs_in[i]["patient_id"]), target_shape=(96, 96, 96), crop_cache=crop_cache
                    )
                    for i in ct_idx
                ],
                dim=0,
            )
            chunks: list[torch.Tensor] = []
            for st in range(0, len(ct_vols), 2):
                bx = ct_vols[st : st + 2].to(device)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        chunks.append(swin_bb.extract_features(bx).float())
                else:
                    chunks.append(swin_bb.extract_features(bx).float())
            out_z[torch.tensor(ct_idx, dtype=torch.long, device=device)] = torch.cat(chunks, dim=0)
            return out_z

        # 1. Counterfactual & XAI on OOF validation graphs of this fold
        val_graphs = bundle["val"]
        if val_graphs:
            va_batch = collate_spine_graphs(val_graphs, device=device)
            with torch.no_grad():
                z_swin_va = _eval_z_swin(val_graphs)
                base_out = model.forward_batch(va_batch, z_swin=z_swin_va, grl_lambda=0.0)
                node_attn = base_out["node_attention"].cpu().numpy()
                node_probs = torch.sigmoid(base_out["node_risk_logits"]).cpu().numpy()
                edge_attn_mean = (
                    base_out["edge_attention"].mean(dim=1).cpu().numpy()
                    if base_out["edge_attention"].numel() > 0
                    else np.empty(0)
                )

                scen_probs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                for fx in fractions:
                    dose_over = va_batch["dose_scenarios"].get(str(fx))
                    so = model.forward_batch(
                        va_batch, dose_override=dose_over, z_swin=z_swin_va, grl_lambda=0.0
                    )
                    scen_probs[fx] = (
                        torch.sigmoid(so["frag_logit"]).cpu().numpy(),
                        torch.sigmoid(so["instab_logit"]).cpu().numpy(),
                    )

            node_offset = 0
            edge_offset = 0
            for idx_g, g in enumerate(val_graphs):
                pid = str(g["patient_id"])
                ds = str(g["dataset"])
                has_lbl = bool(g["has_clinical_label"])
                y_frag_val = float(g["y_frag"]) if has_lbl else float("nan")
                y_inst_val = float(g["y_instab"]) if has_lbl else float("nan")
                if has_lbl:
                    bone_group = (
                        "Osteolytic / High-Fragility Bone"
                        if y_frag_val >= 0.5
                        else "Intact / Low-Fragility Trabeculae"
                    )
                else:
                    bone_group = f"Unlabeled Anatomical Cohort ({ds})"

                for fx in fractions:
                    pf, pi = scen_probs[fx]
                    eqd2_mean = float(g["eqd2_mean_by_fx"][fractions.index(fx)].mean())
                    cf_rows.append(
                        {
                            "split": "cv_oof",
                            "fold": fold_id,
                            "patient_id": pid,
                            "dataset": ds,
                            "bone_group": bone_group,
                            "has_clinical_label": has_lbl,
                            "y_frag": y_frag_val,
                            "y_instab": y_inst_val,
                            "n_fractions": fx,
                            "mean_eqd2_gy": round(eqd2_mean, 3),
                            "prob_frag": float(pf[idx_g]),
                            "prob_instab": float(pi[idx_g]),
                        }
                    )

                n_nodes = int(g["x"].size(0))
                n_edges = int(g["edge_index"].size(1))
                # Save XAI node & edge attention for labeled Spine-Mets + sample SPIDER patients
                if has_lbl or idx_g < 3:
                    z_coords = g["z_coords_mm"].cpu().numpy()
                    eq25 = g["eqd2_mean_by_fx"][fractions.index(25)].cpu().numpy()
                    nnames = g["node_names"]
                    for j in range(n_nodes):
                        gj = node_offset + j
                        node_xai_rows.append(
                            {
                                "split": "cv_oof",
                                "fold": fold_id,
                                "patient_id": pid,
                                "dataset": ds,
                                "node_name": nnames[j],
                                "z_coord_mm": round(float(z_coords[j]), 2),
                                "eqd2_fx25_gy": round(float(eq25[j]), 3),
                                "node_attention": round(float(node_attn[gj]), 5),
                                "node_risk_frag": round(float(node_probs[gj, 0]), 5),
                                "node_risk_instab": round(float(node_probs[gj, 1]), 5),
                            }
                        )
                    ei_local = g["edge_index"].cpu().numpy()
                    ew_local = g["edge_weight"].cpu().numpy()
                    for e in range(n_edges):
                        ge = edge_offset + e
                        u_idx, v_idx = int(ei_local[0, e]), int(ei_local[1, e])
                        if u_idx == v_idx:
                            continue
                        edge_xai_rows.append(
                            {
                                "split": "cv_oof",
                                "fold": fold_id,
                                "patient_id": pid,
                                "src_node": nnames[u_idx],
                                "dst_node": nnames[v_idx],
                                "mechanical_weight_e_uv": round(float(ew_local[e]), 4),
                                "gat_attention_alpha": round(float(edge_attn_mean[ge]), 5)
                                if ge < len(edge_attn_mean)
                                else 0.0,
                            }
                        )
                node_offset += n_nodes
                edge_offset += n_edges

        # 2. Accumulate Holdout Ensemble counterfactuals across all 5 folds
        ho_graphs = bundle["holdout"]
        if ho_graphs:
            ho_batch = collate_spine_graphs(ho_graphs, device=device)
            with torch.no_grad():
                z_swin_ho = _eval_z_swin(ho_graphs)
                for fx in fractions:
                    dose_over = ho_batch["dose_scenarios"].get(str(fx))
                    so = model.forward_batch(
                        ho_batch, dose_override=dose_over, z_swin=z_swin_ho, grl_lambda=0.0
                    )
                    pf = torch.sigmoid(so["frag_logit"]).cpu().numpy()
                    pi = torch.sigmoid(so["instab_logit"]).cpu().numpy()
                    for idx_g, g in enumerate(ho_graphs):
                        pid = str(g["patient_id"])
                        ho_patient_scores.setdefault((pid, fx), []).append(
                            (float(pf[idx_g]), float(pi[idx_g]))
                        )
                        if pid not in ho_patient_meta:
                            has_lbl = bool(g["has_clinical_label"])
                            y_f = float(g["y_frag"]) if has_lbl else float("nan")
                            y_i = float(g["y_instab"]) if has_lbl else float("nan")
                            ds = str(g["dataset"])
                            bg = (
                                ("Osteolytic / High-Fragility Bone" if y_f >= 0.5 else "Intact / Low-Fragility Trabeculae")
                                if has_lbl
                                else f"Unlabeled Anatomical Cohort ({ds})"
                            )
                            ho_patient_meta[pid] = {
                                "dataset": ds,
                                "bone_group": bg,
                                "has_clinical_label": has_lbl,
                                "y_frag": y_f,
                                "y_instab": y_i,
                                "eqd2_by_fx": [
                                    float(g["eqd2_mean_by_fx"][fractions.index(f_id)].mean())
                                    for f_id in fractions
                                ],
                            }
        if swin_bb is not None:
            del swin_bb
            if use_amp:
                torch.cuda.empty_cache()

    for (pid, fx), vals in sorted(ho_patient_scores.items()):
        meta = ho_patient_meta[pid]
        cf_rows.append(
            {
                "split": "holdout_ensemble",
                "fold": -1,
                "patient_id": pid,
                "dataset": meta["dataset"],
                "bone_group": meta["bone_group"],
                "has_clinical_label": meta["has_clinical_label"],
                "y_frag": meta["y_frag"],
                "y_instab": meta["y_instab"],
                "n_fractions": fx,
                "mean_eqd2_gy": round(meta["eqd2_by_fx"][fractions.index(fx)], 3),
                "prob_frag": float(np.mean([v[0] for v in vals])),
                "prob_instab": float(np.mean([v[1] for v in vals])),
            }
        )

    cf_df = pd.DataFrame(cf_rows)
    cf_csv = out_dir / "counterfactual_escalation_trajectories.csv"
    cf_df.to_csv(cf_csv, index=False)

    # Audit exact monotonicity satisfaction across 15 -> 20 -> 25 -> 30 steps
    total_steps = 0
    frag_ok = 0
    instab_ok = 0
    for (sp, pid), grp in cf_df.groupby(["split", "patient_id"]):
        grp_s = grp.sort_values("n_fractions")
        pf_seq = grp_s["prob_frag"].to_numpy()
        pi_seq = grp_s["prob_instab"].to_numpy()
        for k in range(len(pf_seq) - 1):
            total_steps += 1
            if pf_seq[k + 1] + 1e-4 >= pf_seq[k]:
                frag_ok += 1
            if pi_seq[k + 1] + 1e-4 >= pi_seq[k]:
                instab_ok += 1

    group_summary = (
        cf_df.groupby(["split", "bone_group", "n_fractions"], as_index=False)[
            ["mean_eqd2_gy", "prob_frag", "prob_instab"]
        ]
        .mean()
        .round(4)
    )
    cf_summary = {
        "counterfactual_csv": str(cf_csv),
        "total_escalation_steps": total_steps,
        "monotonicity_frag_pct": round(100.0 * frag_ok / max(total_steps, 1), 2),
        "monotonicity_instab_pct": round(100.0 * instab_ok / max(total_steps, 1), 2),
        "group_trajectories": group_summary.to_dict(orient="records"),
    }
    (out_dir / "counterfactual_summary.json").write_text(
        json.dumps(cf_summary, indent=2), encoding="utf-8"
    )

    node_xai_csv = out_dir / "xai_node_attention.csv"
    edge_xai_csv = out_dir / "xai_edge_attention.csv"
    pd.DataFrame(node_xai_rows).to_csv(node_xai_csv, index=False)
    pd.DataFrame(edge_xai_rows).to_csv(edge_xai_csv, index=False)

    return {
        "counterfactual": cf_summary,
        "xai_node_csv": str(node_xai_csv),
        "xai_edge_csv": str(edge_xai_csv),
    }


def _restandardize_ct_fold_graphs(
    tr_ct: list[dict[str, Any]],
    va_ct: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Refit feature scalers strictly on training-fold CT graphs to guarantee zero leakage."""
    rad_tr = np.vstack([g["x_rad"].cpu().numpy() for g in tr_ct]).astype(np.float64)
    dose_tr = np.vstack([g["x_dose"].cpu().numpy() for g in tr_ct]).astype(np.float64)
    rad_sc = StandardScaler().fit(rad_tr)
    dose_sc = StandardScaler().fit(dose_tr)

    has_clin = all(bool(g.get("has_clin_meta", False)) and "x_clin" in g for g in tr_ct)
    clin_sc: StandardScaler | None = None
    if has_clin:
        clin_tr = np.vstack([g["x_clin"].cpu().numpy().reshape(1, -1) for g in tr_ct]).astype(np.float64)
        clin_sc = StandardScaler().fit(clin_tr)

    def _clone_scaled(graphs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for g in graphs:
            ng = dict(g)
            xr = np.clip(
                rad_sc.transform(g["x_rad"].cpu().numpy().astype(np.float64)), -8.0, 8.0
            ).astype(np.float32)
            xd = np.clip(
                dose_sc.transform(g["x_dose"].cpu().numpy().astype(np.float64)), -8.0, 8.0
            ).astype(np.float32)
            xm = g["x_morph"].cpu().numpy().copy().astype(np.float32)
            if xr.shape[0] > 1 and xm.shape[1] >= 5:
                med = np.median(xr, axis=0, keepdims=True)
                xm[:, 4] = np.clip(
                    np.sqrt(np.mean(np.square(xr - med), axis=1)), 0.0, 5.0
                ).astype(np.float32)
            elif xm.shape[1] >= 5:
                xm[:, 4] = 0.0

            ng["x_rad"] = torch.from_numpy(xr)
            ng["x_dose"] = torch.from_numpy(xd)
            ng["x_morph"] = torch.from_numpy(xm)
            ng["x"] = torch.cat([ng["x_rad"], ng["x_dose"], ng["x_morph"]], dim=1)
            scen_new: dict[str, torch.Tensor] = {}
            for k, v in g.get("dose_scenarios", {}).items():
                vs = np.clip(dose_sc.transform(v.cpu().numpy().astype(np.float64)), -8.0, 8.0).astype(
                    np.float32
                )
                scen_new[k] = torch.from_numpy(vs)
            ng["dose_scenarios"] = scen_new
            if clin_sc is not None and bool(g.get("has_clin_meta", False)) and "x_clin" in g:
                xc = np.clip(
                    clin_sc.transform(g["x_clin"].cpu().numpy().reshape(1, -1).astype(np.float64))[0],
                    -5.0,
                    5.0,
                ).astype(np.float32)
                ng["x_clin"] = torch.from_numpy(xc)
            out.append(ng)
        return out

    return _clone_scaled(tr_ct), _clone_scaled(va_ct)


def _bootstrap_macro_auroc_ci(
    yt_f: np.ndarray,
    yp_f: np.ndarray,
    yt_i: np.ndarray,
    yp_i: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute 95% stratified-pair bootstrap confidence interval for Macro AUROC."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    n = len(yt_f)
    if n < 4:
        return float("nan"), float("nan")
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(yt_f[idx])) < 2 or len(np.unique(yt_i[idx])) < 2:
            continue
        af = float(roc_auc_score(yt_f[idx], yp_f[idx]))
        ai = float(roc_auc_score(yt_i[idx], yp_i[idx]))
        vals.append(0.5 * (af + ai))
    if not vals:
        return float("nan"), float("nan")
    return round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)


def _run_all_7_models_for_fold(
    data_root: Path,
    tr_g: list[dict[str, Any]],
    va_g: list[dict[str, Any]],
    ho_g: list[dict[str, Any]],
    *,
    fdims: dict[str, int],
    fold_seed: int,
    vision_fold_id: int,
    pi_ckpt: Path | None,
    device: str,
    pi_epochs: int,
    vision_epochs: int,
    skip_3d_baselines: bool,
    crop_cache: dict[tuple[str, tuple[int, int, int]], torch.Tensor] | None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Train and evaluate all 7 SOTA/ablation models on one (train, val, optional holdout) split."""
    va_lbl = [g for g in va_g if g["has_clinical_label"]]
    ho_lbl = [g for g in ho_g if g["has_clinical_label"]]

    model_outputs: dict[str, dict[str, Any]] = {}
    model_outputs["Clinical Baseline (LogReg)"] = run_tabular_baseline_fold(
        tr_g, va_g, ho_g, mode="clinical", kind="logreg", seed=fold_seed
    )
    model_outputs["Tabular ML (Radiomics Only)"] = run_tabular_baseline_fold(
        tr_g, va_g, ho_g, mode="rad", kind="gbdt", seed=fold_seed
    )
    model_outputs["Ablation: Radiomics + EQD2 (No Graph)"] = run_tabular_baseline_fold(
        tr_g, va_g, ho_g, mode="rad_dose", kind="gbdt", seed=fold_seed + 100
    )
    model_outputs["Standard GNN (GCN)"] = train_standard_gcn_fold(
        tr_g, va_g, ho_g, device=device, epochs=80, seed=fold_seed
    )

    if not skip_3d_baselines:
        model_outputs["SOTA 3D CNN (ResNet-3D)"] = train_3d_vision_baseline_fold(
            data_root,
            tr_g,
            va_g,
            ho_g,
            backbone="resnet3d",
            fold_id=vision_fold_id,
            device=device,
            epochs=vision_epochs,
            seed=fold_seed,
            crop_cache=crop_cache,
        )
        model_outputs["SOTA 3D Vision (Swin-Encoder)"] = train_3d_vision_baseline_fold(
            data_root,
            tr_g,
            va_g,
            ho_g,
            backbone="swin_encoder",
            fold_id=vision_fold_id,
            device=device,
            epochs=vision_epochs,
            seed=fold_seed,
            crop_cache=crop_cache,
        )
    else:
        zero_res = {
            "val_frag": np.full(len(va_lbl), 0.5),
            "val_instab": np.full(len(va_lbl), 0.5),
            "ho_frag": np.full(len(ho_lbl), 0.5),
            "ho_instab": np.full(len(ho_lbl), 0.5),
        }
        model_outputs["SOTA 3D CNN (ResNet-3D)"] = zero_res
        model_outputs["SOTA 3D Vision (Swin-Encoder)"] = zero_res

    pi_res = train_pi_cmgt_fold(
        tr_g,
        va_g,
        ho_g,
        feature_dims=fdims,
        ckpt_path=pi_ckpt,
        data_root=data_root,
        vision_fold_id=vision_fold_id,
        crop_cache=crop_cache,
        device=device,
        epochs=pi_epochs,
        seed=fold_seed,
    )
    model_outputs["Proposed Full PI-CMGT"] = pi_res
    return model_outputs, list(pi_res.get("history", []))


ABLATION_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "Ablation: Anchor Only", "use_graph": False, "use_swin": False, "use_dose": False},
    {"name": "Ablation: Anchor + Graph", "use_graph": True, "use_swin": False, "use_dose": False},
    {"name": "Ablation: Anchor + Swin", "use_graph": False, "use_swin": True, "use_dose": False},
    {"name": "Ablation: Anchor + Graph + Swin", "use_graph": True, "use_swin": True, "use_dose": False},
)

FEATURE_FUSION_NAMES: tuple[str, ...] = (
    "Feature Fusion: Clin+Anat+Graph (LR)",
    "Feature Fusion: Clin+Anat+Graph+Swin-PCA (LR)",
    "Feature Fusion: Clin+Anat+Graph+Swin-PCA (GBDT)",
)


def _compute_swin_embeddings(
    data_root: Path,
    ct_graphs: list[dict[str, Any]],
    *,
    device: str | torch.device,
    crop_cache: dict[tuple[str, tuple[int, int, int]], torch.Tensor] | None,
    vision_fold_id: int = 0,
) -> dict[str, np.ndarray]:
    """Extract frozen SwinUNETR encoder embeddings (per patient) once for feature-level fusion."""
    model = load_fold_swin_backbone(
        data_root, vision_fold_id, device=device, target_shape=(96, 96, 96), freeze_all=True
    )
    model.eval()
    use_amp = str(device) == "cuda" or (isinstance(device, torch.device) and device.type == "cuda")
    embs: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for g in ct_graphs:
            pid = str(g["patient_id"])
            if pid in embs:
                continue
            x = get_patient_ct_tensor(
                data_root, pid, target_shape=(96, 96, 96), crop_cache=crop_cache
            )
            bx = x.unsqueeze(0).to(device)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    feat = model.extract_features(bx).float()
            else:
                feat = model.extract_features(bx).float()
            embs[pid] = feat.cpu().numpy()[0].astype(np.float64)
    del model
    if use_amp:
        torch.cuda.empty_cache()
    return embs


def run_repeated_cv_benchmark(
    data_root: Path,
    base_bundle: dict[str, Any],
    *,
    n_splits: int = 5,
    n_repeats: int = 5,
    pi_epochs: int = 16,
    vision_epochs: int = 12,
    skip_3d_baselines: bool = False,
    device: str = "cpu",
    crop_cache: dict[tuple[str, tuple[int, int, int]], torch.Tensor] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run leak-free Repeated Stratified K-Fold CV across all N=55 labeled CT patients."""
    out_dir = Path(data_root) / "outputs" / "phase4"
    out_dir.mkdir(parents=True, exist_ok=True)
    rcv_csv = out_dir / "table4_repeated_cv.csv"
    rcv_md = out_dir / "table4_repeated_cv.md"

    all_raw = base_bundle["train"] + base_bundle["val"] + base_bundle["holdout"]
    ct_by_pid: dict[str, dict[str, Any]] = {}
    mr_by_pid: dict[str, dict[str, Any]] = {}
    for g in all_raw:
        pid = str(g["patient_id"])
        if g["has_clinical_label"]:
            ct_by_pid.setdefault(pid, g)
        else:
            mr_by_pid.setdefault(pid, g)

    ct_graphs = [ct_by_pid[p] for p in sorted(ct_by_pid.keys())]
    mr_graphs = [mr_by_pid[p] for p in sorted(mr_by_pid.keys())]
    fdims = base_bundle["feature_dims"]

    if len(ct_graphs) < n_splits:
        return {"status": "skipped_insufficient_patients", "n_patients": len(ct_graphs)}

    yf_all = np.array([int(round(float(g["y_frag"]))) for g in ct_graphs], dtype=np.int32)
    yi_all = np.array([int(round(float(g["y_instab"]))) for g in ct_graphs], dtype=np.int32)
    strata = 2 * yf_all + yi_all
    _, strata_counts = np.unique(strata, return_counts=True)
    strat_vec = strata if int(strata_counts.min()) >= n_splits else yf_all

    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    splits_list = list(rskf.split(np.zeros(len(ct_graphs)), strat_vec))

    # Store predictions[model][repeat][patient_idx] = (pf, pi)
    # Precompute frozen Swin embeddings once for the feature-level fusion variants.
    # Only use embeddings for the CT patients in the labeled cohort.
    ablation_names = [spec["name"] for spec in ABLATION_SPECS]
    swin_embs = _compute_swin_embeddings(
        data_root, ct_graphs, device=device, crop_cache=crop_cache, vision_fold_id=0
    )
    fusion_names = list(FEATURE_FUSION_NAMES)
    all_model_names = list(MODEL_ORDER) + ablation_names + fusion_names
    preds_map: dict[str, np.ndarray] = {
        m: np.full((n_repeats, len(ct_graphs), 2), 0.5, dtype=np.float64) for m in all_model_names
    }

    for split_idx, (tr_idx, va_idx) in enumerate(splits_list):
        rep_id = split_idx // n_splits
        fold_id = split_idx % n_splits
        tr_ct_raw = [ct_graphs[int(i)] for i in tr_idx]
        va_ct_raw = [ct_graphs[int(i)] for i in va_idx]
        tr_ct, va_ct = _restandardize_ct_fold_graphs(tr_ct_raw, va_ct_raw)
        tr_g = tr_ct + mr_graphs
        va_g = va_ct

        model_outputs, _ = _run_all_7_models_for_fold(
            data_root,
            tr_g,
            va_g,
            [],
            fdims=fdims,
            fold_seed=1000 + rep_id * 100 + fold_id,
            vision_fold_id=0,
            pi_ckpt=None,
            device=device,
            pi_epochs=pi_epochs,
            vision_epochs=vision_epochs,
            skip_3d_baselines=skip_3d_baselines,
            crop_cache=crop_cache,
        )
        for mname, res in model_outputs.items():
            for pos_idx, g_idx in enumerate(va_idx):
                preds_map[mname][rep_id, int(g_idx), 0] = float(res["val_frag"][pos_idx])
                preds_map[mname][rep_id, int(g_idx), 1] = float(res["val_instab"][pos_idx])

        # Controlled ablations: same anchor init + graph/Swin/dose toggles, identical folds.
        for spec in ABLATION_SPECS:
            ab_res = train_pi_cmgt_fold(
                tr_g,
                va_g,
                [],
                feature_dims=fdims,
                ckpt_path=None,
                data_root=data_root,
                vision_fold_id=0,
                crop_cache=crop_cache,
                device=device,
                epochs=pi_epochs,
                seed=1000 + rep_id * 100 + fold_id,
                use_graph=spec["use_graph"],
                use_swin=spec["use_swin"],
                use_dose=spec["use_dose"],
            )
            for pos_idx, g_idx in enumerate(va_idx):
                preds_map[spec["name"]][rep_id, int(g_idx), 0] = float(ab_res["val_frag"][pos_idx])
                preds_map[spec["name"]][rep_id, int(g_idx), 1] = float(ab_res["val_instab"][pos_idx])

        # Feature-level fusion variants (patient-level vectors, in-fold PCA for Swin).
        fusion_cfgs = (
            (FEATURE_FUSION_NAMES[0], None, "logreg"),
            (FEATURE_FUSION_NAMES[1], swin_embs, "logreg"),
            (FEATURE_FUSION_NAMES[2], swin_embs, "gbdt"),
        )
        for fname, embs, fkind in fusion_cfgs:
            ff_res = run_feature_fusion_fold(
                tr_ct,
                va_ct,
                [],
                swin_by_pid=embs,
                kind=fkind,
                seed=1000 + rep_id * 100 + fold_id,
            )
            for pos_idx, g_idx in enumerate(va_idx):
                preds_map[fname][rep_id, int(g_idx), 0] = float(ff_res["val_frag"][pos_idx])
                preds_map[fname][rep_id, int(g_idx), 1] = float(ff_res["val_instab"][pos_idx])

        if fold_id == n_splits - 1:
            print(
                f"[Repeated CV] Repeat {rep_id + 1}/{n_repeats} ({n_splits} folds) selesai",
                flush=True,
            )

    prop_name = "Proposed Full PI-CMGT"
    prop_ens_f = preds_map[prop_name][:, :, 0].mean(axis=0)
    prop_ens_i = preds_map[prop_name][:, :, 1].mean(axis=0)

    rcv_rows: list[dict[str, Any]] = []
    for mname in all_model_names:
        rep_f_aucs, rep_i_aucs, rep_m_aucs = [], [], []
        rep_auprcs, rep_f1s, rep_briers, rep_eces = [], [], [], []
        for rep_id in range(n_repeats):
            pf_r = preds_map[mname][rep_id, :, 0]
            pi_r = preds_map[mname][rep_id, :, 1]
            mf = compute_classification_metrics(yf_all, pf_r)
            mi = compute_classification_metrics(yi_all, pi_r)
            rep_f_aucs.append(mf["auroc"])
            rep_i_aucs.append(mi["auroc"])
            rep_m_aucs.append(float(np.nanmean([mf["auroc"], mi["auroc"]])))
            rep_auprcs.append(float(np.nanmean([mf["auprc"], mi["auprc"]])))
            rep_f1s.append(float(np.nanmean([mf["f1"], mi["f1"]])))
            rep_briers.append(float(np.nanmean([mf["brier"], mi["brier"]])))
            rep_eces.append(float(np.nanmean([mf["ece"], mi["ece"]])))

        ens_f = preds_map[mname][:, :, 0].mean(axis=0)
        ens_i = preds_map[mname][:, :, 1].mean(axis=0)
        emf = compute_classification_metrics(yf_all, ens_f)
        emi = compute_classification_metrics(yi_all, ens_i)
        ci_lo, ci_hi = _bootstrap_macro_auroc_ci(yf_all, ens_f, yi_all, ens_i, seed=seed)

        if mname == prop_name:
            dl_f_p, dl_i_p, mc_f_p, mc_i_p = 1.0, 1.0, 1.0, 1.0
        else:
            dl_f_p = delong_roc_test(yf_all, prop_ens_f, ens_f)["p_value"]
            dl_i_p = delong_roc_test(yi_all, prop_ens_i, ens_i)["p_value"]
            mc_f_p = mcnemar_paired_test(yf_all, prop_ens_f, ens_f)["p_value"]
            mc_i_p = mcnemar_paired_test(yi_all, prop_ens_i, ens_i)["p_value"]

        rcv_rows.append(
            {
                "n_patients": int(len(ct_graphs)),
                "n_splits": int(n_splits),
                "n_repeats": int(n_repeats),
                "model": mname,
                "frag_auroc_mean": round(float(np.nanmean(rep_f_aucs)), 4),
                "frag_auroc_std": round(float(np.nanstd(rep_f_aucs)), 4),
                "instab_auroc_mean": round(float(np.nanmean(rep_i_aucs)), 4),
                "instab_auroc_std": round(float(np.nanstd(rep_i_aucs)), 4),
                "macro_auroc_mean": round(float(np.nanmean(rep_m_aucs)), 4),
                "macro_auroc_std": round(float(np.nanstd(rep_m_aucs)), 4),
                "ens_frag_auroc": emf["auroc"],
                "ens_instab_auroc": emi["auroc"],
                "ens_macro_auroc": round(float(np.nanmean([emf["auroc"], emi["auroc"]])), 4),
                "ens_macro_ci_low": ci_lo,
                "ens_macro_ci_high": ci_hi,
                "macro_auprc_mean": round(float(np.nanmean(rep_auprcs)), 4),
                "macro_f1_mean": round(float(np.nanmean(rep_f1s)), 4),
                "macro_brier_mean": round(float(np.nanmean(rep_briers)), 4),
                "macro_ece_mean": round(float(np.nanmean(rep_eces)), 4),
                "frag_delong_p": dl_f_p,
                "instab_delong_p": dl_i_p,
                "frag_mcnemar_p": mc_f_p,
                "instab_mcnemar_p": mc_i_p,
            }
        )

    rcv_df = pd.DataFrame(rcv_rows)
    rcv_df.to_csv(rcv_csv, index=False)

    md_lines = [
        f"# Table 4B: Repeated {n_repeats}x{n_splits} Stratified CV across Full Cohort (N={len(ct_graphs)})",
        "",
        "| Model | Frag AUROC (Mean ± SD) | Instab AUROC (Mean ± SD) | Macro AUROC (Mean ± SD) | Ens Macro (95% CI) | Macro AUPRC | Macro F1 | Brier | ECE | DeLong p (F/I) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in rcv_df.iterrows():
        p_str = (
            "—"
            if r["model"] == prop_name
            else f"{r['frag_delong_p']:.4f} / {r['instab_delong_p']:.4f}"
        )
        md_lines.append(
            f"| {r['model']} | {r['frag_auroc_mean']:.4f} ± {r['frag_auroc_std']:.4f} | "
            f"{r['instab_auroc_mean']:.4f} ± {r['instab_auroc_std']:.4f} | "
            f"{r['macro_auroc_mean']:.4f} ± {r['macro_auroc_std']:.4f} | "
            f"{r['ens_macro_auroc']:.4f} ({r['ens_macro_ci_low']:.3f}–{r['ens_macro_ci_high']:.3f}) | "
            f"{r['macro_auprc_mean']:.4f} | {r['macro_f1_mean']:.4f} | "
            f"{r['macro_brier_mean']:.4f} | {r['macro_ece_mean']:.4f} | {p_str} |"
        )
    rcv_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "repeated_cv_csv": str(rcv_csv),
        "repeated_cv_md": str(rcv_md),
        "n_patients": int(len(ct_graphs)),
        "n_splits": int(n_splits),
        "n_repeats": int(n_repeats),
        "rows": rcv_rows,
    }


def run_phase4_benchmark_and_training(
    data_root: Path,
    *,
    folds: list[int] | None = None,
    pi_epochs: int = 20,
    vision_epochs: int = 25,
    repeated_cv_splits: int = 5,
    repeated_cv_repeats: int = 5,
    repeated_cv_pi_epochs: int = 16,
    repeated_cv_vision_epochs: int = 12,
    skip_3d_baselines: bool = False,
    allow_cpu: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Train & compare all 7 models (5-fold CV OOF + Hold-out), Table 4, XAI & counterfactuals."""
    data_root = Path(data_root)
    device = require_cuda(allow_cpu=allow_cpu)

    graph_dir = data_root / "outputs" / "phase3" / "graphs"
    out_dir = data_root / "outputs" / "phase4"
    ckpt_dir = data_root / "checkpoints" / "pi_cmgt"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t4_csv = out_dir / "table4_model_comparison.csv"
    t4_md = out_dir / "table4_model_comparison.md"
    preds_csv = out_dir / "all_models_predictions.csv"
    summary_json = out_dir / "phase4_summary.json"

    if t4_csv.exists() and t4_md.exists() and summary_json.exists() and not overwrite:
        logger.info("Using cached Phase 4 Table 4 outputs (%s)", summary_json)
        return json.loads(summary_json.read_text(encoding="utf-8"))

    fold_files = sorted(graph_dir.glob("fold_*_graphs.pt"))
    if not fold_files:
        raise FileNotFoundError(f"No Phase 3 graph bundles found in {graph_dir}")

    fold_bundles: dict[int, dict[str, Any]] = {}
    for fp in fold_files:
        b = torch.load(fp, map_location="cpu", weights_only=False)
        fid = int(b["fold_id"])
        if folds is None or fid in folds:
            fold_bundles[fid] = b

    if not fold_bundles:
        raise ValueError("Selected folds produced 0 loaded graph bundles.")

    # Collect OOF and Hold-out ensemble predictions per model
    oof_records: list[dict[str, Any]] = []
    ho_acc: dict[str, dict[str, dict[str, list[float]]]] = {m: {} for m in MODEL_ORDER}
    ho_truth: dict[str, tuple[int, int]] = {}
    history_all: list[dict[str, Any]] = []

    crop_cache: dict[tuple[str, tuple[int, int, int]], torch.Tensor] = {}

    for fold_id, bundle in sorted(fold_bundles.items()):
        tr_g = bundle["train"]
        va_g = bundle["val"]
        ho_g = bundle["holdout"]
        fdims = bundle["feature_dims"]

        va_lbl = [g for g in va_g if g["has_clinical_label"]]
        ho_lbl = [g for g in ho_g if g["has_clinical_label"]]
        for g in ho_lbl:
            ho_truth[str(g["patient_id"])] = (
                int(round(float(g["y_frag"]))),
                int(round(float(g["y_instab"]))),
            )

        logger.info("=== Phase 4 Fold %d (%d val labeled, %d ho labeled) ===", fold_id, len(va_lbl), len(ho_lbl))

        pi_ckpt = ckpt_dir / f"pi_cmgt_fold_{fold_id}_best.pt"
        model_outputs, pi_hist = _run_all_7_models_for_fold(
            data_root,
            tr_g,
            va_g,
            ho_g,
            fdims=fdims,
            fold_seed=42 + fold_id,
            vision_fold_id=fold_id,
            pi_ckpt=pi_ckpt,
            device=device,
            pi_epochs=pi_epochs,
            vision_epochs=vision_epochs,
            skip_3d_baselines=skip_3d_baselines,
            crop_cache=crop_cache,
        )
        for h in pi_hist:
            history_all.append({"fold": fold_id, **h})

        for mname, res in model_outputs.items():
            for idx_p, g in enumerate(va_lbl):
                oof_records.append(
                    {
                        "eval_split": "cv_oof",
                        "fold": fold_id,
                        "model": mname,
                        "patient_id": str(g["patient_id"]),
                        "y_frag": int(round(float(g["y_frag"]))),
                        "y_instab": int(round(float(g["y_instab"]))),
                        "prob_frag": float(res["val_frag"][idx_p]),
                        "prob_instab": float(res["val_instab"][idx_p]),
                    }
                )
            for idx_p, g in enumerate(ho_lbl):
                pid = str(g["patient_id"])
                slot = ho_acc[mname].setdefault(pid, {"frag": [], "instab": []})
                slot["frag"].append(float(res["ho_frag"][idx_p]))
                slot["instab"].append(float(res["ho_instab"][idx_p]))

    ho_records: list[dict[str, Any]] = []
    for mname in MODEL_ORDER:
        for pid in sorted(ho_truth.keys()):
            yf, yi = ho_truth[pid]
            vals = ho_acc[mname].get(pid, {"frag": [0.5], "instab": [0.5]})
            ho_records.append(
                {
                    "eval_split": "holdout_test",
                    "fold": -1,
                    "model": mname,
                    "patient_id": pid,
                    "y_frag": yf,
                    "y_instab": yi,
                    "prob_frag": float(np.mean(vals["frag"])),
                    "prob_instab": float(np.mean(vals["instab"])),
                }
            )

    preds_df = pd.DataFrame(oof_records + ho_records)
    preds_df.to_csv(preds_csv, index=False)
    if history_all:
        pd.DataFrame(history_all).to_csv(out_dir / "training_history.csv", index=False)

    # Evaluate Table 4 across both splits and both tasks, plus DeLong/McNemar vs Full PI-CMGT
    prop_name = "Proposed Full PI-CMGT"
    table4_rows: list[dict[str, Any]] = []
    for split_name in ("cv_oof", "holdout_test"):
        sub_sp = preds_df[preds_df["eval_split"] == split_name]
        prop_sp = sub_sp[sub_sp["model"] == prop_name].sort_values("patient_id")
        if prop_sp.empty:
            continue

        for mname in MODEL_ORDER:
            mod_sp = sub_sp[sub_sp["model"] == mname].sort_values("patient_id")
            if mod_sp.empty:
                continue

            yt_f = mod_sp["y_frag"].to_numpy(dtype=np.int32)
            yp_f = mod_sp["prob_frag"].to_numpy(dtype=np.float64)
            yt_i = mod_sp["y_instab"].to_numpy(dtype=np.int32)
            yp_i = mod_sp["prob_instab"].to_numpy(dtype=np.float64)

            mf = compute_classification_metrics(yt_f, yp_f)
            mi = compute_classification_metrics(yt_i, yp_i)

            if mname == prop_name:
                dl_f_p, dl_i_p, mc_f_p, mc_i_p = 1.0, 1.0, 1.0, 1.0
            else:
                dl_f_p = delong_roc_test(
                    yt_f, prop_sp["prob_frag"].to_numpy(dtype=np.float64), yp_f
                )["p_value"]
                dl_i_p = delong_roc_test(
                    yt_i, prop_sp["prob_instab"].to_numpy(dtype=np.float64), yp_i
                )["p_value"]
                mc_f_p = mcnemar_paired_test(
                    yt_f, prop_sp["prob_frag"].to_numpy(dtype=np.float64), yp_f
                )["p_value"]
                mc_i_p = mcnemar_paired_test(
                    yt_i, prop_sp["prob_instab"].to_numpy(dtype=np.float64), yp_i
                )["p_value"]

            macro_auroc = round(float(np.nanmean([mf["auroc"], mi["auroc"]])), 4)
            macro_auprc = round(float(np.nanmean([mf["auprc"], mi["auprc"]])), 4)
            macro_f1 = round(float(np.nanmean([mf["f1"], mi["f1"]])), 4)
            macro_brier = round(float(np.nanmean([mf["brier"], mi["brier"]])), 4)
            macro_ece = round(float(np.nanmean([mf["ece"], mi["ece"]])), 4)

            if split_name == "cv_oof":
                pf_aucs: list[float] = []
                pi_aucs: list[float] = []
                for _, grp in mod_sp.groupby("fold"):
                    pf_aucs.append(
                        _safe_auc(
                            grp["y_frag"].to_numpy(dtype=np.int32),
                            grp["prob_frag"].to_numpy(dtype=np.float64),
                        )
                    )
                    pi_aucs.append(
                        _safe_auc(
                            grp["y_instab"].to_numpy(dtype=np.int32),
                            grp["prob_instab"].to_numpy(dtype=np.float64),
                        )
                    )
                perfold_frag = round(float(np.mean(pf_aucs)), 4) if pf_aucs else float("nan")
                perfold_instab = round(float(np.mean(pi_aucs)), 4) if pi_aucs else float("nan")
            else:
                perfold_frag = float("nan")
                perfold_instab = float("nan")

            table4_rows.append(
                {
                    "split": split_name,
                    "n_patients": int(len(mod_sp)),
                    "model": mname,
                    "frag_auroc": mf["auroc"],
                    "frag_auprc": mf["auprc"],
                    "frag_f1": mf["f1"],
                    "frag_brier": mf["brier"],
                    "frag_ece": mf["ece"],
                    "frag_delong_p": dl_f_p,
                    "frag_mcnemar_p": mc_f_p,
                    "instab_auroc": mi["auroc"],
                    "instab_auprc": mi["auprc"],
                    "instab_f1": mi["f1"],
                    "instab_brier": mi["brier"],
                    "instab_ece": mi["ece"],
                    "instab_delong_p": dl_i_p,
                    "instab_mcnemar_p": mc_i_p,
                    "perfold_frag_auroc": perfold_frag,
                    "perfold_instab_auroc": perfold_instab,
                    "macro_auroc": macro_auroc,
                    "macro_auprc": macro_auprc,
                    "macro_f1": macro_f1,
                    "macro_brier": macro_brier,
                    "macro_ece": macro_ece,
                }
            )

    t4_df = pd.DataFrame(table4_rows)
    t4_df.to_csv(t4_csv, index=False)

    md_lines = [
        "# Table 4: 7-Model SOTA Benchmark & Ablation Study (PI-CMGT vs Baselines)",
        "",
        "| Split | N | Model | Frag AUROC | Instab AUROC | PerFold AUROC (F/I) | Macro AUROC | Macro AUPRC | Macro F1 | Brier | ECE | DeLong p (Frag / Instab) |",
        "| :--- | ---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in t4_df.iterrows():
        p_str = (
            "—"
            if r["model"] == prop_name
            else f"{r['frag_delong_p']:.4f} / {r['instab_delong_p']:.4f}"
        )
        pf_str = (
            f"{r['perfold_frag_auroc']:.4f} / {r['perfold_instab_auroc']:.4f}"
            if pd.notna(r.get("perfold_frag_auroc"))
            else "—"
        )
        md_lines.append(
            f"| {r['split']} | {int(r['n_patients'])} | {r['model']} | "
            f"{r['frag_auroc']:.4f} | {r['instab_auroc']:.4f} | {pf_str} | {r['macro_auroc']:.4f} | "
            f"{r['macro_auprc']:.4f} | {r['macro_f1']:.4f} | {r['macro_brier']:.4f} | "
            f"{r['macro_ece']:.4f} | {p_str} |"
        )
    t4_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Counterfactual dose-escalation (15->20->25->30 fx) + XAI node/edge export
    cf_xai = _export_xai_attention_and_counterfactuals(
        data_root, fold_bundles, ckpt_dir, crop_cache=crop_cache, device=device
    )

    repeated_cv_summary: dict[str, Any] = {}
    if repeated_cv_repeats > 0 and repeated_cv_splits >= 2:
        first_bundle = fold_bundles[sorted(fold_bundles.keys())[0]]
        logger.info(
            "=== Phase 4 Repeated %dx%d Stratified CV on Full Labeled Cohort ===",
            repeated_cv_repeats,
            repeated_cv_splits,
        )
        repeated_cv_summary = run_repeated_cv_benchmark(
            data_root,
            first_bundle,
            n_splits=repeated_cv_splits,
            n_repeats=repeated_cv_repeats,
            pi_epochs=repeated_cv_pi_epochs,
            vision_epochs=repeated_cv_vision_epochs,
            skip_3d_baselines=skip_3d_baselines,
            device=device,
            crop_cache=crop_cache,
        )

    summary = {
        "device": device,
        "folds_evaluated": sorted(fold_bundles.keys()),
        "table4_csv": str(t4_csv),
        "table4_md": str(t4_md),
        "predictions_csv": str(preds_csv),
        "counterfactual": cf_xai["counterfactual"],
        "xai_node_csv": cf_xai["xai_node_csv"],
        "xai_edge_csv": cf_xai["xai_edge_csv"],
        "table4_rows": table4_rows,
        "repeated_cv": repeated_cv_summary,
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
