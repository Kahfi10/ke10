"""External SOTA baselines (3D ResNet, 3D Swin-Encoder, Tabular ML, Clinical LR) and GNN ablations."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .pi_cmgt import collate_spine_graphs, compute_focal_bce_loss

logger = logging.getLogger(__name__)


def _aggregate_graph_nodes_to_patient_vec(
    graph: dict[str, Any],
    *,
    mode: str = "morph",
) -> np.ndarray:
    """Aggregate per-vertebra node matrix into a fixed patient-level feature vector."""
    if mode == "clinical":
        if bool(graph.get("has_clin_meta", False)) and "x_clin" in graph:
            xc = graph["x_clin"].detach().cpu().numpy().astype(np.float64).ravel()
            xm = graph["x_morph"].detach().cpu().numpy().astype(np.float64)
            anat_stats = np.mean(xm[:, :2], axis=0) if xm.shape[1] >= 2 else np.zeros(2, dtype=np.float64)
            return np.nan_to_num(np.concatenate([xc, anat_stats]), nan=0.0, posinf=0.0, neginf=0.0)
        arr = graph["x_morph"].detach().cpu().numpy().astype(np.float64)
    elif mode == "morph":
        arr = graph["x_morph"].detach().cpu().numpy().astype(np.float64)
    elif mode == "rad":
        arr = graph["x_rad"].detach().cpu().numpy().astype(np.float64)
    elif mode == "rad_dose":
        arr = np.concatenate(
            [
                graph["x_rad"].detach().cpu().numpy(),
                graph["x_dose"].detach().cpu().numpy(),
                graph["x_morph"].detach().cpu().numpy(),
            ],
            axis=1,
        ).astype(np.float64)
    elif mode == "feature_fusion":
        # Patient-level feature fusion: [clin, anat] + mean/median/std of radiomics + dose
        # (+ EQD2 at baseline 25 fx), so the tabular learner sees both graph summaries and dose.
        xm = graph["x_morph"].detach().cpu().numpy().astype(np.float64)
        anat = np.mean(xm[:, :2], axis=0) if xm.shape[1] >= 2 else np.zeros(2, dtype=np.float64)
        parts = [anat]
        if bool(graph.get("has_clin_meta", False)) and "x_clin" in graph:
            parts.insert(0, graph["x_clin"].detach().cpu().numpy().astype(np.float64).ravel())
        else:
            parts.insert(0, np.zeros(3, dtype=np.float64))
        for key in ("x_rad", "x_dose"):
            arr_k = graph[key].detach().cpu().numpy().astype(np.float64)
            if arr_k.shape[0] > 1:
                med_k = np.median(arr_k, axis=0)
                parts.extend([np.mean(arr_k, axis=0), med_k, np.std(arr_k, axis=0)])
            else:
                parts.extend([arr_k[0], arr_k[0], np.zeros(arr_k.shape[1], dtype=np.float64)])
        return np.nan_to_num(np.concatenate(parts), nan=0.0, posinf=0.0, neginf=0.0)
    else:
        raise ValueError(f"Unknown feature mode: {mode}")

    mean_v = np.mean(arr, axis=0)
    med_v = np.median(arr, axis=0)
    max_dev = np.max(arr - med_v, axis=0) if arr.shape[0] > 1 else np.zeros_like(mean_v)
    min_dev = np.min(arr - med_v, axis=0) if arr.shape[0] > 1 else np.zeros_like(mean_v)
    std_v = np.std(arr, axis=0) if arr.shape[0] > 1 else np.zeros_like(mean_v)
    return np.nan_to_num(
        np.concatenate([mean_v, std_v, max_dev, min_dev]), nan=0.0, posinf=0.0, neginf=0.0
    )


def _fit_predict_tabular_binary(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    X_ho: np.ndarray,
    *,
    kind: str = "gbdt",
    seed: int = 42,
    k_best: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    if len(np.unique(y_tr)) < 2:
        const_p = float(np.mean(y_tr))
        return (
            np.full(len(X_val), const_p, dtype=np.float64),
            np.full(len(X_ho), const_p, dtype=np.float64),
        )

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val) if len(X_val) > 0 else np.empty((0, X_tr.shape[1]))
    X_ho_s = scaler.transform(X_ho) if len(X_ho) > 0 else np.empty((0, X_tr.shape[1]))

    # Remove constant columns and apply strict in-fold univariate top-k selection for small N
    vt = VarianceThreshold(threshold=1e-8)
    try:
        X_tr_v = vt.fit_transform(X_tr_s)
        X_val_v = vt.transform(X_val_s) if len(X_val_s) > 0 else np.empty((0, X_tr_v.shape[1]))
        X_ho_v = vt.transform(X_ho_s) if len(X_ho_s) > 0 else np.empty((0, X_tr_v.shape[1]))
    except ValueError:
        const_p = float(np.mean(y_tr))
        return (
            np.full(len(X_val), const_p, dtype=np.float64),
            np.full(len(X_ho), const_p, dtype=np.float64),
        )

    k_best = min(k_best, int(X_tr_v.shape[1]))
    if X_tr_v.shape[1] > k_best:
        selector = SelectKBest(f_classif, k=k_best)
        X_tr_v = np.nan_to_num(selector.fit_transform(X_tr_v, y_tr), nan=0.0, posinf=0.0, neginf=0.0)
        X_val_v = (
            np.nan_to_num(selector.transform(X_val_v), nan=0.0, posinf=0.0, neginf=0.0)
            if len(X_val_v) > 0
            else np.empty((0, k_best))
        )
        X_ho_v = (
            np.nan_to_num(selector.transform(X_ho_v), nan=0.0, posinf=0.0, neginf=0.0)
            if len(X_ho_v) > 0
            else np.empty((0, k_best))
        )

    if kind == "logreg":
        clf = LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced", random_state=seed)
        clf.fit(X_tr_v, y_tr)
        p_val = clf.predict_proba(X_val_v)[:, 1] if len(X_val_v) > 0 else np.empty(0)
        p_ho = clf.predict_proba(X_ho_v)[:, 1] if len(X_ho_v) > 0 else np.empty(0)
        return p_val, p_ho

    # Regularized Tabular ensemble (stump GBDT + shallow RF for small clinical N)
    gb = GradientBoostingClassifier(
        n_estimators=40, max_depth=1, learning_rate=0.05, subsample=0.8, random_state=seed
    )
    rf = RandomForestClassifier(
        n_estimators=80, max_depth=3, min_samples_leaf=3, class_weight="balanced", random_state=seed
    )
    gb.fit(X_tr_v, y_tr)
    rf.fit(X_tr_v, y_tr)
    p_val = (
        0.5 * gb.predict_proba(X_val_v)[:, 1] + 0.5 * rf.predict_proba(X_val_v)[:, 1]
        if len(X_val_v) > 0
        else np.empty(0)
    )
    p_ho = (
        0.5 * gb.predict_proba(X_ho_v)[:, 1] + 0.5 * rf.predict_proba(X_ho_v)[:, 1]
        if len(X_ho_v) > 0
        else np.empty(0)
    )
    return p_val, p_ho


def run_tabular_baseline_fold(
    train_graphs: list[dict[str, Any]],
    val_graphs: list[dict[str, Any]],
    holdout_graphs: list[dict[str, Any]],
    *,
    mode: str,
    kind: str,
    seed: int = 42,
    k_best: int = 12,
) -> dict[str, np.ndarray]:
    """Train & predict one CV fold for Clinical LR / Tabular Radiomics / Radiomics+EQD2 ablation."""
    tr_lbl = [g for g in train_graphs if g["has_clinical_label"]]
    va_lbl = [g for g in val_graphs if g["has_clinical_label"]]
    ho_lbl = [g for g in holdout_graphs if g["has_clinical_label"]]

    X_tr = np.vstack([_aggregate_graph_nodes_to_patient_vec(g, mode=mode) for g in tr_lbl])
    X_val = (
        np.vstack([_aggregate_graph_nodes_to_patient_vec(g, mode=mode) for g in va_lbl])
        if va_lbl
        else np.empty((0, X_tr.shape[1]), dtype=np.float64)
    )
    X_ho = (
        np.vstack([_aggregate_graph_nodes_to_patient_vec(g, mode=mode) for g in ho_lbl])
        if ho_lbl
        else np.empty((0, X_tr.shape[1]), dtype=np.float64)
    )

    y_frag_tr = np.array([int(round(float(g["y_frag"]))) for g in tr_lbl], dtype=np.int32)
    y_inst_tr = np.array([int(round(float(g["y_instab"]))) for g in tr_lbl], dtype=np.int32)

    vf, hf = _fit_predict_tabular_binary(X_tr, y_frag_tr, X_val, X_ho, kind=kind, seed=seed, k_best=k_best)
    vi, hi = _fit_predict_tabular_binary(
        X_tr, y_inst_tr, X_val, X_ho, kind=kind, seed=seed + 1, k_best=k_best
    )
    return {
        "val_frag": vf,
        "val_instab": vi,
        "ho_frag": hf,
        "ho_instab": hi,
    }


def run_feature_fusion_fold(
    train_graphs: list[dict[str, Any]],
    val_graphs: list[dict[str, Any]],
    holdout_graphs: list[dict[str, Any]],
    *,
    swin_by_pid: dict[str, np.ndarray] | None = None,
    kind: str = "logreg",
    seed: int = 42,
    n_pca: int = 4,
    k_best: int = 12,
) -> dict[str, np.ndarray]:
    """Patient-level feature fusion: [clin, anat, graph rad/dose stats] + in-fold PCA(Swin).

    All preprocessing (scaler, top-k selection, PCA) is fit on the training fold only.
    """
    from sklearn.decomposition import PCA

    tr_lbl = [g for g in train_graphs if g["has_clinical_label"]]
    va_lbl = [g for g in val_graphs if g["has_clinical_label"]]
    ho_lbl = [g for g in holdout_graphs if g["has_clinical_label"]]

    def _base(graphs: list[dict[str, Any]]) -> np.ndarray:
        if not graphs:
            return np.empty((0, 0), dtype=np.float64)
        return np.vstack([_aggregate_graph_nodes_to_patient_vec(g, mode="feature_fusion") for g in graphs])

    def _swin(graphs: list[dict[str, Any]], d: int) -> np.ndarray:
        if not graphs:
            return np.empty((0, d), dtype=np.float64)
        rows = []
        for g in graphs:
            emb = (swin_by_pid or {}).get(str(g["patient_id"]))
            rows.append(emb if emb is not None else np.zeros(d, dtype=np.float64))
        return np.vstack(rows).astype(np.float64)

    X_tr = _base(tr_lbl)
    X_va = _base(va_lbl) if va_lbl else np.empty((0, X_tr.shape[1]), dtype=np.float64)
    X_ho = _base(ho_lbl) if ho_lbl else np.empty((0, X_tr.shape[1]), dtype=np.float64)

    swin_dim = 0
    if swin_by_pid:
        swin_dim = int(next(iter(swin_by_pid.values())).shape[0])
    if swin_dim > 0:
        S_tr = _swin(tr_lbl, swin_dim)
        S_va = _swin(va_lbl, swin_dim)
        S_ho = _swin(ho_lbl, swin_dim)
        n_comp = int(min(n_pca, S_tr.shape[0] - 1, S_tr.shape[1]))
        if n_comp >= 1:
            s_scaler = StandardScaler().fit(S_tr)
            pca = PCA(n_components=n_comp, random_state=seed).fit(s_scaler.transform(S_tr))
            X_tr = np.hstack([X_tr, pca.transform(s_scaler.transform(S_tr))])
            if len(S_va):
                X_va = np.hstack([X_va, pca.transform(s_scaler.transform(S_va))])
            if len(S_ho):
                X_ho = np.hstack([X_ho, pca.transform(s_scaler.transform(S_ho))])

    y_frag_tr = np.array([int(round(float(g["y_frag"]))) for g in tr_lbl], dtype=np.int32)
    y_inst_tr = np.array([int(round(float(g["y_instab"]))) for g in tr_lbl], dtype=np.int32)

    vf, hf = _fit_predict_tabular_binary(
        X_tr, y_frag_tr, X_va, X_ho, kind=kind, seed=seed, k_best=k_best
    )
    vi, hi = _fit_predict_tabular_binary(
        X_tr, y_inst_tr, X_va, X_ho, kind=kind, seed=seed + 1, k_best=k_best
    )
    return {"val_frag": vf, "val_instab": vi, "ho_frag": hf, "ho_instab": hi}


class StandardGCNClassifier(nn.Module):
    """Standard 2-layer GCN without edge attributes, cross-attention, or physics losses."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.35) -> None:
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    @staticmethod
    def _gcn_propagate(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        n = x.size(0)
        deg = torch.zeros((n,), device=x.device, dtype=x.dtype)
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        deg_inv_sqrt = torch.pow(deg.clamp(min=1.0), -0.5)
        norm_w = deg_inv_sqrt[src] * deg_inv_sqrt[dst]
        out = torch.zeros_like(x)
        out.index_add_(0, dst, x[src] * norm_w.unsqueeze(-1))
        return out

    def forward_batch(self, batch: dict[str, Any]) -> torch.Tensor:
        x = torch.cat([batch["x_rad"], batch["x_dose"], batch["x_morph"]], dim=-1)
        ei = batch["edge_index"]
        bi = batch["batch_idx"]
        bs = int(batch["batch_size"])

        h = self.norm1(F.gelu(self._gcn_propagate(self.lin1(x), ei)))
        h = self.drop(h)
        h = self.norm2(h + F.gelu(self._gcn_propagate(self.lin2(h), ei)))

        counts = torch.bincount(bi, minlength=bs).clamp(min=1).unsqueeze(-1).to(h.dtype)
        pooled = torch.zeros((bs, h.size(-1)), device=h.device, dtype=h.dtype)
        pooled.index_add_(0, bi, h)
        pooled = pooled / counts
        return self.head(pooled)


def train_standard_gcn_fold(
    train_graphs: list[dict[str, Any]],
    val_graphs: list[dict[str, Any]],
    holdout_graphs: list[dict[str, Any]],
    *,
    device: str | torch.device = "cpu",
    epochs: int = 80,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Train standard GCN ablation on labeled patient graphs for one CV fold."""
    torch.manual_seed(seed)
    tr_lbl = [g for g in train_graphs if g["has_clinical_label"]]
    va_lbl = [g for g in val_graphs if g["has_clinical_label"]]
    ho_lbl = [g for g in holdout_graphs if g["has_clinical_label"]]

    tr_batch = collate_spine_graphs(tr_lbl, device=device)
    va_batch = collate_spine_graphs(va_lbl, device=device)
    ho_batch = collate_spine_graphs(ho_lbl, device=device) if ho_lbl else None

    in_dim = int(tr_batch["x_rad"].size(1) + tr_batch["x_dose"].size(1) + tr_batch["x_morph"].size(1))
    model = StandardGCNClassifier(in_dim=in_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    # Leak-free: average weights over the last quarter of epochs instead of picking
    # the epoch with lowest validation loss (val fold is never used for selection).
    swa_k = max(1, epochs // 4)
    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model.forward_batch(tr_batch)
        loss = compute_focal_bce_loss(logits[:, 0], tr_batch["y_frag"]) + compute_focal_bce_loss(
            logits[:, 1], tr_batch["y_instab"]
        )
        loss.backward()
        opt.step()
        sched.step()

        if ep > epochs - swa_k:
            cur = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = cur
            else:
                for k in swa_state:
                    swa_state[k] += cur[k]
            swa_count += 1

    if swa_state is not None and swa_count > 0:
        best_state = {k: (v / swa_count).to(dtype=torch.float32) for k, v in swa_state.items()}
    else:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        vp = torch.sigmoid(model.forward_batch(va_batch)).cpu().numpy()
        hp = (
            torch.sigmoid(model.forward_batch(ho_batch)).cpu().numpy()
            if ho_batch is not None
            else np.empty((0, 2), dtype=np.float32)
        )

    return {
        "val_frag": vp[:, 0],
        "val_instab": vp[:, 1],
        "ho_frag": hp[:, 0],
        "ho_instab": hp[:, 1],
    }


class ResNet3DClassifier(nn.Module):
    """Compact 3D Residual CNN baseline for volumetric spine outcome prediction."""

    def __init__(self, in_channels: int = 1, base_ch: int = 16, dropout: float = 0.35) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, base_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm3d(base_ch),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList()
        chs = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8]
        for idx in range(len(chs) - 1):
            c_in, c_out = chs[idx], chs[idx + 1]
            self.blocks.append(
                nn.Sequential(
                    nn.Conv3d(c_in, c_out, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.InstanceNorm3d(c_out),
                    nn.GELU(),
                    nn.Conv3d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.InstanceNorm3d(c_out),
                    nn.GELU(),
                )
            )
        feat_dim = chs[-1] * 2
        self.feat_dim = feat_dim
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        p_avg = F.adaptive_avg_pool3d(h, 1).flatten(1)
        p_max = F.adaptive_max_pool3d(h, 1).flatten(1)
        return torch.cat([p_avg, p_max], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x))


class SwinEncoder3DClassifier(nn.Module):
    """3D SwinUNETR encoder transfer classifier initialized from Phase 2 checkpoint."""

    def __init__(
        self,
        *,
        swin_ckpt: Path | None = None,
        patch_size: tuple[int, int, int] = (96, 96, 96),
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.use_monai_swin = False
        feat_dim = 256
        try:
            from pi_cmgt.segmentation.backbone_trainer import build_segmentation_model

            seg_net = build_segmentation_model(
                arch="swinunetr", in_channels=2, out_channels=4, patch_size=patch_size
            )
            if swin_ckpt is not None and swin_ckpt.exists():
                state = torch.load(swin_ckpt, map_location="cpu", weights_only=True)
                seg_net.load_state_dict(state, strict=False)
            self.swin_vit = seg_net.swinViT
            self.normalize_flag = getattr(seg_net, "normalize", True)
            with torch.no_grad():
                dummy = torch.zeros((1, 2, *patch_size), dtype=torch.float32)
                hs = self.swin_vit(dummy, self.normalize_flag)
                feat_dim = int(hs[-1].shape[1]) * 2
            self.use_monai_swin = True
        except Exception as exc:
            logger.warning("Using compact 3D vision backbone fallback (%s)", exc)
            self.proxy_encoder = ResNet3DClassifier(in_channels=2, base_ch=16, dropout=dropout)

        self.feat_dim = int(feat_dim)
        if self.use_monai_swin:
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(feat_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 2),
            )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        # x comes as (B, 1, D, H, W) CT -> expand cleanly into 2-ch [CT, zeros]
        if x.size(1) == 1:
            x = torch.cat([x, torch.zeros_like(x)], dim=1)
        if not self.use_monai_swin:
            return self.proxy_encoder.extract_features(x)
        hs = self.swin_vit(x, self.normalize_flag)
        top = hs[-1]
        p_avg = F.adaptive_avg_pool3d(top, 1).flatten(1)
        p_max = F.adaptive_max_pool3d(top, 1).flatten(1)
        return torch.cat([p_avg, p_max], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        if not self.use_monai_swin:
            return self.proxy_encoder.head(feats)
        return self.head(feats)


def _load_patient_ct_tensor(
    npz_path: Path,
    *,
    target_shape: tuple[int, int, int],
) -> torch.Tensor:
    with np.load(npz_path) as data:
        img = data["image"].astype(np.float32, copy=False)
    t = torch.from_numpy(img[None, None, ...])
    resized = F.interpolate(t, size=target_shape, mode="trilinear", align_corners=False)
    return resized[0]  # (1, D, H, W)


def get_patient_ct_tensor(
    data_root: Path,
    patient_id: str,
    *,
    target_shape: tuple[int, int, int] = (96, 96, 96),
    crop_cache: dict[tuple[str, tuple[int, int, int]], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Load and cache resized 3D CT crop (1, D, H, W) for a patient."""
    cache_k = (str(patient_id), target_shape)
    if crop_cache is not None and cache_k in crop_cache:
        return crop_cache[cache_k]
    crop_dir = Path(data_root) / "preprocessed" / "seg_crop_cache"
    matches = sorted(crop_dir.glob(f"{patient_id}__*.npz"))
    if matches and matches[0].exists():
        ten = _load_patient_ct_tensor(matches[0], target_shape=target_shape)
    else:
        ten = torch.zeros((1, *target_shape), dtype=torch.float32)
    if crop_cache is not None:
        crop_cache[cache_k] = ten
    return ten


def load_fold_swin_backbone(
    data_root: Path,
    fold_id: int,
    *,
    device: str | torch.device = "cpu",
    target_shape: tuple[int, int, int] = (96, 96, 96),
    freeze_all: bool = False,
) -> SwinEncoder3DClassifier:
    """Load Phase 2 SwinUNETR encoder; freeze_all=True keeps the whole 3D encoder frozen."""
    ckpt = Path(data_root) / "checkpoints" / "segmentation" / f"seg_swinunetr_fold_{fold_id}_best.pt"
    model = SwinEncoder3DClassifier(swin_ckpt=ckpt, patch_size=target_shape).to(device)
    if getattr(model, "use_monai_swin", False):
        for p in model.swin_vit.parameters():
            p.requires_grad = False
        if not freeze_all:
            if hasattr(model.swin_vit, "layers4"):
                for p in model.swin_vit.layers4.parameters():
                    p.requires_grad = True
            elif hasattr(model.swin_vit, "layers") and len(model.swin_vit.layers) > 0:
                for p in model.swin_vit.layers[-1].parameters():
                    p.requires_grad = True
    if freeze_all:
        for p in model.parameters():
            p.requires_grad = False
    return model


def train_3d_vision_baseline_fold(
    data_root: Path,
    train_graphs: list[dict[str, Any]],
    val_graphs: list[dict[str, Any]],
    holdout_graphs: list[dict[str, Any]],
    *,
    backbone: str,
    fold_id: int,
    device: str | torch.device = "cpu",
    epochs: int = 25,
    lr: float = 2e-4,
    seed: int = 42,
    crop_cache: dict[tuple[str, tuple[int, int, int]], torch.Tensor] | None = None,
) -> dict[str, np.ndarray]:
    """Train end-to-end 3D CNN (3D ResNet or Phase-2 Swin-Encoder) on cropped CT volumes."""
    torch.manual_seed(seed)
    crop_dir = Path(data_root) / "preprocessed" / "seg_crop_cache"

    tr_lbl = [g for g in train_graphs if g["has_clinical_label"]]
    va_lbl = [g for g in val_graphs if g["has_clinical_label"]]
    ho_lbl = [g for g in holdout_graphs if g["has_clinical_label"]]

    target_shape = (64, 64, 64) if backbone == "resnet3d" else (96, 96, 96)

    def _load_split(graphs: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xs: list[torch.Tensor] = []
        yf: list[float] = []
        yi: list[float] = []
        for g in graphs:
            xs.append(
                get_patient_ct_tensor(
                    data_root,
                    str(g["patient_id"]),
                    target_shape=target_shape,
                    crop_cache=crop_cache,
                )
            )
            yf.append(float(g["y_frag"]))
            yi.append(float(g["y_instab"]))
        if not xs:
            return (
                torch.empty((0, 1, *target_shape), dtype=torch.float32),
                torch.empty((0,), dtype=torch.float32),
                torch.empty((0,), dtype=torch.float32),
            )
        return (
            torch.stack(xs, dim=0),
            torch.tensor(yf, dtype=torch.float32),
            torch.tensor(yi, dtype=torch.float32),
        )

    X_tr, yf_tr, yi_tr = _load_split(tr_lbl)
    X_va, yf_va, yi_va = _load_split(va_lbl)
    X_ho, _, _ = _load_split(ho_lbl)

    if backbone == "resnet3d":
        model: nn.Module = ResNet3DClassifier(in_channels=1).to(device)
    else:
        model = load_fold_swin_backbone(
            data_root, fold_id, device=device, target_shape=target_shape
        )

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-3
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    use_amp = str(device) == "cuda" or (isinstance(device, torch.device) and device.type == "cuda")

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed)

    swa_k = max(1, epochs // 4)
    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0

    batch_sz = 4 if backbone == "resnet3d" else 2
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(X_tr))
        for start in range(0, len(perm), batch_sz):
            idx = perm[start : start + batch_sz]
            bx = X_tr[idx].to(device)
            # Lightweight 3D flip augmentation
            if rng.random() < 0.5:
                bx = torch.flip(bx, dims=[2])
            byf = yf_tr[idx].to(device)
            byi = yi_tr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(bx)
                    loss = compute_focal_bce_loss(out[:, 0], byf) + compute_focal_bce_loss(out[:, 1], byi)
            else:
                out = model(bx)
                loss = compute_focal_bce_loss(out[:, 0], byf) + compute_focal_bce_loss(out[:, 1], byi)
            loss.backward()
            opt.step()
        sched.step()

        if ep > epochs - swa_k:
            cur = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = cur
            else:
                for k in swa_state:
                    swa_state[k] += cur[k]
            swa_count += 1

    if swa_state is not None and swa_count > 0:
        best_state = {k: (v / swa_count).to(dtype=torch.float32) for k, v in swa_state.items()}
    else:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    def _predict_tensor(X_eval: torch.Tensor) -> np.ndarray:
        preds: list[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, len(X_eval), batch_sz):
                ex = X_eval[s : s + batch_sz].to(device)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        eo = model(ex)
                else:
                    eo = model(ex)
                preds.append(torch.sigmoid(eo.float()).cpu().numpy())
        return np.vstack(preds) if preds else np.empty((0, 2), dtype=np.float32)

    vp = _predict_tensor(X_va)
    hp = _predict_tensor(X_ho)
    del model, opt, X_tr, X_va, X_ho
    if use_amp:
        torch.cuda.empty_cache()

    return {
        "val_frag": vp[:, 0],
        "val_instab": vp[:, 1],
        "ho_frag": hp[:, 0],
        "ho_instab": hp[:, 1],
    }
