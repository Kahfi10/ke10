"""Physics-Informed Cross-Modality Graph-Transformer (PI-CMGT) architecture and physics losses."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    """Apply gradient reversal for domain adversarial alignment (L_DA)."""
    return _GradReverse.apply(x, lambd)


def _edge_softmax(logits: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Pure-PyTorch segment-wise softmax over incoming edges per destination node."""
    n_heads = logits.size(1)
    max_per_dst = torch.full(
        (num_nodes, n_heads), -1e9, device=logits.device, dtype=logits.dtype
    )
    idx_exp = dst.unsqueeze(-1).expand(-1, n_heads)
    max_per_dst.scatter_reduce_(0, idx_exp, logits, reduce="amax", include_self=True)
    exp_val = torch.exp(logits - max_per_dst[dst])
    sum_exp = torch.zeros((num_nodes, n_heads), device=logits.device, dtype=logits.dtype)
    sum_exp.index_add_(0, dst, exp_val)
    return exp_val / (sum_exp[dst] + 1e-9)


class EdgeAwareGATLayer(nn.Module):
    """Multi-head Edge-Aware Graph Attention layer injecting mechanical weights e_uv."""

    def __init__(
        self,
        d_model: int,
        edge_dim: int = 4,
        n_heads: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.qkv_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(1, n_heads, 2 * self.d_head))
        nn.init.xavier_uniform_(self.attn_vec)
        self.edge_bias = nn.Sequential(
            nn.Linear(edge_dim, n_heads),
            nn.GELU(),
            nn.Linear(n_heads, n_heads),
        )
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_nodes = x.size(0)
        h = self.qkv_proj(x).view(n_nodes, self.n_heads, self.d_head)

        src, dst = edge_index[0], edge_index[1]
        pair_cat = torch.cat([h[src], h[dst]], dim=-1)  # (E, H, 2*d_head)
        raw_logits = F.leaky_relu((pair_cat * self.attn_vec).sum(dim=-1), negative_slope=0.2)
        e_logits = raw_logits + self.edge_bias(edge_attr)

        # Sub-graph masking: disallow messages from/to invisible FOV nodes
        pair_vis = (node_mask[src] * node_mask[dst]).unsqueeze(-1)
        e_logits = e_logits.masked_fill(pair_vis < 0.5, -1e4)

        alpha = _edge_softmax(e_logits, dst, n_nodes)
        alpha_drop = self.drop(alpha)

        msg = h[src] * alpha_drop.unsqueeze(-1)  # (E, H, d_head)
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)
        out = self.out_proj(agg.reshape(n_nodes, self.d_model))
        return self.norm(x + self.drop(out)), alpha


def _pack_to_dense_batch(
    node_feats: torch.Tensor,
    node_mask: torch.Tensor,
    batch_idx: torch.Tensor,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ragged graph nodes into dense (B, N_max, D) tensor + valid boolean mask."""
    counts = torch.bincount(batch_idx, minlength=batch_size)
    n_max = int(counts.max().item()) if counts.numel() > 0 else 1
    d = node_feats.size(-1)
    dense_x = torch.zeros((batch_size, n_max, d), device=node_feats.device, dtype=node_feats.dtype)
    dense_valid = torch.zeros((batch_size, n_max), device=node_feats.device, dtype=torch.bool)

    for b in range(batch_size):
        sel = batch_idx == b
        nb = int(sel.sum().item())
        if nb > 0:
            dense_x[b, :nb] = node_feats[sel]
            dense_valid[b, :nb] = node_mask[sel] > 0.5
    return dense_x, dense_valid


def _unpack_from_dense_batch(
    dense_x: torch.Tensor,
    batch_idx: torch.Tensor,
    batch_size: int,
    total_nodes: int,
) -> torch.Tensor:
    out = torch.zeros(
        (total_nodes, dense_x.size(-1)), device=dense_x.device, dtype=dense_x.dtype
    )
    for b in range(batch_size):
        sel = batch_idx == b
        nb = int(sel.sum().item())
        if nb > 0:
            out[sel] = dense_x[b, :nb]
    return out


class PICMGTNet(nn.Module):
    """Physics-Informed Cross-Modality Graph-Transformer for bone fragility & instability."""

    def __init__(
        self,
        d_rad: int,
        d_dose: int,
        d_morph: int,
        *,
        d_clin: int = 3,
        d_swin: int = 256,
        d_model: int = 16,
        n_heads: int = 2,
        n_gat_layers: int = 1,
        dropout: float = 0.45,
        use_graph: bool = True,
        use_swin: bool = True,
        use_dose: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_clin = d_clin
        self.d_swin = d_swin
        self.use_graph = bool(use_graph)
        self.use_swin = bool(use_swin)
        self.use_dose = bool(use_dose)

        # Disentangled Cross-Modality Radiomics Stems (CT vs MRI -> Shared Latent Space)
        self.ct_rad_enc = nn.Sequential(
            nn.Linear(d_rad, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mr_rad_enc = nn.Sequential(
            nn.Linear(d_rad, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.dose_morph_enc = nn.Sequential(
            nn.Linear(d_dose + d_morph, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.stem_fuse = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Edge-Aware Graph Attention Network stack
        self.gat_layers = nn.ModuleList(
            [
                EdgeAwareGATLayer(d_model, edge_dim=4, n_heads=n_heads, dropout=dropout)
                for _ in range(n_gat_layers)
            ]
        )

        # Cross-Attention between Structural Graph Nodes & Physics Dosiomics Tokens
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.self_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.ffn_norm = nn.LayerNorm(d_model)

        # Node-level risk & attention pooling heads
        self.node_risk_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
        )
        self.attn_pool_gate = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

        # Multi-task patient prediction heads (residual combination of pooled + max node risk)
        self.patient_frag_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        self.patient_instab_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        # Physics-informed vulnerability-gated strictly monotonic EQD2 response head
        self.vuln_gate = nn.Sequential(
            nn.Linear(d_model, max(8, d_model // 2)),
            nn.GELU(),
            nn.Linear(max(8, d_model // 2), 2),
        )
        self.mono_slope_raw = nn.Parameter(torch.full((2,), -0.5))
        self.clin_anat_head = nn.Linear(d_clin + 2, 2)
        # Fixed clinical anchor (initialized from an in-fold logistic regression and
        # frozen); buffers hold the feature standardization so inference matches.
        self.register_buffer("clin_mean", torch.zeros(d_clin + 2), persistent=True)
        self.register_buffer("clin_scale", torch.ones(d_clin + 2), persistent=True)
        self.swin_head = nn.Sequential(
            nn.LayerNorm(d_swin),
            nn.Dropout(dropout),
            nn.Linear(d_swin, 16),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(16, 2),
        )
        # Residual gates start near zero so the clinical anchor dominates until
        # graph/Swin/dose branches prove useful on the training fold.
        self.res_gate_raw = nn.Parameter(torch.full((2,), -4.0))
        self.dose_gate_raw = nn.Parameter(torch.full((2,), -0.5))

        # Domain adversarial discriminator (CT vs MRI)
        self.domain_clf = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
        )

    def forward_batch(
        self,
        batch: dict[str, Any],
        *,
        dose_override: torch.Tensor | None = None,
        z_swin: torch.Tensor | None = None,
        grl_lambda: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        x_rad = batch["x_rad"]
        x_dose = dose_override if dose_override is not None else batch["x_dose"]
        x_morph = batch["x_morph"]
        is_ct_node = batch["is_ct_node"]  # (total_nodes, 1)
        node_mask = batch["node_mask"]
        edge_index = batch["edge_index"]
        edge_attr = batch["edge_attr"]
        batch_idx = batch["batch_idx"]
        batch_size = int(batch["batch_size"])
        total_nodes = x_rad.size(0)

        # Modality-conditioned encoding of bone radiomics + scale-invariant spatial dose-morphology.
        # Global prescription escalation acts strictly through the monotonic EQD2 interaction head below.
        lin_cols = min(8, x_dose.size(-1))
        node_mask_col = node_mask.unsqueeze(-1)
        x_dose_lin = x_dose[:, :lin_cols] * node_mask_col
        node_counts = torch.zeros((batch_size, 1), device=x_dose.device, dtype=x_dose.dtype)
        node_counts.index_add_(0, batch_idx, node_mask_col)
        pat_lin_sum = torch.zeros((batch_size, lin_cols), device=x_dose.device, dtype=x_dose.dtype)
        pat_lin_sum.index_add_(0, batch_idx, x_dose_lin)
        pat_lin_mean = pat_lin_sum / node_counts.clamp(min=1.0)
        rel_lin = (x_dose[:, :lin_cols] - pat_lin_mean[batch_idx]) * node_mask_col
        rel_sq = torch.zeros((batch_size, 1), device=x_dose.device, dtype=x_dose.dtype)
        rel_sq.index_add_(0, batch_idx, rel_lin.pow(2).sum(dim=-1, keepdim=True))
        pat_norm = torch.sqrt(rel_sq + 1e-12).clamp(min=1e-5)
        rel_lin_normed = rel_lin / pat_norm[batch_idx]
        if x_dose.size(-1) > lin_cols:
            pad_zeros = torch.zeros(
                (total_nodes, x_dose.size(-1) - lin_cols),
                device=x_dose.device,
                dtype=x_dose.dtype,
            )
            x_dose_spatial = torch.cat([rel_lin_normed, pad_zeros], dim=-1)
        else:
            x_dose_spatial = rel_lin_normed

        z_ct = self.ct_rad_enc(x_rad)
        z_mr = self.mr_rad_enc(x_rad)
        z_rad = is_ct_node * z_ct + (1.0 - is_ct_node) * z_mr
        z_dose = self.dose_morph_enc(torch.cat([x_dose_spatial, x_morph], dim=-1))

        h = self.stem_fuse(torch.cat([z_rad, z_dose], dim=-1))

        last_edge_alpha = torch.empty(0, device=x_rad.device)
        for gat in self.gat_layers:
            h, last_edge_alpha = gat(h, edge_index, edge_attr, node_mask)

        # Dense sequence view for Cross-Attention & Spine Self-Attention
        h_seq, valid_seq = _pack_to_dense_batch(h, node_mask, batch_idx, batch_size)
        d_seq, _ = _pack_to_dense_batch(z_dose, node_mask, batch_idx, batch_size)
        pad_mask = ~valid_seq

        ca_out, _ = self.cross_attn(h_seq, d_seq, d_seq, key_padding_mask=pad_mask)
        h_seq = self.cross_norm(h_seq + ca_out)

        sa_out, _ = self.self_attn(h_seq, h_seq, h_seq, key_padding_mask=pad_mask)
        h_seq = self.self_norm(h_seq + sa_out)
        h_seq = self.ffn_norm(h_seq + self.ffn(h_seq))

        h_nodes = _unpack_from_dense_batch(h_seq, batch_idx, batch_size, total_nodes)
        node_risk_logits = self.node_risk_head(h_nodes)  # (total_nodes, 2)

        # Sub-graph masked attention pooling per patient graph
        gate_logits = self.attn_pool_gate(h_nodes).squeeze(-1)
        gate_logits = gate_logits.masked_fill(node_mask < 0.5, -1e9)
        attn_weights = _edge_softmax(gate_logits.unsqueeze(-1), batch_idx, batch_size).squeeze(-1)

        z_patient = torch.zeros((batch_size, self.d_model), device=x_rad.device, dtype=h_nodes.dtype)
        z_patient.index_add_(0, batch_idx, h_nodes * attn_weights.unsqueeze(-1))

        # Combine pooled graph representation with attention-weighted node risk summary
        pooled_node_risk = torch.zeros((batch_size, 2), device=x_rad.device, dtype=h_nodes.dtype)
        pooled_node_risk.index_add_(0, batch_idx, node_risk_logits * attn_weights.unsqueeze(-1))

        # Strictly monotonic physics-informed EQD2 dose-response modulated by anatomy vulnerability
        eqd2_slice = x_dose[:, 8:12] if x_dose.size(-1) >= 12 else x_dose
        eqd2_node = eqd2_slice.mean(dim=-1) * node_mask
        eqd2_sum = torch.zeros((batch_size,), device=x_dose.device, dtype=x_dose.dtype)
        eqd2_sum.index_add_(0, batch_idx, eqd2_node)
        eqd2_pat = eqd2_sum / node_counts.squeeze(-1).clamp(min=1.0)
        mono_slopes = F.softplus(self.mono_slope_raw) + 0.05
        vuln_weights = torch.sigmoid(self.vuln_gate(z_patient))
        dose_response = mono_slopes.unsqueeze(0) * vuln_weights * eqd2_pat.unsqueeze(-1)

        anat_slice = x_morph[:, :2] if x_morph.size(-1) >= 2 else torch.zeros((total_nodes, 2), device=x_rad.device, dtype=h_nodes.dtype)
        anat_sum = torch.zeros((batch_size, 2), device=x_rad.device, dtype=h_nodes.dtype)
        anat_sum.index_add_(0, batch_idx, anat_slice * node_mask_col)
        anat_pat = anat_sum / node_counts.clamp(min=1.0)

        x_clin = batch.get("x_clin")
        has_clin = batch.get("has_clin_meta")
        if x_clin is not None and has_clin is not None:
            clin_in = torch.cat([x_clin, anat_pat], dim=-1)
            clin_in = (clin_in - self.clin_mean) / self.clin_scale.clamp(min=1e-6)
            clin_delta = self.clin_anat_head(clin_in) * has_clin.unsqueeze(-1)
        else:
            clin_delta = torch.zeros((batch_size, 2), device=x_rad.device, dtype=h_nodes.dtype)

        swin_src = z_swin if z_swin is not None else batch.get("z_swin")
        if self.use_swin and swin_src is not None:
            ct_g_mask = batch["is_ct_graph"].to(dtype=h_nodes.dtype).unsqueeze(-1)
            swin_delta = self.swin_head(swin_src) * ct_g_mask
        else:
            swin_delta = torch.zeros((batch_size, 2), device=x_rad.device, dtype=h_nodes.dtype)

        graph_frag = self.patient_frag_head(z_patient).squeeze(-1) + 0.35 * pooled_node_risk[:, 0]
        graph_instab = self.patient_instab_head(z_patient).squeeze(-1) + 0.35 * pooled_node_risk[:, 1]
        if not self.use_graph:
            graph_frag = torch.zeros_like(graph_frag)
            graph_instab = torch.zeros_like(graph_instab)
        if not self.use_dose:
            dose_response = torch.zeros_like(dose_response)

        res_gate = torch.sigmoid(self.res_gate_raw)
        dose_gate = torch.sigmoid(self.dose_gate_raw)
        frag_logit = (
            clin_delta[:, 0]
            + res_gate[0] * (swin_delta[:, 0] + 0.5 * graph_frag)
            + dose_gate[0] * dose_response[:, 0]
        )
        instab_logit = (
            clin_delta[:, 1]
            + res_gate[1] * (swin_delta[:, 1] + 0.5 * graph_instab)
            + dose_gate[1] * dose_response[:, 1]
        )

        domain_logits = self.domain_clf(grad_reverse(z_patient, lambd=grl_lambda))

        return {
            "frag_logit": frag_logit,
            "instab_logit": instab_logit,
            "node_risk_logits": node_risk_logits,
            "node_attention": attn_weights,
            "edge_attention": last_edge_alpha,
            "z_patient": z_patient,
            "domain_logits": domain_logits,
        }


def collate_spine_graphs(
    graphs: list[dict[str, Any]],
    *,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Collate variable-size patient spine graph dicts into a single vectorized PyTorch batch."""
    x_rad_list: list[torch.Tensor] = []
    x_dose_list: list[torch.Tensor] = []
    x_morph_list: list[torch.Tensor] = []
    is_ct_node_list: list[torch.Tensor] = []
    node_mask_list: list[torch.Tensor] = []
    edge_index_list: list[torch.Tensor] = []
    edge_attr_list: list[torch.Tensor] = []
    edge_weight_list: list[torch.Tensor] = []
    batch_idx_list: list[torch.Tensor] = []

    y_frag_list: list[torch.Tensor] = []
    y_instab_list: list[torch.Tensor] = []
    x_clin_list: list[torch.Tensor] = []
    has_clin_list: list[float] = []
    has_label_list: list[bool] = []
    is_ct_graph_list: list[int] = []

    scenario_buckets: dict[str, list[torch.Tensor]] = {"15": [], "20": [], "25": [], "30": []}

    offset = 0
    for b_idx, g in enumerate(graphs):
        n = int(g["x_rad"].size(0))
        x_rad_list.append(g["x_rad"])
        x_dose_list.append(g["x_dose"])
        x_morph_list.append(g["x_morph"])
        is_ct_node_list.append(torch.full((n, 1), float(g["is_ct"]), dtype=torch.float32))
        node_mask_list.append(g["node_visibility_mask"])
        edge_index_list.append(g["edge_index"] + offset)
        edge_attr_list.append(g["edge_attr"])
        edge_weight_list.append(g["edge_weight"])
        batch_idx_list.append(torch.full((n,), b_idx, dtype=torch.long))

        y_frag_list.append(g["y_frag"])
        y_instab_list.append(g["y_instab"])
        xc = g.get("x_clin")
        x_clin_list.append(
            xc.reshape(-1) if isinstance(xc, torch.Tensor) else torch.zeros(3, dtype=torch.float32)
        )
        has_clin_list.append(1.0 if bool(g.get("has_clin_meta", False)) else 0.0)
        has_label_list.append(bool(g["has_clinical_label"]))
        is_ct_graph_list.append(int(g["is_ct"]))

        scen = g.get("dose_scenarios", {})
        for k in scenario_buckets:
            if k in scen:
                scenario_buckets[k].append(scen[k])

        offset += n

    dose_scenarios_batched = {
        k: torch.cat(v, dim=0).to(device)
        for k, v in scenario_buckets.items()
        if len(v) == len(graphs)
    }

    return {
        "batch_size": len(graphs),
        "x_rad": torch.cat(x_rad_list, dim=0).to(device),
        "x_dose": torch.cat(x_dose_list, dim=0).to(device),
        "x_morph": torch.cat(x_morph_list, dim=0).to(device),
        "is_ct_node": torch.cat(is_ct_node_list, dim=0).to(device),
        "node_mask": torch.cat(node_mask_list, dim=0).to(device),
        "edge_index": torch.cat(edge_index_list, dim=1).to(device),
        "edge_attr": torch.cat(edge_attr_list, dim=0).to(device),
        "edge_weight": torch.cat(edge_weight_list, dim=0).to(device),
        "batch_idx": torch.cat(batch_idx_list, dim=0).to(device),
        "y_frag": torch.stack(y_frag_list).to(device),
        "y_instab": torch.stack(y_instab_list).to(device),
        "x_clin": torch.stack(x_clin_list).to(device),
        "has_clin_meta": torch.tensor(has_clin_list, dtype=torch.float32, device=device),
        "has_label": torch.tensor(has_label_list, dtype=torch.bool, device=device),
        "is_ct_graph": torch.tensor(is_ct_graph_list, dtype=torch.long, device=device),
        "dose_scenarios": dose_scenarios_batched,
    }


def compute_focal_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    pos_weight: float = 1.0,
    gamma: float = 0.0,
    label_smoothing: float = 0.08,
) -> torch.Tensor:
    """Compute smoothed class-balanced focal binary cross-entropy loss."""
    smooth_t = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    pw = torch.tensor([float(pos_weight)], device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, smooth_t, pos_weight=pw, reduction="none")
    if gamma <= 0:
        return bce.mean()
    probs = torch.sigmoid(logits)
    pt = targets * probs + (1.0 - targets) * (1.0 - probs)
    focal_factor = torch.pow(torch.clamp(1.0 - pt, min=1e-4, max=1.0), gamma)
    return (focal_factor * bce).mean()


def compute_mmd_loss(
    z_source: torch.Tensor,
    z_target: torch.Tensor,
    *,
    sigmas: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0),
) -> torch.Tensor:
    """Compute multi-kernel RBF Maximum Mean Discrepancy between CT and MRI patient latents."""
    if z_source.size(0) < 2 or z_target.size(0) < 2:
        return z_source.sum() * 0.0

    def _rbf(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d2 = torch.cdist(a, b, p=2.0).pow(2)
        k_val = torch.zeros_like(d2)
        for s in sigmas:
            k_val = k_val + torch.exp(-d2 / (2.0 * s * s))
        return k_val / float(len(sigmas))

    k_ss = _rbf(z_source, z_source).mean()
    k_tt = _rbf(z_target, z_target).mean()
    k_st = _rbf(z_source, z_target).mean()
    return torch.clamp(k_ss + k_tt - 2.0 * k_st, min=0.0)


def compute_axial_continuity_loss(
    node_risk_logits: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
) -> torch.Tensor:
    """L_axial: penalize abrupt risk jumps across mechanically connected adjacent vertebrae."""
    src, dst = edge_index[0], edge_index[1]
    non_self = src != dst
    if not torch.any(non_self):
        return node_risk_logits.sum() * 0.0
    probs = torch.sigmoid(node_risk_logits)
    diff2 = (probs[src[non_self]] - probs[dst[non_self]]).pow(2).sum(dim=-1)
    weights = edge_weight[non_self]
    return (weights * diff2).sum() / (weights.sum() + 1e-6)


def compute_monotonicity_loss(
    logits_low: torch.Tensor,
    logits_high: torch.Tensor,
    *,
    margin: float = 0.005,
) -> torch.Tensor:
    """L_mono: enforce radiobiological monotonicity hat_y(D_high) >= hat_y(D_low)."""
    p_low = torch.sigmoid(logits_low)
    p_high = torch.sigmoid(logits_high)
    violation = F.relu(p_low - p_high + float(margin))
    return violation.mean()
