"""Trabecular-to-Canal spatial graph construction with sub-graph masking and mechanical edge weights."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

DOMAIN_TO_ID: dict[str, int] = {
    "spine_mets_ct_seg": 0,
    "spider": 1,
    "cc_tumor_heterogeneity": 2,
    "tcga_cesc": 3,
}

DOSE_FEATURE_SUFFIXES: tuple[str, ...] = (
    "dose_mean_gy",
    "dose_std_gy",
    "dose_min_gy",
    "dose_max_gy",
    "dose_d95_gy",
    "dose_median_gy",
    "dose_d05_gy",
    "dose_grad_mean_gy_mm",
    "eqd2_mean_gy",
    "eqd2_max_gy",
    "eqd2_d95_gy",
    "eqd2_d05_gy",
)

MORPH_FEATURE_NAMES: tuple[str, ...] = (
    "anat_level_norm",
    "is_junctional",
    "d_canal_norm",
    "is_ct",
    "intra_spine_anomaly",
)

_SPINE_LEVEL_MAP: dict[str, int] = {
    **{f"C{i}": i - 1 for i in range(1, 8)},
    **{f"T{i}": 6 + i for i in range(1, 13)},
    **{f"L{i}": 18 + i for i in range(1, 6)},
    "S1": 24,
}
_JUNCTIONAL_LEVELS: frozenset[str] = frozenset({"C7", "T1", "T11", "T12", "L1", "L5", "S1"})


def _parse_anatomical_level(node_name: str, fallback_rel: float) -> tuple[float, float]:
    """Return canonical (level_norm in [0,1], is_junctional in {0,1}) immune to CT FOV."""
    upper = str(node_name).upper()
    if "SACR" in upper:
        return 1.0, 1.0
    m = re.search(r"\b(C[1-7]|T(?:1[0-2]|[1-9])|L[1-5]|S1)\b", upper)
    if m is not None:
        lvl = m.group(1)
        idx = _SPINE_LEVEL_MAP[lvl]
        return float(idx) / 24.0, (1.0 if lvl in _JUNCTIONAL_LEVELS else 0.0)
    return float(np.clip(fallback_rel, 0.0, 1.0)), 0.0


def _load_clinical_demographics(data_root: Path) -> dict[str, tuple[float, float, float]]:
    """Load raw patient Age, is_female, BMI from Spine-Mets-CT-SEG spreadsheet (unscaled)."""
    raw_dir = Path(data_root) / "raw" / "spine_mets_ct_seg"
    if not raw_dir.exists():
        return {}
    xl_files = sorted(raw_dir.rglob("*.xlsx"))
    if not xl_files:
        return {}
    try:
        xl = pd.ExcelFile(xl_files[0])
        sheet = "Spine-Mets-CT-SEG" if "Spine-Mets-CT-SEG" in xl.sheet_names else xl.sheet_names[0]
        df = xl.parse(sheet)
    except Exception:
        return {}

    cols_l = {str(c).strip().lower(): c for c in df.columns}
    pid_col = next((cols_l[k] for k in ("case", "patient_id", "case_id") if k in cols_l), None)
    if pid_col is None:
        return {}

    age_col = next((c for k, c in cols_l.items() if "age" in k), None)
    sex_col = next((c for k, c in cols_l.items() if k == "sex" or "gender" in k), None)
    bmi_col = next((c for k, c in cols_l.items() if "bmi" in k), None)

    out: dict[str, tuple[float, float, float]] = {}
    for _, row in df.iterrows():
        raw_id = row.get(pid_col)
        if pd.isna(raw_id):
            continue
        pid_str = str(raw_id).strip()
        if pid_str.endswith(".0"):
            pid_str = pid_str[:-2]
        pid = pid_str if pid_str.startswith("SPINE_METS_CT_SEG_") else f"SPINE_METS_CT_SEG_{pid_str}"

        age = float(pd.to_numeric(row.get(age_col), errors="coerce")) if age_col else float("nan")
        bmi = float(pd.to_numeric(row.get(bmi_col), errors="coerce")) if bmi_col else float("nan")
        is_fem = float("nan")
        if sex_col is not None and pd.notna(row.get(sex_col)):
            sx = str(row.get(sex_col)).strip().upper()
            if sx.startswith("F"):
                is_fem = 1.0
            elif sx.startswith("M"):
                is_fem = 0.0
        out[pid] = (age, is_fem, bmi)
    return out


def compute_mechanical_edge_weight(
    dz_abs_mm: float,
    d_canal_u_mm: float,
    d_canal_v_mm: float,
    *,
    w_axial: float = 0.6,
    w_canal: float = 0.4,
    tau_z_mm: float = 35.0,
    tau_canal_mm: float = 15.0,
) -> float:
    """Compute anatomical/biomechanical edge weight e_uv per Section 3.2 formulation."""
    d_pair = 0.5 * (float(d_canal_u_mm) + float(d_canal_v_mm))
    axial_term = float(w_axial) * float(np.exp(-abs(float(dz_abs_mm)) / max(float(tau_z_mm), 1e-6)))
    canal_term = float(w_canal) * float(np.exp(-max(d_pair, 0.0) / max(float(tau_canal_mm), 1e-6)))
    return float(axial_term + canal_term)


def build_patient_spine_graph(
    patient_df: pd.DataFrame,
    *,
    rad_cols: list[str],
    dose_scalers: StandardScaler | dict[str, StandardScaler],
    rad_scalers: dict[str, StandardScaler] | None = None,
    clin_vec: np.ndarray | None = None,
    has_clin_meta: bool = False,
    baseline_fx: int = 25,
    fractions: tuple[int, ...] = (15, 20, 25, 30),
    max_hop: int = 2,
) -> dict[str, Any]:
    """Build one patient's Trabecular-to-Canal graph tensor dict ordered craniocaudally."""
    import torch

    df = patient_df.drop_duplicates(subset=["node_name"], keep="first").copy()
    if "centroid_z_mm" in df.columns:
        df = df.sort_values(["centroid_z_mm", "node_name"], ascending=[True, True]).reset_index(
            drop=True
        )
    else:
        df = df.sort_values("node_name").reset_index(drop=True)

    n_nodes = int(len(df))
    if n_nodes == 0:
        raise ValueError("Cannot build graph from empty patient DataFrame")

    first = df.iloc[0]
    pid = str(first["patient_id"])
    ds = str(first["dataset"])
    mod = str(first.get("modality", "CT" if ds == "spine_mets_ct_seg" else "MR")).upper()
    is_ct = 1.0 if mod == "CT" else 0.0
    mod_key = "CT" if is_ct > 0.5 else "MR"
    domain_id = int(DOMAIN_TO_ID.get(ds, -1))

    # Modality-specific in-fold standardization eliminates CT-vs-MRI scale distortion
    raw_rad = np.nan_to_num(
        df[rad_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    if rad_scalers is not None and mod_key in rad_scalers:
        x_rad_np = np.clip(rad_scalers[mod_key].transform(raw_rad), -8.0, 8.0).astype(np.float32)
    else:
        x_rad_np = np.clip(raw_rad, -8.0, 8.0).astype(np.float32)

    active_dose_scaler = (
        dose_scalers[mod_key]
        if isinstance(dose_scalers, dict) and mod_key in dose_scalers
        else (dose_scalers["all"] if isinstance(dose_scalers, dict) else dose_scalers)
    )

    # Virtual Dosiomics standardized strictly via train-fold dose_scaler across all scenarios
    dose_scenarios: dict[str, Any] = {}
    eqd2_raw_list: list[np.ndarray] = []
    for n_fx in fractions:
        fx_cols = [f"fx{int(n_fx)}_{suf}" for suf in DOSE_FEATURE_SUFFIXES]
        raw_fx = np.nan_to_num(
            df[fx_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )
        scaled_fx = np.clip(active_dose_scaler.transform(raw_fx), -8.0, 8.0).astype(np.float32)
        dose_scenarios[str(int(n_fx))] = torch.from_numpy(scaled_fx)
        eqd2_mean_col = f"fx{int(n_fx)}_eqd2_mean_gy"
        eqd2_raw_list.append(
            np.nan_to_num(df[eqd2_mean_col].to_numpy(dtype=np.float32), nan=0.0)
        )

    x_dose_base = dose_scenarios[str(int(baseline_fx))]

    # Morphological & anatomical level encoding (Feature-Target Isolation: immune to partial CT FOV)
    z_coords = (
        np.nan_to_num(df["centroid_z_mm"].to_numpy(dtype=np.float32), nan=0.0)
        if "centroid_z_mm" in df.columns
        else np.arange(n_nodes, dtype=np.float32)
    )
    z_span = float(np.max(z_coords) - np.min(z_coords))
    if z_span > 1e-4:
        z_rel = (z_coords - np.min(z_coords)) / z_span
    else:
        z_rel = np.linspace(0.0, 1.0, n_nodes, dtype=np.float32)

    node_names_list = df["node_name"].astype(str).tolist()
    anat_levels = np.empty(n_nodes, dtype=np.float32)
    is_junc = np.empty(n_nodes, dtype=np.float32)
    for idx_n, nname in enumerate(node_names_list):
        lv, jc = _parse_anatomical_level(nname, float(z_rel[idx_n]))
        anat_levels[idx_n] = lv
        is_junc[idx_n] = jc

    d_canal_raw = (
        np.nan_to_num(df["d_canal_min_mm"].to_numpy(dtype=np.float32), nan=20.0)
        if "d_canal_min_mm" in df.columns
        else np.full(n_nodes, 20.0, dtype=np.float32)
    )
    d_canal_norm = np.clip(d_canal_raw / 20.0, 0.0, 5.0).astype(np.float32)
    is_ct_vec = np.full(n_nodes, is_ct, dtype=np.float32)

    # Self-calibrated within-patient trabecular anomaly index (detects focal lesion inside multi-level spine)
    if n_nodes > 1:
        pat_med = np.median(x_rad_np, axis=0, keepdims=True)
        intra_anom = np.sqrt(np.mean(np.square(x_rad_np - pat_med), axis=1)).astype(np.float32)
        intra_anom = np.clip(intra_anom, 0.0, 5.0)
    else:
        intra_anom = np.zeros(n_nodes, dtype=np.float32)

    x_morph_np = np.column_stack(
        [anat_levels, is_junc, d_canal_norm, is_ct_vec, intra_anom]
    ).astype(np.float32)

    x_rad = torch.from_numpy(x_rad_np)
    x_morph = torch.from_numpy(x_morph_np)
    x_full = torch.cat([x_rad, x_dose_base, x_morph], dim=1)

    # Construct bidirectional craniocaudal edges (1..max_hop neighbors + self-loops)
    src_list: list[int] = []
    dst_list: list[int] = []
    e_weights: list[float] = []
    e_attrs: list[list[float]] = []

    for u in range(n_nodes):
        for v in range(n_nodes):
            hop = abs(u - v)
            if hop > max_hop:
                continue
            dz = abs(float(z_coords[u]) - float(z_coords[v]))
            du = float(d_canal_raw[u])
            dv = float(d_canal_raw[v])
            w_uv = compute_mechanical_edge_weight(dz, du, dv)
            src_list.append(u)
            dst_list.append(v)
            e_weights.append(w_uv)
            e_attrs.append(
                [w_uv, min(dz / 50.0, 5.0), float(hop), min(0.5 * (du + dv) / 20.0, 5.0)]
            )

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_weight = torch.tensor(e_weights, dtype=torch.float32)
    edge_attr = torch.tensor(e_attrs, dtype=torch.float32)

    y_frag_raw = first.get("label_fragility", np.nan)
    y_instab_raw = first.get("label_instability", np.nan)
    has_label = bool(pd.notna(y_frag_raw) and pd.notna(y_instab_raw))
    y_frag = float(y_frag_raw) if has_label else -1.0
    y_instab = float(y_instab_raw) if has_label else -1.0

    x_clin_t = (
        torch.from_numpy(np.asarray(clin_vec, dtype=np.float32))
        if clin_vec is not None
        else torch.zeros(3, dtype=torch.float32)
    )

    return {
        "patient_id": pid,
        "dataset": ds,
        "domain_id": domain_id,
        "is_ct": int(is_ct),
        "has_clinical_label": has_label,
        "has_clin_meta": bool(has_clin_meta),
        "y_frag": torch.tensor(y_frag, dtype=torch.float32),
        "y_instab": torch.tensor(y_instab, dtype=torch.float32),
        "x": x_full,
        "x_rad": x_rad,
        "x_dose": x_dose_base,
        "x_morph": x_morph,
        "x_clin": x_clin_t,
        "dose_scenarios": dose_scenarios,
        "eqd2_mean_by_fx": torch.from_numpy(np.stack(eqd2_raw_list, axis=0)),  # (F, N)
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "edge_attr": edge_attr,
        "node_visibility_mask": torch.ones(n_nodes, dtype=torch.float32),
        "node_names": df["node_name"].astype(str).tolist(),
        "z_coords_mm": torch.from_numpy(z_coords.astype(np.float32)),
    }


def graph_dict_to_pyg_data(graph: dict[str, Any]) -> Any:
    """Convert a serialized Phase 3 graph dict into a torch_geometric.data.Data object."""
    from torch_geometric.data import Data  # type: ignore[import-not-found]

    return Data(
        x=graph["x"],
        x_rad=graph["x_rad"],
        x_dose=graph["x_dose"],
        x_morph=graph["x_morph"],
        edge_index=graph["edge_index"],
        edge_weight=graph["edge_weight"],
        edge_attr=graph["edge_attr"],
        node_visibility_mask=graph["node_visibility_mask"],
        y_frag=graph["y_frag"],
        y_instab=graph["y_instab"],
        domain_id=graph["domain_id"],
        has_clinical_label=graph["has_clinical_label"],
        patient_id=graph["patient_id"],
        dataset=graph["dataset"],
        is_ct=graph["is_ct"],
    )


def build_fold_spine_graphs(
    data_root: Path,
    *,
    folds: list[int] | None = None,
    baseline_fx: int = 25,
    fractions: tuple[int, ...] = (15, 20, 25, 30),
    overwrite: bool = False,
) -> dict[str, Any]:
    """Construct leak-free train/val/holdout patient graphs for all CV folds."""
    import torch

    data_root = Path(data_root)
    rad_dir = data_root / "outputs" / "phase2" / "radiomics"
    dos_csv = data_root / "outputs" / "phase3" / "virtual_dosiomics_per_vertebra.csv"
    splits_json = data_root / "preprocessed" / "splits" / "patient_splits.json"

    if not rad_dir.exists():
        raise FileNotFoundError(f"Phase 2 radiomics directory not found: {rad_dir}")
    if not dos_csv.exists():
        raise FileNotFoundError(f"Phase 3 virtual dosiomics CSV not found: {dos_csv}")
    if not splits_json.exists():
        raise FileNotFoundError(f"Patient splits JSON not found: {splits_json}")

    out_dir = data_root / "outputs" / "phase3" / "graphs"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_json = out_dir / "graph_construction_summary.json"
    if summary_json.exists() and not overwrite:
        logger.info("Using cached Phase 3 graph bundles (%s)", summary_json)
        return json.loads(summary_json.read_text(encoding="utf-8"))

    dos_df = pd.read_csv(dos_csv).drop_duplicates(subset=["patient_id", "node_name"], keep="first")
    clin_demo = _load_clinical_demographics(data_root)
    splits_data = json.loads(splits_json.read_text(encoding="utf-8"))
    target_folds = (
        folds if folds is not None else sorted(int(k) for k in splits_data["folds"].keys())
    )

    fold_stats: dict[str, Any] = {}
    base_dose_cols = [f"fx{int(baseline_fx)}_{suf}" for suf in DOSE_FEATURE_SUFFIXES]

    for fold_id in target_folds:
        sel_json = rad_dir / f"selected_features_fold_{fold_id}.json"
        tr_csv = rad_dir / f"radiomics_fold_{fold_id}_train.csv"
        va_csv = rad_dir / f"radiomics_fold_{fold_id}_val.csv"
        ho_csv = rad_dir / f"radiomics_fold_{fold_id}_holdout.csv"

        if not (sel_json.exists() and tr_csv.exists() and va_csv.exists()):
            logger.warning("Skipping fold %d: missing Phase 2 radiomics split files", fold_id)
            continue

        raw_sel = list(json.loads(sel_json.read_text(encoding="utf-8"))["selected_features"])
        # Remove scan-FOV shape features & noisy high-order GLRLM/GLSZM, retaining core attenuation/texture
        non_shape = [c for c in raw_sel if "shape_" not in c] or raw_sel
        core_suffixes = (
            "firstorder_Mean",
            "firstorder_10Percentile",
            "firstorder_90Percentile",
            "firstorder_Entropy",
            "firstorder_InterquartileRange",
            "glcm_Contrast",
            "glcm_Homogeneity",
            "ngtdm_Busyness",
            "ngtdm_Contrast",
        )
        core_cols = [c for c in non_shape if any(c.endswith(suf) for suf in core_suffixes)]
        rad_cols = core_cols if len(core_cols) >= 3 else non_shape
        tr_df = pd.read_csv(tr_csv).merge(
            dos_df, on=["patient_id", "node_name"], how="left", suffixes=("", "_dos")
        )
        va_df = pd.read_csv(va_csv).merge(
            dos_df, on=["patient_id", "node_name"], how="left", suffixes=("", "_dos")
        )
        ho_df = (
            pd.read_csv(ho_csv).merge(
                dos_df, on=["patient_id", "node_name"], how="left", suffixes=("", "_dos")
            )
            if ho_csv.exists()
            else pd.DataFrame()
        )

        # Ensure all dosiomics scenario columns exist cleanly
        all_fx_cols = [f"fx{int(f)}_{suf}" for f in fractions for suf in DOSE_FEATURE_SUFFIXES]
        for frame in (tr_df, va_df, ho_df):
            if frame.empty:
                continue
            for col in all_fx_cols:
                if col not in frame.columns:
                    frame[col] = 0.0

        # Strict in-fold per-modality scaler fit on train_patients ONLY
        tr_unique = tr_df.drop_duplicates(subset=["patient_id", "node_name"], keep="first").copy()
        is_ct_tr = tr_unique["dataset"].astype(str) == "spine_mets_ct_seg"

        def _fit_mod_scalers(cols: list[str]) -> dict[str, StandardScaler]:
            all_arr = np.nan_to_num(tr_unique[cols].to_numpy(dtype=np.float64), nan=0.0)
            s_all = StandardScaler().fit(all_arr)
            res_map: dict[str, StandardScaler] = {"all": s_all}
            for key, mask_s in (("CT", is_ct_tr), ("MR", ~is_ct_tr)):
                sub_arr = all_arr[mask_s.to_numpy()]
                res_map[key] = StandardScaler().fit(sub_arr) if len(sub_arr) >= 2 else s_all
            return res_map

        rad_scalers = _fit_mod_scalers(rad_cols)
        dose_scalers = _fit_mod_scalers(base_dose_cols)

        # Fit clinical covariate imputation + scaler strictly inside labeled CT training fold
        tr_ct_pids = sorted(
            {
                str(pid)
                for pid in tr_unique.loc[is_ct_tr, "patient_id"].astype(str).tolist()
                if str(pid) in clin_demo
            }
        )
        has_clin_meta = len(tr_ct_pids) >= 2
        if has_clin_meta:
            tr_c_raw = np.array([clin_demo[pid] for pid in tr_ct_pids], dtype=np.float64)
            clin_medians = np.nanmedian(tr_c_raw, axis=0)
            clin_medians = np.where(np.isfinite(clin_medians), clin_medians, 0.0)
            for col_j in range(3):
                bad = ~np.isfinite(tr_c_raw[:, col_j])
                tr_c_raw[bad, col_j] = clin_medians[col_j]
            clin_scaler: StandardScaler | None = StandardScaler().fit(tr_c_raw)
        else:
            clin_medians = np.zeros(3, dtype=np.float64)
            clin_scaler = None

        def _transform_clin(pid_str: str) -> tuple[np.ndarray, bool]:
            if not has_clin_meta or clin_scaler is None or pid_str not in clin_demo:
                return np.zeros(3, dtype=np.float32), False
            arr = np.array(clin_demo[pid_str], dtype=np.float64).reshape(1, 3)
            for col_j in range(3):
                if not np.isfinite(arr[0, col_j]):
                    arr[0, col_j] = clin_medians[col_j]
            scaled = np.clip(clin_scaler.transform(arr)[0], -5.0, 5.0).astype(np.float32)
            return scaled, True

        def _convert_split(frame: pd.DataFrame) -> list[dict[str, Any]]:
            if frame.empty:
                return []
            graphs: list[dict[str, Any]] = []
            for pid_val, pat_grp in frame.groupby("patient_id", sort=True):
                c_vec, c_ok = _transform_clin(str(pid_val))
                graphs.append(
                    build_patient_spine_graph(
                        pat_grp,
                        rad_cols=rad_cols,
                        dose_scalers=dose_scalers,
                        rad_scalers=rad_scalers,
                        clin_vec=c_vec,
                        has_clin_meta=c_ok,
                        baseline_fx=baseline_fx,
                        fractions=fractions,
                    )
                )
            return graphs

        tr_graphs = _convert_split(tr_df)
        va_graphs = _convert_split(va_df)
        ho_graphs = _convert_split(ho_df)

        bundle = {
            "fold_id": fold_id,
            "train": tr_graphs,
            "val": va_graphs,
            "holdout": ho_graphs,
            "feature_dims": {
                "rad": len(rad_cols),
                "dose": len(base_dose_cols),
                "morph": len(MORPH_FEATURE_NAMES),
                "total": len(rad_cols) + len(base_dose_cols) + len(MORPH_FEATURE_NAMES),
            },
            "rad_cols": rad_cols,
            "dose_cols": base_dose_cols,
            "morph_cols": list(MORPH_FEATURE_NAMES),
            "fractions": list(fractions),
            "baseline_fx": int(baseline_fx),
        }
        fold_pt = out_dir / f"fold_{fold_id}_graphs.pt"
        torch.save(bundle, fold_pt)

        fold_stats[str(fold_id)] = {
            "graph_pt": str(fold_pt),
            "train_graphs": len(tr_graphs),
            "val_graphs": len(va_graphs),
            "holdout_graphs": len(ho_graphs),
            "labeled_train": sum(1 for g in tr_graphs if g["has_clinical_label"]),
            "labeled_val": sum(1 for g in va_graphs if g["has_clinical_label"]),
            "labeled_holdout": sum(1 for g in ho_graphs if g["has_clinical_label"]),
            "mean_nodes_per_graph": round(
                float(np.mean([g["x"].shape[0] for g in tr_graphs + va_graphs + ho_graphs])), 2
            ),
            "feature_dim_total": bundle["feature_dims"]["total"],
        }

    summary = {
        "graphs_dir": str(out_dir),
        "baseline_fx": int(baseline_fx),
        "fractions": list(fractions),
        "folds": fold_stats,
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
