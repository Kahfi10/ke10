"""External calibration and clinical RTDOSE validation on the OpenKBP (340-patient) cohort."""

from __future__ import annotations

import importlib.util
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize
from tqdm import tqdm

from .virtual_dose import evaluate_dose_from_distances

logger = logging.getLogger(__name__)

OPENKBP_SHAPE: tuple[int, int, int] = (128, 128, 128)
PTV_PRESCRIPTIONS_GY: tuple[tuple[str, float], ...] = (
    ("PTV70.csv", 70.0),
    ("PTV63.csv", 63.0),
    ("PTV56.csv", 56.0),
)


def _load_official_openkbp_loader(openkbp_dir: Path) -> Any | None:
    utils_path = openkbp_dir / "provided_code" / "utils.py"
    if not utils_path.exists():
        return None
    try:
        spec = importlib.util.spec_from_file_location("_openkbp_provided_utils", str(utils_path))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return getattr(mod, "load_file", None)
    except Exception:
        return None


def _read_voxel_dimensions(csv_path: Path) -> tuple[float, float, float]:
    """Read (dx, dy, dz) voxel spacing in mm from OpenKBP voxel_dimensions.csv."""
    if not csv_path.exists():
        return (2.5, 2.5, 2.5)
    vals: list[float] = []
    for raw_line in csv_path.read_text(encoding="utf-8").splitlines():
        for tok in raw_line.replace(",", " ").split():
            try:
                vals.append(float(tok))
            except ValueError:
                continue
    if len(vals) >= 4 and abs(vals[0]) < 1e-6:
        vals = vals[-3:]
    elif len(vals) > 3:
        vals = vals[-3:]
    if len(vals) == 3 and all(v > 0 for v in vals):
        return (float(vals[0]), float(vals[1]), float(vals[2]))
    return (2.5, 2.5, 2.5)


def load_openkbp_sparse_array(
    csv_path: Path,
    *,
    shape: tuple[int, int, int] = OPENKBP_SHAPE,
    is_mask: bool = False,
    official_loader: Any | None = None,
) -> np.ndarray:
    """Decode an OpenKBP sparse CSV file into a dense 3D float32/bool volume."""
    dtype = bool if is_mask else np.float32
    out = np.zeros(shape, dtype=dtype)
    if not csv_path.exists():
        return out

    if official_loader is not None:
        try:
            loaded = official_loader(csv_path)
            if isinstance(loaded, dict) and "indices" in loaded:
                idx = np.asarray(loaded["indices"], dtype=np.int64)
                idx = idx[(idx >= 0) & (idx < out.size)]
                if is_mask:
                    out.ravel()[idx] = True
                else:
                    vals = np.asarray(loaded.get("data", np.ones_like(idx)), dtype=np.float32)
                    out.ravel()[idx] = vals[: len(idx)]
                return out
        except Exception:
            pass

    df = pd.read_csv(csv_path, index_col=0)
    if df.empty and len(df.index) == 0:
        return out

    if "data" in df.columns:
        idx = pd.to_numeric(df.index, errors="coerce").to_numpy()
        vals = pd.to_numeric(df["data"], errors="coerce").to_numpy(dtype=np.float32)
    elif df.shape[1] == 0:
        idx = pd.to_numeric(df.index, errors="coerce").to_numpy()
        vals = np.ones(len(idx), dtype=np.float32)
    else:
        col0 = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(dtype=np.float64)
        idx_col = pd.to_numeric(df.index, errors="coerce").to_numpy()
        n_check = min(5, len(df))
        looks_sequential_row_id = (
            n_check > 1
            and np.all(np.isfinite(idx_col[:n_check]))
            and np.array_equal(idx_col[:n_check].astype(np.int64), np.arange(n_check))
            and float(np.nanmax(col0)) > float(len(df))
        )
        if is_mask and looks_sequential_row_id:
            idx = col0
            vals = np.ones(len(idx), dtype=np.float32)
        else:
            idx = idx_col
            vals = col0.astype(np.float32)

    valid = np.isfinite(idx)
    idx_int = idx[valid].astype(np.int64)
    in_bounds = (idx_int >= 0) & (idx_int < out.size)
    idx_int = idx_int[in_bounds]
    if is_mask:
        out.ravel()[idx_int] = True
    else:
        vals_clean = np.asarray(vals, dtype=np.float32)[valid][in_bounds]
        vals_clean = np.nan_to_num(vals_clean, nan=0.0)
        out.ravel()[idx_int] = vals_clean
    return out


def compute_3d_gamma_passing_rate(
    ref_dose: np.ndarray,
    eval_dose: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    spacing_mm: tuple[float, float, float] = (2.5, 2.5, 2.5),
    dose_pct: float = 3.0,
    dta_mm: float = 3.0,
    dose_threshold_pct: float = 10.0,
) -> float:
    """Compute vectorized global 3D Gamma passing rate (AAPM TG-218, default 3%/3mm)."""
    ref = np.asarray(ref_dose, dtype=np.float32)
    ev = np.asarray(eval_dose, dtype=np.float32)
    max_ref = float(np.max(ref[mask])) if mask is not None and np.any(mask) else float(np.max(ref))
    if max_ref <= 1e-6:
        return float("nan")

    roi = ref >= (float(dose_threshold_pct) / 100.0) * max_ref
    if mask is not None:
        roi = roi & np.asarray(mask, dtype=bool)
    if not np.any(roi):
        return float("nan")

    dose_crit = max((float(dose_pct) / 100.0) * max_ref, 1e-4)
    dta = max(float(dta_mm), 1e-4)
    dx, dy, dz = [max(float(s), 1e-3) for s in spacing_mm]

    # Tight ROI bbox keeps shift search fast while preserving neighborhood up to 2.2 * dta_mm
    max_search_mm = 2.2 * dta
    rx = int(np.ceil(max_search_mm / dx))
    ry = int(np.ceil(max_search_mm / dy))
    rz = int(np.ceil(max_search_mm / dz))

    x_idx = np.flatnonzero(roi.any(axis=(1, 2)))
    y_idx = np.flatnonzero(roi.any(axis=(0, 2)))
    z_idx = np.flatnonzero(roi.any(axis=(0, 1)))
    x0, x1 = max(0, int(x_idx[0]) - rx), min(ref.shape[0], int(x_idx[-1]) + rx + 1)
    y0, y1 = max(0, int(y_idx[0]) - ry), min(ref.shape[1], int(y_idx[-1]) + ry + 1)
    z0, z1 = max(0, int(z_idx[0]) - rz), min(ref.shape[2], int(z_idx[-1]) + rz + 1)

    sub_ref = ref[x0:x1, y0:y1, z0:z1]
    sub_ev = ev[x0:x1, y0:y1, z0:z1]
    sub_roi = roi[x0:x1, y0:y1, z0:z1]

    ref_vals = sub_ref[sub_roi]
    pts_x, pts_y, pts_z = np.nonzero(sub_roi)
    min_gamma2 = np.full(ref_vals.shape, np.inf, dtype=np.float32)

    sx, sy, sz = sub_ev.shape
    for ox in range(-rx, rx + 1):
        dist2_x = (ox * dx) ** 2
        if dist2_x > max_search_mm**2:
            continue
        for oy in range(-ry, ry + 1):
            dist2_xy = dist2_x + (oy * dy) ** 2
            if dist2_xy > max_search_mm**2:
                continue
            for oz in range(-rz, rz + 1):
                dist2 = dist2_xy + (oz * dz) ** 2
                if dist2 > max_search_mm**2:
                    continue
                nx = pts_x + ox
                ny = pts_y + oy
                nz = pts_z + oz
                valid = (nx >= 0) & (nx < sx) & (ny >= 0) & (ny < sy) & (nz >= 0) & (nz < sz)
                if not np.any(valid):
                    continue
                diff_d = sub_ev[nx[valid], ny[valid], nz[valid]] - ref_vals[valid]
                g2 = (dist2 / (dta * dta)) + np.square(diff_d / dose_crit)
                min_gamma2[valid] = np.minimum(min_gamma2[valid], g2)

    return float(np.mean(min_gamma2 <= 1.0))


def _dvh_summary(dose_arr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    vals = dose_arr[mask]
    if vals.size == 0:
        return {"d95": float("nan"), "dmean": float("nan"), "dmax": float("nan")}
    # Clinical DVH convention: D95 = 5th percentile (dose received by >= 95% of volume)
    d95 = float(np.percentile(vals, 5))
    return {
        "d95": d95,
        "dmean": float(np.mean(vals)),
        "dmax": float(np.max(vals)),
    }


def _discover_openkbp_patients(openkbp_dir: Path) -> list[dict[str, Any]]:
    provided_dir = openkbp_dir / "provided-data"
    if not provided_dir.exists():
        raise FileNotFoundError(f"OpenKBP provided-data directory not found: {provided_dir}")

    patients: list[dict[str, Any]] = []
    for split_name in ("train-pats", "validation-pats", "test-pats"):
        split_dir = provided_dir / split_name
        if not split_dir.exists():
            continue
        for pat_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            if not (pat_dir / "dose.csv").exists():
                continue
            has_ptv = any((pat_dir / ptv_name).exists() for ptv_name, _ in PTV_PRESCRIPTIONS_GY)
            if not has_ptv:
                continue
            patients.append(
                {
                    "patient_id": pat_dir.name,
                    "split": split_name,
                    "pat_dir": pat_dir,
                }
            )
    return patients


def _load_patient_tensors(
    pat_dir: Path,
    official_loader: Any | None = None,
) -> dict[str, Any]:
    spacing = _read_voxel_dimensions(pat_dir / "voxel_dimensions.csv")
    dose_true = load_openkbp_sparse_array(
        pat_dir / "dose.csv", is_mask=False, official_loader=official_loader
    )
    possible_mask = load_openkbp_sparse_array(
        pat_dir / "possible_dose_mask.csv", is_mask=True, official_loader=official_loader
    )
    if not np.any(possible_mask):
        possible_mask = dose_true > 0

    ptv_masks: list[tuple[np.ndarray, float]] = []
    union_ptv = np.zeros(OPENKBP_SHAPE, dtype=bool)
    for fname, presc_gy in PTV_PRESCRIPTIONS_GY:
        fpath = pat_dir / fname
        if fpath.exists():
            m = load_openkbp_sparse_array(fpath, is_mask=True, official_loader=official_loader)
            if np.any(m):
                ptv_masks.append((m, presc_gy))
                union_ptv |= m

    cord_path = pat_dir / "SpinalCord.csv"
    if not cord_path.exists():
        cord_path = pat_dir / "Brainstem.csv"
    cord_mask = (
        load_openkbp_sparse_array(cord_path, is_mask=True, official_loader=official_loader)
        if cord_path.exists()
        else np.zeros(OPENKBP_SHAPE, dtype=bool)
    )

    target_dists = [
        (distance_transform_edt(~m, sampling=spacing).astype(np.float32), presc)
        for m, presc in ptv_masks
    ]
    d_canal = (
        distance_transform_edt(~cord_mask, sampling=spacing).astype(np.float32)
        if np.any(cord_mask)
        else None
    )

    return {
        "spacing": spacing,
        "dose_true": dose_true,
        "possible_mask": possible_mask,
        "union_ptv": union_ptv,
        "cord_mask": cord_mask,
        "target_dists": target_dists,
        "d_canal": d_canal,
    }


def _evaluate_patient_metrics(
    tensors: dict[str, Any],
    *,
    mu_eff: float,
    alpha_spare: float,
    sigma_canal: float,
) -> dict[str, float]:
    dose_pred = evaluate_dose_from_distances(
        tensors["target_dists"],
        tensors["d_canal"],
        mu_eff=mu_eff,
        alpha_spare=alpha_spare,
        sigma_canal=sigma_canal,
    )
    mask = tensors["possible_mask"]
    dose_true = tensors["dose_true"]
    mae_gy = float(np.mean(np.abs(dose_pred[mask] - dose_true[mask]))) if np.any(mask) else float("nan")

    ptv_m = tensors["union_ptv"]
    ptv_pred = _dvh_summary(dose_pred, ptv_m)
    ptv_true = _dvh_summary(dose_true, ptv_m)

    cord_m = tensors["cord_mask"]
    cord_pred = _dvh_summary(dose_pred, cord_m)
    cord_true = _dvh_summary(dose_true, cord_m)

    gamma = compute_3d_gamma_passing_rate(
        dose_true,
        dose_pred,
        mask=mask,
        spacing_mm=tensors["spacing"],
        dose_pct=3.0,
        dta_mm=3.0,
        dose_threshold_pct=10.0,
    )

    return {
        "mae_gy": mae_gy,
        "ptv_d95_err_gy": abs(ptv_pred["d95"] - ptv_true["d95"])
        if np.isfinite(ptv_true["d95"])
        else float("nan"),
        "ptv_dmean_err_gy": abs(ptv_pred["dmean"] - ptv_true["dmean"])
        if np.isfinite(ptv_true["dmean"])
        else float("nan"),
        "ptv_dmax_err_gy": abs(ptv_pred["dmax"] - ptv_true["dmax"])
        if np.isfinite(ptv_true["dmax"])
        else float("nan"),
        "cord_dmean_err_gy": abs(cord_pred["dmean"] - cord_true["dmean"])
        if np.isfinite(cord_true["dmean"])
        else float("nan"),
        "cord_dmax_err_gy": abs(cord_pred["dmax"] - cord_true["dmax"])
        if np.isfinite(cord_true["dmax"])
        else float("nan"),
        "gamma_3pct_3mm": gamma,
    }


def calibrate_and_validate_openkbp(
    data_root: Path,
    *,
    config: dict[str, Any] | None = None,
    max_calib_patients: int = 80,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Calibrate (mu_eff, alpha_spare, sigma_canal) on OpenKBP train and validate externally for Table 3."""
    data_root = Path(data_root)
    openkbp_sub = (
        config.get("datasets", {}).get("openkbp", {}).get("raw_subdir", "raw/openkbp")
        if config
        else "raw/openkbp"
    )
    openkbp_dir = data_root / openkbp_sub

    out_dir = data_root / "outputs" / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)
    params_json = out_dir / "calibrated_dose_params.json"
    t3_csv = out_dir / "table3_openkbp_validation.csv"
    t3_md = out_dir / "table3_openkbp_validation.md"
    per_pat_csv = out_dir / "openkbp_patient_metrics.csv"

    if params_json.exists() and t3_csv.exists() and t3_md.exists() and not overwrite:
        logger.info("Resuming: OpenKBP Table 3 calibration already complete (%s)", params_json)
        return json.loads(params_json.read_text(encoding="utf-8"))

    official_loader = _load_official_openkbp_loader(openkbp_dir)
    all_pats = _discover_openkbp_patients(openkbp_dir)
    if not all_pats:
        raise FileNotFoundError(f"No OpenKBP patients with dose.csv + PTVs found under {openkbp_dir}")

    train_pats = [p for p in all_pats if p["split"] == "train-pats"]
    eval_pats = [p for p in all_pats if p["split"] in {"validation-pats", "test-pats"}]
    if not eval_pats:
        # Fallback deterministic 80/20 split when only train-pats contains ground-truth dose.csv
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(all_pats))
        n_cal = max(1, int(round(0.8 * len(all_pats))))
        train_pats = [all_pats[int(i)] for i in perm[:n_cal]]
        eval_pats = [all_pats[int(i)] for i in perm[n_cal:]]

    calib_subset = train_pats[: max(1, min(len(train_pats), int(max_calib_patients)))]

    # Pre-cache 1D masked arrays for blazing-fast parameter optimization
    cached_calib: list[dict[str, Any]] = []
    for p in tqdm(calib_subset, desc="Phase3 OpenKBP Calibration Prep", unit="pat"):
        ten = _load_patient_tensors(p["pat_dir"], official_loader=official_loader)
        m = ten["possible_mask"]
        if not np.any(m):
            continue
        cord_in_m = ten["cord_mask"][m]
        cached_calib.append(
            {
                "dists": [(d[m], float(presc)) for d, presc in ten["target_dists"]],
                "d_canal": ten["d_canal"][m] if ten["d_canal"] is not None else None,
                "dose_true": ten["dose_true"][m],
                "cord_bool": cord_in_m if np.any(cord_in_m) else None,
            }
        )

    if not cached_calib:
        raise ValueError("Calibration set produced 0 valid masked OpenKBP patients")

    def _eval_theta(mu_v: float, alpha_v: float, sig_v: float) -> float:
        losses: list[float] = []
        for item in cached_calib:
            pred = evaluate_dose_from_distances(
                item["dists"],
                item["d_canal"],
                mu_eff=mu_v,
                alpha_spare=alpha_v,
                sigma_canal=sig_v,
            )
            diff = np.abs(pred - item["dose_true"])
            loss_val = float(np.mean(diff))
            if item["cord_bool"] is not None:
                loss_val += 0.5 * float(np.mean(diff[item["cord_bool"]]))
            losses.append(loss_val)
        return float(np.mean(losses))

    # Coarse grid search over physical parameter space followed by bounded Nelder-Mead polish
    best_grid = (0.030, 0.35, 10.0)
    best_grid_loss = float("inf")
    for mu_c in (0.015, 0.030, 0.055, 0.090):
        for alpha_c in (0.20, 0.45, 0.70):
            for sig_c in (6.0, 12.0, 22.0):
                lv = _eval_theta(mu_c, alpha_c, sig_c)
                if lv < best_grid_loss:
                    best_grid_loss = lv
                    best_grid = (mu_c, alpha_c, sig_c)

    def _calib_loss(theta: np.ndarray) -> float:
        mu_v = float(np.clip(theta[0], 0.005, 0.25))
        alpha_v = float(np.clip(theta[1], 0.05, 0.90))
        sig_v = float(np.clip(theta[2], 2.0, 35.0))
        penalty = 0.0
        if theta[0] < 0.005 or theta[0] > 0.25:
            penalty += 50.0 * abs(float(theta[0]) - mu_v)
        if theta[1] < 0.05 or theta[1] > 0.90:
            penalty += 50.0 * abs(float(theta[1]) - alpha_v)
        if theta[2] < 2.0 or theta[2] > 35.0:
            penalty += 10.0 * abs(float(theta[2]) - sig_v)
        return _eval_theta(mu_v, alpha_v, sig_v) + penalty

    opt = minimize(
        _calib_loss,
        x0=np.array(best_grid, dtype=np.float64),
        method="Nelder-Mead",
        options={"maxiter": 120, "xatol": 1e-4, "fatol": 1e-4},
    )
    mu_opt = round(float(np.clip(opt.x[0], 0.005, 0.25)), 6)
    alpha_opt = round(float(np.clip(opt.x[1], 0.05, 0.90)), 6)
    sigma_opt = round(float(np.clip(opt.x[2], 2.0, 35.0)), 4)

    configs_eval = [
        ("Uncalibrated Baseline", 0.030, 0.30, 10.0),
        ("Calibrated Virtual Dose-Field", mu_opt, alpha_opt, sigma_opt),
    ]

    per_pat_rows: list[dict[str, Any]] = []
    for p in tqdm(eval_pats, desc="Phase3 OpenKBP Validation", unit="pat"):
        ten = _load_patient_tensors(p["pat_dir"], official_loader=official_loader)
        for cfg_name, mu_v, alpha_v, sig_v in configs_eval:
            m = _evaluate_patient_metrics(
                ten, mu_eff=mu_v, alpha_spare=alpha_v, sigma_canal=sig_v
            )
            per_pat_rows.append(
                {
                    "patient_id": p["patient_id"],
                    "openkbp_split": p["split"],
                    "method": cfg_name,
                    **m,
                }
            )

    per_pat_df = pd.DataFrame(per_pat_rows)
    per_pat_df.to_csv(per_pat_csv, index=False)

    table3_rows: list[dict[str, Any]] = []
    for cfg_name, mu_v, alpha_v, sig_v in configs_eval:
        sub = per_pat_df[per_pat_df["method"] == cfg_name]
        table3_rows.append(
            {
                "method": cfg_name,
                "n_eval": int(len(sub)),
                "mu_eff_per_mm": mu_v,
                "alpha_spare": alpha_v,
                "sigma_canal_mm": sig_v,
                "mae_gy_mean": round(float(sub["mae_gy"].mean(skipna=True)), 3),
                "mae_gy_std": round(float(sub["mae_gy"].std(skipna=True)), 3) if len(sub) > 1 else 0.0,
                "ptv_d95_err_mean": round(float(sub["ptv_d95_err_gy"].mean(skipna=True)), 3),
                "ptv_dmean_err_mean": round(float(sub["ptv_dmean_err_gy"].mean(skipna=True)), 3),
                "ptv_dmax_err_mean": round(float(sub["ptv_dmax_err_gy"].mean(skipna=True)), 3),
                "cord_dmean_err_mean": round(float(sub["cord_dmean_err_gy"].mean(skipna=True)), 3),
                "cord_dmax_err_mean": round(float(sub["cord_dmax_err_gy"].mean(skipna=True)), 3),
                "gamma_pass_pct_mean": round(float(sub["gamma_3pct_3mm"].mean(skipna=True) * 100.0), 2),
                "gamma_pass_pct_std": round(float(sub["gamma_3pct_3mm"].std(skipna=True) * 100.0), 2)
                if sub["gamma_3pct_3mm"].notna().sum() > 1
                else 0.0,
            }
        )

    table3_df = pd.DataFrame(table3_rows)
    table3_df.to_csv(t3_csv, index=False)

    md_lines = [
        "# Table 3: External Calibration & Validation on OpenKBP Clinical RTDOSE",
        "",
        "| Method | N | MAE (Gy) | PTV |dD95| (Gy) | PTV |dDmean| (Gy) | Cord |dDmax| (Gy) | 3D Gamma 3%/3mm (%) |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, row in table3_df.iterrows():
        md_lines.append(
            f"| {row['method']} | {int(row['n_eval'])} | "
            f"{row['mae_gy_mean']:.2f} ± {row['mae_gy_std']:.2f} | "
            f"{row['ptv_d95_err_mean']:.2f} | "
            f"{row['ptv_dmean_err_mean']:.2f} | "
            f"{row['cord_dmax_err_mean']:.2f} | "
            f"{row['gamma_pass_pct_mean']:.1f} ± {row['gamma_pass_pct_std']:.1f} |"
        )
    t3_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    result_payload = {
        "calibrated_params": {
            "mu_eff": mu_opt,
            "alpha_spare": alpha_opt,
            "sigma_canal": sigma_opt,
        },
        "n_calib_used": len(cached_calib),
        "n_eval_patients": len(eval_pats),
        "table3_csv": str(t3_csv),
        "table3_md": str(t3_md),
        "per_patient_csv": str(per_pat_csv),
        "table3_rows": table3_rows,
    }
    params_json.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    return result_payload
