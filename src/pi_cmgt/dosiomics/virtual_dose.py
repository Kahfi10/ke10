"""Physics-informed 3D virtual dose-field generator and radiobiological EQD2 conversion."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.ndimage import distance_transform_edt


def compute_oar_sparing_kernel(
    d_canal_mm: np.ndarray | None,
    *,
    alpha_spare: float,
    sigma_canal: float,
) -> np.ndarray | float:
    """Compute Gaussian spinal-cord / OAR dose-sparing modulation Psi_OAR(x) in (0, 1]."""
    if d_canal_mm is None:
        return 1.0
    sigma = max(float(sigma_canal), 1e-3)
    alpha = float(np.clip(alpha_spare, 0.0, 0.99))
    d2 = np.square(np.asarray(d_canal_mm, dtype=np.float32))
    return (1.0 - alpha * np.exp(-d2 / (2.0 * sigma * sigma))).astype(np.float32, copy=False)


def evaluate_dose_from_distances(
    target_dists: Sequence[tuple[np.ndarray, float]],
    d_canal_mm: np.ndarray | None,
    *,
    mu_eff: float,
    alpha_spare: float,
    sigma_canal: float,
) -> np.ndarray:
    """Evaluate 3D physical dose envelope D_virt(x) from precomputed Euclidean distances."""
    if not target_dists:
        raise ValueError("At least one (d_target_mm, prescription_gy) entry is required")

    mu = max(float(mu_eff), 1e-5)
    base_dose: np.ndarray | None = None
    for d_target_mm, presc_gy in target_dists:
        d_arr = np.asarray(d_target_mm, dtype=np.float32)
        term = np.float32(presc_gy) * np.exp(-np.float32(mu) * d_arr)
        if base_dose is None:
            base_dose = term
        else:
            np.maximum(base_dose, term, out=base_dose)

    assert base_dose is not None
    psi_oar = compute_oar_sparing_kernel(
        d_canal_mm, alpha_spare=alpha_spare, sigma_canal=sigma_canal
    )
    return (base_dose * psi_oar).astype(np.float32, copy=False)


def compute_virtual_dose_field(
    target_masks: Sequence[tuple[np.ndarray, float]],
    canal_mask: np.ndarray | None = None,
    *,
    mu_eff: float = 0.035,
    alpha_spare: float = 0.45,
    sigma_canal: float = 10.0,
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Compute calibrated 3D virtual physical dose map (Gy) from masks and spacing."""
    target_dists: list[tuple[np.ndarray, float]] = []
    ref_shape: tuple[int, ...] | None = None
    for mask_arr, presc_gy in target_masks:
        m = np.asarray(mask_arr, dtype=bool)
        ref_shape = m.shape
        if not np.any(m):
            continue
        d_t = distance_transform_edt(~m, sampling=spacing_mm).astype(np.float32)
        target_dists.append((d_t, float(presc_gy)))

    if not target_dists:
        assert ref_shape is not None
        return np.zeros(ref_shape, dtype=np.float32)

    d_canal: np.ndarray | None = None
    if canal_mask is not None:
        c = np.asarray(canal_mask, dtype=bool)
        if np.any(c):
            d_canal = distance_transform_edt(~c, sampling=spacing_mm).astype(np.float32)

    return evaluate_dose_from_distances(
        target_dists,
        d_canal,
        mu_eff=mu_eff,
        alpha_spare=alpha_spare,
        sigma_canal=sigma_canal,
    )


def compute_eqd2_map(
    dose_gy: np.ndarray,
    *,
    n_fractions: int,
    alpha_beta: float = 3.0,
) -> np.ndarray:
    """Convert physical 3D dose (Gy) to Equivalent Dose in 2 Gy fractions (EQD2)."""
    if n_fractions <= 0:
        raise ValueError(f"n_fractions must be positive, got {n_fractions}")
    if alpha_beta <= 0:
        raise ValueError(f"alpha_beta must be positive, got {alpha_beta}")

    d = np.asarray(dose_gy, dtype=np.float32)
    d_fx = d / float(n_fractions)
    ab = float(alpha_beta)
    return (d * ((d_fx + ab) / (2.0 + ab))).astype(np.float32, copy=False)


def compute_dose_gradient_magnitude(
    dose_gy: np.ndarray,
    *,
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Compute 3D spatial dose gradient magnitude ||grad D|| in Gy/mm."""
    arr = np.asarray(dose_gy, dtype=np.float32)
    if min(arr.shape) < 2:
        return np.zeros_like(arr, dtype=np.float32)
    grads = np.gradient(arr, *[max(float(s), 1e-3) for s in spacing_mm])
    sq = np.zeros_like(arr, dtype=np.float32)
    for g in grads:
        sq += np.square(g.astype(np.float32, copy=False))
    return np.sqrt(sq)


def extract_dose_node_features(
    dose_vals: np.ndarray,
    eqd2_vals: np.ndarray,
    grad_vals: np.ndarray | None = None,
    *,
    prefix: str = "",
) -> dict[str, float]:
    """Summarize 3D virtual dosiomics & EQD2 statistics on a vertebra ROI."""
    d = np.asarray(dose_vals, dtype=np.float64)
    e = np.asarray(eqd2_vals, dtype=np.float64)
    if d.size == 0:
        return {}

    p05, p50, p95 = [float(v) for v in np.percentile(d, [5, 50, 95])]
    e05, e95 = [float(v) for v in np.percentile(e, [5, 95])]
    grad_mean = float(np.mean(grad_vals)) if grad_vals is not None and grad_vals.size > 0 else 0.0

    raw = {
        "dose_mean_gy": float(np.mean(d)),
        "dose_std_gy": float(np.std(d)),
        "dose_min_gy": float(np.min(d)),
        "dose_max_gy": float(np.max(d)),
        "dose_d95_gy": p05,
        "dose_median_gy": p50,
        "dose_d05_gy": p95,
        "dose_grad_mean_gy_mm": grad_mean,
        "eqd2_mean_gy": float(np.mean(e)),
        "eqd2_max_gy": float(np.max(e)),
        "eqd2_d95_gy": e05,
        "eqd2_d05_gy": e95,
    }
    if not prefix:
        return raw
    return {f"{prefix}{k}": v for k, v in raw.items()}


def build_anatomical_target_proxy(
    canon_mask: np.ndarray,
    *,
    dataset: str,
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Build deterministic anatomy-only CTV target proxy without reading clinical labels."""
    canon = np.asarray(canon_mask, dtype=np.int32)
    vert_or_sac = (canon == 1) | (canon == 3)
    if not np.any(vert_or_sac):
        return np.zeros(canon.shape, dtype=bool)

    dz = float(spacing_mm[2]) if len(spacing_mm) > 2 else 1.0
    z_indices = np.arange(canon.shape[2], dtype=np.float32) * dz

    if dataset in {"cc_tumor_heterogeneity", "tcga_cesc"}:
        # Pelvic cervical cancer EBRT targets pelvic/sacral level & lower lumbar junction
        sac = canon == 3
        anchor = sac if np.any(sac) else vert_or_sac
        anchor_z = np.flatnonzero(anchor.any(axis=(0, 1)))
        z_center = float(np.mean(anchor_z)) * dz
        z_band = np.abs(z_indices - z_center) <= 45.0
        target = anchor & z_band[None, None, :]
        return target if np.any(target) else anchor

    # Spine radiotherapy proxy: central ~80 mm vertebral body segment around FOV spine center
    vert = canon == 1
    bone = vert if np.any(vert) else vert_or_sac
    bone_z = np.flatnonzero(bone.any(axis=(0, 1)))
    z_center = float(np.median(bone_z)) * dz
    z_band = np.abs(z_indices - z_center) <= 40.0
    target = bone & z_band[None, None, :]
    return target if np.any(target) else bone
