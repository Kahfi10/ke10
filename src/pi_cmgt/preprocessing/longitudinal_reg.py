"""Longitudinal MRI ordering and deformable registration (Tugas 1.4)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)
_SITK_REG_THREADS_SET = False


def _configure_sitk_threads(sitk: Any) -> None:
    global _SITK_REG_THREADS_SET
    if not _SITK_REG_THREADS_SET:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        _SITK_REG_THREADS_SET = True


def group_cc_longitudinal_studies(
    manifest_df: pd.DataFrame,
    patient_col: str = "patient_id",
    date_col: str = "study_date",
) -> pd.DataFrame:
    """Assign chronological timepoint indices (T0_baseline, T1_followup, ...) per patient."""
    if manifest_df.empty:
        return manifest_df.copy()

    work = manifest_df.copy()
    if date_col not in work.columns:
        work[date_col] = ""
    work[date_col] = work[date_col].fillna("").astype(str)
    work = work.sort_values([patient_col, date_col]).reset_index(drop=True)

    timepoint_labels: list[str] = []
    timepoint_indices: list[int] = []
    seen_dates_per_patient: dict[str, list[str]] = {}

    for _, row in work.iterrows():
        pid = str(row[patient_col])
        dt_val = str(row[date_col])
        dates = seen_dates_per_patient.setdefault(pid, [])
        if dt_val not in dates:
            dates.append(dt_val)
        tp_idx = dates.index(dt_val)
        timepoint_indices.append(tp_idx)
        timepoint_labels.append("T0_baseline" if tp_idx == 0 else f"T{tp_idx}_followup")

    work["timepoint_index"] = timepoint_indices
    work["timepoint_label"] = timepoint_labels
    return work


def register_deformable_pair(
    fixed_nii: Path,
    moving_nii: Path,
    out_warped_nii: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Register moving_nii to fixed_nii using ANTsPy SyN or fast multi-res SimpleITK BSpline."""
    fixed_nii = Path(fixed_nii)
    moving_nii = Path(moving_nii)
    out_warped_nii = Path(out_warped_nii)
    out_warped_nii.parent.mkdir(parents=True, exist_ok=True)

    if out_warped_nii.exists() and not overwrite:
        return {"status": "skipped", "warped_nii": str(out_warped_nii)}

    try:
        import ants  # type: ignore[import-not-found]

        fixed = ants.image_read(str(fixed_nii))
        moving = ants.image_read(str(moving_nii))
        reg = ants.registration(fixed=fixed, moving=moving, type_of_transform="SyN")
        ants.image_write(reg["warpedmovout"], str(out_warped_nii))
        return {
            "status": "registered",
            "backend": "antspy_SyN",
            "warped_nii": str(out_warped_nii),
            "fixed_nii": str(fixed_nii),
            "moving_nii": str(moving_nii),
        }
    except ImportError:
        pass

    try:
        import SimpleITK as sitk  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Either antspyx or SimpleITK is required for deformable longitudinal registration."
        ) from exc

    _configure_sitk_threads(sitk)

    fixed_img = sitk.ReadImage(str(fixed_nii), sitk.sitkFloat32)
    moving_img = sitk.ReadImage(str(moving_nii), sitk.sitkFloat32)

    if min(fixed_img.GetSize()) < 12 or min(moving_img.GetSize()) < 12:
        raise ValueError(
            f"Volume too small for 3D registration: fixed={fixed_img.GetSize()}, moving={moving_img.GetSize()}"
        )

    initial_tx = sitk.CenteredTransformInitializer(
        fixed_img,
        moving_img,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )

    # Multi-resolution rigid alignment with 1% random sampling (fast & stable)
    reg_method = sitk.ImageRegistrationMethod()
    reg_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg_method.SetMetricSamplingStrategy(reg_method.RANDOM)
    reg_method.SetMetricSamplingPercentage(0.01)
    reg_method.SetInterpolator(sitk.sitkLinear)
    reg_method.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2])
    reg_method.SetSmoothingSigmasPerLevel(smoothingSigmas=[2.0, 1.0])
    reg_method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg_method.SetOptimizerAsGradientDescent(
        learningRate=1.0, numberOfIterations=60, convergenceMinimumValue=1e-5
    )
    reg_method.SetOptimizerScalesFromPhysicalShift()
    reg_method.SetInitialTransform(initial_tx, inPlace=False)
    rigid_tx = reg_method.Execute(fixed_img, moving_img)

    # Multi-resolution B-spline deformable refinement with bounded evaluations
    mesh_size = [5, 5, 5]
    bspline_tx = sitk.BSplineTransformInitializer(fixed_img, mesh_size)
    reg_deform = sitk.ImageRegistrationMethod()
    reg_deform.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg_deform.SetMetricSamplingStrategy(reg_deform.RANDOM)
    reg_deform.SetMetricSamplingPercentage(0.01)
    reg_deform.SetInterpolator(sitk.sitkLinear)
    reg_deform.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2])
    reg_deform.SetSmoothingSigmasPerLevel(smoothingSigmas=[2.0, 1.0])
    reg_deform.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg_deform.SetMovingInitialTransform(rigid_tx)
    reg_deform.SetInitialTransform(bspline_tx, inPlace=False)
    reg_deform.SetOptimizerAsLBFGSB(
        gradientConvergenceTolerance=1e-4,
        numberOfIterations=20,
        maximumNumberOfCorrections=5,
        maximumNumberOfFunctionEvaluations=40,
    )
    final_tx = reg_deform.Execute(fixed_img, moving_img)

    composite = sitk.CompositeTransform([rigid_tx, final_tx])
    warped = sitk.Resample(
        moving_img,
        fixed_img,
        composite,
        sitk.sitkLinear,
        0.0,
        sitk.sitkFloat32,
    )
    sitk.WriteImage(warped, str(out_warped_nii), useCompression=True)
    return {
        "status": "registered",
        "backend": "sitk_BSpline",
        "warped_nii": str(out_warped_nii),
        "fixed_nii": str(fixed_nii),
        "moving_nii": str(moving_nii),
    }
