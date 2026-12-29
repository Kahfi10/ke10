"""Unit tests for strict patient-level splitting and zero-leakage guarantees."""

from __future__ import annotations

import pandas as pd

from pi_cmgt.data.splitting import create_patient_level_splits, verify_zero_leakage


def _build_multi_series_manifest(n_patients: int = 30) -> pd.DataFrame:
    rows = []
    for idx in range(n_patients):
        pid = f"PAT_{idx:03d}"
        label = 1 if idx % 3 == 0 else 0
        # 3 series rows per patient to test patient-level grouping
        for s in range(3):
            rows.append(
                {
                    "patient_id": pid,
                    "series_uid": f"{pid}_S{s}",
                    "label_fragility": label,
                }
            )
    return pd.DataFrame(rows)


def test_patient_level_splits_zero_leakage_and_deterministic() -> None:
    df = _build_multi_series_manifest(30)

    split_df_1, splits_1 = create_patient_level_splits(
        df,
        patient_col="patient_id",
        stratify_col="label_fragility",
        holdout_ratio=0.2,
        n_folds=5,
        seed=42,
    )
    split_df_2, splits_2 = create_patient_level_splits(
        df,
        patient_col="patient_id",
        stratify_col="label_fragility",
        holdout_ratio=0.2,
        n_folds=5,
        seed=42,
    )

    verify_zero_leakage(splits_1)
    assert splits_1 == splits_2
    assert split_df_1.equals(split_df_2)

    # Ensure every patient appears exclusively in one split role
    patient_splits = split_df_1.groupby("patient_id")["split"].nunique()
    assert (patient_splits == 1).all()
    patient_folds = split_df_1.groupby("patient_id")["fold"].nunique()
    assert (patient_folds == 1).all()
    assert len(splits_1["holdout_patients"]) == 6


def test_patient_level_splits_without_stratify_column() -> None:
    df = _build_multi_series_manifest(20)
    split_df, splits = create_patient_level_splits(
        df,
        patient_col="patient_id",
        stratify_col=None,
        holdout_ratio=0.2,
        n_folds=5,
        seed=7,
    )
    verify_zero_leakage(splits)
    assert len(split_df) == len(df)
    assert len(splits["all_patients"]) == 20
