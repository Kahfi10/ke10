"""Strict patient-level hold-out and K-fold cross-validation splitting."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

logger = logging.getLogger(__name__)


def verify_zero_leakage(splits_dict: dict[str, Any]) -> None:
    """Assert zero patient overlap across train/val/holdout in every fold and full coverage."""
    holdout = set(splits_dict["holdout_patients"])
    folds = splits_dict["folds"]
    all_assigned = set(holdout)

    for fold_id, fold_data in folds.items():
        train_set = set(fold_data["train_patients"])
        val_set = set(fold_data["val_patients"])
        if train_set & val_set:
            raise AssertionError(f"Patient leakage between train and val in fold {fold_id}")
        if train_set & holdout:
            raise AssertionError(f"Patient leakage between train and holdout in fold {fold_id}")
        if val_set & holdout:
            raise AssertionError(f"Patient leakage between val and holdout in fold {fold_id}")
        all_assigned.update(train_set)
        all_assigned.update(val_set)

    expected = set(splits_dict["all_patients"])
    if all_assigned != expected:
        raise AssertionError("Split assignments do not cover 100% of unique patients")


def create_patient_level_splits(
    manifest_df: pd.DataFrame,
    patient_col: str = "patient_id",
    stratify_col: str | None = None,
    holdout_ratio: float = 0.2,
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create deterministic patient-level hold-out and K-fold splits with zero leakage."""
    if manifest_df.empty:
        raise ValueError("Input manifest DataFrame is empty")
    if patient_col not in manifest_df.columns:
        raise KeyError(f"Patient column '{patient_col}' not found in manifest")
    if not (0.0 < holdout_ratio < 1.0):
        raise ValueError(f"holdout_ratio must be in (0, 1), got {holdout_ratio}")
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    work_df = manifest_df.copy()
    work_df[patient_col] = work_df[patient_col].astype(str)

    if stratify_col and stratify_col in work_df.columns:
        patient_df = (
            work_df.groupby(patient_col, sort=True)[stratify_col]
            .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
            .reset_index()
        )
    else:
        if stratify_col:
            logger.warning(
                "Stratify column '%s' not found; proceeding without stratification",
                stratify_col,
            )
        patient_df = pd.DataFrame(
            {patient_col: sorted(work_df[patient_col].unique().tolist())}
        )
        stratify_col = None

    patients = patient_df[patient_col].tolist()
    if len(patients) < n_folds + 1:
        raise ValueError(
            f"Need at least {n_folds + 1} unique patients for hold-out + {n_folds}-fold CV; got {len(patients)}"
        )

    strat_labels = patient_df[stratify_col].tolist() if stratify_col else None
    can_stratify_holdout = False
    if strat_labels is not None:
        counts = pd.Series(strat_labels).value_counts()
        n_classes = len(counts)
        est_holdout = int(round(len(patients) * holdout_ratio))
        est_dev = len(patients) - est_holdout
        if (
            n_classes > 1
            and int(counts.min()) >= 2
            and est_holdout >= n_classes
            and est_dev >= n_classes
        ):
            can_stratify_holdout = True
        else:
            logger.warning(
                "Insufficient per-class or holdout samples for stratified hold-out; falling back to random split"
            )

    dev_df, holdout_df = train_test_split(
        patient_df,
        test_size=holdout_ratio,
        random_state=seed,
        stratify=strat_labels if can_stratify_holdout else None,
    )
    dev_df = dev_df.sort_values(patient_col).reset_index(drop=True)
    holdout_patients = sorted(holdout_df[patient_col].tolist())

    dev_patients = dev_df[patient_col].tolist()
    if len(dev_patients) < n_folds:
        raise ValueError(
            f"Not enough development patients ({len(dev_patients)}) for {n_folds}-fold CV"
        )

    can_stratify_cv = False
    if stratify_col:
        dev_counts = dev_df[stratify_col].value_counts()
        if len(dev_counts) > 1 and int(dev_counts.min()) >= n_folds:
            can_stratify_cv = True
        else:
            logger.warning(
                "Insufficient per-class dev samples for %d-fold StratifiedKFold; falling back to KFold",
                n_folds,
            )

    if can_stratify_cv:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(dev_df[patient_col], dev_df[stratify_col])
    else:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(dev_df[patient_col])

    folds_dict: dict[str, dict[str, list[str]]] = {}
    val_fold_map: dict[str, int] = {pid: -1 for pid in holdout_patients}

    for fold_idx, (train_idx, val_idx) in enumerate(split_iter):
        train_pids = sorted(dev_df.iloc[train_idx][patient_col].tolist())
        val_pids = sorted(dev_df.iloc[val_idx][patient_col].tolist())
        folds_dict[str(fold_idx)] = {
            "train_patients": train_pids,
            "val_patients": val_pids,
        }
        for pid in val_pids:
            val_fold_map[pid] = fold_idx

    splits_dict: dict[str, Any] = {
        "seed": seed,
        "holdout_ratio": holdout_ratio,
        "n_folds": n_folds,
        "patient_col": patient_col,
        "stratify_col": stratify_col,
        "all_patients": sorted(patients),
        "holdout_patients": holdout_patients,
        "folds": folds_dict,
    }
    verify_zero_leakage(splits_dict)

    holdout_set = set(holdout_patients)
    work_df["split"] = work_df[patient_col].map(
        lambda pid: "holdout_test" if pid in holdout_set else "development"
    )
    work_df["fold"] = work_df[patient_col].map(lambda pid: val_fold_map[pid])
    return work_df, splits_dict
