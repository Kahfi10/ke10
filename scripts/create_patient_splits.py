"""CLI to generate leak-free patient-level hold-out and 5-fold CV splits."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pi_cmgt.data import create_patient_level_splits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create deterministic, leak-free patient-level splits from a manifest CSV."
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to input CSV manifest containing at least patient_id.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "outputs" / "splits"),
        help="Output directory for patient_splits.csv and patient_splits.json.",
    )
    parser.add_argument(
        "--patient-col",
        default="patient_id",
        help="Column name identifying unique patients (default: patient_id).",
    )
    parser.add_argument(
        "--stratify-col",
        default=None,
        help="Optional column name for stratified patient-level splitting.",
    )
    parser.add_argument(
        "--holdout-ratio",
        type=float,
        default=0.2,
        help="Fraction of unique patients reserved for locked hold-out test (default: 0.2).",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds for development patients (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splitting (default: 42).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    manifest_df = pd.read_csv(args.manifest)

    split_df, splits_dict = create_patient_level_splits(
        manifest_df=manifest_df,
        patient_col=args.patient_col,
        stratify_col=args.stratify_col,
        holdout_ratio=args.holdout_ratio,
        n_folds=args.n_folds,
        seed=args.seed,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "patient_splits.csv"
    json_path = out_dir / "patient_splits.json"

    split_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(splits_dict, indent=2), encoding="utf-8")

    logging.info(
        "Created patient-level splits: %d total patients, %d hold-out, %d folds",
        len(splits_dict["all_patients"]),
        len(splits_dict["holdout_patients"]),
        args.n_folds,
    )
    logging.info("Saved %s and %s", csv_path, json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
