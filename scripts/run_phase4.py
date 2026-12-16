"""CLI for Phase 4: Train PI-CMGT + 6 SOTA/Ablation Baselines (Table 4), XAI, & Counterfactuals."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pi_cmgt.config import default_computehub_data_root
from pi_cmgt.models import run_phase4_benchmark_and_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 4 pipeline: 5-fold + Hold-out benchmark of Full PI-CMGT vs 6 SOTA/ablation "
            "models (Table 4 with DeLong/McNemar), XAI attention export, and 15->30 fx counterfactuals."
        )
    )
    parser.add_argument("--data-root", default=None, help="Root data directory.")
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=None,
        help="Subset of CV folds to run (default: all 5 folds).",
    )
    parser.add_argument(
        "--pi-epochs",
        type=int,
        default=20,
        help="Training epochs per fold for Proposed Full PI-CMGT (default: 20).",
    )
    parser.add_argument(
        "--vision-epochs",
        type=int,
        default=25,
        help="Training epochs per fold for 3D CNN / 3D Swin baselines (default: 25).",
    )
    parser.add_argument(
        "--repeated-splits",
        type=int,
        default=5,
        help="K splits for full-cohort Repeated Stratified CV (default: 5).",
    )
    parser.add_argument(
        "--repeated-repeats",
        type=int,
        default=5,
        help="Repeats for full-cohort Repeated Stratified CV (0 disables; default: 5).",
    )
    parser.add_argument(
        "--repeated-pi-epochs",
        type=int,
        default=16,
        help="Training epochs per Repeated CV fold for Proposed Full PI-CMGT (default: 16).",
    )
    parser.add_argument(
        "--repeated-vision-epochs",
        type=int,
        default=12,
        help="Training epochs per Repeated CV fold for 3D CNN/Swin baselines (default: 12).",
    )
    parser.add_argument(
        "--skip-3d-baselines",
        action="store_true",
        help="Skip volumetric 3D ResNet/Swin-Encoder baselines (fast graph-only debug).",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow running Phase 4 models on CPU.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite cached Phase 4 outputs instead of resuming.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
    args = build_parser().parse_args(argv)
    data_root = default_computehub_data_root(args.data_root)

    summary = run_phase4_benchmark_and_training(
        data_root=data_root,
        folds=args.folds,
        pi_epochs=args.pi_epochs,
        vision_epochs=args.vision_epochs,
        repeated_cv_splits=args.repeated_splits,
        repeated_cv_repeats=args.repeated_repeats,
        repeated_cv_pi_epochs=args.repeated_pi_epochs,
        repeated_cv_vision_epochs=args.repeated_vision_epochs,
        skip_3d_baselines=args.skip_3d_baselines,
        allow_cpu=args.allow_cpu,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
