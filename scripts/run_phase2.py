"""CLI for Phase 2: TotalSegmentator sacrum/canal completion, 3D segmentation, and IBSI radiomics."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pi_cmgt.config import default_computehub_data_root, load_dataset_config
from pi_cmgt.radiomics import run_radiomics_extraction_and_selection
from pi_cmgt.segmentation import (
    repair_spine_mets_masks,
    require_cuda,
    run_totalsegmentator_completion,
    train_and_evaluate_segmentation,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 2 pipeline: (1) TotalSegmentator sacrum/canal completion, "
            "(2) 5-fold 3D SwinUNETR/SegResNet segmentation + Table 2 metrics, and "
            "(3) IBSI bone radiomics + leak-free in-fold feature selection."
        )
    )
    parser.add_argument(
        "--stage",
        choices=("all", "totalseg", "train_seg", "radiomics"),
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument("--data-root", default=None, help="Root data directory.")
    parser.add_argument("--config", default=None, help="Path to datasets.yaml.")
    parser.add_argument(
        "--arch",
        choices=("swinunetr", "segresnet"),
        default="swinunetr",
        help="3D segmentation backbone architecture (default: swinunetr).",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=None,
        help="Subset of CV folds to train (default: all 5 folds).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
        help="Max training epochs per fold for 3D segmentation (default: 40).",
    )
    parser.add_argument(
        "--repair-spine-mets",
        action="store_true",
        help="Re-align Spine-Mets-CT-SEG DICOM-SEG masks via true physical LPS->RAS coordinates before running stages.",
    )
    parser.add_argument(
        "--fast-totalseg",
        action="store_true",
        help="Use TotalSegmentator --fast (3mm) mode for quicker sacrum/canal completion.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of CPU workers for radiomics extraction (default: 4).",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow running GPU stages on CPU (not recommended for full dataset).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite cached Phase 2 outputs instead of resuming.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
    args = build_parser().parse_args(argv)
    cfg = load_dataset_config(args.config)
    data_root = default_computehub_data_root(args.data_root)

    needs_gpu = args.stage in ("all", "totalseg", "train_seg")
    device = "cpu"
    if needs_gpu:
        device = require_cuda(allow_cpu=args.allow_cpu)

    summary: dict[str, Any] = {
        "stage": args.stage,
        "data_root": str(data_root),
        "device": device,
    }

    if args.repair_spine_mets:
        summary["repair_spine_mets"] = repair_spine_mets_masks(data_root)

    if args.stage in ("all", "totalseg"):
        summary["totalsegmentator"] = run_totalsegmentator_completion(
            data_root=data_root,
            config=cfg,
            fast=args.fast_totalseg,
            device="gpu" if device == "cuda" else "cpu",
            overwrite=args.overwrite,
        )

    if args.stage in ("all", "train_seg"):
        summary["segmentation_training"] = train_and_evaluate_segmentation(
            data_root=data_root,
            arch=args.arch,
            folds=args.folds,
            max_epochs=args.epochs,
            allow_cpu=args.allow_cpu,
            overwrite=args.overwrite,
        )

    if args.stage in ("all", "radiomics"):
        summary["radiomics"] = run_radiomics_extraction_and_selection(
            data_root=data_root,
            workers=args.workers,
            overwrite=args.overwrite,
        )

    out_summary = data_root / "outputs" / "phase2" / "phase2_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
