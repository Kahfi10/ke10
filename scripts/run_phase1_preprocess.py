"""CLI for Phase 1 Tugas 1.2-1.4: NIfTI standardization, N4, registration, and splits."""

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

from pi_cmgt.config import default_computehub_data_root, load_dataset_config
from pi_cmgt.preprocessing import run_phase1_preprocessing

DATASET_CHOICES = (
    "all",
    "spider",
    "spine_mets_ct_seg",
    "cc_tumor_heterogeneity",
    "tcga_cesc",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Standardize SPIDER and TCIA volumes to 1mm isotropic RAS NIfTI, "
            "apply N4 bias correction, register longitudinal MRI, and build "
            "patient-level splits (CPU-only, 0 min GPU quota)."
        )
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=["all"],
        choices=DATASET_CHOICES,
        help="Target dataset(s) or 'all' (default: all).",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Root directory containing raw/ (defaults to /persist/pi_cmgt_data on ComputeHub).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to datasets.yaml configuration.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of CPU worker processes (default: min(16, cpu_count - 2)).",
    )
    parser.add_argument(
        "--skip-n4",
        action="store_true",
        help="Skip N4ITK bias field correction on MRI volumes.",
    )
    parser.add_argument(
        "--skip-registration",
        action="store_true",
        help="Skip longitudinal deformable registration on CC-Tumor-Heterogeneity.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess volumes even if output .nii.gz already exists.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
    args = build_parser().parse_args(argv)
    config = load_dataset_config(args.config)
    data_root = default_computehub_data_root(args.data_root)
    targets = None if "all" in args.dataset else list(dict.fromkeys(args.dataset))

    summary = run_phase1_preprocessing(
        data_root=data_root,
        config=config,
        datasets=targets,
        workers=args.workers,
        apply_n4=not args.skip_n4,
        run_registration=not args.skip_registration,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
