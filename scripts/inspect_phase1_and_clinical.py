"""CLI to fetch Spine-Mets-CT-SEG clinical Excel, inspect preprocessed NIfTIs, and refresh splits."""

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
from pi_cmgt.preprocessing import inspect_and_clean_preprocessed_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch Spine-Mets-CT-SEG_Clinical.xlsx, inspect preprocessed NIfTI "
            "volumes, filter localizer/scout outliers, and update patient splits."
        )
    )
    parser.add_argument("--data-root", default=None, help="Root data directory.")
    parser.add_argument("--config", default=None, help="Path to datasets.yaml.")
    parser.add_argument(
        "--min-slices",
        type=int,
        default=12,
        help="Minimum voxel extent along shortest axis to keep a 3D volume (default: 12).",
    )
    parser.add_argument(
        "--min-bytes",
        type=int,
        default=262144,
        help="Minimum .nii.gz file size in bytes (default: 262144).",
    )
    parser.add_argument(
        "--no-fetch-clinical",
        action="store_true",
        help="Skip downloading clinical spreadsheet even if missing locally.",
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

    report = inspect_and_clean_preprocessed_manifest(
        data_root=data_root,
        config=cfg,
        min_slices=args.min_slices,
        min_bytes=args.min_bytes,
        fetch_clinical=not args.no_fetch_clinical,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
