"""CLI to download public datasets (SPIDER, TCIA collections, OpenKBP)."""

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

from pi_cmgt.config import load_dataset_config, resolve_data_root
from pi_cmgt.data import (
    download_openkbp,
    download_tcia_collection,
    download_zenodo_dataset,
)

DATASET_CHOICES = (
    "all",
    "spider",
    "spine_mets_ct_seg",
    "cc_tumor_heterogeneity",
    "tcga_cesc",
    "openkbp",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download PI-CMGT public datasets (Zenodo, TCIA NBIA, OpenKBP)."
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=["all"],
        choices=DATASET_CHOICES,
        help="Target dataset key(s) or 'all' (default: all).",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Root directory for dataset storage (overrides PI_CMGT_DATA_ROOT).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to datasets.yaml configuration.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch manifests/series metadata without downloading imaging files.",
    )
    parser.add_argument(
        "--max-series",
        type=int,
        default=None,
        help="Limit number of TCIA series per collection (useful for smoke tests).",
    )
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=None,
        help="Filter TCIA series by modality (e.g., CT MR SEG RTSTRUCT).",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Keep downloaded ZIP archives without extracting.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    config = load_dataset_config(args.config)
    data_root = resolve_data_root(args.data_root)
    datasets_cfg = config["datasets"]

    if "all" in args.dataset:
        targets = list(datasets_cfg.keys())
    else:
        targets = list(dict.fromkeys(args.dataset))

    extract_zips = not args.skip_extract
    summaries: dict[str, Any] = {}

    for key in targets:
        if key not in datasets_cfg:
            raise KeyError(f"Dataset '{key}' not configured in datasets.yaml")
        spec = datasets_cfg[key]
        out_dir = data_root / spec.get("raw_subdir", f"raw/{key}")
        source = spec["source"]
        logging.info("Processing '%s' (%s) -> %s", key, source, out_dir)

        if source == "zenodo":
            summaries[key] = download_zenodo_dataset(
                record_id=str(spec["record_id"]),
                output_dir=out_dir,
                dry_run=args.dry_run,
                extract_zips=extract_zips,
            )
        elif source == "tcia":
            summaries[key] = download_tcia_collection(
                collection=str(spec["collection"]),
                output_dir=out_dir,
                dry_run=args.dry_run,
                modalities=args.modalities,
                max_series=args.max_series,
                extract_zips=extract_zips,
            )
        elif source == "github":
            summaries[key] = download_openkbp(
                output_dir=out_dir,
                repo_url=str(spec["repo_url"]),
                archive_url=str(spec["archive_url"]),
                dry_run=args.dry_run,
            )
        else:
            raise ValueError(f"Unsupported dataset source '{source}' for '{key}'")

    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
