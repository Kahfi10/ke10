"""CPU-only ComputeHub Job Batch runner for Phase 1 acquisition and integrity audit.

Designed for UNISMUH ComputeHub ('Daftar Job -> Submit Job') so downloads and
audits keep running even when the user's laptop is turned off, without consuming
daily GPU quota (0 CUDA / 0 VRAM imports).
"""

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
from pi_cmgt.data import (
    audit_all_datasets,
    audit_spider,
    download_openkbp,
    download_tcia_collection,
    download_zenodo_dataset,
    write_audit_reports,
)

DATASET_CHOICES = (
    "all",
    "spider",
    "spine_mets_ct_seg",
    "cc_tumor_heterogeneity",
    "tcga_cesc",
    "openkbp",
)
HEMAT_CC_MODALITIES = ["MR", "RTSTRUCT", "REG"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 1 dataset acquisition and integrity audit as a CPU-only "
            "ComputeHub batch job (0 min GPU quota)."
        )
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=["all"],
        choices=DATASET_CHOICES,
        help="Target dataset key(s) or 'all' (default: all).",
    )
    parser.add_argument(
        "--mode",
        choices=("dry-run", "hemat", "full"),
        default="hemat",
        help=(
            "Execution mode: 'dry-run' (manifests only), 'hemat' (filters "
            "CC-Tumor-Heterogeneity to MR/RTSTRUCT/REG, saving ~12.5 GB), or "
            "'full' (all modalities)."
        ),
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Root directory for dataset storage (defaults to /persist/pi_cmgt_data on ComputeHub).",
    )
    parser.add_argument(
        "--audit-dir",
        default=None,
        help="Directory to write audit reports (defaults to <data_root>/audit_reports).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to datasets.yaml configuration.",
    )
    parser.add_argument(
        "--max-series",
        type=int,
        default=None,
        help="Limit number of TCIA series per collection (useful for smoke tests).",
    )
    parser.add_argument(
        "--cleanup-spider-zips",
        action="store_true",
        help=(
            "Remove SPIDER images.zip/masks.zip after extraction ONLY if SPIDER "
            "audit passes with status 'present' and paired_count > 0."
        ),
    )
    return parser


def _cleanup_verified_spider_zips(spider_dir: Path) -> list[str]:
    audit_res = audit_spider(spider_dir)
    if audit_res.get("status") != "present" or int(audit_res.get("paired_count", 0)) <= 0:
        logging.warning(
            "Skipping SPIDER ZIP cleanup because audit did not pass cleanly: %s",
            audit_res,
        )
        return []

    removed: list[str] = []
    for archive_name in ("images.zip", "masks.zip"):
        archive_path = spider_dir / archive_name
        if archive_path.exists() and archive_path.is_file():
            archive_path.unlink()
            removed.append(archive_name)
    if removed:
        logging.info("Cleaned up verified SPIDER ZIP archives: %s", removed)
    return removed


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    config = load_dataset_config(args.config)
    data_root = default_computehub_data_root(args.data_root)
    audit_dir = Path(args.audit_dir) if args.audit_dir else (data_root / "audit_reports")
    datasets_cfg = config["datasets"]

    if "all" in args.dataset:
        targets = list(datasets_cfg.keys())
    else:
        targets = list(dict.fromkeys(args.dataset))

    is_dry_run = args.mode == "dry-run"
    summaries: dict[str, Any] = {}

    for key in targets:
        if key not in datasets_cfg:
            raise KeyError(f"Dataset '{key}' not configured in datasets.yaml")
        spec = datasets_cfg[key]
        out_dir = data_root / spec.get("raw_subdir", f"raw/{key}")
        source = spec["source"]
        logging.info("Phase 1 batch [%s] -> %s (mode=%s)", key, out_dir, args.mode)

        if source == "zenodo":
            summaries[key] = download_zenodo_dataset(
                record_id=str(spec["record_id"]),
                output_dir=out_dir,
                dry_run=is_dry_run,
                extract_zips=True,
            )
            if not is_dry_run and args.cleanup_spider_zips:
                summaries[key]["cleaned_zips"] = _cleanup_verified_spider_zips(out_dir)
        elif source == "tcia":
            modalities = None
            if args.mode == "hemat" and key == "cc_tumor_heterogeneity":
                modalities = HEMAT_CC_MODALITIES
            summaries[key] = download_tcia_collection(
                collection=str(spec["collection"]),
                output_dir=out_dir,
                dry_run=is_dry_run,
                modalities=modalities,
                max_series=args.max_series,
                extract_zips=True,
            )
        elif source == "github":
            summaries[key] = download_openkbp(
                output_dir=out_dir,
                repo_url=str(spec["repo_url"]),
                archive_url=str(spec["archive_url"]),
                dry_run=is_dry_run,
            )
        else:
            raise ValueError(f"Unsupported dataset source '{source}' for '{key}'")

    result_payload: dict[str, Any] = {
        "mode": args.mode,
        "data_root": str(data_root),
        "downloads": summaries,
    }

    if not is_dry_run:
        report = audit_all_datasets(data_root=data_root, config=config)
        json_path, md_path = write_audit_reports(report, audit_dir)
        result_payload["audit_json"] = str(json_path)
        result_payload["audit_markdown"] = str(md_path)
        print(md_path.read_text(encoding="utf-8"))

    print(json.dumps(result_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
