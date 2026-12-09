"""CLI to audit downloaded PI-CMGT datasets and emit JSON + Markdown reports."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pi_cmgt.config import load_dataset_config, resolve_data_root
from pi_cmgt.data import audit_all_datasets, write_audit_reports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit downloaded PI-CMGT datasets and generate integrity reports."
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Root directory containing raw dataset folders.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to datasets.yaml configuration.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "outputs" / "audit"),
        help="Directory to write data_audit_report.json and data_audit_summary.md.",
    )
    parser.add_argument(
        "--inspect-headers",
        action="store_true",
        help="Inspect sample .mha image headers using SimpleITK when available.",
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

    report = audit_all_datasets(
        data_root=data_root,
        config=config,
        inspect_headers=args.inspect_headers,
    )
    json_path, md_path = write_audit_reports(report, Path(args.out_dir))

    print(md_path.read_text(encoding="utf-8"))
    logging.info("Audit JSON written to: %s", json_path)
    logging.info("Audit Markdown written to: %s", md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
