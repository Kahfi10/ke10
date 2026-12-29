"""CLI for Phase 3: OpenKBP RTDOSE calibration (Table 3), Virtual Dosiomics (EQD2), and Spine Graphs."""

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
from pi_cmgt.dosiomics import calibrate_and_validate_openkbp, run_cohort_virtual_dosiomics
from pi_cmgt.graph import build_fold_spine_graphs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 3 pipeline: (1) OpenKBP RTDOSE calibration & Table 3 external validation, "
            "(2) 3D Virtual Dosiomics + EQD2 extraction across fractionation scenarios, and "
            "(3) leak-free Trabecular-to-Canal spatial graph construction."
        )
    )
    parser.add_argument(
        "--stage",
        choices=("all", "calibrate", "dosiomics", "graphs"),
        default="all",
        help="Phase 3 stage to run (default: all).",
    )
    parser.add_argument("--data-root", default=None, help="Root data directory.")
    parser.add_argument("--config", default=None, help="Path to datasets.yaml.")
    parser.add_argument(
        "--max-calib-patients",
        type=int,
        default=80,
        help="Max OpenKBP train patients used for parameter calibration (default: 80).",
    )
    parser.add_argument(
        "--baseline-fx",
        type=int,
        default=25,
        help="Baseline fractionation protocol used for default node dose block (default: 25).",
    )
    parser.add_argument(
        "--dose-per-fx",
        type=float,
        default=2.0,
        help="Nominal dose per fraction in Gy (default: 2.0 Gy/fx).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of CPU workers for cohort virtual dosiomics extraction (default: 8).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite cached Phase 3 outputs instead of resuming.",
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
    alpha_beta = float(cfg.get("preprocessing", {}).get("alpha_beta_bone_gy", 3.0))

    out_dir = data_root / "outputs" / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)
    params_path = out_dir / "calibrated_dose_params.json"

    summary: dict[str, Any] = {
        "stage": args.stage,
        "data_root": str(data_root),
        "alpha_beta_bone_gy": alpha_beta,
    }

    if args.stage in ("all", "calibrate"):
        summary["openkbp_calibration"] = calibrate_and_validate_openkbp(
            data_root=data_root,
            config=cfg,
            max_calib_patients=args.max_calib_patients,
            overwrite=args.overwrite,
        )

    if args.stage in ("all", "dosiomics"):
        if "openkbp_calibration" in summary:
            cal_params = summary["openkbp_calibration"]["calibrated_params"]
        elif params_path.exists():
            cal_params = json.loads(params_path.read_text(encoding="utf-8"))["calibrated_params"]
        else:
            raise FileNotFoundError(
                f"Calibrated parameters not found at {params_path}; run '--stage calibrate' first."
            )

        summary["virtual_dosiomics"] = run_cohort_virtual_dosiomics(
            data_root=data_root,
            calibrated_params=cal_params,
            alpha_beta=alpha_beta,
            dose_per_fx_gy=args.dose_per_fx,
            workers=args.workers,
            overwrite=args.overwrite,
        )

    if args.stage in ("all", "graphs"):
        summary["spine_graphs"] = build_fold_spine_graphs(
            data_root=data_root,
            baseline_fx=args.baseline_fx,
            overwrite=args.overwrite,
        )

    out_summary = out_dir / "phase3_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
