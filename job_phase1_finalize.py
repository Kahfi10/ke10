"""Zero-argument ComputeHub entrypoint to finalize Phase 1 from preprocessed NIfTIs.

Scans already-converted NIfTIs in /persist/pi_cmgt_data/preprocessed/ (after raw
cleanup), finishes any remaining SEG/RTSTRUCT masks and longitudinal MRI
registration, downloads Spine-Mets-CT-SEG_Clinical.xlsx, filters out thin
localizers, and builds leak-free 5-fold patient splits.
CPU-only (no torch/CUDA imports) -> 0 minutes GPU quota.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import site
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("PYTHONUNBUFFERED", "1")

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
for path_str in (str(REPO_ROOT), str(SRC_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

REQUIRED_PKGS = (
    ("SimpleITK", "SimpleITK>=2.3"),
    ("nibabel", "nibabel>=5.2"),
    ("pydicom", "pydicom>=2.4"),
    ("highdicom", "highdicom>=0.22"),
    ("openpyxl", "openpyxl>=3.1"),
)


def ensure_packages() -> None:
    missing = [
        spec
        for mod_name, spec in REQUIRED_PKGS
        if importlib.util.find_spec(mod_name) is None
    ]
    if missing:
        print(f"Installing missing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        site.addsitedir(site.getusersitepackages())
        importlib.invalidate_caches()


def run() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
    ensure_packages()

    from pi_cmgt.config import default_computehub_data_root, load_dataset_config
    from pi_cmgt.preprocessing import finalize_phase1_from_preprocessed

    cfg = load_dataset_config()
    data_root = default_computehub_data_root()
    report = finalize_phase1_from_preprocessed(
        data_root=data_root,
        config=cfg,
        workers=4,
        run_registration=True,
    )
    print(json.dumps(report, indent=2))
    print("Selesai finalisasi Fase 1! Semua manifest & split siap digunakan.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
