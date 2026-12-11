"""Zero-argument ComputeHub entrypoint for Phase 1 preprocessing (Tugas 1.2-1.4).

Converts SPIDER (.mha) and TCIA (DICOM/DICOM-SEG/RTSTRUCT) to 1x1x1 mm RAS NIfTI,
applies N4 bias correction & longitudinal registration, parses clinical labels, and
generates leak-free 5-fold patient splits.
CPU-only (no torch/CUDA imports) -> 0 minutes GPU quota.
"""

from __future__ import annotations

import importlib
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

REQUIRED_MEDICAL_PKGS = (
    ("SimpleITK", "SimpleITK>=2.3"),
    ("nibabel", "nibabel>=5.2"),
    ("pydicom", "pydicom>=2.4"),
    ("highdicom", "highdicom>=0.22"),
    ("openpyxl", "openpyxl>=3.1"),
)


def ensure_medical_packages() -> None:
    """Install missing CPU medical-imaging packages without touching PyTorch."""
    missing = [
        spec
        for mod_name, spec in REQUIRED_MEDICAL_PKGS
        if importlib.util.find_spec(mod_name) is None
    ]
    if missing:
        print(f"Installing missing preprocessing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        site.addsitedir(site.getusersitepackages())
        importlib.invalidate_caches()
        print("Finished installing preprocessing packages.", flush=True)


def run() -> int:
    """Ensure preprocessing dependencies and run parallel Phase 1 preprocessing."""
    ensure_medical_packages()
    from scripts import inspect_phase1_and_clinical, run_phase1_preprocess

    exit_code = run_phase1_preprocess.main(["--dataset", "all", "--workers", "4"])
    if exit_code == 0:
        exit_code = inspect_phase1_and_clinical.main([])
    print(
        "Selesai preprocessing Fase 1 & inspeksi klinis! Output NIfTI, manifest, dan split tersimpan di /persist/pi_cmgt_data/preprocessed/."
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run())
