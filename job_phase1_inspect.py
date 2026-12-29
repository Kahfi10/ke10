"""Zero-argument ComputeHub entrypoint for Phase 1 manifest inspection & clinical labeling.

Downloads Spine-Mets-CT-SEG_Clinical.xlsx if missing, filters out thin localizer
outliers from preprocessed_manifest.csv, attaches anti-circularity ground-truth
labels (y_frag, y_instab, sins_radiographic), and refreshes patient-level splits.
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


def ensure_excel_and_nifti_packages() -> None:
    missing = [
        spec
        for mod, spec in (("openpyxl", "openpyxl>=3.1"), ("nibabel", "nibabel>=5.2"))
        if importlib.util.find_spec(mod) is None
    ]
    if missing:
        print(f"Installing missing inspection packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        site.addsitedir(site.getusersitepackages())
        importlib.invalidate_caches()


def run() -> int:
    ensure_excel_and_nifti_packages()
    from scripts import inspect_phase1_and_clinical

    exit_code = inspect_phase1_and_clinical.main([])
    print("Selesai inspeksi manifest Fase 1 & pemetaan label klinis Spine-Mets-CT-SEG!")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run())
