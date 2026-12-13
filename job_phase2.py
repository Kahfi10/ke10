"""Zero-argument ComputeHub entrypoint for Phase 2 ("One-Shot One-Kill").

Executes end-to-end Phase 2 on ComputeHub L40S GPU (with BF16 & 10 GB VRAM safety):
  1. TotalSegmentator sacrum/canal/vertebrae completion (resumable, /persist cached).
  2. 5-fold 3D SwinUNETR segmentation training & DSC/NSD/HD95 Table 2 evaluation.
  3. IBSI trabecular/cortical bone radiomics + leak-free in-fold ICC/correlation selection.
"""

from __future__ import annotations

import importlib
import os
import site
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("USER", "computehub")
os.environ.setdefault("LOGNAME", "computehub")

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
for path_str in (str(REPO_ROOT), str(SRC_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

# Never reinstall torch/torchvision on ComputeHub (uses built-in PyTorch + CUDA 12.1)
REQUIRED_PHASE2_PKGS = (
    ("monai", "monai>=1.3"),
    ("totalsegmentator", "TotalSegmentator>=2.2"),
    ("nibabel", "nibabel>=5.2"),
    ("SimpleITK", "SimpleITK>=2.3"),
    ("scipy", "scipy>=1.12"),
)


def ensure_phase2_packages() -> None:
    """Install missing Phase 2 medical packages and attempt optional PyRadiomics install."""
    missing = [
        spec
        for mod_name, spec in REQUIRED_PHASE2_PKGS
        if importlib.util.find_spec(mod_name) is None
    ]
    if missing:
        print(f"Installing missing Phase 2 packages: {missing}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed", *missing]
        )

    if importlib.util.find_spec("radiomics") is None:
        print("Attempting optional PyRadiomics install (--no-build-isolation)...", flush=True)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-build-isolation",
                "--upgrade-strategy",
                "only-if-needed",
                "pyradiomics>=3.1",
            ],
            check=False,
        )
        if proc.returncode != 0:
            print(
                "PyRadiomics C-extension build skipped; using built-in pure-NumPy IBSI radiomics extractor.",
                flush=True,
            )

    site.addsitedir(site.getusersitepackages())
    local_bin = "/persist/.local/bin"
    if Path(local_bin).exists() and local_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{local_bin}:" + os.environ.get("PATH", "")
    importlib.invalidate_caches()


def run() -> int:
    """Ensure Phase 2 dependencies and execute resumable end-to-end Phase 2 pipeline."""
    ensure_phase2_packages()
    from scripts import run_phase2

    exit_code = run_phase2.main(
        [
            "--stage",
            "all",
            "--arch",
            "swinunetr",
            "--epochs",
            "15",
            "--fast-totalseg",
            "--workers",
            "4",
        ]
    )
    print(
        "Selesai Fase 2! Hasil Table 2 (DSC/NSD/HD95), checkpoints, dan fitur radiomics tersimpan di /persist/pi_cmgt_data/outputs/phase2/."
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run())
