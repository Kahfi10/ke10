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
# Avoid expandable_segments:True which conflicts with ComputeHub's CUDA VRAM hook
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
os.environ.setdefault("USER", "computehub")
os.environ.setdefault("LOGNAME", "computehub")

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
for path_str in (str(REPO_ROOT), str(SRC_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

# Never reinstall torch/torchvision on ComputeHub (uses built-in PyTorch + CUDA 12.1)
REQUIRED_PHASE2_PKGS = (
    # monai>=1.6 requires torch>=2.8, which would replace ComputeHub's built-in torch 2.5.1.
    ("monai", "monai>=1.3,<1.6"),
    ("totalsegmentator", "TotalSegmentator>=2.2"),
    ("nibabel", "nibabel>=5.2"),
    ("SimpleITK", "SimpleITK>=2.3"),
    ("scipy", "scipy>=1.12"),
)


def ensure_phase2_packages() -> None:
    """Install missing Phase 2 medical packages and attempt optional PyRadiomics install."""
    # ComputeHub installs pip packages into /persist/.local; make them visible before find_spec.
    site.addsitedir(site.getusersitepackages())
    importlib.invalidate_caches()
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
        print(
            "PyRadiomics wheel not present; using built-in pure-NumPy/SciPy IBSI radiomics extractor.",
            flush=True,
        )

    site.addsitedir(site.getusersitepackages())
    local_bin = "/persist/.local/bin"
    if Path(local_bin).exists() and local_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{local_bin}:" + os.environ.get("PATH", "")
    importlib.invalidate_caches()


def ensure_phase2_v2_clean_geometry() -> None:
    """One-time migration: repair Spine-Mets DICOM-SEG geometry & reset v1 outputs while keeping TotalSegmentator."""
    import json
    import shutil
    from pi_cmgt.config import default_computehub_data_root
    from pi_cmgt.segmentation import repair_spine_mets_masks

    data_root = default_computehub_data_root(None)
    prep_root = data_root / "preprocessed"
    harm_csv = prep_root / "harmonized_segmentation_manifest.csv"
    marker = prep_root / ".phase2_v2_geom_ready"
    if not harm_csv.exists() or marker.exists():
        return

    print("=== [v2 Upgrade] Repairing Spine-Mets DICOM-SEG Physical Alignment ===", flush=True)
    repair_info = repair_spine_mets_masks(data_root)
    print(f"Spine-Mets alignment repair result: {repair_info}", flush=True)

    ckpt_dir = data_root / "checkpoints" / "segmentation"
    out_dir = data_root / "outputs" / "phase2"
    for p in list(ckpt_dir.glob("seg_*.pt")) if ckpt_dir.exists() else []:
        p.unlink(missing_ok=True)
    if out_dir.exists():
        for pattern in ("seg_*.csv", "table2_*", "segmentation_metrics_per_fold.csv"):
            for p in out_dir.glob(pattern):
                p.unlink(missing_ok=True)
        rad_dir = out_dir / "radiomics"
        if rad_dir.exists():
            shutil.rmtree(rad_dir, ignore_errors=True)

    marker.write_text(json.dumps(repair_info, indent=2), encoding="utf-8")


def run() -> int:
    """Ensure Phase 2 dependencies and execute resumable end-to-end Phase 2 pipeline."""
    ensure_phase2_packages()
    ensure_phase2_v2_clean_geometry()
    from scripts import run_phase2

    exit_code = run_phase2.main(
        [
            "--stage",
            "all",
            "--arch",
            "swinunetr",
            "--epochs",
            "40",
            "--fast-totalseg",
            "--workers",
            "8",
        ]
    )
    out_dir = Path("/persist/pi_cmgt_data/outputs/phase2")
    for title, fname in (
        ("Table 2 Segmentation Summary", "table2_segmentation_summary.md"),
        ("Table 2 By-Dataset Breakdown", "table2_by_dataset_summary.md"),
    ):
        md_path = out_dir / fname
        if md_path.exists():
            print(f"\n=== {title} ===")
            print(md_path.read_text(encoding="utf-8"), flush=True)
    print(
        "Selesai Fase 2! Hasil Table 2 (DSC/NSD/HD95), checkpoints, dan fitur radiomics tersimpan di /persist/pi_cmgt_data/outputs/phase2/."
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run())
