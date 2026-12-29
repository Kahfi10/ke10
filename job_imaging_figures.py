"""Zero-argument ComputeHub entrypoint for generating 600 DPI medical imaging figures.

Run via:
  - `python job_imaging_figures.py`
  - or `PI_CMGT_ENTRYPOINT=job_imaging_figures python main.py`
"""

from __future__ import annotations

import importlib
import os
import site
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
os.environ.setdefault("USER", "computehub")
os.environ.setdefault("LOGNAME", "computehub")

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
for path_str in (str(REPO_ROOT), str(SRC_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

REQUIRED_IMAGING_PKGS = (
    ("monai", "monai>=1.3,<1.6"),
    ("einops", "einops>=0.7"),
    ("nibabel", "nibabel>=5.2"),
    ("scipy", "scipy>=1.12"),
    ("matplotlib", "matplotlib>=3.8"),
    ("pandas", "pandas>=2.1"),
)


def ensure_imaging_packages() -> None:
    """Make /persist/.local visible and install any missing imaging dependencies safely."""
    site.addsitedir(site.getusersitepackages())
    importlib.invalidate_caches()
    missing = [
        spec
        for mod_name, spec in REQUIRED_IMAGING_PKGS
        if importlib.util.find_spec(mod_name) is None
    ]
    if missing:
        print(f"Installing missing imaging packages: {missing}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed", *missing]
        )
        site.addsitedir(site.getusersitepackages())
        importlib.invalidate_caches()


def run() -> int:
    ensure_imaging_packages()
    from pi_cmgt.config import default_computehub_data_root
    from scripts import make_imaging_figures

    rc = int(make_imaging_figures.main(["--mirror-repo-docs"]))
    out_dir = default_computehub_data_root(None) / "outputs" / "imaging_figures"
    if out_dir.exists():
        print("\n=== Imaging Figures Saved ===", flush=True)
        for p in sorted(out_dir.glob("*")):
            print(f"  {p.name} ({p.stat().st_size / 1024:.1f} KiB)", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(run())
