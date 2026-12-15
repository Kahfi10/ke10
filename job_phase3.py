"""Zero-argument ComputeHub entrypoint for Phase 3 ("One-Shot One-Kill").

Executes end-to-end Phase 3:
  1. External OpenKBP (340 patients) calibration & Table 3 clinical RTDOSE validation.
  2. Parallel 3D Virtual Dosiomics & EQD2 (alpha/beta=3 Gy) extraction across 15/20/25/30 fx.
  3. Leak-free 5-fold Trabecular-to-Canal spatial graph bundle generation for Phase 4 PI-CMGT.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("USER", "computehub")
os.environ.setdefault("LOGNAME", "computehub")

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
for path_str in (str(REPO_ROOT), str(SRC_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

REQUIRED_PHASE3_PKGS = (
    ("nibabel", "nibabel>=5.2"),
    ("scipy", "scipy>=1.12"),
    ("sklearn", "scikit-learn>=1.4"),
    ("pandas", "pandas>=2.1"),
)


def ensure_phase3_packages() -> None:
    """Ensure lightweight Phase 3 scientific Python packages are importable."""
    missing = [
        spec
        for mod_name, spec in REQUIRED_PHASE3_PKGS
        if importlib.util.find_spec(mod_name) is None
    ]
    if missing:
        print(f"Installing missing Phase 3 packages: {missing}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed", *missing]
        )


def tidy_phase2_table2_split_labels(data_root: Path) -> None:
    """Cosmetic cleanup: normalize ('cv_val',) tuple strings in existing Table 2 CSV/MD files."""
    p2_dir = data_root / "outputs" / "phase2"
    for fname in ("table2_segmentation_summary.csv", "table2_segmentation_summary.md"):
        fpath = p2_dir / fname
        if fpath.exists():
            txt = fpath.read_text(encoding="utf-8")
            cleaned = txt.replace("('cv_val',)", "cv_val").replace("('holdout_test',)", "holdout_test")
            if cleaned != txt:
                fpath.write_text(cleaned, encoding="utf-8")


def run() -> int:
    """Execute end-to-end Phase 3 calibration, virtual dosiomics, and spatial graph generation."""
    ensure_phase3_packages()
    from pi_cmgt.config import default_computehub_data_root
    from scripts import run_phase3

    data_root = default_computehub_data_root(None)
    tidy_phase2_table2_split_labels(data_root)

    exit_code = run_phase3.main(
        [
            "--stage",
            "all",
            "--workers",
            "8",
        ]
    )

    out_dir = data_root / "outputs" / "phase3"
    t3_md = out_dir / "table3_openkbp_validation.md"
    if t3_md.exists():
        print("\n=== Table 3: OpenKBP Clinical RTDOSE Validation ===", flush=True)
        print(t3_md.read_text(encoding="utf-8"), flush=True)

    graph_summary = out_dir / "graphs" / "graph_construction_summary.json"
    if graph_summary.exists():
        print("\n=== Phase 3 Spatial Graph Summary ===", flush=True)
        print(json.dumps(json.loads(graph_summary.read_text(encoding="utf-8")), indent=2), flush=True)

    print(
        f"Selesai Fase 3! Output Table 3, Virtual Dosiomics EQD2, dan graf spasial tersimpan di {out_dir}."
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run())
