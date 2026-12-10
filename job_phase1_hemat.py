"""Zero-argument ComputeHub entrypoint for Phase 1 download & audit (hemat mode).

Filters CC-Tumor-Heterogeneity to MR/RTSTRUCT/REG (~50 GB raw total) and
cleans up SPIDER ZIP archives after verified audit.
CPU-only (no torch/CUDA imports) -> 0 minutes GPU quota.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
for path_str in (str(REPO_ROOT), str(SRC_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from scripts import run_computehub_phase1_job


def run() -> int:
    """Run Phase 1 download and integrity audit in space-saving hemat mode."""
    exit_code = run_computehub_phase1_job.main(
        ["--dataset", "all", "--mode", "hemat", "--cleanup-spider-zips"]
    )
    print(
        "Selesai unduh & audit Fase 1 (mode hemat). Laporan audit tersedia di audit_reports/data_audit_summary.md."
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run())
