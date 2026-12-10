"""Zero-argument ComputeHub entrypoint for Phase 1 dry-run manifest verification.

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
    """Run Phase 1 manifest/metadata dry-run across all five datasets."""
    exit_code = run_computehub_phase1_job.main(["--dataset", "all", "--mode", "dry-run"])
    print("Selesai dry-run manifest Fase 1. Cek output JSON & manifest di /persist/pi_cmgt_data (atau ./data).")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run())
