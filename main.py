"""Default UNISMUH ComputeHub repository entrypoint (`python main.py`).

Defaults to Phase 3 end-to-end pipeline (OpenKBP RTDOSE Calibration + Virtual
Dosiomics EQD2 + Trabecular-to-Canal Spatial Graphs). Override target module via
PI_CMGT_ENTRYPOINT if needed (e.g., 'job_phase1_finalize', 'job_phase2', 'job_phase3').
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

os.environ.setdefault("USER", "computehub")
os.environ.setdefault("LOGNAME", "computehub")

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
for path_str in (str(REPO_ROOT), str(SRC_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def main() -> int:
    target_name = os.environ.get("PI_CMGT_ENTRYPOINT", "job_phase3").strip()
    mod = importlib.import_module(target_name)
    return int(mod.run())


if __name__ == "__main__":
    raise SystemExit(main())
