"""Default UNISMUH ComputeHub repository entrypoint (`python main.py`).

Defaults to Phase 4 end-to-end pipeline (Full PI-CMGT + 6 SOTA/Ablation Models,
Table 4 DeLong/McNemar, XAI, & Counterfactual Simulation). Override target module via
PI_CMGT_ENTRYPOINT if needed (e.g., 'job_phase2', 'job_phase3', 'job_phase4').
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
    target_name = os.environ.get("PI_CMGT_ENTRYPOINT", "job_phase4").strip()
    mod = importlib.import_module(target_name)
    return int(mod.run())


if __name__ == "__main__":
    raise SystemExit(main())
