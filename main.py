"""Default UNISMUH ComputeHub repository entrypoint (`python main.py`).

Defaults to Phase 1 preprocessing (CPU-only, 0 min GPU quota). Override target
module via environment variable PI_CMGT_ENTRYPOINT if needed (e.g.,
'job_phase1_dryrun', 'job_phase1_hemat', 'job_phase1_full', 'job_phase1_preprocess').
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
for path_str in (str(REPO_ROOT), str(SRC_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def main() -> int:
    target_name = os.environ.get("PI_CMGT_ENTRYPOINT", "job_phase1_preprocess").strip()
    mod = importlib.import_module(target_name)
    return int(mod.run())


if __name__ == "__main__":
    raise SystemExit(main())
