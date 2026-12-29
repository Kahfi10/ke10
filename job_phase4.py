"""Zero-argument ComputeHub entrypoint for Phase 4 ("One-Shot One-Kill").

Executes end-to-end Phase 4 on ComputeHub GPU:
  1. Trains & evaluates all 7 models across 5-fold CV OOF + Hold-out Test (Table 4 + DeLong/McNemar).
  2. Runs In-Silico Counterfactual Dose-Escalation Simulation (15 -> 20 -> 25 -> 30 fx).
  3. Exports XAI node & GAT edge attention weights for Phase 5 Q1 visualization.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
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

REQUIRED_PHASE4_PKGS = (
    # monai>=1.6 requires torch>=2.8, which would replace ComputeHub's built-in torch 2.5.1.
    ("monai", "monai>=1.3,<1.6"),
    ("scipy", "scipy>=1.12"),
    ("sklearn", "scikit-learn>=1.4"),
    ("pandas", "pandas>=2.1"),
)


def ensure_phase4_packages() -> None:
    """Ensure Phase 4 packages are importable on ComputeHub without reinstalling torch."""
    # ComputeHub installs pip packages into /persist/.local; make them visible in this process.
    site.addsitedir(site.getusersitepackages())
    importlib.invalidate_caches()
    missing = [
        spec
        for mod_name, spec in REQUIRED_PHASE4_PKGS
        if importlib.util.find_spec(mod_name) is None
    ]
    if missing:
        print(f"Installing missing Phase 4 packages: {missing}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed", *missing]
        )
        site.addsitedir(site.getusersitepackages())
        importlib.invalidate_caches()


def ensure_phase4_v4_clean_graphs(data_root: Path) -> bool:
    """One-time Phase 4 v4 migration: rebuild core-node/clinical graphs and purge stale outputs."""
    out_dir = data_root / "outputs" / "phase4"
    marker = out_dir / ".phase4_v4_ready"
    fold0 = data_root / "outputs" / "phase3" / "graphs" / "fold_0_graphs.pt"
    if marker.exists() or not fold0.exists():
        return False

    print(
        "[Phase 4 v4] Rebuilding Phase 3 graphs (core non-noisy radiomics + anatomical levels + clinical) "
        "and clearing stale Phase 4 checkpoints/outputs...",
        flush=True,
    )
    from pi_cmgt.graph.spine_graph import build_fold_spine_graphs

    build_fold_spine_graphs(data_root, overwrite=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.rmtree(data_root / "checkpoints" / "pi_cmgt", ignore_errors=True)
    return True


def ensure_phase4_v5_clean_outputs(data_root: Path) -> bool:
    """One-time Phase 4 v5 migration: clear v4 outputs/checkpoints so the leak-free model is retrained."""
    out_dir = data_root / "outputs" / "phase4"
    marker = out_dir / ".phase4_v5_ready"
    if marker.exists():
        return False
    print(
        "[Phase 4 v5] Clearing stale Phase 4 outputs/checkpoints (leak-free SWA selection, "
        "frozen Swin encoder, gated clinical anchor)...",
        flush=True,
    )
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.rmtree(data_root / "checkpoints" / "pi_cmgt", ignore_errors=True)
    return True


def ensure_phase4_v6_clean_outputs(data_root: Path) -> bool:
    """One-time Phase 4 v6 migration: clear v5 outputs/checkpoints for the LR-anchored model."""
    out_dir = data_root / "outputs" / "phase4"
    marker = out_dir / ".phase4_v6_ready"
    if marker.exists():
        return False
    print(
        "[Phase 4 v6] Clearing stale Phase 4 outputs/checkpoints (frozen LR clinical anchor + "
        "controlled component ablations)...",
        flush=True,
    )
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.rmtree(data_root / "checkpoints" / "pi_cmgt", ignore_errors=True)
    return True


def ensure_phase4_v7_clean_outputs(data_root: Path) -> bool:
    """One-time Phase 4 v7 migration: clear v6 outputs/checkpoints for feature-level fusion experiments."""
    out_dir = data_root / "outputs" / "phase4"
    marker = out_dir / ".phase4_v7_ready"
    if marker.exists():
        return False
    print(
        "[Phase 4 v7] Clearing stale Phase 4 outputs/checkpoints (feature-level fusion ablations)...",
        flush=True,
    )
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.rmtree(data_root / "checkpoints" / "pi_cmgt", ignore_errors=True)
    return True


def run() -> int:
    """Execute end-to-end Phase 4 PI-CMGT training, 7-model benchmark, XAI, and counterfactuals."""
    ensure_phase4_packages()
    from pi_cmgt.config import default_computehub_data_root
    from scripts import run_phase4

    data_root = default_computehub_data_root(None)
    migrated = ensure_phase4_v4_clean_graphs(data_root)
    migrated_v5 = ensure_phase4_v5_clean_outputs(data_root)
    migrated_v6 = ensure_phase4_v6_clean_outputs(data_root)
    migrated_v7 = ensure_phase4_v7_clean_outputs(data_root)
    exit_code = run_phase4.main([])

    out_dir = data_root / "outputs" / "phase4"
    if exit_code == 0 and (
        migrated
        or migrated_v5
        or migrated_v6
        or migrated_v7
        or (out_dir / "table4_model_comparison.csv").exists()
    ):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / ".phase4_v4_ready").write_text("v4\n", encoding="utf-8")
        (out_dir / ".phase4_v5_ready").write_text("v5\n", encoding="utf-8")
        (out_dir / ".phase4_v6_ready").write_text("v6\n", encoding="utf-8")
        (out_dir / ".phase4_v7_ready").write_text("v7\n", encoding="utf-8")
    t4_md = out_dir / "table4_model_comparison.md"
    if t4_md.exists():
        print("\n=== Table 4: 7-Model Benchmark & Ablation Summary ===", flush=True)
        print(t4_md.read_text(encoding="utf-8"), flush=True)

    rcv_md = out_dir / "table4_repeated_cv.md"
    if rcv_md.exists():
        print("\n=== Table 4B: Full-Cohort Repeated 5x5 Stratified CV ===", flush=True)
        print(rcv_md.read_text(encoding="utf-8"), flush=True)

    cf_json = out_dir / "counterfactual_summary.json"
    if cf_json.exists():
        print("\n=== Phase 4 Counterfactual Dose-Escalation Summary ===", flush=True)
        print(json.dumps(json.loads(cf_json.read_text(encoding="utf-8")), indent=2), flush=True)

    print(
        f"Selesai Fase 4! Output Table 4, prediksi 7 model, bobot XAI, dan simulasi kontrafaktual tersimpan di {out_dir}."
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run())
