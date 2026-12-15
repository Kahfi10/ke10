"""Phase 4 PI-CMGT architecture, 6 SOTA/ablation baselines, and training orchestrator."""

from __future__ import annotations

__all__ = [
    "EdgeAwareGATLayer",
    "MODEL_ORDER",
    "PICMGTNet",
    "ResNet3DClassifier",
    "StandardGCNClassifier",
    "SwinEncoder3DClassifier",
    "collate_spine_graphs",
    "run_phase4_benchmark_and_training",
]

from .baselines import (
    ResNet3DClassifier,
    StandardGCNClassifier,
    SwinEncoder3DClassifier,
)
from .pi_cmgt import (
    EdgeAwareGATLayer,
    PICMGTNet,
    collate_spine_graphs,
)
from .trainer import (
    MODEL_ORDER,
    run_phase4_benchmark_and_training,
)
