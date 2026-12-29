"""Phase 2 anatomical label harmonization and TotalSegmentator sacrum/canal completion."""

from __future__ import annotations

__all__ = [
    "CANONICAL_LABELS",
    "build_segmentation_model",
    "compute_segmentation_metrics",
    "harmonize_spider_mask",
    "harmonize_spine_mets_seg_mask",
    "merge_sacrum_and_canal",
    "repair_spine_mets_masks",
    "require_cuda",
    "run_totalsegmentator_completion",
    "select_representative_volumes",
    "train_and_evaluate_segmentation",
]

from .backbone_trainer import (
    build_segmentation_model,
    require_cuda,
    train_and_evaluate_segmentation,
)
from .label_harmonization import (
    CANONICAL_LABELS,
    harmonize_spider_mask,
    harmonize_spine_mets_seg_mask,
    merge_sacrum_and_canal,
)
from .metrics import compute_segmentation_metrics
from .totalseg_runner import (
    repair_spine_mets_masks,
    run_totalsegmentator_completion,
    select_representative_volumes,
)
