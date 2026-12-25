"""Unit tests for the Phase 4 Jalur A benchmark summary / power analysis script."""

from __future__ import annotations

import importlib


def _synthetic_summary() -> dict:
    return {
        "repeated_cv": {
            "rows": [
                {
                    "n_patients": 55,
                    "model": "Clinical Baseline (LogReg)",
                    "macro_auroc_mean": 0.6256,
                    "ens_macro_ci_low": 0.50,
                    "ens_macro_ci_high": 0.75,
                    "frag_delong_p": 0.3821,
                    "instab_delong_p": 0.6585,
                },
                {
                    "n_patients": 55,
                    "model": "Proposed Full PI-CMGT",
                    "macro_auroc_mean": 0.6244,
                    "ens_macro_ci_low": 0.49,
                    "ens_macro_ci_high": 0.74,
                    "frag_delong_p": 0.9,
                    "instab_delong_p": 0.9,
                },
            ]
        }
    }


def test_summarize_repeated_cv_power_and_deltas() -> None:
    mod = importlib.import_module("scripts.phase4_benchmark_summary")
    info = mod.summarize_repeated_cv(_synthetic_summary())

    assert info["n_patients"] == 55
    assert info["ci_half_width"] == 0.125
    assert info["required_n"]["0.07"] == 175  # 55 * (0.125 / 0.07)^2
    assert info["required_n"]["0.05"] == 344  # 55 * (0.125 / 0.05)^2
    prop = info["deltas"][1]
    assert prop["model"] == "Proposed Full PI-CMGT"
    assert prop["delta_macro_vs_ref"] == -0.0012
    assert prop["delta_pct_of_ci_half_width"] == 0.96
    assert prop["significant_frag"] is False


def test_render_markdown_contains_sections() -> None:
    mod = importlib.import_module("scripts.phase4_benchmark_summary")
    md = mod.render_markdown(mod.summarize_repeated_cv(_synthetic_summary()))
    assert "Required N for half-width" in md
    assert "Proposed Full PI-CMGT" in md
    assert "+/-0.06: N ~=" in md
