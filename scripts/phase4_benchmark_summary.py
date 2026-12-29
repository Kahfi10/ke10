"""Generate a Jalur A benchmark/power-analysis section from Phase 4 summary JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REFERENCE_MODEL = "Clinical Baseline (LogReg)"
TARGET_HALF_WIDTHS = (0.07, 0.06, 0.05)


def summarize_repeated_cv(summary: dict) -> dict:
    """Compute CI half-width, sample sizes, and deltas vs the clinical anchor."""
    rows = summary["repeated_cv"]["rows"]
    if not rows:
        raise ValueError("phase4 summary has no repeated_cv rows")

    ref = next((r for r in rows if r["model"] == REFERENCE_MODEL), rows[0])
    n = int(ref["n_patients"])
    half = (float(ref["ens_macro_ci_high"]) - float(ref["ens_macro_ci_low"])) / 2.0
    if half <= 0.0:
        raise ValueError("reference model has non-positive CI half-width")
    ref_mean = float(ref["macro_auroc_mean"])

    required_n = {
        f"{target:.2f}": int(round(n * (half / target) ** 2)) for target in TARGET_HALF_WIDTHS
    }
    deltas = [
        {
            "model": r["model"],
            "delta_macro_vs_ref": round(float(r["macro_auroc_mean"]) - ref_mean, 4),
            "delta_pct_of_ci_half_width": round(
                100.0 * abs(float(r["macro_auroc_mean"]) - ref_mean) / half, 2
            ),
            "significant_frag": float(r["frag_delong_p"]) < 0.05,
            "significant_instab": float(r["instab_delong_p"]) < 0.05,
        }
        for r in rows
    ]
    return {
        "n_patients": n,
        "reference_model": ref["model"],
        "reference_macro_auroc": ref_mean,
        "ci_half_width": round(half, 4),
        "required_n": required_n,
        "deltas": deltas,
    }


def render_markdown(info: dict) -> str:
    lines = [
        f"Reference model: {info['reference_model']} "
        f"(macro AUROC {info['reference_macro_auroc']:.4f}, N={info['n_patients']})",
        "",
        f"- 95% CI half-width: +/-{info['ci_half_width']:.4f}",
        "- Required N for half-width (CI scales as 1/sqrt(N)):",
    ]
    for target, needed in info["required_n"].items():
        lines.append(f"  - +/-{target}: N ~= {needed}")
    lines.extend(
        [
            "",
            "| Model | Delta macro AUROC vs anchor | % of CI half-width | DeLong p<0.05 (F / I) |",
            "| :--- | ---: | ---: | :---: |",
        ]
    )
    for d in info["deltas"]:
        lines.append(
            f"| {d['model']} | {d['delta_macro_vs_ref']:+.4f} | "
            f"{d['delta_pct_of_ci_half_width']:.2f}% | "
            f"{d['significant_frag']} / {d['significant_instab']} |"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Print benchmark power analysis from outputs/phase4/phase4_summary.json"
    )
    parser.add_argument(
        "summary",
        type=Path,
        help="Path to phase4_summary.json",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    print(render_markdown(summarize_repeated_cv(summary)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
