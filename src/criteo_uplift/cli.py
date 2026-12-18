"""Command-line interface for evaluation and business-policy analysis."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from criteo_uplift.config import EvaluationConfig
from criteo_uplift.pipeline import run_business_analysis, run_evaluation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="YAML configuration file")
    parser.add_argument("--prediction-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--validation-fraction", type=float)
    parser.add_argument("--bootstrap-samples", type=int)
    parser.add_argument("--confidence-level", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--top-fractions", type=float, nargs="+")
    parser.add_argument("--curve-points", type=int)
    parser.add_argument("--cost-per-target", type=float)
    parser.add_argument("--value-per-conversion", type=float)
    parser.add_argument("--currency")
    parser.add_argument("--budget", type=float)
    parser.add_argument("--model", help="Override the selected model for business analysis")
    parser.add_argument(
        "--business-only",
        action="store_true",
        help="Recalculate policy outputs from an existing combined prediction file",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    base = EvaluationConfig.from_yaml(args.config) if args.config else EvaluationConfig()

    business_changes = {
        key: value
        for key, value in {
            "cost_per_target": args.cost_per_target,
            "value_per_incremental_conversion": args.value_per_conversion,
            "currency": args.currency,
            "budget": args.budget,
        }.items()
        if value is not None
    }
    business = replace(base.business, **business_changes)
    config_changes = {
        key: value
        for key, value in {
            "prediction_dir": args.prediction_dir,
            "output_dir": args.output_dir,
            "validation_fraction": args.validation_fraction,
            "bootstrap_samples": args.bootstrap_samples,
            "confidence_level": args.confidence_level,
            "random_state": args.seed,
            "top_fractions": tuple(args.top_fractions) if args.top_fractions else None,
            "curve_points": args.curve_points,
        }.items()
        if value is not None
    }
    config = replace(base, business=business, **config_changes)

    if args.business_only:
        result = run_business_analysis(config, model=args.model)
        print(f"Business analysis for {result.model} written to {result.output_dir}")
        print(result.policy_summary.to_string(index=False))
        return

    result = run_evaluation(config)
    print(f"Selected model: {result.selected_model}")
    print(
        f"Rows: {result.metadata['rows_total']:,} total; "
        f"{result.metadata['rows_validation']:,} validation; "
        f"{result.metadata['rows_evaluation']:,} final evaluation"
    )
    print(f"Reports written to: {result.output_dir}")
    print(result.evaluation_metrics.to_string(index=False))
    if not config.business.monetary_enabled:
        print("ROI not calculated: supply cost and conversion-value assumptions.")


if __name__ == "__main__":
    main()
