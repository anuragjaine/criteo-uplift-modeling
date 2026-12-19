"""End-to-end evaluation and business-analysis pipelines."""

from __future__ import annotations

import json
import platform
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from criteo_uplift import __version__
from criteo_uplift.business import (
    bootstrap_policy_samples,
    evaluate_policy,
    policy_curve,
)
from criteo_uplift.config import EvaluationConfig
from criteo_uplift.evaluation import (
    METRIC_DEFINITIONS,
    Ranking,
    UpliftMetricCalculator,
    add_random_scores,
    evaluate_split,
    iter_bootstrap_indices,
    percentile_interval,
    select_model,
    split_holdout,
    valid_bootstrap_sample,
)
from criteo_uplift.io import load_combined_predictions, load_prediction_bundle
from criteo_uplift.reporting import (
    plot_curves,
    plot_deciles,
    plot_policy_curve,
    write_json,
    write_summary,
)

EXPLORATORY_WARNING = (
    "The supplied holdout was already inspected in notebooks 03-06. Splitting it now gives "
    "a useful exploratory validation/evaluation comparison, but not a pristine confirmatory "
    "test. A new untouched holdout or a fresh end-to-end run is required for confirmation."
)


@dataclass
class EvaluationResult:
    config: EvaluationConfig
    selected_model: str
    validation_metrics: pd.DataFrame
    evaluation_metrics: pd.DataFrame
    deciles: pd.DataFrame
    selected_deciles: pd.DataFrame
    policy_curve: pd.DataFrame
    policy_summary: pd.DataFrame
    metadata: dict[str, Any]
    output_dir: Path


@dataclass
class BusinessResult:
    model: str
    policy_curve: pd.DataFrame
    policy_summary: pd.DataFrame
    metadata: dict[str, Any]
    output_dir: Path


def _policy_intervals(
    point_estimates: pd.DataFrame,
    samples: dict[float, dict[str, list[float]]],
    confidence_level: float,
) -> pd.DataFrame:
    result = point_estimates.copy()
    for index, row in result.iterrows():
        fraction = float(row["requested_fraction"])
        for field, values in samples.get(fraction, {}).items():
            interval = percentile_interval(values, confidence_level)
            result.loc[index, f"{field}_ci_lower"] = interval["lower"]
            result.loc[index, f"{field}_ci_upper"] = interval["upper"]
            result.loc[index, f"{field}_ci_n"] = interval["n"]
    return result


def _policy_fractions(config: EvaluationConfig) -> tuple[float, ...]:
    return tuple(
        sorted(set(config.top_fractions).union(float(value) for value in np.linspace(0.01, 1, 50)))
    )


def _software_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "criteo_uplift": __version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    for package in ("scikit-learn", "scikit-uplift", "matplotlib", "streamlit"):
        try:
            versions[package] = version(package)
        except Exception:  # pragma: no cover - optional package metadata
            versions[package] = "unknown"
    return versions


def run_evaluation(config: EvaluationConfig) -> EvaluationResult:
    """Run alignment, validation, final evaluation, bootstrap, and report generation."""

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)

    bundle = load_prediction_bundle(config.prediction_dir)
    combined = bundle.data.copy()
    validation, evaluation = split_holdout(
        combined,
        validation_fraction=config.validation_fraction,
        random_state=config.random_state,
    )
    combined["split"] = ""
    combined.loc[validation.index, "split"] = "validation"
    combined.loc[evaluation.index, "split"] = "evaluation"
    if (combined["split"] == "").any():
        raise RuntimeError("Not every row received a validation/evaluation assignment")

    validation = add_random_scores(validation, config.random_state)
    evaluation = add_random_scores(evaluation, config.random_state + 1)
    combined["random"] = np.nan
    combined.loc[validation.index, "random"] = validation["random"]
    combined.loc[evaluation.index, "random"] = evaluation["random"]

    # Ranking uses a stable sort, so row order within tied scores affects top-k
    # counts and decile membership. Preserve the exact split order in the saved
    # artifact so read-back evaluation, Notebook 08, and Streamlit reproduce the
    # same results instead of silently using the original source-file order.
    split_order = np.concatenate([validation.index.to_numpy(), evaluation.index.to_numpy()])
    combined = combined.loc[split_order].copy()
    score_columns = (*bundle.score_columns, "random")

    validation_metrics, validation_curves = evaluate_split(
        validation,
        score_columns,
        top_fractions=config.top_fractions,
        curve_points=config.curve_points,
    )
    selected_model, validation_metrics = select_model(validation_metrics)
    evaluation_metrics, evaluation_curves = evaluate_split(
        evaluation,
        score_columns,
        top_fractions=config.top_fractions,
        curve_points=config.curve_points,
    )
    evaluation_metrics = evaluation_metrics.merge(
        validation_metrics[["model", "validation_rank"]],
        on="model",
        how="left",
        validate="one_to_one",
    )
    evaluation_metrics["selected_on_validation"] = evaluation_metrics["model"] == selected_model
    validation_metrics["selected_on_validation"] = validation_metrics["model"] == selected_model
    validation_metrics = validation_metrics.sort_values("validation_rank", na_position="last")
    evaluation_metrics = evaluation_metrics.sort_values("validation_rank", na_position="last")

    decile_frames: list[pd.DataFrame] = []
    for model in score_columns:
        ranking = Ranking(
            evaluation["conversion"].to_numpy(),
            evaluation["treatment"].to_numpy(),
            evaluation[model].to_numpy(),
        )
        frame = ranking.deciles()
        frame.insert(0, "model", model)
        decile_frames.append(frame)
    deciles = pd.concat(decile_frames, ignore_index=True)
    selected_deciles = deciles.loc[deciles["model"] == selected_model].copy()

    y = evaluation["conversion"].to_numpy()
    t = evaluation["treatment"].to_numpy()
    selected_score = evaluation[selected_model].to_numpy()
    metric_samples: dict[str, list[float]] = defaultdict(list)
    decile_samples: list[np.ndarray] = []
    policy_fields = (
        "uplift",
        "incremental_conversions",
        "ad_cost",
        "incremental_value",
        "net_incremental_value",
        "roi",
    )
    policy_samples: dict[float, dict[str, list[float]]] = {
        fraction: {field: [] for field in policy_fields} for fraction in config.top_fractions
    }
    bootstrap_successful = 0
    bootstrap_skipped = 0

    for indices in iter_bootstrap_indices(
        len(evaluation), config.bootstrap_samples, config.random_state + 2
    ):
        y_boot = y[indices]
        t_boot = t[indices]
        if not valid_bootstrap_sample(y_boot, t_boot):
            bootstrap_skipped += 1
            continue
        try:
            ranking = Ranking(y_boot, t_boot, selected_score[indices])
            calculator = UpliftMetricCalculator(y_boot, t_boot)
            metrics = calculator.evaluate_ranking(ranking)
        except ValueError:
            bootstrap_skipped += 1
            continue
        for field in ("qini_coefficient", "auuc", "qini_area", "uplift_area", "ate", "ate_pp"):
            metric_samples[field].append(metrics[field])
        decile_samples.append(ranking.deciles()["uplift_pp"].to_numpy(dtype=float))
        for fraction in config.top_fractions:
            policy = evaluate_policy(ranking, fraction, config.business).to_dict()
            for field in policy_samples[fraction]:
                value = policy[field]
                if value is not None:
                    policy_samples[fraction][field].append(float(value))
        bootstrap_successful += 1

    metric_intervals = {
        field: percentile_interval(values, config.confidence_level)
        for field, values in metric_samples.items()
    }
    selected_point = (
        evaluation_metrics.loc[evaluation_metrics["model"] == selected_model].iloc[0].to_dict()
    )
    selected_summary = {
        "model": selected_model,
        "point_estimates": selected_point,
        "intervals": metric_intervals,
        "bootstrap_requested": config.bootstrap_samples,
        "bootstrap_successful": bootstrap_successful,
        "bootstrap_skipped": bootstrap_skipped,
        "confidence_level": config.confidence_level,
    }

    selected_metric_row = dict(selected_point)
    for field, interval in metric_intervals.items():
        selected_metric_row[f"{field}_ci_lower"] = interval["lower"]
        selected_metric_row[f"{field}_ci_upper"] = interval["upper"]
        selected_metric_row[f"{field}_ci_n"] = interval["n"]

    if decile_samples:
        decile_array = np.vstack(decile_samples)
        for decile in selected_deciles["decile"]:
            mask = selected_deciles["decile"] == decile
            interval = percentile_interval(
                decile_array[:, int(decile) - 1], config.confidence_level
            )
            selected_deciles.loc[mask, "uplift_pp_ci_lower"] = interval["lower"]
            selected_deciles.loc[mask, "uplift_pp_ci_upper"] = interval["upper"]
            selected_deciles.loc[mask, "uplift_pp_ci_n"] = interval["n"]
    else:
        selected_deciles["uplift_pp_ci_lower"] = np.nan
        selected_deciles["uplift_pp_ci_upper"] = np.nan
        selected_deciles["uplift_pp_ci_n"] = 0

    selected_ranking = Ranking(y, t, selected_score)
    policy_curve_frame = policy_curve(selected_ranking, _policy_fractions(config), config.business)
    policy_summary = policy_curve(selected_ranking, config.top_fractions, config.business)
    policy_summary = _policy_intervals(policy_summary, policy_samples, config.confidence_level)

    curve_frames: list[pd.DataFrame] = []
    for split_name, curves in (
        ("validation", validation_curves),
        ("evaluation", evaluation_curves),
    ):
        for model, frame in curves.items():
            curve = frame.copy()
            curve.insert(0, "model", model)
            curve.insert(0, "split", split_name)
            curve_frames.append(curve)
    curves_frame = pd.concat(curve_frames, ignore_index=True)

    validation_metrics.to_csv(output_dir / "validation_metrics.csv", index=False)
    evaluation_metrics.to_csv(output_dir / "evaluation_metrics.csv", index=False)
    pd.DataFrame([selected_metric_row]).to_csv(
        output_dir / "selected_model_metrics.csv", index=False
    )
    deciles.to_csv(output_dir / "deciles.csv", index=False)
    selected_deciles.to_csv(output_dir / "selected_model_deciles.csv", index=False)
    curves_frame.to_csv(output_dir / "curves.csv", index=False)
    policy_curve_frame.to_csv(output_dir / "policy_curve.csv", index=False)
    policy_summary.to_csv(output_dir / "policy_summary.csv", index=False)
    write_json(output_dir / "selected_model_summary.json", selected_summary)
    if config.save_combined_predictions:
        combined.to_parquet(output_dir / "evaluation_predictions.parquet", index=False)

    metadata = {
        "status": "exploratory_existing_holdout",
        "warning": EXPLORATORY_WARNING,
        "created_utc": datetime.now(UTC).isoformat(),
        "rows_total": bundle.row_count,
        "rows_validation": len(validation),
        "rows_evaluation": len(evaluation),
        "combined_row_order": (
            "Validation split order followed by evaluation split order; preserve this "
            "order when reading the Parquet because stable ranking makes tied-score "
            "top-k and decile membership row-order dependent."
        ),
        "selected_model": selected_model,
        "selection_rule": "Maximum validation Qini; ties broken by AUUC then model name",
        "config": config.to_dict(),
        "inputs": list(bundle.files),
        "bootstrap": {
            "requested": config.bootstrap_samples,
            "successful": bootstrap_successful,
            "skipped": bootstrap_skipped,
            "confidence_level": config.confidence_level,
            "random_state": config.random_state + 2,
            "unit": "rows sampled with replacement on the final evaluation partition",
        },
        "metric_definitions": METRIC_DEFINITIONS,
        "business_status": (
            "monetary_assumptions_supplied"
            if config.business.monetary_enabled
            else "incremental_outcomes_only_no_roi_assumptions"
        ),
        "software": _software_versions(),
    }
    write_json(output_dir / "run_metadata.json", metadata)

    plot_curves(evaluation_curves, selected_model, output_dir)
    plot_deciles(selected_deciles, output_dir)
    plot_policy_curve(policy_curve_frame, output_dir, "policy_curve.png")
    write_summary(
        output_dir / "summary.md",
        metadata,
        evaluation_metrics,
        selected_model,
        policy_summary,
    )

    return EvaluationResult(
        config=config,
        selected_model=selected_model,
        validation_metrics=validation_metrics,
        evaluation_metrics=evaluation_metrics,
        deciles=deciles,
        selected_deciles=selected_deciles,
        policy_curve=policy_curve_frame,
        policy_summary=policy_summary,
        metadata=metadata,
        output_dir=output_dir,
    )


def run_business_analysis(
    config: EvaluationConfig,
    model: str | None = None,
) -> BusinessResult:
    """Recalculate policy/ROI outputs from a combined file with new assumptions."""

    output_dir = Path(config.output_dir)
    combined_path = output_dir / "evaluation_predictions.parquet"
    data = load_combined_predictions(combined_path)
    metadata_path = output_dir / "run_metadata.json"
    previous_metadata = {}
    if metadata_path.exists():
        with metadata_path.open(encoding="utf-8") as handle:
            previous_metadata = json.load(handle)
    selected_model = model or previous_metadata.get("selected_model")
    if not selected_model:
        raise ValueError("model is required when run_metadata.json has no selected_model")
    if selected_model not in data:
        raise ValueError(f"Model score column not found: {selected_model}")
    if "split" in data and (data["split"] == "evaluation").any():
        data = data.loc[data["split"] == "evaluation"].copy()

    ranking = Ranking(
        data["conversion"].to_numpy(),
        data["treatment"].to_numpy(),
        data[selected_model].to_numpy(),
    )
    curve = policy_curve(ranking, _policy_fractions(config), config.business)
    summary = policy_curve(ranking, config.top_fractions, config.business)
    samples, successful = bootstrap_policy_samples(
        data["conversion"].to_numpy(),
        data["treatment"].to_numpy(),
        data[selected_model].to_numpy(),
        config.top_fractions,
        config.business,
        config.bootstrap_samples,
        # Match run_evaluation so unchanged assumptions reproduce both point
        # estimates and intervals from the saved combined artifact.
        config.random_state + 2,
    )
    summary = _policy_intervals(summary, samples, config.confidence_level)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)
    curve.to_csv(output_dir / "business_policy_curve.csv", index=False)
    summary.to_csv(output_dir / "business_policy_summary.csv", index=False)
    metadata = {
        "status": "exploratory_policy_simulation",
        "warning": EXPLORATORY_WARNING,
        "created_utc": datetime.now(UTC).isoformat(),
        "model": selected_model,
        "rows_evaluation": len(data),
        "business": config.business.to_dict(),
        "business_status": (
            "monetary_assumptions_supplied"
            if config.business.monetary_enabled
            else "incremental_outcomes_only_no_roi_assumptions"
        ),
        "bootstrap_requested": config.bootstrap_samples,
        "bootstrap_successful": successful,
        "bootstrap_random_state": config.random_state + 2,
        "confidence_level": config.confidence_level,
        "software": _software_versions(),
    }
    write_json(output_dir / "business_run_metadata.json", metadata)
    plot_policy_curve(curve, output_dir, "business_policy_curve.png")
    return BusinessResult(
        model=selected_model,
        policy_curve=curve,
        policy_summary=summary,
        metadata=metadata,
        output_dir=output_dir,
    )
