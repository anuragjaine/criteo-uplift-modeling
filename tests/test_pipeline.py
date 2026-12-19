from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd

from criteo_uplift.config import BusinessConfig, EvaluationConfig
from criteo_uplift.evaluation import Ranking
from criteo_uplift.io import FILE_SPECS
from criteo_uplift.pipeline import run_business_analysis, run_evaluation


def test_full_pipeline_and_business_analysis(prediction_files, tmp_path):
    prediction_dir, _ = prediction_files
    output_dir = tmp_path / "report"
    config = EvaluationConfig(
        prediction_dir=prediction_dir,
        output_dir=output_dir,
        bootstrap_samples=2,
        curve_points=20,
        business=BusinessConfig(),
    )
    result = run_evaluation(config)
    assert result.selected_model
    assert result.metadata["rows_total"] == 2_000
    assert result.metadata["rows_validation"] == 1_000
    assert result.metadata["rows_evaluation"] == 1_000
    assert result.metadata["bootstrap"]["successful"] == 2
    assert result.evaluation_metrics["model"].nunique() == 10
    assert result.deciles["users"].sum() == 10 * 1_000

    expected = {
        "validation_metrics.csv",
        "evaluation_metrics.csv",
        "selected_model_metrics.csv",
        "selected_model_summary.json",
        "deciles.csv",
        "selected_model_deciles.csv",
        "curves.csv",
        "policy_curve.csv",
        "policy_summary.csv",
        "evaluation_predictions.parquet",
        "run_metadata.json",
        "summary.md",
        "figures/qini_curves.png",
        "figures/uplift_curves.png",
        "figures/selected_model_deciles.png",
        "figures/policy_curve.png",
    }
    assert all((output_dir / path).exists() for path in expected)
    summary = (output_dir / "summary.md").read_text(encoding="utf-8")
    assert "Exploratory existing-holdout" in summary
    assert result.selected_model in summary

    # Every metadata file must be strict JSON (NaN/Infinity are not allowed).
    for path in output_dir.glob("*.json"):
        json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
        )

    combined = pd.read_parquet(output_dir / "evaluation_predictions.parquet")
    assert set(combined["split"]) == {"validation", "evaluation"}
    assert combined["row_id"].is_unique

    business_config = replace(
        config,
        bootstrap_samples=2,
        business=BusinessConfig(
            cost_per_target=2,
            value_per_incremental_conversion=100,
            currency="USD",
            budget=500,
        ),
    )
    business = run_business_analysis(business_config)
    assert business.model == result.selected_model
    assert business.metadata["business_status"] == "monetary_assumptions_supplied"
    assert business.policy_summary["ad_cost"].notna().all()
    assert (output_dir / "business_policy_curve.csv").exists()
    assert (output_dir / "business_policy_summary.csv").exists()
    assert (output_dir / "business_run_metadata.json").exists()
    assert (output_dir / "figures/business_policy_curve.png").exists()


def test_saved_split_order_reproduces_tied_score_results(prediction_files, tmp_path):
    prediction_dir, _ = prediction_files
    for filename, spec in FILE_SPECS.items():
        path = prediction_dir / filename
        frame = pd.read_parquet(path)
        for column in spec["scores"]:
            frame[column] = frame[column].round(2)
        frame.to_parquet(path, index=False)

    config = EvaluationConfig(
        prediction_dir=prediction_dir,
        output_dir=tmp_path / "tied-report",
        bootstrap_samples=2,
        curve_points=20,
    )
    result = run_evaluation(config)
    combined = pd.read_parquet(config.output_dir / "evaluation_predictions.parquet")

    validation_rows = result.metadata["rows_validation"]
    assert combined["split"].iloc[:validation_rows].eq("validation").all()
    assert combined["split"].iloc[validation_rows:].eq("evaluation").all()
    evaluation = combined.loc[combined["split"] == "evaluation"]

    for model in result.evaluation_metrics["model"]:
        ranking = Ranking(
            evaluation["conversion"].to_numpy(),
            evaluation["treatment"].to_numpy(),
            evaluation[model].to_numpy(),
        )
        expected_metrics = result.evaluation_metrics.loc[
            result.evaluation_metrics["model"] == model
        ].iloc[0]
        for fraction, column in ((0.1, "uplift_at_10pct_pp"), (0.2, "uplift_at_20pct_pp")):
            np.testing.assert_allclose(
                ranking.stats_at_fraction(fraction)["uplift_pp"],
                expected_metrics[column],
                rtol=1e-12,
                atol=1e-12,
            )

        saved_deciles = ranking.deciles()
        expected_deciles = result.deciles.loc[
            result.deciles["model"] == model, saved_deciles.columns
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            saved_deciles,
            expected_deciles,
            check_dtype=False,
            rtol=1e-12,
            atol=1e-12,
        )

    business = run_business_analysis(replace(config, bootstrap_samples=2))
    point_columns = [
        "requested_fraction",
        "targeted_users",
        "uplift_pp",
        "incremental_conversions",
    ]
    pd.testing.assert_frame_equal(
        business.policy_summary[point_columns].reset_index(drop=True),
        result.policy_summary[point_columns].reset_index(drop=True),
        check_dtype=False,
        rtol=1e-12,
        atol=1e-12,
    )
