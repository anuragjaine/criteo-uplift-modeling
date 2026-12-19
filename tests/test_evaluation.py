from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklift.metrics import (
    qini_auc_score,
    qini_curve,
    uplift_auc_score,
    uplift_curve,
)

from criteo_uplift.evaluation import (
    Ranking,
    UpliftMetricCalculator,
    percentile_interval,
    select_model,
    split_holdout,
    users_for_fraction,
)


def test_curves_and_normalized_metrics_match_scikit_uplift():
    rng = np.random.default_rng(7)
    n = 1_000
    treatment = rng.binomial(1, 0.85, n)
    outcome = rng.binomial(1, 0.08, n)
    score = np.round(rng.normal(size=n), 1)  # ties exercise threshold handling
    ranking = Ranking(outcome, treatment, score)

    for actual, expected in (
        (ranking.qini_curve(), qini_curve(outcome, score, treatment)),
        (ranking.uplift_curve(), uplift_curve(outcome, score, treatment)),
    ):
        np.testing.assert_allclose(actual[0], expected[0])
        np.testing.assert_allclose(actual[1], expected[1])

    metrics = UpliftMetricCalculator(outcome, treatment).evaluate(score)
    assert metrics["qini_coefficient"] == pytest.approx(qini_auc_score(outcome, score, treatment))
    assert metrics["auuc"] == pytest.approx(uplift_auc_score(outcome, score, treatment))


def test_manual_top_k_statistics():
    outcome = np.array([1, 1, 0, 0, 0, 1, 1, 0])
    treatment = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    ranking = Ranking(outcome, treatment, score)
    stats = ranking.stats_at_fraction(0.5)
    assert stats["users"] == 4
    assert stats["n_treated"] == 2
    assert stats["n_control"] == 2
    assert stats["treatment_conversion_rate"] == 1
    assert stats["control_conversion_rate"] == 0
    assert stats["uplift"] == 1
    assert ranking.stats_at_users(0)["users"] == 0
    assert users_for_fraction(8, 0.01) == 1


def test_deciles_are_ordered_and_cover_every_row(synthetic_data):
    ranking = Ranking(
        synthetic_data["conversion"],
        synthetic_data["treatment"],
        synthetic_data["x_learner"],
    )
    deciles = ranking.deciles()
    assert len(deciles) == 10
    assert deciles["users"].sum() == len(synthetic_data)
    assert deciles.iloc[0]["avg_score"] > deciles.iloc[-1]["avg_score"]
    assert deciles["n_treated"].sum() == synthetic_data["treatment"].sum()


def test_holdout_split_is_disjoint_and_stratified(synthetic_data):
    validation, evaluation = split_holdout(synthetic_data, 0.4, random_state=11)
    assert len(validation) == 800
    assert len(evaluation) == 1_200
    assert set(validation.index).isdisjoint(evaluation.index)
    assert len(validation) + len(evaluation) == len(synthetic_data)
    for frame in (validation, evaluation):
        assert set(frame["treatment"].unique()) == {0, 1}
        assert set(frame["conversion"].unique()) == {0, 1}
        assert frame["treatment"].mean() == pytest.approx(
            synthetic_data["treatment"].mean(), abs=0.02
        )


def test_model_selection_uses_validation_qini_then_auuc():
    metrics = pd.DataFrame(
        {
            "model": ["a", "b", "c", "d"],
            "qini_coefficient": [0.2, 0.2, 0.1, np.nan],
            "auuc": [0.1, 0.3, 0.9, 0.9],
        }
    )
    best, ranked = select_model(metrics)
    assert best == "b"
    assert ranked.loc[ranked["model"] == "b", "validation_rank"].iloc[0] == 1
    assert ranked["validation_rank"].isna().sum() == 1


def test_percentile_interval_ignores_non_finite_values():
    interval = percentile_interval([0, 1, 2, 3, np.nan], 0.95)
    assert interval["n"] == 4
    assert interval["lower"] == pytest.approx(0.075)
    assert interval["upper"] == pytest.approx(2.925)
    assert percentile_interval([np.nan])["n"] == 0


def test_invalid_ranking_inputs_are_rejected():
    with pytest.raises(ValueError, match="only 0 and 1"):
        Ranking([0, 2], [0, 1], [0.1, 0.2])
    with pytest.raises(ValueError, match="missing or infinite"):
        Ranking([0, 1], [0, 1], [0.1, np.nan])
    with pytest.raises(ValueError, match="Both treatment groups"):
        UpliftMetricCalculator([0, 1, 0, 1], [1, 1, 1, 1])
