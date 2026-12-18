from __future__ import annotations

import numpy as np
import pytest

from criteo_uplift.business import (
    bootstrap_policy_samples,
    evaluate_policy,
    policy_curve,
)
from criteo_uplift.config import BusinessConfig
from criteo_uplift.evaluation import Ranking


def manual_ranking():
    outcome = np.array([1, 1, 0, 0, 0, 1, 1, 0])
    treatment = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    return Ranking(outcome, treatment, score)


def test_manual_policy_and_roi_calculation():
    result = evaluate_policy(
        manual_ranking(),
        0.5,
        BusinessConfig(
            cost_per_target=2,
            value_per_incremental_conversion=100,
            currency="USD",
        ),
    )
    assert result.targeted_users == 4
    assert result.uplift == 1
    assert result.incremental_conversions == 4
    assert result.ad_cost == 8
    assert result.incremental_value == 400
    assert result.net_incremental_value == 392
    assert result.roi == 49
    assert result.roi_percent == 4_900


def test_budget_caps_targeting():
    result = evaluate_policy(
        manual_ranking(),
        0.5,
        BusinessConfig(cost_per_target=2, value_per_incremental_conversion=100, budget=6),
    )
    assert result.max_affordable_users == 3
    assert result.targeted_users == 3
    assert result.budget_constrained
    assert result.evaluated_fraction == 3 / 8
    assert result.ad_cost == 6


def test_zero_budget_has_zero_cost_and_incremental_conversions():
    result = evaluate_policy(
        manual_ranking(),
        0.5,
        BusinessConfig(cost_per_target=2, value_per_incremental_conversion=100, budget=1),
    )
    assert result.targeted_users == 0
    assert result.incremental_conversions == 0
    assert result.ad_cost == 0
    assert result.incremental_value == 0
    assert result.net_incremental_value == 0
    assert result.roi is None


def test_missing_assumptions_do_not_invent_roi():
    result = evaluate_policy(manual_ranking(), 0.5)
    assert result.incremental_conversions == 4
    assert result.ad_cost is None
    assert result.incremental_value is None
    assert result.roi is None


def test_budget_requires_cost():
    with pytest.raises(ValueError, match="budget requires cost"):
        evaluate_policy(manual_ranking(), 0.5, BusinessConfig(budget=10))


def test_policy_curve_and_bootstrap(synthetic_data):
    ranking = Ranking(
        synthetic_data["conversion"],
        synthetic_data["treatment"],
        synthetic_data["x_learner"],
    )
    config = BusinessConfig(cost_per_target=1, value_per_incremental_conversion=50)
    curve = policy_curve(ranking, (0.1, 0.2), config)
    assert len(curve) == 2
    samples, successful = bootstrap_policy_samples(
        synthetic_data["conversion"].to_numpy(),
        synthetic_data["treatment"].to_numpy(),
        synthetic_data["x_learner"].to_numpy(),
        (0.1, 0.2),
        config,
        n_bootstrap=3,
        random_state=5,
    )
    assert successful == 3
    assert len(samples[0.1]["incremental_conversions"]) == 3
    assert len(samples[0.2]["roi"]) == 3
