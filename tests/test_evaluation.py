import numpy as np
import pytest

from src.evaluation import qini_curve, uplift_at_k, decile_uplift_table
from src.business import estimate_policy_economics


def synthetic_randomized_data(seed=123, n=80000):
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=n)
    treatment = rng.binomial(1, 0.85, size=n)
    # A heterogeneous effect: the upper quartile responds much more strongly.
    treatment_effect = np.where(x >= 0.75, 0.018, 0.0005)
    conversion_probability = 0.001 + treatment * treatment_effect
    conversion = rng.binomial(1, conversion_probability)
    return conversion, treatment, x


def test_qini_curve_is_finite_and_ranks_signal():
    y, treatment, score = synthetic_randomized_data()
    curve = qini_curve(y, treatment, score)
    assert {"fraction_targeted", "model_gain", "random_gain", "qini_gap"} <= set(curve.columns)
    assert np.isfinite(curve.select_dtypes("number").to_numpy()).all()
    assert np.trapz(curve["qini_gap"], curve["fraction_targeted"]) > 0


def test_uplift_at_k_detects_high_response_segment():
    y, treatment, score = synthetic_randomized_data()
    top = uplift_at_k(y, treatment, score, fraction=0.10)
    assert top["n_treated"] > 0
    assert top["n_control"] > 0
    assert top["uplift"] > 0


def test_decile_table_has_ten_ranked_groups():
    y, treatment, score = synthetic_randomized_data()
    result = decile_uplift_table(y, treatment, score, n_bins=10)
    assert len(result) == 10
    assert result.iloc[0]["decile"] == "D10"
    assert result.iloc[-1]["decile"] == "D1"


def test_business_scenario_returns_explicit_assumption_outputs():
    y, treatment, score = synthetic_randomized_data()
    result = estimate_policy_economics(
        y, treatment, score, target_fraction=0.20,
        contribution_margin_per_conversion=100,
        average_ad_cost_per_targeted_user=0.01,
    )
    assert result["users_targeted"] > 0
    assert "estimated_net_incremental_profit" in result
    assert "estimated_roi" in result
    assert "Criteo" not in result["interpretation"]


def test_qini_requires_both_assignment_arms():
    with pytest.raises(ValueError):
        qini_curve([0, 1, 0], [1, 1, 1], [0.1, 0.2, 0.3])
