"""Business scenario calculations for randomized uplift evaluation."""

from __future__ import annotations

import numpy as np

from .evaluation import _validate_inputs, uplift_at_k


def estimate_policy_economics(
    y_true,
    treatment,
    uplift_scores,
    target_fraction=0.20,
    contribution_margin_per_conversion=50.0,
    average_ad_cost_per_targeted_user=0.05,
):
    """Estimate economics of targeting the highest-scoring fraction.

    The two monetary inputs are scenario assumptions supplied by the analyst,
    not fields observed in the Criteo dataset. Cost is interpreted as average
    media cost per selected/eligible user (including users who do not receive
    an impression), and contribution margin is net contribution per incremental
    conversion.

    The uplift estimate is the randomized treatment-control conversion gap
    within the selected top-score group.
    """
    y, t, scores = _validate_inputs(y_true, treatment, uplift_scores)
    target_fraction = float(target_fraction)
    margin = float(contribution_margin_per_conversion)
    cost = float(average_ad_cost_per_targeted_user)

    if not 0.0 < target_fraction <= 1.0:
        raise ValueError("target_fraction must be in (0, 1].")
    if margin < 0 or cost < 0:
        raise ValueError("Margin and cost assumptions must be non-negative.")

    uplift = uplift_at_k(y, t, scores, target_fraction)
    n_targeted = uplift["n_targeted"]
    incremental_conversions = n_targeted * uplift["uplift"]
    incremental_contribution = incremental_conversions * margin
    media_cost = n_targeted * cost
    net_profit = incremental_contribution - media_cost
    roi = net_profit / media_cost if media_cost > 0 else np.nan

    return {
        **uplift,
        "contribution_margin_per_conversion": margin,
        "average_ad_cost_per_targeted_user": cost,
        "estimated_incremental_conversions": float(incremental_conversions),
        "estimated_incremental_contribution": float(incremental_contribution),
        "estimated_media_cost": float(media_cost),
        "estimated_net_incremental_profit": float(net_profit),
        "estimated_roi": float(roi) if np.isfinite(roi) else np.nan,
        "break_even_ad_cost_per_targeted_user": max(0.0, float(uplift["uplift"] * margin)),
        "is_profitable_under_assumptions": bool(net_profit > 0),
        "interpretation": (
            "Scenario estimate on the held-out experimental sample; not a "
            "real campaign result or a guarantee of future performance."
        ),
    }
