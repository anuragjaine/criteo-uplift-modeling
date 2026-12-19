"""Targeting-policy and optional ROI calculations for ranked holdout users."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from criteo_uplift.config import BusinessConfig
from criteo_uplift.evaluation import (
    Ranking,
    iter_bootstrap_indices,
    users_for_fraction,
    valid_bootstrap_sample,
)


@dataclass(frozen=True)
class PolicyResult:
    """Observed top-k policy estimate under explicit targeting assumptions."""

    requested_fraction: float
    evaluated_fraction: float
    requested_users: int
    targeted_users: int
    max_affordable_users: int | None
    budget_constrained: bool
    n_treated: int
    n_control: int
    treated_conversions: int
    control_conversions: int
    treatment_conversion_rate: float
    control_conversion_rate: float
    uplift: float
    uplift_pp: float
    incremental_conversions: float
    ad_cost: float | None
    incremental_value: float | None
    net_incremental_value: float | None
    roi: float | None
    roi_percent: float | None
    currency: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_policy(
    ranking: Ranking,
    fraction: float,
    config: BusinessConfig | None = None,
) -> PolicyResult:
    """Evaluate treating the highest-scored fraction versus treating none of them.

    Incremental conversions = targeted users * (treatment rate - control rate).
    Net incremental value = incremental conversions * value - ad cost.
    ROI = net incremental value / ad cost. These are holdout estimates, not realized
    campaign results, and require the causal assumptions documented in docs/methodology.md.
    """

    config = config or BusinessConfig()
    requested_users = users_for_fraction(ranking.n, fraction)
    if config.budget is not None and config.cost_per_target is None:
        raise ValueError("budget requires cost_per_target")

    max_affordable: int | None = None
    if config.budget is not None and config.cost_per_target is not None:
        if config.cost_per_target > 0:
            max_affordable = int(np.floor(config.budget / config.cost_per_target))

    targeted_users = requested_users
    if max_affordable is not None:
        targeted_users = min(targeted_users, max_affordable)
    stats = ranking.stats_at_users(targeted_users)
    uplift = float(stats["uplift"])
    incremental = (
        0.0 if targeted_users == 0 else targeted_users * uplift if np.isfinite(uplift) else np.nan
    )

    ad_cost = (
        float(targeted_users * config.cost_per_target)
        if config.cost_per_target is not None
        else None
    )
    incremental_value = (
        float(incremental * config.value_per_incremental_conversion)
        if config.value_per_incremental_conversion is not None and np.isfinite(incremental)
        else None
    )
    net_value = (
        float(incremental_value - ad_cost)
        if incremental_value is not None and ad_cost is not None
        else None
    )
    roi = (
        float(net_value / ad_cost)
        if net_value is not None and ad_cost is not None and ad_cost > 0
        else None
    )

    return PolicyResult(
        requested_fraction=float(fraction),
        evaluated_fraction=targeted_users / ranking.n,
        requested_users=requested_users,
        targeted_users=targeted_users,
        max_affordable_users=max_affordable,
        budget_constrained=targeted_users < requested_users,
        n_treated=int(stats["n_treated"]),
        n_control=int(stats["n_control"]),
        treated_conversions=int(stats["treated_conversions"]),
        control_conversions=int(stats["control_conversions"]),
        treatment_conversion_rate=float(stats["treatment_conversion_rate"]),
        control_conversion_rate=float(stats["control_conversion_rate"]),
        uplift=uplift,
        uplift_pp=float(stats["uplift_pp"]),
        incremental_conversions=float(incremental),
        ad_cost=ad_cost,
        incremental_value=incremental_value,
        net_incremental_value=net_value,
        roi=roi,
        roi_percent=roi * 100 if roi is not None else None,
        currency=config.currency,
    )


def policy_curve(
    ranking: Ranking,
    fractions: Iterable[float],
    config: BusinessConfig | None = None,
) -> pd.DataFrame:
    fractions = tuple(float(value) for value in fractions)
    if not fractions:
        raise ValueError("fractions must not be empty")
    return pd.DataFrame(
        [evaluate_policy(ranking, fraction, config).to_dict() for fraction in fractions]
    )


def bootstrap_policy_samples(
    y_true: Any,
    treatment: Any,
    score: Any,
    fractions: tuple[float, ...],
    config: BusinessConfig,
    n_bootstrap: int,
    random_state: int,
) -> tuple[dict[float, dict[str, list[float]]], int]:
    """Bootstrap policy estimates, returning samples by fraction and field."""

    y = np.asarray(y_true)
    t = np.asarray(treatment)
    score_array = np.asarray(score)
    samples: dict[float, dict[str, list[float]]] = {
        fraction: {
            field: []
            for field in (
                "uplift",
                "incremental_conversions",
                "ad_cost",
                "incremental_value",
                "net_incremental_value",
                "roi",
            )
        }
        for fraction in fractions
    }
    successful = 0
    for indices in iter_bootstrap_indices(len(y), n_bootstrap, random_state):
        y_boot = y[indices]
        t_boot = t[indices]
        if not valid_bootstrap_sample(y_boot, t_boot):
            continue
        ranking = Ranking(y_boot, t_boot, score_array[indices])
        for fraction in fractions:
            result = evaluate_policy(ranking, fraction, config).to_dict()
            for field in samples[fraction]:
                value = result[field]
                if value is not None:
                    samples[fraction][field].append(float(value))
        successful += 1
    return samples, successful
