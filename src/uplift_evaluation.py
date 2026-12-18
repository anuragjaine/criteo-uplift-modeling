"""Out-of-sample evaluation utilities for uplift models.

Suitable for randomized treatment-assignment data. The metrics evaluate ranking
quality with outcomes observed in a held-out experiment; individual counterfactuals
are not observed.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
import numpy as np
import pandas as pd

@dataclass
class UpliftCurve:
    curve: pd.DataFrame
    auuc: float
    random_auuc: float
    qini_coefficient: float
    endpoint_gain: float

def _validate_inputs(y, treatment, score):
    y = np.asarray(y, dtype=float).reshape(-1)
    treatment = np.asarray(treatment, dtype=int).reshape(-1)
    score = np.asarray(score, dtype=float).reshape(-1)
    if not (len(y) == len(treatment) == len(score)):
        raise ValueError("y, treatment and score must have the same length.")
    if len(y) < 2:
        raise ValueError("At least two observations are required.")
    if not np.isfinite(y).all() or not np.isfinite(score).all():
        raise ValueError("Inputs contain NaN or infinite values.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("The outcome must be binary (0/1).")
    if not np.isin(treatment, [0, 1]).all():
        raise ValueError("Treatment assignment must be binary (0/1).")
    if treatment.sum() == 0 or treatment.sum() == len(treatment):
        raise ValueError("Both treatment and control observations are required.")
    return y, treatment, score

def uplift_curve(y, treatment, score, min_per_arm: int = 20) -> UpliftCurve:
    """Cumulative gain = treated conversions - control conversions * n_t/n_c."""
    y, treatment, score = _validate_inputs(y, treatment, score)
    if min_per_arm < 1:
        raise ValueError("min_per_arm must be positive.")
    order = np.argsort(-score, kind="mergesort")
    y, t = y[order], treatment[order]
    n = len(y)
    cum_t = np.cumsum(t == 1)
    cum_c = np.cumsum(t == 0)
    cum_y_t = np.cumsum(y * (t == 1))
    cum_y_c = np.cumsum(y * (t == 0))
    valid = (cum_t >= min_per_arm) & (cum_c >= min_per_arm)
    if not valid.any():
        raise ValueError("Not enough observations in both arms for a stable curve.")
    idx = np.flatnonzero(valid)
    gain = cum_y_t[idx] - cum_y_c[idx] * (cum_t[idx] / cum_c[idx])
    fraction = (idx + 1) / n
    endpoint = float(gain[-1])
    x = np.concatenate(([0.0], fraction))
    yy = np.concatenate(([0.0], gain))
    curve = pd.DataFrame({
        "fraction_targeted": x,
        "incremental_gain": yy,
        "random_policy_gain": endpoint * x,
        "n_targeted": np.concatenate(([0], idx + 1)),
        "treated_in_prefix": np.concatenate(([0], cum_t[idx])),
        "control_in_prefix": np.concatenate(([0], cum_c[idx])),
    })
    auuc = float(np.trapz(yy, x))
    random_auuc = float(endpoint / 2.0)
    return UpliftCurve(curve, auuc, random_auuc, auuc - random_auuc, endpoint)

def uplift_at_fractions(y, treatment, score,
                        fractions: Iterable[float] = (0.05, 0.10, 0.20, 0.30, 0.50)):
    """Observed held-out ITT lift and approximate 95% CI in top-scored subgroups."""
    y, treatment, score = _validate_inputs(y, treatment, score)
    order = np.argsort(-score, kind="mergesort")
    rows = []
    for fraction in fractions:
        if not 0 < fraction <= 1:
            raise ValueError("Target fractions must be in (0, 1].")
        k = max(2, int(np.ceil(len(y) * fraction)))
        idx = order[:k]
        yt = y[idx][treatment[idx] == 1]
        yc = y[idx][treatment[idx] == 0]
        if len(yt) == 0 or len(yc) == 0:
            rate_t = rate_c = lift = se = lower = upper = np.nan
        else:
            rate_t, rate_c = float(yt.mean()), float(yc.mean())
            lift = rate_t - rate_c
            se = float(np.sqrt(rate_t * (1-rate_t) / len(yt) +
                               rate_c * (1-rate_c) / len(yc)))
            lower, upper = lift - 1.96*se, lift + 1.96*se
        rows.append({
            "target_fraction": fraction, "n_targeted": k,
            "n_treated": len(yt), "n_control": len(yc),
            "conversion_rate_treated": rate_t,
            "conversion_rate_control": rate_c,
            "observed_itt_lift": lift, "lift_ci95_lower": lower,
            "lift_ci95_upper": upper,
            "predicted_mean_uplift": float(score[idx].mean()),
        })
    return pd.DataFrame(rows)

def evaluate_uplift_model(y, treatment, score, model_name: str, min_per_arm: int = 20):
    """Return model summary, cumulative gain curve and uplift-at-k table."""
    curve = uplift_curve(y, treatment, score, min_per_arm=min_per_arm)
    at_k = uplift_at_fractions(y, treatment, score)
    y_arr, t_arr, s_arr = _validate_inputs(y, treatment, score)
    overall_lift = float(y_arr[t_arr == 1].mean() - y_arr[t_arr == 0].mean())
    metrics = {
        "model": model_name, "auuc": curve.auuc,
        "random_auuc": curve.random_auuc,
        "qini_coefficient": curve.qini_coefficient,
        "qini_endpoint_gain": curve.endpoint_gain,
        "observed_overall_itt_lift": overall_lift,
        "mean_predicted_uplift": float(s_arr.mean()),
        "uplift_at_10pct": float(at_k.loc[at_k.target_fraction == 0.10,
                                                "observed_itt_lift"].iloc[0]),
        "uplift_at_20pct": float(at_k.loc[at_k.target_fraction == 0.20,
                                                "observed_itt_lift"].iloc[0]),
    }
    return metrics, curve, at_k
