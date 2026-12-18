"""Out-of-sample evaluation utilities for uplift models.

The Qini curve uses inverse-propensity-weighted incremental outcomes:
    w_i = Y_i * (T_i / p - (1 - T_i) / (1 - p))
where p is the randomized treatment-assignment probability.

For the pooled Criteo file, p defaults to the treatment share in the
evaluation sample. This is an approximation to the pooled assignment
probability; campaign-specific randomization probabilities are not supplied.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd


def _validate_inputs(y_true, treatment, scores):
    y = np.asarray(y_true, dtype=float).reshape(-1)
    t = np.asarray(treatment, dtype=float).reshape(-1)
    s = np.asarray(scores, dtype=float).reshape(-1)

    if not (len(y) == len(t) == len(s)):
        raise ValueError("y_true, treatment, and scores must have equal lengths.")
    if len(y) < 2:
        raise ValueError("At least two observations are required.")
    if not np.isfinite(y).all() or not np.isfinite(t).all() or not np.isfinite(s).all():
        raise ValueError("Inputs must not contain NaN or infinite values.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must be binary (0/1).")
    if not np.isin(t, [0, 1]).all():
        raise ValueError("treatment must be binary (0/1).")
    if t.sum() == 0 or t.sum() == len(t):
        raise ValueError("Both treatment and control observations are required.")
    return y, t, s


def _get_propensity(treatment, treatment_probability=None):
    p = float(np.mean(treatment)) if treatment_probability is None else float(treatment_probability)
    if not 0.0 < p < 1.0:
        raise ValueError("treatment_probability must be strictly between 0 and 1.")
    return p


def qini_curve(y_true, treatment, scores, treatment_probability=None):
    """Return the cumulative Qini gain curve and its random-targeting baseline.

    Rows are ranked from highest to lowest predicted treatment effect. The
    curve is an inverse-propensity-weighted estimate of incremental outcomes
    among the top fraction of the population.
    """
    y, t, s = _validate_inputs(y_true, treatment, scores)
    p = _get_propensity(t, treatment_probability)

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    t_sorted = t[order]

    incremental_outcome = y_sorted * (t_sorted / p - (1.0 - t_sorted) / (1.0 - p))
    cumulative_gain = np.cumsum(incremental_outcome, dtype=float)
    fraction_targeted = np.arange(1, len(y) + 1, dtype=float) / len(y)

    random_gain = fraction_targeted * cumulative_gain[-1]
    curve = pd.DataFrame({
        "fraction_targeted": np.concatenate(([0.0], fraction_targeted)),
        "model_gain": np.concatenate(([0.0], cumulative_gain)),
        "random_gain": np.concatenate(([0.0], random_gain)),
    })
    curve["qini_gap"] = curve["model_gain"] - curve["random_gain"]
    return curve


def uplift_at_k(y_true, treatment, scores, fraction=0.10):
    """Estimate treatment-control conversion difference in the top score fraction."""
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError("fraction must be in (0, 1].")

    y, t, s = _validate_inputs(y_true, treatment, scores)
    n_target = max(2, int(np.ceil(len(y) * float(fraction))))
    chosen = np.argsort(-s, kind="mergesort")[:n_target]

    y_top, t_top = y[chosen], t[chosen]
    y_treat = y_top[t_top == 1]
    y_control = y_top[t_top == 0]
    if len(y_treat) == 0 or len(y_control) == 0:
        raise ValueError("The selected group must contain treatment and control observations.")

    rate_treat = float(y_treat.mean())
    rate_control = float(y_control.mean())
    uplift = rate_treat - rate_control
    se = float(np.sqrt(
        rate_treat * (1.0 - rate_treat) / len(y_treat)
        + rate_control * (1.0 - rate_control) / len(y_control)
    ))
    return {
        "fraction_targeted": float(fraction),
        "n_targeted": int(n_target),
        "n_treated": int(len(y_treat)),
        "n_control": int(len(y_control)),
        "treatment_conversion_rate": rate_treat,
        "control_conversion_rate": rate_control,
        "uplift": uplift,
        "uplift_pp": uplift * 100.0,
        "se": se,
        "ci_lower": uplift - 1.96 * se,
        "ci_upper": uplift + 1.96 * se,
    }


def decile_uplift_table(y_true, treatment, scores, n_bins=10):
    """Observed treatment-control conversion gap by score decile.

    Deciles are formed using predictions only; the held-out outcomes are used
    only to estimate the treatment-control gap within each group.
    """
    if int(n_bins) < 2:
        raise ValueError("n_bins must be at least 2.")

    y, t, s = _validate_inputs(y_true, treatment, scores)
    frame = pd.DataFrame({"y": y, "t": t, "score": s})
    frame["rank"] = frame["score"].rank(method="first", ascending=True)
    labels = [f"D{i}" for i in range(1, int(n_bins) + 1)]
    frame["decile"] = pd.qcut(frame["rank"], q=int(n_bins), labels=labels)

    rows = []
    for decile, group in frame.groupby("decile", observed=True):
        yt = group.loc[group["t"] == 1, "y"].to_numpy()
        yc = group.loc[group["t"] == 0, "y"].to_numpy()
        if len(yt) == 0 or len(yc) == 0:
            uplift = se = np.nan
            treat_rate = control_rate = np.nan
        else:
            treat_rate = float(yt.mean())
            control_rate = float(yc.mean())
            uplift = treat_rate - control_rate
            se = float(np.sqrt(
                treat_rate * (1.0 - treat_rate) / len(yt)
                + control_rate * (1.0 - control_rate) / len(yc)
            ))
        rows.append({
            "decile": str(decile),
            "users": int(len(group)),
            "treated": int(len(yt)),
            "control": int(len(yc)),
            "mean_predicted_uplift": float(group["score"].mean()),
            "treatment_conversion_rate": treat_rate,
            "control_conversion_rate": control_rate,
            "observed_uplift": uplift,
            "observed_uplift_pp": uplift * 100.0 if np.isfinite(uplift) else np.nan,
            "ci_lower": uplift - 1.96 * se if np.isfinite(se) else np.nan,
            "ci_upper": uplift + 1.96 * se if np.isfinite(se) else np.nan,
        })

    result = pd.DataFrame(rows)
    result["decile_number"] = result["decile"].str.extract(r"(\d+)").astype(int)
    return result.sort_values("decile_number", ascending=False).drop(columns="decile_number").reset_index(drop=True)


def evaluate_models(y_true, treatment, score_columns: Mapping[str, str]):
    """Compare multiple out-of-sample uplift scores on the same randomized holdout.

    Parameters
    ----------
    score_columns:
        Mapping of display name -> column name in a DataFrame containing
        each model's out-of-sample score.
    """
    rows = []
    for model_name, score_col in score_columns.items():
        if score_col not in y_true:
            raise KeyError(f"Missing score column: {score_col}")
        curve = qini_curve(y_true["conversion"], treatment, y_true[score_col])
        top10 = uplift_at_k(y_true["conversion"], treatment, y_true[score_col], 0.10)
        top20 = uplift_at_k(y_true["conversion"], treatment, y_true[score_col], 0.20)
        auuc = float(np.trapz(curve["model_gain"], curve["fraction_targeted"]))
        qini = float(np.trapz(curve["qini_gap"], curve["fraction_targeted"]))
        rows.append({
            "model": model_name,
            "score_column": score_col,
            "auuc": auuc,
            "qini_coefficient": qini,
            "uplift_top_10_pp": top10["uplift_pp"],
            "uplift_top_20_pp": top20["uplift_pp"],
            "overall_itt_pp": (
                y_true.loc[np.asarray(treatment) == 1, "conversion"].mean()
                - y_true.loc[np.asarray(treatment) == 0, "conversion"].mean()
            ) * 100.0,
        })
    return pd.DataFrame(rows).sort_values("qini_coefficient", ascending=False).reset_index(drop=True)
