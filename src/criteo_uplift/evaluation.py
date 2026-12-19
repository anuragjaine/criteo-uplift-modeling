"""Uplift ranking metrics, curves, deciles, and resampling utilities.

The curve implementations mirror scikit-uplift. Normalized Qini and AUUC are areas above
the random-ranking diagonal divided by the corresponding perfect-ranking area above that
diagonal. Raw per-user areas are also reported to make the normalization auditable.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import auc
from sklearn.model_selection import train_test_split
from sklift.metrics import perfect_qini_curve, perfect_uplift_curve

METRIC_DEFINITIONS = {
    "qini_coefficient": (
        "Normalized area above the random Qini diagonal divided by the perfect-model "
        "area above that diagonal (scikit-uplift definition)."
    ),
    "auuc": (
        "Normalized area above the random uplift-curve diagonal divided by the "
        "perfect-model area above that diagonal; this is normalized AUUC, not raw area."
    ),
    "qini_area": "Raw area under the Qini curve with both axes scaled per user.",
    "uplift_area": "Raw area under the uplift curve with both axes scaled per user.",
    "uplift_at_k": (
        "Treatment conversion rate minus control conversion rate among the highest-scored "
        "overall top k users; reported as a proportion and in percentage points."
    ),
    "incremental_conversions": (
        "Top-k user count multiplied by the observed treatment-control conversion-rate "
        "difference. This estimates treating all top-k users versus treating none of them."
    ),
}


def _binary_array(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if len(array) == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isin(array, [0, 1]).all():
        raise ValueError(f"{name} must contain only 0 and 1")
    return array.astype(np.int8, copy=False)


def _score_array(values: Any, expected_length: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or len(array) != expected_length:
        raise ValueError(f"score must be one-dimensional with length {expected_length}")
    if not np.isfinite(array).all():
        raise ValueError("score contains missing or infinite values")
    return array


def _validate_pair(y_true: Any, treatment: Any, require_variation: bool = False) -> tuple:
    y = _binary_array(y_true, "y_true")
    t = _binary_array(treatment, "treatment")
    if len(y) != len(t):
        raise ValueError("y_true and treatment must have the same length")
    if require_variation:
        if len(np.unique(t)) != 2:
            raise ValueError("Both treatment groups are required")
        if len(np.unique(y)) != 2:
            raise ValueError("Both outcome classes are required for normalized metrics")
    return y, t


def users_for_fraction(n_users: int, fraction: float) -> int:
    """Convert a fraction to a top-k count, with at least one user for positive k."""

    if not np.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    return min(n_users, max(1, int(np.floor(n_users * fraction))))


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator != 0,
    )


def _add_origin(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if x.size == 0 or x[0] != 0 or y[0] != 0:
        x = np.r_[0, x]
        y = np.r_[0, y]
    return x, y


class Ranking:
    """A descending score ranking with reusable cumulative sufficient statistics."""

    def __init__(self, y_true: Any, treatment: Any, score: Any):
        self.y_original, self.t_original = _validate_pair(y_true, treatment)
        score_array = _score_array(score, len(self.y_original))
        self.n = len(score_array)
        self.signature = (
            self.n,
            int(self.y_original.sum()),
            int(self.t_original.sum()),
            int((self.y_original * self.t_original).sum()),
        )

        # This is the same stable-sort/reverse convention used by scikit-uplift.
        self.order = np.argsort(score_array, kind="mergesort")[::-1]
        self.y = self.y_original[self.order]
        self.t = self.t_original[self.order]
        self.score = score_array[self.order]
        self.num_all = np.arange(1, self.n + 1, dtype=np.float64)
        self.num_treated = np.cumsum(self.t, dtype=np.float64)
        self.num_control = self.num_all - self.num_treated
        self.y_treated = np.cumsum(self.y * self.t, dtype=np.float64)
        self.y_control = np.cumsum(self.y * (1 - self.t), dtype=np.float64)
        self.score_sum = np.cumsum(self.score, dtype=np.float64)

    def _threshold_indices(self) -> np.ndarray:
        distinct = np.flatnonzero(np.diff(self.score))
        return np.r_[distinct, self.n - 1]

    def qini_curve(self) -> tuple[np.ndarray, np.ndarray]:
        indices = self._threshold_indices()
        x = self.num_all[indices]
        n_t = self.num_treated[indices]
        n_c = self.num_control[indices]
        y_t = self.y_treated[indices]
        y_c = self.y_control[indices]
        values = y_t - y_c * _safe_divide(n_t, n_c)
        return _add_origin(x, values)

    def uplift_curve(self) -> tuple[np.ndarray, np.ndarray]:
        indices = self._threshold_indices()
        x = self.num_all[indices]
        n_t = self.num_treated[indices]
        n_c = self.num_control[indices]
        y_t = self.y_treated[indices]
        y_c = self.y_control[indices]
        values = (_safe_divide(y_t, n_t) - _safe_divide(y_c, n_c)) * x
        return _add_origin(x, values)

    def stats_at_users(self, k: int) -> dict[str, float | int]:
        """Return observed treatment/control statistics for the highest-scored k rows."""

        if not isinstance(k, (int, np.integer)) or not 0 <= k <= self.n:
            raise ValueError(f"k must be an integer between 0 and {self.n}")
        if k == 0:
            return {
                "users": 0,
                "n_treated": 0,
                "n_control": 0,
                "treated_conversions": 0,
                "control_conversions": 0,
                "treatment_conversion_rate": np.nan,
                "control_conversion_rate": np.nan,
                "uplift": np.nan,
                "uplift_pp": np.nan,
                "avg_score": np.nan,
            }

        index = k - 1
        n_t = float(self.num_treated[index])
        n_c = float(self.num_control[index])
        y_t = float(self.y_treated[index])
        y_c = float(self.y_control[index])
        rate_t = y_t / n_t if n_t else np.nan
        rate_c = y_c / n_c if n_c else np.nan
        uplift = rate_t - rate_c if n_t and n_c else np.nan
        return {
            "users": int(k),
            "n_treated": int(n_t),
            "n_control": int(n_c),
            "treated_conversions": int(y_t),
            "control_conversions": int(y_c),
            "treatment_conversion_rate": rate_t,
            "control_conversion_rate": rate_c,
            "uplift": uplift,
            "uplift_pp": uplift * 100 if np.isfinite(uplift) else np.nan,
            "avg_score": float(self.score_sum[index] / k),
        }

    def stats_at_fraction(self, fraction: float) -> dict[str, float | int]:
        return self.stats_at_users(users_for_fraction(self.n, fraction))

    def deciles(self, bins: int = 10) -> pd.DataFrame:
        """Return approximately equal-sized score bins; decile 1 has the highest scores."""

        if not isinstance(bins, int) or bins < 2 or bins > self.n:
            raise ValueError(f"bins must be an integer between 2 and {self.n}")
        rows: list[dict[str, Any]] = []
        for decile, positions in enumerate(np.array_split(np.arange(self.n), bins), start=1):
            y = self.y[positions]
            t = self.t[positions]
            n_t = int(t.sum())
            n_c = int(len(positions) - n_t)
            y_t = int(y[t == 1].sum())
            y_c = int(y[t == 0].sum())
            rate_t = y_t / n_t if n_t else np.nan
            rate_c = y_c / n_c if n_c else np.nan
            uplift = rate_t - rate_c if n_t and n_c else np.nan
            rows.append(
                {
                    "decile": decile,
                    "users": len(positions),
                    "n_treated": n_t,
                    "n_control": n_c,
                    "treated_conversions": y_t,
                    "control_conversions": y_c,
                    "treatment_conversion_rate": rate_t,
                    "control_conversion_rate": rate_c,
                    "uplift": uplift,
                    "uplift_pp": uplift * 100 if np.isfinite(uplift) else np.nan,
                    "avg_score": float(self.score[positions].mean()),
                }
            )
        return pd.DataFrame(rows)


class UpliftMetricCalculator:
    """Calculate ranking metrics while reusing perfect-curve denominators."""

    def __init__(self, y_true: Any, treatment: Any):
        self.y, self.t = _validate_pair(y_true, treatment, require_variation=True)
        self.n = len(self.y)
        self.signature = (
            self.n,
            int(self.y.sum()),
            int(self.t.sum()),
            int((self.y * self.t).sum()),
        )
        perfect_qini = perfect_qini_curve(self.y, self.t, negative_effect=True)
        perfect_uplift = perfect_uplift_curve(self.y, self.t)
        _, self.qini_denominator = self._area_and_gain(*perfect_qini)
        _, self.auuc_denominator = self._area_and_gain(*perfect_uplift)

    def _area_and_gain(self, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if len(x) != len(y) or len(x) < 2 or x[-1] != self.n:
            raise ValueError("Invalid curve coordinates")
        area = float(auc(x / self.n, y / self.n))
        random_area = float(y[-1] / self.n / 2)
        return area, area - random_area

    @staticmethod
    def _normalized(numerator: float, denominator: float) -> float:
        if not np.isfinite(numerator) or not np.isfinite(denominator) or abs(denominator) < 1e-15:
            return np.nan
        return float(numerator / denominator)

    def evaluate_ranking(self, ranking: Ranking) -> dict[str, float]:
        if ranking.signature != self.signature:
            raise ValueError("Ranking and metric calculator use different outcome/treatment data")
        qini_area, qini_gain = self._area_and_gain(*ranking.qini_curve())
        uplift_area, uplift_gain = self._area_and_gain(*ranking.uplift_curve())
        rate_t = self.y[self.t == 1].mean()
        rate_c = self.y[self.t == 0].mean()
        ate = float(rate_t - rate_c)
        return {
            "qini_coefficient": self._normalized(qini_gain, self.qini_denominator),
            "auuc": self._normalized(uplift_gain, self.auuc_denominator),
            "qini_area": qini_area,
            "uplift_area": uplift_area,
            "ate": ate,
            "ate_pp": ate * 100,
            "qini_perfect_denominator": self.qini_denominator,
            "auuc_perfect_denominator": self.auuc_denominator,
        }

    def evaluate(self, score: Any) -> dict[str, float]:
        return self.evaluate_ranking(Ranking(self.y, self.t, score))

    def curve_frame(self, ranking: Ranking, max_points: int = 1_000) -> pd.DataFrame:
        """Return plottable per-user curves, downsampled without removing endpoints."""

        if max_points < 10:
            raise ValueError("max_points must be at least 10")
        x_q, qini = ranking.qini_curve()
        x_u, uplift = ranking.uplift_curve()
        fraction = np.unique(np.r_[x_q / self.n, x_u / self.n])
        qini_values = np.interp(fraction, x_q / self.n, qini / self.n)
        uplift_values = np.interp(fraction, x_u / self.n, uplift / self.n)
        if len(fraction) > max_points:
            selected = np.unique(np.linspace(0, len(fraction) - 1, max_points).astype(int))
            fraction = fraction[selected]
            qini_values = qini_values[selected]
            uplift_values = uplift_values[selected]
        qini_endpoint = qini[-1] / self.n
        uplift_endpoint = uplift[-1] / self.n
        return pd.DataFrame(
            {
                "fraction": fraction,
                "qini_per_user": qini_values,
                "uplift_per_user": uplift_values,
                "qini_random": fraction * qini_endpoint,
                "uplift_random": fraction * uplift_endpoint,
            }
        )


def evaluate_split(
    data: pd.DataFrame,
    score_columns: list[str] | tuple[str, ...],
    top_fractions: tuple[float, ...] = (0.1, 0.2),
    curve_points: int = 1_000,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate every score column on one shared set of rows."""

    y = data["conversion"].to_numpy()
    t = data["treatment"].to_numpy()
    calculator = UpliftMetricCalculator(y, t)
    rows: list[dict[str, Any]] = []
    curves: dict[str, pd.DataFrame] = {}
    for model in score_columns:
        ranking = Ranking(y, t, data[model].to_numpy())
        row = {"model": model, **calculator.evaluate_ranking(ranking)}
        for fraction in top_fractions:
            stats = ranking.stats_at_fraction(fraction)
            percentage = fraction * 100
            label = str(int(percentage)) if percentage.is_integer() else str(fraction)
            row[f"uplift_at_{label}pct"] = stats["uplift"]
            row[f"uplift_at_{label}pct_pp"] = stats["uplift_pp"]
            row[f"users_at_{label}pct"] = stats["users"]
        rows.append(row)
        curves[model] = calculator.curve_frame(ranking, max_points=curve_points)
    return pd.DataFrame(rows), curves


def split_holdout(
    data: pd.DataFrame,
    validation_fraction: float = 0.5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split existing holdout predictions into validation and final evaluation partitions."""

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    indices = np.arange(len(data))
    strata = data["treatment"].astype(str) + "_" + data["conversion"].astype(str)
    validation_indices, evaluation_indices = train_test_split(
        indices,
        train_size=validation_fraction,
        random_state=random_state,
        stratify=strata,
    )
    return data.iloc[validation_indices].copy(), data.iloc[evaluation_indices].copy()


def add_random_scores(data: pd.DataFrame, random_state: int) -> pd.DataFrame:
    result = data.copy()
    result["random"] = np.random.default_rng(random_state).random(len(result))
    return result


def select_model(validation_metrics: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Select by validation Qini, then AUUC, then model name for deterministic ties."""

    ranked = validation_metrics.copy()
    ranked["_qini"] = pd.to_numeric(ranked["qini_coefficient"], errors="coerce")
    ranked["_auuc"] = pd.to_numeric(ranked["auuc"], errors="coerce")
    finite = ranked[np.isfinite(ranked["_qini"])].copy()
    if finite.empty:
        raise ValueError("No model has a finite validation Qini coefficient")
    finite = finite.sort_values(
        ["_qini", "_auuc", "model"],
        ascending=[False, False, True],
        na_position="last",
    )
    finite["validation_rank"] = np.arange(1, len(finite) + 1)
    best_model = str(finite.iloc[0]["model"])
    ranked = ranked.drop(columns=["_qini", "_auuc"])
    ranked = ranked.merge(
        finite[["model", "validation_rank"]], on="model", how="left", validate="one_to_one"
    )
    return best_model, ranked


def percentile_interval(samples: Any, confidence_level: float = 0.95) -> dict[str, float]:
    values = np.asarray(samples, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    if not len(values):
        return {"lower": np.nan, "upper": np.nan, "mean": np.nan, "std": np.nan, "n": 0}
    alpha = (1 - confidence_level) / 2
    lower, upper = np.percentile(values, [100 * alpha, 100 * (1 - alpha)])
    return {
        "lower": float(lower),
        "upper": float(upper),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "n": int(len(values)),
    }


def iter_bootstrap_indices(
    n_users: int,
    n_bootstrap: int,
    random_state: int,
) -> Iterator[np.ndarray]:
    """Yield ordinary row-bootstrap indices with replacement."""

    if n_users <= 0 or n_bootstrap < 0:
        raise ValueError("Invalid bootstrap dimensions")
    rng = np.random.default_rng(random_state)
    for _ in range(n_bootstrap):
        yield rng.integers(0, n_users, size=n_users)


def valid_bootstrap_sample(y_true: np.ndarray, treatment: np.ndarray) -> bool:
    return len(np.unique(y_true)) == 2 and len(np.unique(treatment)) == 2
