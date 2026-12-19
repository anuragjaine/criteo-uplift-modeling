"""Synthetic data for tests and clearly labeled software demonstrations.

These data are not Criteo data and must never be used for resume metrics or business claims.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _expit(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values))


def make_synthetic_predictions(
    n_users: int = 20_000,
    random_state: int = 42,
    base_logit: float = -3.0,
) -> pd.DataFrame:
    """Create correlated synthetic scores with a known, noisy treatment effect."""

    if n_users < 100:
        raise ValueError("n_users must be at least 100")
    rng = np.random.default_rng(random_state)
    latent = rng.normal(size=n_users)
    treatment = rng.binomial(1, 0.85, size=n_users).astype(np.int8)
    control_probability = np.clip(_expit(base_logit + 0.5 * latent), 0.001, 0.95)
    true_effect = 0.01 + 0.02 * np.tanh(latent)
    treated_probability = np.clip(control_probability + true_effect, 0.001, 0.99)
    probability = np.where(treatment == 1, treated_probability, control_probability)
    conversion = rng.binomial(1, probability).astype(np.int8)

    def noisy(scale: float) -> np.ndarray:
        return true_effect + rng.normal(0, scale, size=n_users)

    data = pd.DataFrame(
        {
            "row_id": np.arange(n_users, dtype=np.int64),
            "treatment": treatment,
            "conversion": conversion,
            "xgboost_classifier": np.clip(
                control_probability + rng.normal(0, 0.02, size=n_users), 0, 1
            ),
            "s_learner": noisy(0.030),
            "t_learner": noisy(0.025),
            "x_learner": noisy(0.005),
            "r_learner": noisy(0.015),
            "causal_forest": noisy(0.020),
            "linear_dml": 0.01 + 0.02 * latent + rng.normal(0, 0.01, size=n_users),
            "causal_forest_dml": noisy(0.010),
            "dragonnet": noisy(0.008),
            "random": rng.random(n_users),
            "true_effect": true_effect,
        }
    )
    data["cfdml_lower"] = data["causal_forest_dml"] - 0.01
    data["cfdml_upper"] = data["causal_forest_dml"] + 0.01
    data["dragonnet_propensity"] = np.clip(0.85 + rng.normal(0, 0.01, size=n_users), 0.01, 0.99)
    return data


def write_synthetic_prediction_files(
    directory: str | Path,
    n_users: int = 2_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Write four files matching the original Kaggle artifact schemas."""

    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    data = make_synthetic_predictions(n_users, random_state)
    pd.DataFrame(
        {
            "y_true": data["conversion"],
            "y_pred_proba": data["xgboost_classifier"],
            "treatment": data["treatment"],
        }
    ).to_parquet(output / "baseline_predictions.parquet", index=False)
    pd.DataFrame(
        {
            "s_uplift": data["s_learner"],
            "t_uplift": data["t_learner"],
            "x_uplift": data["x_learner"],
            "r_uplift": data["r_learner"],
            "treatment": data["treatment"],
            "conversion": data["conversion"],
        }
    ).to_parquet(output / "meta_learner_predictions.parquet", index=False)
    pd.DataFrame(
        {
            "cf_uplift": data["causal_forest"],
            "ldml_uplift": data["linear_dml"],
            "cfdml_uplift": data["causal_forest_dml"],
            "cfdml_lower": data["cfdml_lower"],
            "cfdml_upper": data["cfdml_upper"],
            "treatment": data["treatment"],
            "conversion": data["conversion"],
        }
    ).to_parquet(output / "econml_predictions.parquet", index=False)
    pd.DataFrame(
        {
            "dn_uplift": data["dragonnet"],
            "dn_propensity": data["dragonnet_propensity"],
            "treatment": data["treatment"],
            "conversion": data["conversion"],
        }
    ).to_parquet(output / "dragonnet_predictions.parquet", index=False)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/demo"))
    parser.add_argument("--rows", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_synthetic_prediction_files(args.output_dir, args.rows, args.seed)
    combined = make_synthetic_predictions(args.rows, args.seed)
    combined["split"] = "evaluation"
    combined.to_parquet(args.output_dir / "evaluation_predictions.parquet", index=False)
    print(f"Synthetic demo files written to {args.output_dir}")
    print("WARNING: these are not Criteo results and must not be used as real metrics.")


if __name__ == "__main__":
    main()
